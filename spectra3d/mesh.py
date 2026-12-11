"""Stage 4b: Screened Poisson surface reconstruction and ordered anti-bubble trimming."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from spectra3d.config import Config
from spectra3d.io_utils import RunDir

log = logging.getLogger(__name__)

SUPPORTED_FORMATS = {"ply", "obj", "stl"}


def _load_point_cloud_with_cameras(ply_path: Path):
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(ply_path))
    if len(pcd.points) == 0:
        raise ValueError(f"Point cloud {ply_path} has no points.")

    camera_centers = None
    try:
        tpcd = o3d.t.io.read_point_cloud(str(ply_path))
        if all(k in tpcd.point for k in ("cam_x", "cam_y", "cam_z")):
            cx = tpcd.point["cam_x"].numpy().reshape(-1, 1)
            cy = tpcd.point["cam_y"].numpy().reshape(-1, 1)
            cz = tpcd.point["cam_z"].numpy().reshape(-1, 1)
            camera_centers = np.hstack([cx, cy, cz])
            log.info("Loaded per-point camera centers from PLY.")
        elif "camera_centers" in tpcd.point:
            camera_centers = tpcd.point["camera_centers"].numpy()
            log.info("Loaded 'camera_centers' attribute from PLY.")
    except Exception as exc:
        log.debug("No custom camera center attributes found (%s); using fallback.", exc)

    return pcd, camera_centers


def _estimate_and_orient_normals(pcd, voxel_size: float, radius: float, max_nn: int, orient_k: int, camera_centers=None):
    import open3d as o3d

    log.info("Estimating normals (radius=%.4f, max_nn=%d)", radius, max_nn)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )

    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)

    if camera_centers is not None and len(camera_centers) == len(points):
        log.info("Orienting normals toward per-point camera centers...")
        to_cam = camera_centers - points
        dots = np.sum(normals * to_cam, axis=1)
        flip_mask = dots < 0
        flip_ratio = float(np.mean(flip_mask))

        normals[flip_mask] *= -1.0
        pcd.normals = o3d.utility.Vector3dVector(normals)

        log.info("Flipped normal fraction: %.2f%%", flip_ratio * 100.0)
        if flip_ratio > 0.40:
            log.warning(
                "High normal flip ratio (%.2f%% > 40%%). Check input point cloud or camera poses.",
                flip_ratio * 100.0,
            )
    else:
        if len(points) > 25000:
            log.info("Large point cloud without cameras; orienting normals toward exterior viewpoint...")
            bbox_min = np.min(points, axis=0)
            bbox_max = np.max(points, axis=0)
            virtual_cam = np.array([
                (bbox_min[0] + bbox_max[0]) / 2.0,
                bbox_min[1] - (bbox_max[1] - bbox_min[1]),
                bbox_max[2] + (bbox_max[2] - bbox_min[2]),
            ])
            to_cam = virtual_cam - points
            flip_mask = np.sum(normals * to_cam, axis=1) < 0
            normals[flip_mask] *= -1.0
            pcd.normals = o3d.utility.Vector3dVector(normals)
        else:
            log.info("No camera centers available; falling back to consistent tangent plane (k=%d)", orient_k)
            pcd.orient_normals_consistent_tangent_plane(k=orient_k)

    return pcd


def _reconstruct_and_trim(
    pcd,
    voxel_size: float,
    poisson_depth: int,
    poisson_scale: float,
    density_quantile: float,
    max_dist_voxels: float,
    min_component_frac: float,
) -> Tuple[Any, Dict[str, Dict[str, int]], int]:
    import open3d as o3d

    steps: Dict[str, Dict[str, int]] = {}

    log.info("Screened Poisson reconstruction (depth=%d, scale=%s, linear_fit=True)", poisson_depth, poisson_scale)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd,
        depth=poisson_depth,
        scale=poisson_scale,
        linear_fit=True,
    )
    densities = np.asarray(densities)
    steps["raw_poisson"] = {"vertices": len(mesh.vertices), "triangles": len(mesh.triangles)}

    # 1. Density quantile trim
    if len(densities) > 0 and density_quantile > 0:
        thresh = np.quantile(densities, density_quantile)
        mesh.remove_vertices_by_mask(densities < thresh)
    steps["after_density_trim"] = {"vertices": len(mesh.vertices), "triangles": len(mesh.triangles)}

    # 2. Distance-to-cloud trim (KD-tree)
    if len(mesh.vertices) > 0:
        pcd_tree = o3d.geometry.KDTreeFlann(pcd)
        max_dist = max_dist_voxels * voxel_size
        mesh_verts = np.asarray(mesh.vertices)
        far_mask = np.zeros(len(mesh_verts), dtype=bool)
        for i, v in enumerate(mesh_verts):
            _, _, dist_sq = pcd_tree.search_knn_vector_3d(v, 1)
            if np.sqrt(dist_sq[0]) > max_dist:
                far_mask[i] = True
        mesh.remove_vertices_by_mask(far_mask)
    steps["after_distance_trim"] = {"vertices": len(mesh.vertices), "triangles": len(mesh.triangles)}

    # 3. AABB boundary crop (expanded by 2 * voxel)
    if len(mesh.vertices) > 0:
        aabb = pcd.get_axis_aligned_bounding_box()
        margin = 2.0 * voxel_size
        expanded_aabb = o3d.geometry.AxisAlignedBoundingBox(
            min_bound=aabb.min_bound - margin,
            max_bound=aabb.max_bound + margin,
        )
        mesh = mesh.crop(expanded_aabb)
    steps["after_aabb_crop"] = {"vertices": len(mesh.vertices), "triangles": len(mesh.triangles)}

    # 4. Connected component filter
    component_count = 0
    if len(mesh.triangles) > 0:
        triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)

        if len(cluster_n_triangles) > 0:
            max_tris = np.max(cluster_n_triangles)
            min_tris = min_component_frac * max_tris
            triangles_to_remove = cluster_n_triangles[triangle_clusters] < min_tris
            mesh.remove_triangles_by_mask(triangles_to_remove)
            mesh.remove_unreferenced_vertices()
            _, remaining_clusters, _ = mesh.cluster_connected_triangles()
            component_count = len(remaining_clusters)
    steps["after_component_filter"] = {"vertices": len(mesh.vertices), "triangles": len(mesh.triangles)}

    # 5. Mesh hygiene & normals
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    steps["final_clean"] = {"vertices": len(mesh.vertices), "triangles": len(mesh.triangles)}

    return mesh, steps, component_count
def run(run_dir: RunDir, cfg: Config, input_path: Optional[str] = None, stage4a_warned: bool = False) -> Dict[str, Any]:
    import open3d as o3d

    m = cfg.mesh
    voxel_size = float(cfg.cloud.voxel_size)
    radius = float(m.normal_radius) if m.normal_radius is not None else 3.0 * voxel_size

    bad = set(m.formats) - SUPPORTED_FORMATS
    if bad:
        raise ValueError(f"Unsupported mesh formats {sorted(bad)}; use {sorted(SUPPORTED_FORMATS)}")

    src = Path(input_path) if input_path else run_dir.clouds / "cleaned.ply"
    if not src.is_file():
        raise FileNotFoundError(f"No input point cloud at {src}. Run the 'fuse' stage first.")

    poisson_depth = int(m.poisson_depth)
    if stage4a_warned:
        poisson_depth = max(1, poisson_depth - 1)
        log.warning("Stage 4a warning detected; reducing poisson_depth to %d.", poisson_depth)

    pcd, camera_centers = _load_point_cloud_with_cameras(src)
    n_points = len(pcd.points)
    log.info("Loaded %d points from %s", n_points, src)

    pcd = _estimate_and_orient_normals(
        pcd,
        voxel_size=voxel_size,
        radius=radius,
        max_nn=int(m.normal_max_nn),
        orient_k=int(m.orient_k),
        camera_centers=camera_centers,
    )

    mesh, report_steps, component_count = _reconstruct_and_trim(
        pcd=pcd,
        voxel_size=voxel_size,
        poisson_depth=poisson_depth,
        poisson_scale=float(m.poisson_scale),
        density_quantile=float(m.density_quantile),
        max_dist_voxels=float(m.max_dist_voxels),
        min_component_frac=float(m.min_component_frac),
    )

    if m.scale_to_mm:
        log.info("Scaling mesh coordinates by 1000x (meters -> millimeters).")
        mesh.scale(1000.0, center=(0, 0, 0))
        mesh.compute_triangle_normals()
        mesh.compute_vertex_normals()

    outputs = []
    run_dir.mesh.mkdir(parents=True, exist_ok=True)
    for fmt in m.formats:
        fmt_clean = fmt.lower().strip(".")
        out = run_dir.mesh / f"reconstructed.{fmt_clean}"
        if fmt_clean == "stl":
            mesh.compute_triangle_normals()
            log.info("Note: STL files carry no inherent unit metadata (units depend on mesh.scale_to_mm).")
        if not o3d.io.write_triangle_mesh(str(out), mesh):
            raise RuntimeError(f"Could not write {out}")
        outputs.append(str(out))
        log.info("Saved mesh: %s", out)

    if len(mesh.vertices) > 0:
        bbox = mesh.get_axis_aligned_bounding_box()
        bbox_dict = {
            "min_bound": bbox.min_bound.tolist(),
            "max_bound": bbox.max_bound.tolist(),
            "extent": bbox.get_extent().tolist(),
        }
    else:
        bbox_dict = {"min_bound": [], "max_bound": [], "extent": []}

    is_watertight = bool(mesh.is_watertight()) if len(mesh.triangles) > 0 else False

    report = {
        "input": str(src),
        "points": n_points,
        "unit": "millimeters" if m.scale_to_mm else "meters",
        "steps": report_steps,
        "poisson_vertices": report_steps["raw_poisson"]["vertices"],
        "poisson_triangles": report_steps["raw_poisson"]["triangles"],
        "final_vertices": len(mesh.vertices),
        "final_triangles": len(mesh.triangles),
        "component_count": int(component_count),
        "is_watertight": is_watertight,
        "bounding_box": bbox_dict,
        "outputs": outputs,
    }

    report_path = run_dir.mesh / "mesh_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Saved mesh report: %s", report_path)

    return report


def view_file(file_path: str | Path) -> None:
    import open3d as o3d

    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"Geometry file not found: {p}")

    mesh = o3d.io.read_triangle_mesh(str(p))
    if len(mesh.triangles) > 0:
        mesh.compute_vertex_normals()
        o3d.visualization.draw_geometries([mesh], window_name=f"Spectra3D Viewer - {p.name}")
    else:
        pcd = o3d.io.read_point_cloud(str(p))
        o3d.visualization.draw_geometries([pcd], window_name=f"Spectra3D Viewer - {p.name}")
