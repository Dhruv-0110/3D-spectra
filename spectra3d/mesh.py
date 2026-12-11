"""Stage 4b: surface reconstruction (ported from the Poisson cell of notebooks/meshcreation.ipynb).

Behavior is unchanged: normals -> consistent-tangent-plane orientation -> Poisson
-> remove vertices under a density quantile -> export. Artifact trimming,
camera-based normal orientation, etc. come in a later task.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from spectra3d.config import Config
from spectra3d.io_utils import RunDir

log = logging.getLogger(__name__)

SUPPORTED_FORMATS = {"ply", "obj", "stl"}


def run(run_dir: RunDir, cfg: Config, input_path: Optional[str] = None) -> Dict[str, Any]:
    import open3d as o3d

    m = cfg.mesh
    bad = set(m.formats) - SUPPORTED_FORMATS
    if bad:
        raise ValueError(f"Unsupported mesh formats {sorted(bad)}; use {sorted(SUPPORTED_FORMATS)}")

    src = Path(input_path) if input_path else run_dir.clouds / "cleaned.ply"
    if not src.is_file():
        raise FileNotFoundError(f"No input point cloud at {src}. Run the 'fuse' stage first.")

    pcd = o3d.io.read_point_cloud(str(src))
    n_points = len(pcd.points)
    if n_points == 0:
        raise ValueError(f"Point cloud {src} has no points.")
    log.info("Loaded %d points from %s", n_points, src)

    log.info("Estimating normals (radius=%s, max_nn=%d)", m.normal_radius, m.normal_max_nn)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=m.normal_radius, max_nn=m.normal_max_nn)
    )
    pcd.orient_normals_consistent_tangent_plane(k=m.orient_k)

    log.info("Poisson reconstruction (depth=%d, scale=%s)", m.poisson_depth, m.poisson_scale)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=m.poisson_depth, scale=m.poisson_scale
    )
    raw_vertices, raw_triangles = len(mesh.vertices), len(mesh.triangles)

    mesh.remove_vertices_by_mask(np.asarray(densities) < np.quantile(densities, m.density_quantile))
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()  # needed for STL

    outputs = []
    run_dir.mesh.mkdir(parents=True, exist_ok=True)
    for fmt in m.formats:
        out = run_dir.mesh / f"reconstructed.{fmt}"
        if not o3d.io.write_triangle_mesh(str(out), mesh):
            raise RuntimeError(f"Could not write {out}")
        outputs.append(str(out))
        log.info("Saved mesh: %s", out)

    return {
        "input": str(src),
        "points": n_points,
        "poisson_vertices": raw_vertices,
        "poisson_triangles": raw_triangles,
        "final_vertices": len(mesh.vertices),
        "final_triangles": len(mesh.triangles),
        "outputs": outputs,
    }
