import numpy as np
import open3d as o3d

from spectra3d.config import Config
from spectra3d.io_utils import RunDir
from spectra3d.mesh import run as run_mesh


def test_synthetic_noisy_cube_room(tmp_path):
    # 1. Ek nakli cube-room (6 deewaron) ke points generate karna
    rng = np.random.default_rng(42)
    n_per_face = 1500
    u = rng.uniform(-1.0, 1.0, (6, n_per_face))
    v = rng.uniform(-1.0, 1.0, (6, n_per_face))

    faces = [
        np.column_stack([np.full(n_per_face, -1.0), u[0], v[0]]),
        np.column_stack([np.full(n_per_face,  1.0), u[1], v[1]]),
        np.column_stack([u[2], np.full(n_per_face, -1.0), v[2]]),
        np.column_stack([u[3], np.full(n_per_face,  1.0), v[3]]),
        np.column_stack([u[4], v[4], np.full(n_per_face, -1.0)]),
        np.column_stack([u[5], v[5], np.full(n_per_face,  1.0)]),
    ]
    room_points = np.vstack(faces)

    # 2. Usmein 3% random noise (outliers) add karna
    n_noise = int(0.03 * len(room_points))
    noise_points = rng.uniform(-1.8, 1.8, (n_noise, 3))
    all_points = np.vstack([room_points, noise_points])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)

    run_dir = RunDir.create(tmp_path, "cube_test")
    input_ply = run_dir.clouds / "cleaned.ply"
    o3d.io.write_point_cloud(str(input_ply), pcd)

    # 3. Leader ke Config aur RunDir ke saath Stage 4b mesh pipeline run karna
    cfg = Config()
    cfg.cloud.voxel_size = 0.05
    cfg.mesh.poisson_depth = 6
    cfg.mesh.max_dist_voxels = 3.0
    cfg.mesh.formats = ["ply", "obj", "stl"]

    report = run_mesh(run_dir, cfg)

    # Check 1: Sirf 1 dominant component bacha hai
    assert report["component_count"] == 1

    # Check 2: Koi bhi vertex input point cloud se 3 voxels se zyada door nahi hai
    out_mesh = o3d.io.read_triangle_mesh(str(run_dir.mesh / "reconstructed.ply"))
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    max_allowed_dist = cfg.mesh.max_dist_voxels * cfg.cloud.voxel_size
    for vert in np.asarray(out_mesh.vertices):
        _, _, dist_sq = pcd_tree.search_knn_vector_3d(vert, 1)
        assert np.sqrt(dist_sq[0]) <= max_allowed_dist + 1e-6

    # Check 3: Saari requested files aur mesh_report.json ban gayi hain
    assert (run_dir.mesh / "reconstructed.ply").is_file()
    assert (run_dir.mesh / "reconstructed.obj").is_file()
    assert (run_dir.mesh / "reconstructed.stl").is_file()
    assert (run_dir.mesh / "mesh_report.json").is_file()
