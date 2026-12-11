import json

import numpy as np
import pytest

from spectra3d.cli import build_parser, main
from spectra3d.config import ConfigError, load_config


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("frames", "depth", "poses", "stabilize", "fuse", "mesh", "run-all"):
        assert cmd in out


def test_every_subcommand_has_help():
    parser = build_parser()
    for cmd in ("frames", "depth", "poses", "stabilize", "fuse", "mesh", "run-all"):
        with pytest.raises(SystemExit) as e:
            parser.parse_args([cmd, "--help"])
        assert e.value.code == 0


def test_config_defaults_and_overrides(tmp_path):
    cfg = load_config(None, ["mesh.poisson_depth=9", "mesh.formats=ply,obj,stl", "frames.blur_threshold=12"])
    assert cfg.mesh.poisson_depth == 9
    assert cfg.mesh.formats == ["ply", "obj", "stl"]
    assert cfg.frames.blur_threshold == 12.0


@pytest.mark.parametrize("bad", ["mesh.nope=1", "mesh.poisson_depth=abc", "oops", "mesh=3"])
def test_bad_overrides_rejected(bad):
    with pytest.raises(ConfigError):
        load_config(None, [bad])


def test_yaml_file_loads(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("cloud:\n  voxel_size: 0.5\n")
    assert load_config(str(f)).cloud.voxel_size == 0.5


def test_not_implemented_stage_recorded(tmp_path):
    rc = main(["stabilize", "--run", "t", "--runs-root", str(tmp_path)])
    assert rc == 3
    m = json.loads((tmp_path / "t" / "manifest.json").read_text())
    assert m["stages"]["stabilize"]["status"] == "not_implemented"
    for sub in ("frames", "depth", "poses", "clouds", "mesh"):
        assert (tmp_path / "t" / sub).is_dir()


def test_frames_stage(tmp_path):
    cv2 = pytest.importorskip("cv2")
    video = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    rng = np.random.default_rng(0)
    for i in range(10):
        # even frames: sharp noise texture; odd frames: flat grey (blur score ~0)
        img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8) if i % 2 == 0 else np.full((120, 160, 3), 128, np.uint8)
        w.write(img)
    w.release()
    assert main(["frames", "--run", "t", "--runs-root", str(tmp_path), "--video", str(video)]) == 0
    m = json.loads((tmp_path / "t" / "manifest.json").read_text())
    st = m["stages"]["frames"]
    assert st["status"] == "ok"
    assert st["stats"]["total_frames"] == 10 and st["stats"]["saved_frames"] == 5
    assert len(list((tmp_path / "t" / "frames").glob("frame_*.jpg"))) == 5


def test_frames_missing_video_fails_and_is_recorded(tmp_path):
    assert main(["frames", "--run", "t", "--runs-root", str(tmp_path), "--video", "nope.mp4"]) == 1
    m = json.loads((tmp_path / "t" / "manifest.json").read_text())
    assert m["stages"]["frames"]["status"] == "failed"


def test_fuse_and_mesh_stages(tmp_path):
    o3d = pytest.importorskip("open3d")
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=40)
    pcd = sphere.sample_points_uniformly(20000)
    cloud = tmp_path / "in.ply"
    o3d.io.write_point_cloud(str(cloud), pcd)
    base = ["--run", "t", "--runs-root", str(tmp_path)]
    assert main(["fuse", *base, "--input", str(cloud), "--set", "cloud.voxel_size=0.03"]) == 0
    assert (tmp_path / "t" / "clouds" / "cleaned.ply").is_file()
    assert main(["mesh", *base, "--set", "mesh.poisson_depth=6", "--set", "mesh.normal_radius=0.2",
                 "--set", "mesh.formats=ply,obj,stl"]) == 0
    for ext in ("ply", "obj", "stl"):
        assert (tmp_path / "t" / "mesh" / f"reconstructed.{ext}").is_file()
    m = json.loads((tmp_path / "t" / "manifest.json").read_text())
    assert m["stages"]["mesh"]["stats"]["final_triangles"] > 0


def test_run_all_skips_unimplemented_stages(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    o3d = pytest.importorskip("open3d")
    import spectra3d.depth as depth
    import spectra3d.poses as poses

    monkeypatch.setattr(depth, "run", lambda run_dir, cfg, image_dir=None: {"images": 0, "stub": True})
    monkeypatch.setattr(poses, "run", lambda run_dir, cfg, poses_from=None: {"registered_frames": 0, "stub": True})

    video = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    rng = np.random.default_rng(1)
    for _ in range(4):
        w.write(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
    w.release()

    # No cloud supplied -> fuse must fail with a clear error, after frames/depth/poses ok and
    # stabilize recorded as not_implemented.
    base = ["--run", "t", "--runs-root", str(tmp_path), "--video", str(video)]
    assert main(["run-all", *base]) == 1
    st = json.loads((tmp_path / "t" / "manifest.json").read_text())["stages"]
    assert st["frames"]["status"] == "ok" and st["depth"]["status"] == "ok" and st["poses"]["status"] == "ok"
    assert st["stabilize"]["status"] == "not_implemented"
    assert st["fuse"]["status"] == "failed" and "--cloud" in st["fuse"]["error"]

    # With a cloud, the whole chain completes.
    cloud = tmp_path / "c.ply"
    pcd = o3d.geometry.TriangleMesh.create_sphere(1.0, 30).sample_points_uniformly(15000)
    o3d.io.write_point_cloud(str(cloud), pcd)
    rc = main(["run-all", *base, "--cloud", str(cloud), "--set", "cloud.voxel_size=0.03",
               "--set", "mesh.poisson_depth=6", "--set", "mesh.normal_radius=0.2"])
    assert rc == 0
    st = json.loads((tmp_path / "t" / "manifest.json").read_text())["stages"]
    assert st["fuse"]["status"] == "ok" and st["mesh"]["status"] == "ok"
