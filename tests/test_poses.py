from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from spectra3d.config import Config
from spectra3d.io_utils import RunDir
from spectra3d.poses import run as run_poses


def _make_run_with_frames(tmp_path: Path, count: int = 5, run_name: str = "pose_test") -> RunDir:
    run_dir = RunDir.create(str(tmp_path), run_name)
    for idx in range(count):
        (run_dir.frames / f"frame_{idx + 1:04d}.jpg").write_bytes(b"fake-jpeg")
    return run_dir


def test_external_poses_success_and_unregistered_excluded(tmp_path: Path) -> None:
    run_dir = _make_run_with_frames(tmp_path, count=5, run_name="reg_ok")
    eye = np.eye(4).tolist()
    ext_json = tmp_path / "ext_poses.json"
    ext_json.write_text(
        json.dumps({
            "intrinsics": {
                "model": "SIMPLE_RADIAL",
                "width": 848,
                "height": 478,
                "params": [600.0, 424.0, 239.0, 0.0],
            },
            "frames": [
                {"frame": "frame_0001.jpg", "camera_to_world": eye},
                {"frame": "frame_0002.jpg", "camera_to_world": eye},
                {"frame": "frame_0003.jpg", "camera_to_world": eye},
                {"frame": "frame_0004.jpg", "camera_to_world": eye},
                # frame_0005.jpg omitted -> unregistered (4/5 = 80% >= 60%)
            ],
            "points3D": [{"point3D_id": 1, "xyz": [0.0, 0.0, 2.0], "color": [128, 128, 128]}],
        }),
        encoding="utf-8",
    )

    stats = run_poses(run_dir, Config(), poses_from=str(ext_json))
    assert stats["total_frames"] == 5
    assert stats["registered_frames"] == 4
    assert stats["unregistered_frames"] == 1
    assert stats["registration_ratio"] == pytest.approx(0.8)

    poses_payload = json.loads((run_dir.poses / "poses.json").read_text(encoding="utf-8"))
    assert "frame_0005.jpg" in poses_payload["unregistered_frames"]
    assert "frame_0005.jpg" not in poses_payload["registered_frames"]

    by_frame = {item["frame"]: item for item in poses_payload["frames"]}
    assert by_frame["frame_0005.jpg"]["registered"] is False
    assert by_frame["frame_0005.jpg"]["camera_to_world"] is None
    assert np.allclose(np.asarray(by_frame["frame_0001.jpg"]["camera_to_world"]), np.eye(4))

    sparse_payload = json.loads((run_dir.poses / "sparse_points.json").read_text(encoding="utf-8"))
    assert len(sparse_payload["points3D"]) == 1


def test_under_60_percent_registration_aborts_with_guidance(tmp_path: Path) -> None:
    run_dir = _make_run_with_frames(tmp_path, count=5, run_name="reg_low")
    eye = np.eye(4).tolist()
    ext_json = tmp_path / "low_reg.json"
    ext_json.write_text(
        json.dumps({
            "intrinsics": {
                "model": "SIMPLE_RADIAL",
                "width": 848,
                "height": 478,
                "params": [600.0, 424.0, 239.0, 0.0],
            },
            "frames": [
                {"frame": "frame_0001.jpg", "camera_to_world": eye},
                {"frame": "frame_0002.jpg", "camera_to_world": eye},
                # Only 2/5 = 40% < 60%
            ],
        }),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="slower|texture"):
        run_poses(run_dir, Config(), poses_from=str(ext_json))

    poses_payload = json.loads((run_dir.poses / "poses.json").read_text(encoding="utf-8"))
    assert poses_payload["registered_frames"] == ["frame_0001.jpg", "frame_0002.jpg"]
    assert poses_payload["unregistered_frames"] == ["frame_0003.jpg", "frame_0004.jpg", "frame_0005.jpg"]


def test_missing_frames_raises_file_not_found(tmp_path: Path) -> None:
    run_dir = RunDir.create(str(tmp_path), "empty_frames")
    with pytest.raises(FileNotFoundError, match="No frames found"):
        run_poses(run_dir, Config())


def test_pycolmap_unavailable_raises_clean_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    run_dir = _make_run_with_frames(tmp_path, count=3, run_name="no_colmap")
    real_import = builtins.__import__

    def fake_import(name: str, *args, **kwargs):
        if name == "pycolmap":
            raise ImportError("No module named 'pycolmap'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="pycolmap is not installed"):
        run_poses(run_dir, Config())