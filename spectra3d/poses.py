"""Stage 2.5: camera poses, intrinsics, and sparse 3D/2D observations."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from spectra3d.config import Config
from spectra3d.io_utils import RunDir

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MIN_REGISTRATION_RATIO = 0.60


def _discover_frames(frames_dir: Path) -> List[str]:
    """Return sorted kept frame filenames from <run>/frames."""
    manifest_file = frames_dir / "manifest.json"
    if manifest_file.is_file():
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for key in ("frames", "kept_frames", "images"):
                    items = data.get(key)
                    if isinstance(items, list) and items:
                        names: List[str] = []
                        for item in items:
                            if isinstance(item, str):
                                names.append(Path(item).name)
                            elif isinstance(item, dict):
                                if item.get("kept") is False or item.get("dropped") is True:
                                    continue
                                raw = (
                                    item.get("file")
                                    or item.get("filename")
                                    or item.get("path")
                                    or item.get("frame")
                                )
                                if raw:
                                    names.append(Path(str(raw)).name)
                        if names:
                            return [n for n in names if (frames_dir / n).is_file()]
        except Exception as exc:
            log.debug("Could not parse frames manifest (%s); falling back to directory scan.", exc)

    return sorted(
        p.name
        for p in frames_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def _read_exif_focal_px(image_path: Path) -> Optional[float]:
    """Best-effort focal length in pixels from EXIF if Pillow is installed."""
    try:
        from PIL import ExifTags, Image  # type: ignore
    except ImportError:
        return None

    try:
        with Image.open(image_path) as img:
            w, h = img.size
            exif = img.getexif()
            if not exif:
                return None
            tag_map = {v: k for k, v in ExifTags.TAGS.items()}
            focal_35 = exif.get(tag_map.get("FocalLengthIn35mmFilm", -1))
            if focal_35 and float(focal_35) > 0:
                return float(focal_35) * max(w, h) / 36.0
            focal_mm = exif.get(tag_map.get("FocalLength", -1))
            if focal_mm is not None:
                val = float(focal_mm)
                if val > 0:
                    return val * max(w, h) / 36.0
    except Exception:
        return None
    return None


def _rigid_to_c2w_4x4(cam_from_world: Any) -> np.ndarray:
    """Convert a pycolmap Rigid3d / world-to-camera transform into 4x4 camera-to-world."""
    if hasattr(cam_from_world, "matrix"):
        mat34 = np.asarray(cam_from_world.matrix(), dtype=np.float64)
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :4] = mat34[:3, :4]
    else:
        rot = (
            cam_from_world.rotation.matrix()
            if hasattr(cam_from_world.rotation, "matrix")
            else np.asarray(cam_from_world.rotation, dtype=np.float64)
        )
        t = np.asarray(cam_from_world.translation, dtype=np.float64).reshape(3, 1)
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = rot
        w2c[:3, 3:4] = t

    rot_w2c = w2c[:3, :3]
    t_w2c = w2c[:3, 3:4]
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rot_w2c.T
    c2w[:3, 3:4] = -rot_w2c.T @ t_w2c
    return c2w


def _load_external_poses(
    poses_path: Path, frame_names: List[str]
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    """Load poses/intrinsics from an external JSON file."""
    if not poses_path.is_file():
        raise FileNotFoundError(f"External poses file not found: {poses_path}")

    payload = json.loads(poses_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("External poses JSON must be a top-level object.")

    intrinsics = payload.get("intrinsics") or {}
    raw_frames = payload.get("frames")

    lookup: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_frames, dict):
        for k, v in raw_frames.items():
            if isinstance(v, dict):
                lookup[Path(k).name] = v
                lookup[Path(k).stem] = v
    elif isinstance(raw_frames, list):
        for entry in raw_frames:
            if isinstance(entry, dict):
                ident = (
                    entry.get("frame")
                    or entry.get("filename")
                    or entry.get("image")
                    or entry.get("id")
                )
                if ident is not None:
                    lookup[Path(str(ident)).name] = entry
                    lookup[Path(str(ident)).stem] = entry
    else:
        raise ValueError("External poses JSON must contain a 'frames' list or mapping.")

    frame_records: List[Dict[str, Any]] = []
    for fname in frame_names:
        stem = Path(fname).stem
        entry = lookup.get(fname) or lookup.get(stem)
        c2w_raw = None
        if isinstance(entry, dict):
            c2w_raw = entry.get("camera_to_world") or entry.get("c2w") or entry.get("pose")
        if c2w_raw is not None:
            mat = np.asarray(c2w_raw, dtype=np.float64)
            if mat.shape != (4, 4):
                raise ValueError(f"Pose for '{fname}' must be a 4x4 matrix, got {mat.shape}.")
            frame_records.append({
                "frame": fname,
                "registered": True,
                "camera_to_world": mat.tolist(),
            })
        else:
            frame_records.append({
                "frame": fname,
                "registered": False,
                "camera_to_world": None,
            })

    sparse_data = {
        "points3D": payload.get("points3D", []),
        "observations": payload.get("observations", {}),
    }
    return intrinsics, frame_records, sparse_data


def _run_pycolmap(
    frames_dir: Path, poses_dir: Path, frame_names: List[str]
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    """Estimate poses, shared SIMPLE_RADIAL intrinsics, and sparse 3D/2D data via pycolmap."""
    try:
        import pycolmap  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "pycolmap is not installed in this environment. Install it or pass --poses-from <json>."
        ) from exc

    colmap_work = poses_dir / "_colmap"
    colmap_work.mkdir(parents=True, exist_ok=True)
    db_path = colmap_work / "database.db"
    sparse_dir = colmap_work / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    focal_prior = _read_exif_focal_px(frames_dir / frame_names[0]) if frame_names else None
    reader_opts = pycolmap.ImageReaderOptions()
    if hasattr(reader_opts, "camera_model"):
        reader_opts.camera_model = "SIMPLE_RADIAL"
    if hasattr(reader_opts, "single_camera"):
        reader_opts.single_camera = True
    elif hasattr(reader_opts, "camera_mode") and hasattr(pycolmap, "CameraMode"):
        reader_opts.camera_mode = pycolmap.CameraMode.SINGLE
    if focal_prior is not None and focal_prior > 0 and hasattr(reader_opts, "camera_params"):
        reader_opts.camera_params = f"{focal_prior:.2f},0.0,0.0,0.0"

    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(frames_dir),
        image_list=frame_names,
        reader_options=reader_opts,
    )
    pycolmap.match_sequential(database_path=str(db_path))

    reconstructions = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(frames_dir),
        output_path=str(sparse_dir),
    )

    best_rec = None
    if isinstance(reconstructions, dict) and reconstructions:
        best_rec = max(reconstructions.values(), key=lambda r: r.num_reg_images())
    elif isinstance(reconstructions, (list, tuple)) and reconstructions:
        best_rec = max(reconstructions, key=lambda r: r.num_reg_images())
    else:
        candidates = [p for p in sparse_dir.iterdir() if p.is_dir()]
        if candidates:
            models = [pycolmap.Reconstruction(str(p)) for p in candidates]
            best_rec = max(models, key=lambda r: r.num_reg_images())

    if best_rec is None:
        raise RuntimeError("pycolmap failed to produce any reconstruction.")

    cam_intrinsics: Dict[str, Any] = {}
    if best_rec.cameras:
        cam_id, cam = next(iter(best_rec.cameras.items()))
        cam_intrinsics = {
            "camera_id": int(cam_id),
            "model": str(cam.model.name) if hasattr(cam.model, "name") else str(cam.model),
            "width": int(cam.width),
            "height": int(cam.height),
            "params": [float(x) for x in cam.params],
        }

    reg_by_name: Dict[str, Any] = {}
    for _img_id, img in best_rec.images.items():
        if img.has_pose:
            reg_by_name[Path(img.name).name] = img

    frame_records: List[Dict[str, Any]] = []
    for fname in frame_names:
        img = reg_by_name.get(fname)
        if img is not None and img.has_pose:
            c2w = _rigid_to_c2w_4x4(img.cam_from_world())
            frame_records.append({
                "frame": fname,
                "registered": True,
                "camera_to_world": c2w.tolist(),
            })
        else:
            frame_records.append({
                "frame": fname,
                "registered": False,
                "camera_to_world": None,
            })

    points3d_out: List[Dict[str, Any]] = []
    obs_by_frame: Dict[str, List[Dict[str, Any]]] = {fname: [] for fname in frame_names}

    for pt_id, pt in best_rec.points3D.items():
        xyz = [float(x) for x in pt.xyz]
        rgb = [int(x) for x in pt.color] if hasattr(pt, "color") else [255, 255, 255]
        track_items: List[Dict[str, Any]] = []
        for elem in pt.track.elements:
            img_obj = best_rec.images.get(elem.image_id)
            if img_obj is None:
                continue
            fname = Path(img_obj.name).name
            kp = img_obj.points2D[elem.point2D_idx]
            uv = [float(kp.xy[0]), float(kp.xy[1])]
            track_items.append({"frame": fname, "uv": uv})
            if fname in obs_by_frame:
                obs_by_frame[fname].append({"point3D_id": int(pt_id), "uv": uv})
        points3d_out.append({
            "point3D_id": int(pt_id),
            "xyz": xyz,
            "color": rgb,
            "track": track_items,
        })

    sparse_data = {
        "points3D": points3d_out,
        "observations": obs_by_frame,
    }
    return cam_intrinsics, frame_records, sparse_data


def run(run_dir: RunDir, cfg: Config, poses_from: Optional[str] = None) -> Dict[str, Any]:
    """Estimate camera poses, intrinsics, and sparse observations into <run>/poses."""
    frame_names = _discover_frames(run_dir.frames)
    if not frame_names:
        raise FileNotFoundError(
            f"No frames found in '{run_dir.frames}'. Run 'spectra3d frames' first."
        )

    run_dir.poses.mkdir(parents=True, exist_ok=True)
    method = (cfg.poses.method or "colmap").lower()

    if poses_from:
        source_name = "external"
        intrinsics, frame_records, sparse_data = _load_external_poses(Path(poses_from), frame_names)
    elif method == "external":
        raise ValueError("cfg.poses.method='external' requires --poses-from <json>.")
    else:
        source_name = "pycolmap"
        intrinsics, frame_records, sparse_data = _run_pycolmap(
            run_dir.frames, run_dir.poses, frame_names
        )

    total_frames = len(frame_records)
    registered_frames = [r["frame"] for r in frame_records if r["registered"]]
    unregistered_frames = [r["frame"] for r in frame_records if not r["registered"]]
    reg_count = len(registered_frames)
    reg_ratio = reg_count / total_frames if total_frames else 0.0

    poses_payload = {
        "source": source_name,
        "intrinsics": intrinsics,
        "frames": frame_records,
        "registered_frames": registered_frames,
        "unregistered_frames": unregistered_frames,
        "summary": {
            "total_frames": total_frames,
            "registered_frames": reg_count,
            "unregistered_frames": len(unregistered_frames),
            "registration_ratio": round(reg_ratio, 4),
            "min_registration_ratio": MIN_REGISTRATION_RATIO,
        },
    }

    poses_json_path = run_dir.poses / "poses.json"
    poses_json_path.write_text(json.dumps(poses_payload, indent=2), encoding="utf-8")

    sparse_json_path = run_dir.poses / "sparse_points.json"
    sparse_json_path.write_text(json.dumps(sparse_data, indent=2), encoding="utf-8")

    if reg_ratio < MIN_REGISTRATION_RATIO:
        raise RuntimeError(
            f"Low pose registration ({reg_count}/{total_frames} = {reg_ratio:.1%}, "
            f"minimum required {MIN_REGISTRATION_RATIO:.0%}). "
            "Move the camera more slowly and ensure plenty of visual texture/features are in view."
        )

    return {
        "source": source_name,
        "total_frames": total_frames,
        "registered_frames": reg_count,
        "unregistered_frames": len(unregistered_frames),
        "registration_ratio": round(reg_ratio, 4),
        "sparse_points": len(sparse_data.get("points3D", [])),
        "poses_json": str(poses_json_path),
        "sparse_json": str(sparse_json_path),
    }