
"""Stage 1: frame extraction, quality filtering and keyframe selection."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

from spectra3d.config import Config
from spectra3d.io_utils import RunDir

log = logging.getLogger(__name__)

TARGET_FPS = 4
MAX_GAP_S = 1.0
BLUR_REL_THRESH = 0.6
WORK_WIDTH = 640
MIN_MOTION_FRAC = 0.02
WINDOW_SIZE = 15
LOW_TEXTURE_FEATURES = 20


def resize_frame(frame):
    height, width = frame.shape[:2]
    if width <= WORK_WIDTH:
        return frame
    new_height = int(height * WORK_WIDTH / width)
    return cv2.resize(
        frame, (WORK_WIDTH, new_height),
        interpolation=cv2.INTER_AREA
    )


def calculate_scores(gray):
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_score = float(np.var(laplacian))

    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    ten_score = float(np.mean(sx ** 2 + sy ** 2))

    return lap_score, ten_score


def calculate_feature_count(gray):
    features = cv2.goodFeaturesToTrack(
        gray, maxCorners=500, qualityLevel=0.01, minDistance=7
    )
    return 0 if features is None else len(features)


def check_exposure(gray):
    saturated = float(np.mean(gray >= 250))
    brightness = float(np.mean(gray) / 255.0)

    if saturated > 0.30:
        return False, "overexposed"
    if brightness < 0.05:
        return False, "underexposed"
    return True, "exposure_ok"


def add_relative_scores(records):
    for i, record in enumerate(records):
        start = max(0, i - WINDOW_SIZE)
        end = min(len(records), i + WINDOW_SIZE + 1)
        neighbours = records[start:end]

        lap_median = np.median(
            [r["laplacian_score"] for r in neighbours]
        )
        ten_median = np.median(
            [r["tenengrad_score"] for r in neighbours]
        )

        record["lap_ratio"] = (
            record["laplacian_score"] / max(float(lap_median), 1e-9)
        )
        record["ten_ratio"] = (
            record["tenengrad_score"] / max(float(ten_median), 1e-9)
        )
        record["sharpness_ratio"] = max(
            record["lap_ratio"], record["ten_ratio"]
        )
        record["low_texture"] = (
            record["feature_count"] < LOW_TEXTURE_FEATURES
        )
        record["sharp_enough"] = (
            record["sharpness_ratio"] >= BLUR_REL_THRESH
        )


def calculate_motion(previous_gray, current_gray):
    if previous_gray is None:
        return None

    points = cv2.goodFeaturesToTrack(
        previous_gray, maxCorners=200,
        qualityLevel=0.01, minDistance=7
    )
    if points is None or len(points) < 5:
        return None

    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray, current_gray, points, None
    )
    if next_points is None or status is None:
        return None

    valid = status.flatten() == 1
    if np.count_nonzero(valid) < 5:
        return None

    old = points.reshape(-1, 2)[valid]
    new = next_points.reshape(-1, 2)[valid]

    distances = np.linalg.norm(new - old, axis=1)
    return float(np.median(distances))


def run(run_dir: RunDir, cfg: Config, video: str) -> Dict[str, Any]:
    video_path = Path(video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = run_dir.frames
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video could not be opened: {video_path}")

    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

    records = []
    frames = []
    frame_number = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if timestamp <= 0 and frame_number:
                fps = cap.get(cv2.CAP_PROP_FPS)
                timestamp = frame_number / fps if fps > 0 else 0.0

            frame_number += 1
            working = resize_frame(frame)
            gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)

            lap, ten = calculate_scores(gray)
            exposure_ok, exposure_reason = check_exposure(gray)

            records.append({
                "frame_idx": frame_number - 1,
                "timestamp": timestamp,
                "laplacian_score": lap,
                "tenengrad_score": ten,
                "feature_count": calculate_feature_count(gray),
                "exposure_ok": exposure_ok,
                "exposure_reason": exposure_reason,
                "kept": False,
                "reason": "not_selected",
            })
            frames.append(frame)

    finally:
        cap.release()

    if not records:
        raise RuntimeError(f"No frames could be read from {video_path}")

    add_relative_scores(records)

    # Select the sharpest eligible frame in each time window.
    window_duration = 1.0 / TARGET_FPS
    windows = {}

    for record in records:
        if record["exposure_ok"] and record["sharp_enough"]:
            window_id = int(record["timestamp"] / window_duration)
            windows.setdefault(window_id, []).append(record)

    candidates = [
    record
    for record in records
    if record["exposure_ok"] and record["sharp_enough"]
    ]
    candidates.sort(key=lambda r: r["frame_idx"])

    previous_gray = None
    previous_time = None
    saved = 0

    for record in records:
        idx = record["frame_idx"]

        if not record["exposure_ok"]:
            record["reason"] = record["exposure_reason"]
            continue
        if not record["sharp_enough"]:
            record["reason"] = "relative_blur"
            continue
        if record not in candidates:
            record["reason"] = "not_best_in_window"
            continue

        frame = frames[idx]
        working = resize_frame(frame)
        gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)

        motion = calculate_motion(previous_gray, gray)
        min_displacement = MIN_MOTION_FRAC * gray.shape[1]
        time_gap = (
            float("inf") if previous_time is None
            else record["timestamp"] - previous_time
        )

        motion_ok = motion is not None and motion >= min_displacement
        time_ok = time_gap >= MAX_GAP_S

        if previous_gray is None or motion_ok or time_ok:
            saved += 1
            filename = f"frame_{saved:04d}.{cfg.frames.image_ext}"
            output_path = out_dir / filename

            if not cv2.imwrite(str(output_path), frame):
                raise RuntimeError(f"Could not write {output_path}")

            record["kept"] = True
            record["reason"] = (
                "first_frame" if previous_gray is None
                else "motion" if motion_ok else "max_gap"
            )
            record["saved_file"] = filename

            previous_gray = gray
            previous_time = record["timestamp"]
        else:
            record["reason"] = (
                "insufficient_motion" if motion is not None
                else "insufficient_features"
            )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2))

    scores = [r["laplacian_score"] for r in records]
    stats = {
        "video": str(video_path),
        "total_frames": len(records),
        "saved_frames": saved,
        "discarded_frames": len(records) - saved,
        "min_score": min(scores),
        "max_score": max(scores),
        "avg_score": float(np.mean(scores)),
    }

    log.info(
        "Frames done: total=%d saved=%d discarded=%d",
        len(records), saved, len(records) - saved
    )
    return stats
