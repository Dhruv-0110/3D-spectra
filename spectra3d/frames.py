"""Stage 1: frame extraction (ported from frame-extraction/main.py).

Behavior is unchanged: keep a frame when the variance of its Laplacian is
>= ``frames.blur_threshold``. Redundancy/white-wall-aware selection is a later task.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

from spectra3d.config import Config
from spectra3d.io_utils import RunDir

log = logging.getLogger(__name__)


def run(run_dir: RunDir, cfg: Config, video: str) -> Dict[str, Any]:
    video_path = Path(video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video could not be opened: {video_path}")

    threshold = cfg.frames.blur_threshold
    out_dir = run_dir.frames
    frame_number = 0
    saved = 0
    min_score = float("inf")
    max_score = float("-inf")
    total_score = 0.0

    log.info("Frame extraction started: %s (threshold=%.2f)", video_path, threshold)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_number += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur_score = float(np.var(cv2.Laplacian(gray, cv2.CV_64F)))

            min_score = min(min_score, blur_score)
            max_score = max(max_score, blur_score)
            total_score += blur_score

            if blur_score >= threshold:
                saved += 1
                name = f"frame_{saved:04d}.{cfg.frames.image_ext}"
                if not cv2.imwrite(str(out_dir / name), frame):
                    raise RuntimeError(f"Could not write {out_dir / name}")
                log.debug("Frame %d: score=%.2f SAVED", frame_number, blur_score)
            else:
                log.debug("Frame %d: score=%.2f DISCARDED", frame_number, blur_score)
    finally:
        cap.release()

    if frame_number == 0:
        raise RuntimeError(f"No frames could be read from {video_path}")

    stats = {
        "video": str(video_path),
        "total_frames": frame_number,
        "saved_frames": saved,
        "discarded_frames": frame_number - saved,
        "min_score": min_score,
        "max_score": max_score,
        "avg_score": total_score / frame_number,
    }
    log.info(
        "Frames done: total=%d saved=%d discarded=%d (score min/avg/max = %.2f/%.2f/%.2f)",
        frame_number, saved, frame_number - saved, min_score, stats["avg_score"], max_score,
    )
    if saved == 0:
        log.warning("No frame passed the blur threshold; lower frames.blur_threshold.")
    return stats
