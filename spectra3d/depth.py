"""Stage 2: monocular depth (ported from monocular-depth-estimation/depth_inference.py).

Behavior is unchanged: Depth Anything V2 Small via transformers, per-image 0-1
normalisation, saved as <name>_depth.npy and <name>_depth_viz.png.
torch / transformers / matplotlib are imported lazily so `spectra3d --help` and
the other stages work without them.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from spectra3d.config import Config
from spectra3d.io_utils import RunDir

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_device(preference: str = "auto") -> str:
    import torch

    if preference in ("cuda", "cpu"):
        if preference == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("depth.device=cuda requested but CUDA is not available")
        return preference
    if torch.cuda.is_available():
        return "cuda"
    log.warning("CUDA GPU not found - falling back to CPU. Inference will be slower.")
    return "cpu"


def load_model(model_id: str, device: str):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    log.info("Loading model '%s' on device: %s", model_id, device)
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model


def read_image(image_path: str) -> np.ndarray:
    """Read an image as RGB (OpenCV loads BGR)."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input image not found: {image_path}")
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise ValueError(f"Could not decode image: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_inference(processor, model, device: str, rgb_image: np.ndarray) -> np.ndarray:
    """Return a raw depth map resized to the input image's height/width."""
    import torch

    h, w = rgb_image.shape[:2]
    inputs = processor(images=rgb_image, return_tensors="pt").to(device)
    with torch.no_grad():
        predicted = model(**inputs).predicted_depth  # (1, H', W')
    depth = torch.nn.functional.interpolate(
        predicted.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
    ).squeeze()
    return depth.cpu().numpy()


def normalize_depth(raw_depth: np.ndarray) -> np.ndarray:
    """Scale a raw depth array to 0.0-1.0 (flat maps become all zeros)."""
    dmin, dmax = raw_depth.min(), raw_depth.max()
    if dmax - dmin < 1e-8:
        return np.zeros_like(raw_depth, dtype=np.float32)
    return ((raw_depth - dmin) / (dmax - dmin)).astype(np.float32)


def save_outputs(normalized: np.ndarray, image_path: str, output_dir: Path) -> Tuple[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = os.path.splitext(os.path.basename(image_path))[0]
    output_dir.mkdir(parents=True, exist_ok=True)
    npy_path = output_dir / f"{base}_depth.npy"
    png_path = output_dir / f"{base}_depth_viz.png"
    np.save(npy_path, normalized)
    plt.imsave(png_path, normalized, cmap="gray")
    return str(npy_path), str(png_path)


def run(run_dir: RunDir, cfg: Config, image_dir: Optional[str] = None) -> Dict[str, Any]:
    src = Path(image_dir) if image_dir else run_dir.frames
    images = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS) if src.is_dir() else []
    if not images:
        raise FileNotFoundError(f"No input images found in {src}. Run the 'frames' stage first.")

    device = get_device(cfg.depth.device)
    processor, model = load_model(cfg.depth.model_id, device)

    done = 0
    for i, img in enumerate(images, 1):
        log.info("[%d/%d] depth: %s", i, len(images), img.name)
        raw = run_inference(processor, model, device, read_image(str(img)))
        save_outputs(normalize_depth(raw), str(img), run_dir.depth)
        done += 1

    return {"images": done, "device": device, "model_id": cfg.depth.model_id, "source_dir": str(src)}
