# """
# depth_inference.py
# -------------------
# Spectra3D - Stage 2: Monocular Depth Estimation

# Loads a pre-trained Depth Anything V2 (Small) model and generates a
# per-pixel depth map for an input RGB image.

# Usage:
#     python depth_inference.py --image test.jpg

# Outputs (next to the input image, or in --output-dir if given):
#     <basename>_depth.npy       -> raw float32 depth array, normalized 0.0-1.0
#     <basename>_depth_viz.png   -> grayscale visualization of the depth map

# Dependencies:
#     pip install torch torchvision transformers opencv-python numpy matplotlib
# """

# import argparse
# import os

# import cv2
# import numpy as np
# import torch
# from transformers import AutoImageProcessor, AutoModelForDepthEstimation
# import matplotlib.pyplot as plt


# MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


# def get_device() -> str:
#     """Prefer CUDA as specified, fall back to CPU if no GPU is available."""
#     if torch.cuda.is_available():
#         return "cuda"
#     print("[WARN] CUDA GPU not found — falling back to CPU. "
#           "Inference will be slower.")
#     return "cpu"


# def load_model(device: str):
#     """Load Depth Anything V2 Small + its matching image processor."""
#     print(f"[INFO] Loading model '{MODEL_ID}' on device: {device}")
#     processor = AutoImageProcessor.from_pretrained(MODEL_ID)
#     model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(device)
#     model.eval()
#     return processor, model


# def read_image(image_path: str) -> np.ndarray:
#     """Read an image from disk as RGB (OpenCV loads BGR by default)."""
#     if not os.path.exists(image_path):
#         raise FileNotFoundError(f"Input image not found: {image_path}")

#     bgr_image = cv2.imread(image_path)
#     if bgr_image is None:
#         raise ValueError(f"Could not decode image: {image_path}")

#     rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
#     return rgb_image


# def run_inference(processor, model, device: str, rgb_image: np.ndarray) -> np.ndarray:
#     """
#     Preprocess the image, run it through the model, and return a raw
#     depth map resized back to the original image's height/width.
#     """
#     original_h, original_w = rgb_image.shape[:2]

#     inputs = processor(images=rgb_image, return_tensors="pt").to(device)

#     with torch.no_grad():
#         outputs = model(**inputs)
#         predicted_depth = outputs.predicted_depth  # shape: (1, H', W')

#     # Resize the low-res model output back to the original image size
#     depth_map = torch.nn.functional.interpolate(
#         predicted_depth.unsqueeze(1),
#         size=(original_h, original_w),
#         mode="bicubic",
#         align_corners=False,
#     ).squeeze()

#     return depth_map.cpu().numpy()


# def normalize_depth(raw_depth: np.ndarray) -> np.ndarray:
#     """Scale a raw depth array to the 0.0-1.0 range."""
#     depth_min = raw_depth.min()
#     depth_max = raw_depth.max()

#     if depth_max - depth_min < 1e-8:
#         # Avoid divide-by-zero on a degenerate (flat) depth map
#         return np.zeros_like(raw_depth, dtype=np.float32)

#     normalized = (raw_depth - depth_min) / (depth_max - depth_min)
#     return normalized.astype(np.float32)


# def save_outputs(normalized_depth: np.ndarray, image_path: str, output_dir: str) -> tuple[str, str]:
#     """Save the normalized depth as a .npy array and a grayscale .png."""
#     base_name = os.path.splitext(os.path.basename(image_path))[0]
#     os.makedirs(output_dir, exist_ok=True)

#     npy_path = os.path.join(output_dir, f"{base_name}_depth.npy")
#     png_path = os.path.join(output_dir, f"{base_name}_depth_viz.png")

#     # Raw float array — used later for 3D math (point cloud generation)
#     np.save(npy_path, normalized_depth)

#     # Grayscale image — used for quick visual inspection
#     plt.imsave(png_path, normalized_depth, cmap="gray")

#     return npy_path, png_path


# def main():
#     parser = argparse.ArgumentParser(
#         description="Generate a per-pixel depth map from an RGB image using Depth Anything V2 (Small)."
#     )
#     parser.add_argument("--image", required=True, help="Path to the input RGB image (e.g. frame_001.jpg)")
#     parser.add_argument(
#         "--output-dir",
#         default=None,
#         help="Directory to save outputs in. Defaults to the input image's directory.",
#     )
#     args = parser.parse_args()

#     output_dir = args.output_dir or os.path.dirname(os.path.abspath(args.image)) or "."

#     device = get_device()
#     processor, model = load_model(device)

#     print(f"[INFO] Reading image: {args.image}")
#     rgb_image = read_image(args.image)

#     print("[INFO] Running depth inference...")
#     raw_depth = run_inference(processor, model, device, rgb_image)

#     print("[INFO] Normalizing depth to 0.0-1.0 range...")
#     normalized_depth = normalize_depth(raw_depth)

#     npy_path, png_path = save_outputs(normalized_depth, args.image, output_dir)

#     print(f"[DONE] Saved raw depth array -> {npy_path}")
#     print(f"[DONE] Saved depth visualization -> {png_path}")


# if __name__ == "__main__":
#     main()




"""
depth_inference.py
-------------------
Spectra3D - Stage 2: Monocular Depth Estimation

Loads a pre-trained Depth Anything V2 (Small) model ONCE and estimates
relative disparity for one image, a list of images, or a whole frames folder.

Usage:
    python depth_inference.py --image inputs/frame_001.jpg
    python depth_inference.py --frames inputs/ --output-dir outputs
    python depth_inference.py --run-dir runs/demo        # <run_dir>/frames -> <run_dir>/depth

Options:
    --input-size 518      shorter side, positive multiple of 14
    --device auto         auto | cuda | cpu
    --precision auto      auto = fp16 on CUDA, fp32 on CPU | fp16 | fp32
    --batch-size 4

Outputs (per frame, in the output directory):
    <stem>_disp.npy           raw float32 relative disparity, original resolution
                              (LARGER VALUE = CLOSER). NOT normalised per frame.
    <stem>_disp_preview.png   16-bit PNG, for human viewing only
    depth_meta.json           run parameters + per-frame valid / degenerate flags

NOTE: *_disp.npy stores relative inverse depth (disparity), larger means closer.
It is NOT metric depth until it is calibrated in later pipeline stages.

Dependencies:
    pip install torch torchvision transformers opencv-python numpy
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

import cv2
import numpy as np

log = logging.getLogger("depth_inference")

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DEFAULT_INPUT_SIZE = 518
PATCH_SIZE = 14
DEGENERATE_STD = 1e-3
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DISPARITY_NOTE = (
    "Relative inverse depth (disparity): larger value = closer surface. "
    "NOT metric depth until calibrated in later stages."
)


# ----------------------------------------------------------------- settings
def validate_input_size(size) -> int:
    """input_size must be a positive multiple of 14 (the ViT patch size)."""
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError(f"input_size must be an int, got {size!r}")
    if size <= 0 or size % PATCH_SIZE != 0:
        raise ValueError(f"input_size must be a positive multiple of {PATCH_SIZE}, got {size}")
    return size


def get_device(requested: str = "auto") -> str:
    """auto -> CUDA if available else CPU. 'cuda' without a GPU falls back to CPU."""
    import torch

    cuda_ok = torch.cuda.is_available()
    if requested == "auto":
        device = "cuda" if cuda_ok else "cpu"
    elif requested == "cuda" and not cuda_ok:
        log.warning("CUDA requested but not available; falling back to CPU")
        device = "cpu"
    else:
        device = requested
    if device == "cpu":
        log.info("Running on CPU, inference will be slower")
    return device


def get_precision(device: str, requested: str = "auto") -> str:
    """fp16 on CUDA, fp32 on CPU (or whenever fp32 is requested)."""
    if requested == "auto":
        return "fp16" if device == "cuda" else "fp32"
    if requested == "fp16" and device != "cuda":
        log.warning("fp16 requested on CPU; using fp32 instead")
        return "fp32"
    return requested


# ----------------------------------------------------------------- model
def load_model(device: str, precision: str):
    """Load Depth Anything V2 Small + its image processor (called once per run)."""
    import torch  # noqa: F401  (ensures a clear error if torch is missing)
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    log.info("Loading model '%s' on %s (%s)", MODEL_ID, device, precision)
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(device)
    model.eval()
    if precision == "fp16":
        model.half()
    return processor, model


# ----------------------------------------------------------------- input
def list_frames(frames) -> list:
    """Accept a directory, one image path, or a list of image paths."""
    if isinstance(frames, (str, os.PathLike)):
        frames = str(frames)
        if os.path.isdir(frames):
            found = sorted(
                os.path.join(frames, f)
                for f in os.listdir(frames)
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS
            )
            if not found:
                raise FileNotFoundError(f"No image files found in {frames}")
            return found
        frames = [frames]
    paths = [str(p) for p in frames]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Input image(s) not found: {missing}")
    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    if len(set(stems)) != len(stems):
        raise ValueError("Duplicate frame names in input; outputs would overwrite each other")
    return paths


def read_image(image_path: str):
    """Read an image as RGB (OpenCV loads BGR). Returns None if it cannot be decoded."""
    bgr_image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr_image is None:
        return None
    return cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------- inference
def compute_target_size(h: int, w: int, input_size: int):
    """Shorter side ~ input_size, aspect kept, both sides multiples of 14."""
    scale = input_size / min(h, w)
    th = max(PATCH_SIZE, int(round(h * scale / PATCH_SIZE)) * PATCH_SIZE)
    tw = max(PATCH_SIZE, int(round(w * scale / PATCH_SIZE)) * PATCH_SIZE)
    return th, tw


def run_inference(processor, model, device: str, precision: str,
                  rgb_images: list, input_size: int) -> list:
    """
    Run one BATCH of same-sized RGB frames through the model.
    Returns raw float32 disparity maps resized back to each frame's original H x W.
    No normalisation is applied here (that would destroy cross-frame scale).
    """
    import torch

    h, w = rgb_images[0].shape[:2]
    th, tw = compute_target_size(h, w, input_size)
    mean = np.asarray(getattr(processor, "image_mean", None) or IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(getattr(processor, "image_std", None) or IMAGENET_STD, dtype=np.float32)

    batch = []
    for img in rgb_images:
        resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_CUBIC)
        arr = (resized.astype(np.float32) / 255.0 - mean) / std
        batch.append(arr.transpose(2, 0, 1))
    dtype = torch.float16 if precision == "fp16" else torch.float32
    pixel_values = torch.from_numpy(np.stack(batch)).to(device, dtype=dtype)

    with torch.inference_mode():
        predicted = model(pixel_values=pixel_values).predicted_depth  # (B, H', W')
        resized_maps = torch.nn.functional.interpolate(
            predicted.float().unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        ).squeeze(1)
    return [m.astype(np.float32) for m in resized_maps.cpu().numpy()]


# ----------------------------------------------------------------- post-processing
def sanitize_disparity(raw: np.ndarray):
    """
    Replace NaN/inf with the median of the finite values and compute stats.
    A frame is flagged degenerate if std < 1e-3 (flat prediction) or nothing is finite.
    """
    raw = np.asarray(raw, dtype=np.float32)
    finite = np.isfinite(raw)
    n_bad = int(raw.size - np.count_nonzero(finite))

    if n_bad == raw.size:
        clean = np.zeros_like(raw)
    elif n_bad:
        clean = np.where(finite, raw, np.float32(np.median(raw[finite]))).astype(np.float32)
    else:
        clean = raw

    std = float(clean.std(dtype=np.float64))
    stats = {
        "nonfinite_count": n_bad,
        "disp_min": float(clean.min()),
        "disp_max": float(clean.max()),
        "disp_mean": float(clean.mean(dtype=np.float64)),
        "disp_std": std,
        "degenerate": bool(n_bad == raw.size or std < DEGENERATE_STD),
    }
    return clean, stats


def make_preview_u16(disp: np.ndarray) -> np.ndarray:
    """Min-max scale to 16-bit for VIEWING ONLY. Never use this for 3D math."""
    lo, hi = float(disp.min()), float(disp.max())
    if hi - lo <= 0:
        return np.zeros(disp.shape, dtype=np.uint16)
    scaled = (disp.astype(np.float64) - lo) / (hi - lo) * 65535.0
    return np.round(scaled).astype(np.uint16)


def save_outputs(disp: np.ndarray, image_path: str, output_dir: str):
    """Save raw disparity (.npy) and a separate 16-bit PNG preview."""
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    npy_name = f"{base_name}_disp.npy"
    png_name = f"{base_name}_disp_preview.png"
    np.save(os.path.join(output_dir, npy_name), disp)               # raw, for 3D math
    cv2.imwrite(os.path.join(output_dir, png_name), make_preview_u16(disp))  # viewing only
    return npy_name, png_name


# ----------------------------------------------------------------- pipeline
def process_frames(paths: list, output_dir: str, input_size: int = DEFAULT_INPUT_SIZE,
                   device: str = "auto", precision: str = "auto", batch_size: int = 4) -> dict:
    """Load the model once, run all frames in batches, write outputs + depth_meta.json."""
    validate_input_size(input_size)
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    os.makedirs(output_dir, exist_ok=True)
    device = get_device(device)
    precision = get_precision(device, precision)
    processor, model = load_model(device, precision)

    entries = {}
    pending = []  # (path, rgb image); every item in a batch shares one resolution
    t_start = time.perf_counter()

    def flush():
        if not pending:
            return
        t0 = time.perf_counter()
        images = [img for _, img in pending]
        disps = run_inference(processor, model, device, precision, images, input_size)
        for (path, img), raw in zip(pending, disps):
            clean, stats = sanitize_disparity(raw)
            if stats["nonfinite_count"]:
                log.warning("%s: %d non-finite values cleaned", os.path.basename(path),
                            stats["nonfinite_count"])
            if stats["degenerate"]:
                log.warning("%s flagged degenerate (std=%.2e)", os.path.basename(path),
                            stats["disp_std"])
            npy_name, png_name = save_outputs(clean, path, output_dir)
            entries[path] = {"file": os.path.basename(path), "valid": True,
                             "height": img.shape[0], "width": img.shape[1],
                             "disp_file": npy_name, "preview_file": png_name, **stats}
        log.info("batch of %d done in %.2fs", len(images), time.perf_counter() - t0)
        pending.clear()

    for path in paths:
        img = read_image(path)
        if img is None:
            log.error("Could not read image: %s", path)
            entries[path] = {"file": os.path.basename(path), "valid": False,
                             "degenerate": None, "error": "unreadable or not an image"}
            continue
        if pending and img.shape != pending[0][1].shape:
            flush()
        pending.append((path, img))
        if len(pending) >= batch_size:
            flush()
    flush()

    frame_entries = [entries[p] for p in paths]
    meta = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": MODEL_ID,
        "backend": "torch",
        "device": device,
        "dtype": precision,
        "input_size": input_size,
        "batch_size": batch_size,
        "disparity_semantics": DISPARITY_NOTE,
        "degenerate_std_threshold": DEGENERATE_STD,
        "num_frames": len(frame_entries),
        "num_valid": sum(1 for e in frame_entries if e["valid"]),
        "num_degenerate": sum(1 for e in frame_entries if e.get("degenerate")),
        "frames": frame_entries,
    }
    with open(os.path.join(output_dir, "depth_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log.info("Done: %d/%d frames in %.2fs -> %s", meta["num_valid"], meta["num_frames"],
             time.perf_counter() - t_start, output_dir)
    return meta


# ----------------------------------------------------------------- CLI
def _input_size_arg(value: str) -> int:
    try:
        return validate_input_size(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Estimate relative disparity with Depth Anything V2 (Small)."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="Path to one input RGB image (e.g. inputs/frame_001.jpg)")
    src.add_argument("--frames", nargs="+", help="Image files, or one frames directory")
    src.add_argument("--run-dir", help="Reads <run_dir>/frames, writes <run_dir>/depth")
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", default=None,
                        help="Where to save outputs (default: outputs/, or <run_dir>/depth)")
    parser.add_argument("--input-size", type=_input_size_arg, default=DEFAULT_INPUT_SIZE,
                        help="Shorter-side size, positive multiple of 14 (default 518)")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--precision", choices=["auto", "fp16", "fp32"], default="auto",
                        help="auto = fp16 on CUDA, fp32 on CPU")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.run_dir:
        paths = list_frames(os.path.join(args.run_dir, "frames"))
        output_dir = args.output_dir or os.path.join(args.run_dir, "depth")
    else:
        source = args.image if args.image else (args.frames[0] if len(args.frames) == 1 else args.frames)
        paths = list_frames(source)
        output_dir = args.output_dir or "outputs"

    meta = process_frames(paths, output_dir, args.input_size, args.device,
                          args.precision, args.batch_size)
    return 0 if meta["num_valid"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())