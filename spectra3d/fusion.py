"""Stage 4a: point-cloud cleanup (ported from 3d-cloud-projection/noise_reduction.py).

Behavior is unchanged: voxel downsample + statistical outlier removal.
Depth back-projection/fusion from poses is a later task, so for now this stage
needs an existing point cloud (default: <run>/clouds/raw.ply, or --input).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from spectra3d.config import Config
from spectra3d.io_utils import RunDir

log = logging.getLogger(__name__)


def reduce_point_cloud_noise(
    input_file, output_file, voxel_size=0.02, nb_neighbors=20, std_ratio=2.0
) -> Dict[str, Any]:
    import open3d as o3d

    input_path, output_path = Path(input_file), Path(output_file)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input point cloud not found: {input_path}")
    if voxel_size <= 0:
        raise ValueError("voxel_size must be greater than zero.")
    if nb_neighbors < 2:
        raise ValueError("nb_neighbors must be at least 2.")
    if std_ratio <= 0:
        raise ValueError("std_ratio must be greater than zero.")

    log.info("Loading point cloud: %s", input_path)
    pcd = o3d.io.read_point_cloud(str(input_path))
    original = len(pcd.points)
    if original == 0:
        raise ValueError("The input file contains no readable points.")
    log.info("Original points: %d", original)

    log.info("Step 1: voxel grid downsampling (voxel_size=%s)", voxel_size)
    down = pcd.voxel_down_sample(voxel_size=voxel_size)
    down_n = len(down.points)
    log.info("Points after downsampling: %d", down_n)

    log.info("Step 2: statistical outlier removal")
    if down_n <= nb_neighbors:
        raise ValueError(
            "Too few points remain for the selected nb_neighbors. "
            "Reduce nb_neighbors or use a smaller voxel_size."
        )
    cleaned, _ = down.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    cleaned_n = len(cleaned.points)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(output_path), cleaned):
        raise RuntimeError(f"Could not write output file: {output_path}")

    removed = original - cleaned_n
    stats = {
        "input": str(input_path),
        "output": str(output_path),
        "original_points": original,
        "after_downsampling": down_n,
        "cleaned_points": cleaned_n,
        "removed_points": removed,
        "reduction_percent": round(removed / original * 100, 2),
    }
    log.info("Noise reduction: %d -> %d -> %d points (%.2f%% reduction). Saved %s",
             original, down_n, cleaned_n, stats["reduction_percent"], output_path)
    return stats


def run(run_dir: RunDir, cfg: Config, input_path: Optional[str] = None) -> Dict[str, Any]:
    src = Path(input_path) if input_path else run_dir.clouds / "raw.ply"
    if not src.is_file():
        raise FileNotFoundError(
            f"No input point cloud at {src}. Back-projection from depth is not implemented "
            "yet; pass an existing cloud with --input (or --cloud for run-all)."
        )
    return reduce_point_cloud_noise(
        src,
        run_dir.clouds / "cleaned.ply",
        voxel_size=cfg.cloud.voxel_size,
        nb_neighbors=cfg.cloud.nb_neighbors,
        std_ratio=cfg.cloud.std_ratio,
    )
