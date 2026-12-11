"""Stage orchestration: runs a stage, times it, and records it in manifest.json."""
from __future__ import annotations

import importlib
import logging
import time
from typing import Any, Callable, Dict, Optional

from spectra3d.config import Config
from spectra3d.io_utils import RunDir

log = logging.getLogger(__name__)

STAGE_ORDER = ("frames", "depth", "poses", "stabilize", "fuse", "mesh")
_MODULES = {
    "frames": "spectra3d.frames",
    "depth": "spectra3d.depth",
    "poses": "spectra3d.poses",
    "stabilize": "spectra3d.stabilize",
    "fuse": "spectra3d.fusion",
    "mesh": "spectra3d.mesh",
}


def execute_stage(stage: str, run_dir: RunDir, cfg: Config, **kwargs: Any) -> Dict[str, Any]:
    """Run one stage and record status/params/stats/timing in the manifest.

    Re-raises on failure after recording it (NotImplementedError is recorded as
    status 'not_implemented').
    """
    if stage not in _MODULES:
        raise KeyError(f"Unknown stage '{stage}'. Valid: {STAGE_ORDER}")
    module = importlib.import_module(_MODULES[stage])
    params = {k: v for k, v in kwargs.items() if v is not None}

    log.info("=== stage: %s ===", stage)
    t0 = time.perf_counter()
    try:
        stats = module.run(run_dir, cfg, **kwargs)
    except NotImplementedError as exc:
        run_dir.record_stage(stage, "not_implemented", cfg.to_dict(), params,
                             seconds=time.perf_counter() - t0, error=str(exc))
        raise
    except Exception as exc:
        run_dir.record_stage(stage, "failed", cfg.to_dict(), params,
                             seconds=time.perf_counter() - t0, error=f"{type(exc).__name__}: {exc}")
        raise
    run_dir.record_stage(stage, "ok", cfg.to_dict(), params, stats=stats,
                         seconds=time.perf_counter() - t0)
    log.info("stage '%s' finished in %.1fs", stage, time.perf_counter() - t0)
    return stats


def run_all(run_dir: RunDir, cfg: Config, video: str, cloud: Optional[str] = None) -> None:
    """frames -> depth -> poses -> stabilize -> fuse -> mesh.

    Stages that are not implemented yet are skipped with a warning. ``fuse``
    needs a point cloud (``cloud`` or <run>/clouds/raw.ply) until back-projection exists.
    """
    kwargs_for: Dict[str, Dict[str, Any]] = {
        "frames": {"video": video},
        "fuse": {"input_path": cloud},
    }
    for stage in STAGE_ORDER:
        try:
            execute_stage(stage, run_dir, cfg, **kwargs_for.get(stage, {}))
        except NotImplementedError as exc:
            log.warning("Skipping stage '%s': %s", stage, exc)
