"""Stage 2.5: camera poses + intrinsics (NOT IMPLEMENTED YET - see Prompt 5)."""
from __future__ import annotations

from typing import Any, Dict

from spectra3d.config import Config
from spectra3d.io_utils import RunDir


def run(run_dir: RunDir, cfg: Config) -> Dict[str, Any]:
    raise NotImplementedError("poses stage is not implemented yet (planned: pycolmap).")
