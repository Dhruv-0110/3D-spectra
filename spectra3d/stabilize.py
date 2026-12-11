"""Stage 3: depth stabilisation / white-wall handling (NOT IMPLEMENTED YET - see Prompt 6)."""
from __future__ import annotations

from typing import Any, Dict

from spectra3d.config import Config
from spectra3d.io_utils import RunDir


def run(run_dir: RunDir, cfg: Config) -> Dict[str, Any]:
    raise NotImplementedError("stabilize stage is not implemented yet.")
