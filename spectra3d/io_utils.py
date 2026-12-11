"""Run directory layout and manifest.json bookkeeping.

runs/<name>/
    frames/ depth/ poses/ clouds/ mesh/
    manifest.json      (per-stage status, params, outputs, stats, timings)
    spectra3d.log
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from spectra3d import __version__

SUBDIRS = ("frames", "depth", "poses", "clouds", "mesh")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


@dataclass
class RunDir:
    root: Path

    @classmethod
    def create(cls, runs_root: str, name: str) -> "RunDir":
        if not name or any(sep in name for sep in ("/", "\\")):
            raise ValueError(f"Run name must be a simple name, got '{name}'")
        root = Path(runs_root) / name
        for sub in SUBDIRS:
            (root / sub).mkdir(parents=True, exist_ok=True)
        return cls(root=root)

    @property
    def frames(self) -> Path: return self.root / "frames"
    @property
    def depth(self) -> Path: return self.root / "depth"
    @property
    def poses(self) -> Path: return self.root / "poses"
    @property
    def clouds(self) -> Path: return self.root / "clouds"
    @property
    def mesh(self) -> Path: return self.root / "mesh"
    @property
    def manifest_path(self) -> Path: return self.root / "manifest.json"
    @property
    def log_path(self) -> Path: return self.root / "spectra3d.log"

    def load_manifest(self) -> Dict[str, Any]:
        if self.manifest_path.is_file():
            return json.loads(self.manifest_path.read_text())
        return {"spectra3d_version": __version__, "created": _now(), "stages": {}}

    def save_manifest(self, manifest: Dict[str, Any]) -> None:
        manifest["updated"] = _now()
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, default=str))
        os.replace(tmp, self.manifest_path)  # atomic

    def record_stage(
        self,
        stage: str,
        status: str,
        config: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        stats: Optional[Dict[str, Any]] = None,
        seconds: Optional[float] = None,
        error: Optional[str] = None,
    ) -> None:
        manifest = self.load_manifest()
        manifest["config"] = config
        manifest["stages"][stage] = {
            "status": status,  # ok | failed | not_implemented
            "finished": _now(),
            "seconds": None if seconds is None else round(seconds, 3),
            "params": params or {},
            "stats": stats or {},
            "error": error,
        }
        self.save_manifest(manifest)
