"""Typed configuration (dataclasses) with YAML loading and dotted CLI overrides.

Every field of every dataclass below can be overridden from the CLI with
``--set section.key=value`` (repeatable), e.g. ``--set mesh.poisson_depth=9``.
"""
from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import yaml


class ConfigError(ValueError):
    """Raised for unknown keys, wrong types, or malformed overrides."""


@dataclass
class FramesConfig:
    blur_threshold: float = 50.0      # keep frame if variance of Laplacian >= this
    image_ext: str = "jpg"            # output extension for kept frames


@dataclass
class DepthConfig:
    model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    device: str = "auto"              # auto | cuda | cpu


@dataclass
class PosesConfig:
    method: str = "colmap"            # placeholder until poses.py is implemented


@dataclass
class StabilizeConfig:
    enabled: bool = True              # placeholder until stabilize.py is implemented


@dataclass
class CloudConfig:
    voxel_size: float = 0.02
    nb_neighbors: int = 20
    std_ratio: float = 2.0

@dataclass
class MeshConfig:
    normal_radius: Optional[float] = None   # None -> uses 3 * cfg.cloud.voxel_size
    normal_max_nn: int = 50
    orient_k: int = 30
    poisson_depth: int = 8
    poisson_scale: float = 1.1
    density_quantile: float = 0.07
    max_dist_voxels: float = 3.0
    min_component_frac: float = 0.05
    formats: List[str] = field(default_factory=lambda: ["ply", "obj", "stl"])
    scale_to_mm: bool = False

@dataclass
class Config:
    frames: FramesConfig = field(default_factory=FramesConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    poses: PosesConfig = field(default_factory=PosesConfig)
    stabilize: StabilizeConfig = field(default_factory=StabilizeConfig)
    cloud: CloudConfig = field(default_factory=CloudConfig)
    mesh: MeshConfig = field(default_factory=MeshConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _coerce(value: Any, hint: Any, where: str) -> Any:
    """Validate/convert ``value`` to the dataclass field type ``hint``."""
    origin = typing.get_origin(hint)
    if origin in (list, List):
        (item_t,) = typing.get_args(hint) or (str,)
        if isinstance(value, str):
            value = [v.strip() for v in value.split(",") if v.strip()]
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        return [_coerce(v, item_t, where) for v in value]
    if hint is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{where}: expected true/false, got {value!r}")
    if hint is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        raise ConfigError(f"{where}: expected an integer, got {value!r}")
    if hint is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        raise ConfigError(f"{where}: expected a number, got {value!r}")
    if hint is str:
        return str(value)
    return value


def _merge(obj: Any, data: dict, prefix: str = "") -> None:
    hints = typing.get_type_hints(type(obj))
    names = {f.name for f in dataclasses.fields(obj)}
    for key, val in data.items():
        where = f"{prefix}{key}"
        if key not in names:
            raise ConfigError(f"Unknown config key '{where}'. Valid: {sorted(names)}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            if not isinstance(val, dict):
                raise ConfigError(f"'{where}' must be a mapping")
            _merge(current, val, prefix=f"{where}.")
        else:
            setattr(obj, key, _coerce(val, hints[key], where))


def apply_override(cfg: Config, expr: str) -> None:
    """Apply one ``section.key=value`` override (value parsed as YAML)."""
    if "=" not in expr:
        raise ConfigError(f"Override must look like section.key=value, got '{expr}'")
    dotted, raw = expr.split("=", 1)
    parts = dotted.strip().split(".")
    if len(parts) < 2:
        raise ConfigError(f"Override key must be 'section.key', got '{dotted}'")
    data: dict = {}
    node = data
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(raw)
    _merge(cfg, data)


def load_config(path: Optional[str] = None, overrides: Optional[List[str]] = None) -> Config:
    """Defaults -> YAML file (if given, or ./config/default.yaml) -> CLI overrides."""
    cfg = Config()
    if path is None and Path("config/default.yaml").is_file():
        path = "config/default.yaml"
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"Config file not found: {p}")
        data = yaml.safe_load(p.read_text()) or {}
        if not isinstance(data, dict):
            raise ConfigError(f"{p}: top level must be a mapping")
        _merge(cfg, data)
    for expr in overrides or []:
        apply_override(cfg, expr)
    return cfg
