"""`spectra3d` command line interface."""
from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional

from spectra3d import __version__
from spectra3d.config import ConfigError, load_config
from spectra3d.io_utils import RunDir
from spectra3d.mesh import view_file
from spectra3d.pipeline import execute_stage, run_all

log = logging.getLogger("spectra3d")


def _common() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--run", required=True, metavar="NAME",
                   help="Run name; data lives in <runs-root>/<NAME>/")
    p.add_argument("--runs-root", default="runs", help="Parent directory of runs (default: runs)")
    p.add_argument("--config", default=None,
                   help="YAML config (default: ./config/default.yaml if present)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="Override any config value, e.g. --set mesh.poisson_depth=9 (repeatable)")
    p.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    return p


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spectra3d",
        description="Spectra3D: monocular video -> 3D point cloud -> CAD-ready mesh.",
    )
    parser.add_argument("--version", action="version", version=f"spectra3d {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True
    common = _common()

    s = sub.add_parser("frames", parents=[common], help="Stage 1: extract sharp keyframes from a video")
    s.add_argument("--video", required=True, help="Input video file")

    s = sub.add_parser("depth", parents=[common], help="Stage 2: monocular depth for each frame")
    s.add_argument("--image-dir", default=None, help="Images to process (default: <run>/frames)")

    p_poses = sub.add_parser("poses", parents=[common], help="Stage 2.5: camera poses and intrinsics")
    p_poses.add_argument("--poses-from", default=None, help="Path to external poses JSON file")
    sub.add_parser("stabilize", parents=[common], help="Stage 3: depth stabilisation (not implemented yet)")

    s = sub.add_parser("fuse", parents=[common], help="Stage 4a: clean the point cloud")
    s.add_argument("--input", default=None, help="Input .ply cloud (default: <run>/clouds/raw.ply)")

    s = sub.add_parser("mesh", parents=[common], help="Stage 4b: Poisson surface reconstruction")
    s.add_argument("--input", default=None, help="Input .ply cloud (default: <run>/clouds/cleaned.ply)")
    s.add_argument("--scale-to-mm", action="store_true", help="Scale output mesh coordinates from meters to mm")

    s = sub.add_parser("view", help="Inspect a .ply, .obj, or .stl file in the interactive Open3D viewer")
    s.add_argument("file", help="Path to mesh or point cloud file")

    s = sub.add_parser("run-all", parents=[common], help="Run every stage in order")
    s.add_argument("--video", required=True, help="Input video file")
    s.add_argument("--cloud", default=None, help="Existing .ply cloud for 'fuse' (until back-projection exists)")
    return parser


def _setup_logging(verbose: bool, log_file: Optional[str] = None) -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "view":
        try:
            view_file(args.file)
        except Exception as exc:
            print(f"spectra3d view: error: {exc}", file=sys.stderr)
            return 1
        return 0

    try:
        cfg = load_config(args.config, args.overrides)
        if args.command == "mesh" and getattr(args, "scale_to_mm", False):
            cfg.mesh.scale_to_mm = True
        run_dir = RunDir.create(args.runs_root, args.run)
    except (ConfigError, ValueError) as exc:
        print(f"spectra3d: error: {exc}", file=sys.stderr)
        return 2
    _setup_logging(args.verbose, str(run_dir.log_path))

    try:
        if args.command == "run-all":
            run_all(run_dir, cfg, video=args.video, cloud=args.cloud)
        elif args.command == "frames":
            execute_stage("frames", run_dir, cfg, video=args.video)
        elif args.command == "depth":
            execute_stage("depth", run_dir, cfg, image_dir=args.image_dir)
        elif args.command == "poses":
            execute_stage("poses", run_dir, cfg, poses_from=args.poses_from)
        elif args.command in ("fuse", "mesh"):
            execute_stage(args.command, run_dir, cfg, input_path=args.input)
        else:  # stabilize
            execute_stage(args.command, run_dir, cfg)
    except NotImplementedError as exc:
        log.error("%s", exc)
        return 3
    except Exception as exc:  # recorded in manifest by execute_stage
        log.error("%s: %s", type(exc).__name__, exc)
        log.debug("Traceback:", exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
