# Spectra3D

AI-driven monocular video-to-3D architectural reconstruction engine. Converts standard 2D
smartphone videos into CAD-ready 3D meshes without LiDAR or cloud dependencies.

## Install
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps                            # installs the `spectra3d` command
# optional, NVIDIA GPU only:
pip install -r requirements-trt.txt
```

## Usage
```bash
spectra3d --help
spectra3d frames --run room01 --video room.mp4
spectra3d depth  --run room01
spectra3d fuse   --run room01 --input some_cloud.ply
spectra3d mesh   --run room01 --set mesh.poisson_depth=9 --set mesh.formats=ply,obj,stl
spectra3d run-all --run room01 --video room.mp4 --cloud some_cloud.ply
```
Every config value (see `config/default.yaml`) can be overridden with `--set section.key=value`.

## Run directory
```
runs/<name>/{frames,depth,poses,clouds,mesh}/   manifest.json   spectra3d.log
```
`manifest.json` records status, params, stats and timing for each stage.

## Status
| Stage | Module | State |
|---|---|---|
| 1 frames | `frames.py` | ported (blur filter only) |
| 2 depth | `depth.py` | ported (PyTorch, per-image 0-1 normalisation) |
| 2.5 poses | `poses.py` | stub |
| 3 stabilize | `stabilize.py` | stub |
| 4a fuse | `fusion.py` | ported (voxel + SOR; needs an input cloud) |
| 4b mesh | `mesh.py` | ported (Poisson from the notebook) |

`pytest` runs the test-suite. The original exploration notebook is in `notebooks/`
(its sample model is CC-BY, see `notebooks/LICENSE-vacation-house.txt`).
