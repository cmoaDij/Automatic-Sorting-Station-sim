# Automatic Sorting Station · V9

[V9 窄口长夹指 · 设计文件与仿真复核](V9/README.md)

The V9 branch contains a pair of single-material PLA jaws for capped tubes. Use the current pair together. Earlier padded and short prototypes are retired. Results are offline only. The model's slide positions and press reference require separate physical calibration.

## Original MuJoCo V5 workflow

Simulation only. Use the central 8 × 8 slots of each rack. The order must go from an occupied slot to a vacant slot on the other rack. Both branches ship the same pick and place actors, D415 pixel map and calibration in `release/`. Wrist RGB supplies local feedback. Shared modules and assets retain their original paths for imports and scene references.

Run from the checkout on the prepared HHQ Linux host with a free NVIDIA GPU. Set `STATION_GPU` to its index (default 1). The Python environments and GPU drivers are external. See `env.sh` for defaults. On another installation set `STATION_PYTHON_BIN` to the Python 3.11 environment's bin directory and `STATION_RUNTIME_ROOT` to the installed dependency tree. The marking step needs NumPy, Pillow and OpenCV.

```bash
bash run.sh mark AG4 BE4
(cd release && sha256sum -c actors.sha256 release.sha256)
```

See `validation/` for prior simulation results across both engines (1,208 MuJoCo transfers and 29 Isaac Sim transfers), per-order records and training metrics. These results do not establish physical robot accuracy.

## MuJoCo

Use MuJoCo 3.17, EGL, a C compiler, the packages in requirements.lock, PyTorch 2.7.0 with CUDA 12.8 and OpenCV 4.14. Preview scenes are under `scene/`. The evaluator and PPO trainer use `mujoco_sim/handoff_v5/`. Outputs go to `runs/`.

```bash
bash run.sh clamp AG4 BE4
bash run.sh mujoco AG4 BE4
```

For separate warm-start PPO runs use fresh output directories. The place example uses the released pick actor.

```bash
source env.sh
python -m handoff_v5.train --task pick --warm release/pick_actor.pt --side-map release/side_map.json --out runs/new_pick --updates 48 --head-lr 0
python -m handoff_v5.train --task place --pick release/pick_actor.pt --warm release/place_actor.pt --side-map release/side_map.json --out runs/new_place --updates 48 --head-lr 0
```
