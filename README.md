# Automatic Sorting Station · isaac-sim · V5

Simulation only. Use the central 8 × 8 slots of each rack. The order must go from an occupied slot to a vacant slot on the other rack. Both branches ship the same pick and place actors, D415 pixel map and calibration in `release/`. Wrist RGB supplies local feedback. Shared modules and assets retain their original paths for imports and scene references.

Run from the checkout on the prepared HHQ Linux host with a free NVIDIA GPU. Set `STATION_GPU` to its index (default 1). The Python environments and GPU drivers are external. See `env.sh` for defaults. On another installation set `STATION_PYTHON_BIN` to the Python 3.11 environment's bin directory and `STATION_RUNTIME_ROOT` to the installed dependency tree. The marking step needs NumPy, Pillow and OpenCV.

```bash
bash run.sh mark AG4 BE4
(cd release && sha256sum -c actors.sha256 release.sha256)
```

See `validation/` for prior simulation results across both engines (1,208 MuJoCo transfers and 29 Isaac Sim transfers), per-order records and training metrics. These results do not establish physical robot accuracy.

## Isaac Sim

Use the HHQ Isaac Sim 5.1 environment with Isaac Lab 2.3.0. See `isaac_stock_center/handoff_v5/run.sh` for the Kit, Python and native library layout. This launcher accepts the Omniverse EULA. Run only if authorized to accept it. Use `STATION_CPUS` to override CPU affinity.

```bash
bash run.sh survey AG4 BE4
bash run.sh isaac AG4 BE4
```

The survey stops after camera inspection. The full run includes transfer verification. Results go under `outputs/isaac_stock_center_v2/`. The USD layers under `outputs/handoff_20261217/usd06/` are required scene inputs. The XML and JSON in `mujoco_sim/models/` supply shared geometry. For PPO training switch to the mujoco branch.
