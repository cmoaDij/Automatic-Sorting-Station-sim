# Portable MuJoCo V4 replay

Each independent order starts with 199 vials and one vacancy. Git contains the registered model, meshes, textures, native contact source, four frozen TorchScript actors and example orders. No Isaac installation or previous experiment directory is required.

![SideD415 at the registered model default pose](smoke/side.png)

## Install

Use Linux x86-64, Python 3.11 with venv, a C compiler available as `cc`, and an NVIDIA driver with EGL. The default path runs physics and inference on CPU and rendering on GPU.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --single-branch --sparse --branch codex/mujoco-v4 https://github.com/cmoaDij/Automatic-Sorting-Station-sim.git sorting-v4
cd sorting-v4
GIT_LFS_SKIP_SMUDGE=1 git sparse-checkout set mujoco_sim tasks/automatic_sorting_station MyResults/M2/inner_grip/observed/review
python3.11 -m venv mujoco_sim/.venv
source mujoco_sim/.venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r mujoco_sim/v4/requirements.txt
python -m pip check
```

## Replay from the repository root

```bash
bash mujoco_sim/v4/run.sh --workers 1 --route direct --stop 1 --out direct
bash mujoco_sim/v4/run.sh --workers 1 --route scan --stop 1 --out scan
```

Use new output directories on every run. The launcher verifies actor hashes. Check `summary.json` for completed versus scheduled orders, `orders.csv` for placement and decoded IDs, and `manifest.json` for versions. The runner stops on the first rejection. Removing `--stop 1` selects all 140 built-in open orders per route. Custom `--orders file.csv` takes source,destination and, for scanning, angle_deg. The historical [direct](direct.csv) and [scan](scan.csv) CSVs can also serve as inputs.

## Verification and limits

An isolated Git export on an A100 reused installed packages. Both commands passed AB2 to BB2 with 199 supported vials. Scan decoded A0202 at a simulated print angle of 152.75 degrees. See [direct measurements](smoke/direct/orders.csv), [scan measurements](smoke/scan/orders.csv), [wrist](smoke/scan/wrist.png) and [overhead](smoke/scan/top.png). The side preview is a separate static render. Overhead crops part of the left rack and has no verified physical D455 calibration.

[Original freeze versions](versions.txt) record older NumPy and Pillow versions. The install list targets the replay environment. Fresh package installation on another machine remains untested. Historical training and CAD scripts have separate inputs and dependencies. Private experiment caches and training histories are excluded.

[Historical evaluation](evidence/RESULTS.txt) includes 19 independent scan failures and [continuous placement failures](evidence/CONTINUOUS.txt). Paths in those reports refer to the original archive. The smoke test does not repeat that evaluation. No physical hardware was operated.
