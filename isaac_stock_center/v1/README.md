# Stock center v1 on Isaac Sim 5.1

This simulation-only entry point implements I0, I1 and a continuous A/F5 → B/F6 development transfer. Start with the files in this version directory. Keep the USD hierarchy relative to the repository root. The [original composed scene](../station.usdc) is the default. The [RTX composition](visual.usda) adds the recovered historical top camera to the same V4 layout and excludes the optional neural door field before Hydra starts. All physical actors remain present. A bare press of Play in a USD viewer does not select the GPU solver.

The controller is a privileged contact and kinematics baseline. It uses the live registers of the simulated robot, box and vial. Its evidence, images, action traces and state transitions are for mechanical development. It issues no hardware commands and runs no policy training.

## Runtime

The tested host has Ubuntu 22.04.5, driver 580.196.07, an RTX 5880 Ada and the local CUDA 12.8 toolkit. The run selects adapter 0, PhysX GPU PGS and one GPU. The terminal launcher uses the existing Python 3.11.13 interpreter with Isaac Sim 5.1.0, PhysX 107.3.26, Torch 2.7.0+cu128, NumPy 1.26.0, SciPy 1.15.3, hpp-fcl 2.4.4, EAIK 1.2.2, Pillow 11.3 and psutil 5.9.8. The application experiences come from the installed Isaac Lab 2.3.0 tree. This code uses the Isaac Sim Core Cloner and native CUDA tensors. No Lab trainer or PPO policy is launched.

The bundle includes the station code, USD dependencies, CAD, textures and registered model. The NVIDIA runtime, interpreters, third-party packages and original calibration photographs remain external. Use the existing installation layout below. Run from the repository root or the extracted archive root.

```bash
export STATION_RUNTIME_ROOT=/data/HHQ/Real2Sim2Real/Automatic-Sorting-Station-sim
export STATION_CPUS=0-47
v=isaac_stock_center/v1
out=outputs/isaac_stock_center_v1
scene="$v/visual.usda"
order=(--source A/F5 --destination B/F6 --seed 0)
```

The CPU set is local to GPU 0 on this machine. Omit it on hosts with a different topology. The runtime root is read only. It has the following layout.

- `real2sim/envs/isaac51/lib/python3.11/site-packages` holds Isaac and its libraries. See [the station dependencies](../../tasks/automatic_sorting_station/requirements-isaac.txt).
- `real2sim/.tools/python/cpython-3.11.*/bin/python3.11` is used if the environment interpreter symlink points at a previous machine. The second interpreter is CPython 3.12.11 under the same tools tree.
- `real2sim/.tools/IsaacLab-2.3.0/apps/` supplies the headless and headless rendering experiences.
- `outputs/automatic_sorting_station/bench_v2_development/deps` holds the installed EAIK wheel contents. The environment can also provide EAIK directly.
- `.venv/lib/python3.12/site-packages` holds the offline OpenUSD 26.11, NumPy, SciPy and Matplotlib packages. The OpenUSD wheel stays outside Kit. The arm-to-stand check uses the separate native 3.11 USD and collision libraries without starting Kit.
- The commands use Bash, GNU time and timeout, taskset, sha256sum, nvidia-smi, FFmpeg with libx264 and ffprobe. No dependency installation or asset download is performed by the launchers. The simulator launcher unsets proxy variables and disables the Kit extension registry.

## Reproduce the motion

`trial.sh` passes `--tips stock` and creates a new directory under `outputs/isaac_stock_center_v1`. Each command needs a fresh name. The short mode stops after 58 s with 2 s termination grace. It includes cold start, scene loading and shutdown. A timeout is inconclusive. The long mode is for a complete acceptance run after the relevant probes. All commands are local.

```bash
"$v/offline.sh" station --tips stock --check
"$v/offline.sh" inspect_scene
"$v/trial.sh" short startup_a --scene isaac_stock_center/station.usdc --dense --until startup "${order[@]}"
"$v/trial.sh" short six_views_a --scene "$scene" --dense --until startup --rgb "${order[@]}"
"$v/trial.sh" short liftoff_a --scene "$scene" --dense --start grasp --until liftoff \
    --control centered --slider-n 0.125 "${order[@]}"
```

The first two commands use CPU OpenUSD. To repeat the historical photo hash checks add `--originals "$STATION_RUNTIME_ROOT"` to the second command. The short start begins before contact with a completely seated inventory. Only the unladen travel has been shortened. No saved contact initial state is used. The pickup and place commands below always start at the common survey.

```bash
"$v/trial.sh" acceptance pick_a --scene "$scene" --dense --until pickup --video \
    --control normal --slider-n 0.125 "${order[@]}"
"$v/trial.sh" acceptance place_a --scene "$scene" --dense --until place --video \
    --control centered --slider-n 0.125 "${order[@]}"
```

### Faster physics-only runs

For repeated mechanical measurements, omit the camera products and choose the separately tested 192-iteration profile. It keeps the 32 partitions, physical clock, inventory, contact processing, feedback and judge. On the test workstation the full headless single-station process took 502.44 s at 192, compared with 642.58 s at 255. Each case contains 10.4167 s of simulated motion. A batch reports completion only after every station has finished. Measure throughput as completed transfers divided by the full batch wall time.

```bash
fast=(--scene "$scene" --dense --iterations 192 --slider-n 0.125 --control centered "${order[@]}")
"$v/trial.sh" short fast_startup_a "${fast[@]}" --until startup
"$v/trial.sh" short fast_lift_a "${fast[@]}" --start grasp --until liftoff
"$v/trial.sh" acceptance fast_single_a "${fast[@]}" --until place --envs 1
```

After checking the single result, choose the batch size for physics, or record one transfer with the same solver and three live RTX streams. Run these cases separately when timing.

```bash
"$v/trial.sh" acceptance parallel_a "${fast[@]}" --until place --envs 4
"$v/trial.sh" acceptance parallel_b "${fast[@]}" --until place --envs 16
"$v/trial.sh" acceptance fast_video_a "${fast[@]}" --until place --video
```

Use the same order for every lane. The provided compositions have B/F6 vacant before reset. Other destinations require a newly authored inventory and fresh registration checks. The CLI validates both endpoints against the interior address set. No new address was evaluated in this session. Allow space for the per-tick evidence. Four stations generated about 270 MiB for one order.

For direct dispatch the CLI accepts a new output path and explicit order, scene, seed, cutoff and control. Use the same diagnostic timeout when bypassing the trial wrapper.

```bash
timeout --kill-after=2s 58s "$v/run.sh" --tips stock --scene "$scene" --dense \
    --source A/F5 --destination B/F6 --seed 0 --until jaw --output "$out/jaw_a"
```

- `--until passive` uses the original M2 warm-up. On the unmodified profile without `--dense`, the first measured floor crossing is expected to stop the process at step 2.
- `--dense` uses the calibrated maximum of 32 partitions and a minimum of 255 position iterations. `--iterations` varies only that minimum for a separately checked convergence trial. All profiles retain the complete 199-vial inventory.
- `--until startup` checks the first 50 frames. `jaw` cycles the sliders. `survey`, `approach`, `descent`, `contact`, `clamp`, `close`, `liftoff`, `pickup`, `carry`, `seat` and `place` stop at the indicated boundary. Only the continuous pickup and place runs can report the corresponding full-stage success.
- `--control normal` sets identical effort ceilings. The earlier 6 N baseline can be replayed with `--control normal --slider-n 6`. The deliberate empty grip uses `--control no-close --slider-n 6`. Both are expected to exit with an explicit rejection in the pickup. The default centered control adds the station's differential slider feedback, based on the two slider encoders, while carrying the load.
- `--rgb` captures one live frame for each review and installed view at startup. The original composition has no TopCamera. `--video` captures the D415, wrist and a separate close-up at 30 Hz. The two review cameras and the close-up are diagnostics only.
- `--envs N` creates co-located physics replicas with environment IDs and collision filtering **between** replicas. This keeps each base near the same float32 origin for micrometre clearances. The replicas use the same order and inventory, have separate measured states, and share a synchronous clock. A failed lane stops the batch. Rendering requires one station. This setup does not supply independent RGB observations for training.

## Read a result

```bash
"$v/offline.sh" review "$out/place_a"
"$v/offline.sh" audit "$out/place_a"
"$v/offline.sh" stand "$out/place_a"
```

`review` verifies MP4 frame counts and timestamps, projects the live camera matrices and compares the wrist to measured flange FK. `audit` recomputes motion and forces from the step logs. `stand` evaluates conservative separation of the full moving arm collision geometry against the 11 D415 stand parts. Use `offline.sh plot_liftoff FAILED_DIR PICK_DIR NEW.png` for the 6 N versus force-limited comparison.

The output includes the launch command, CPU selection, code snapshot, hashes, wall time, peak RSS and simulator log. Inside `data/`, inspect `runtime.json`, `startup.jsonl`, `ik.json`, `ticks.jsonl`, `observations.jsonl`, `inventory.jsonl`, `frames.jsonl` and `result.json` when relevant. The MP4s are direct encodes of the RTX observations. Step 1 is the first integrated warm-up pose. Steps 2–50 have measurable floor reactions. Control targets are interpolated across four 480 Hz ticks. Terminal inventory is sampled every 16 physical ticks from the start of the dwell. The 20th measurement includes the final solve.

For a placed result require a completed transfer from the survey, passing terminal data for every lane, actual load before release, 20 complete supported inventories with the source empty, no later finger contact, and continuous traces. Review signed proximity and positive divider loads separately. A stage cutoff and a successful process exit alone do not establish these facts. The judge has no reward input. The reference MuJoCo numbers are historical comparison data.

## Source archive and CPU comparison

Run `"$v/offline.sh" bundle PATH_TO_NEW_ARCHIVE.tar.gz` to collect both USD roots, their dependencies, the stock task sources and the matching MuJoCo model. In the extracted `isaac-stock-center-v1` root, run `sha256sum --quiet -c FILES.sha256` before the normal startup checks. Keep `STATION_RUNTIME_ROOT` pointing at the external runtime. `BASE_REVISION` identifies the parent revision. The manifest includes the new version files.

To repeat the separate CPU reference, use a private CPython 3.11 environment containing [the locked packages](../../mujoco_sim/requirements.lock). Run from a disposable extraction so the compiled MuJoCo cache is local. Set `MJ_PYTHON` to its absolute interpreter path and choose fresh output directories.

```bash
(
  cd mujoco_sim
  export PYTHONPATH="$PWD:$PWD/../tasks/automatic_sorting_station"
  export MUJOCO_GL=disable CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  timeout --kill-after=2s 56s "$MJ_PYTHON" -m vial_stock_center_v4 --tips stock \
    --source A/F5 --destination B/F6 --until pickup --out ../mj_pick_a
  timeout --kill-after=2s 56s "$MJ_PYTHON" -m vial_stock_center_v4 --tips stock \
    --source A/F5 --destination B/F6 --until place --out ../mj_place_a
)
```
