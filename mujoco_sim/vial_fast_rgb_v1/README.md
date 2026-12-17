# MuJoCo V4 sorting station

[Install and run the portable policies](../v4/README.md) · [Side D415 preview](../v4/smoke/side.png)

The notes below are inherited from the original project. Use the portable instructions above for this branch.

# Faster evaluation of the frozen V4 RGB policies

Run open, independent MuJoCo transfers from the existing leaf checkout. Each order starts with 199 vials and one vacancy. Resetting the world does not discard the GPU scene. This runner reuses the original V4 physics, per-tick checks, placement and camera logic. It does not implement a persistent inventory across orders or change PPO training.

## Start a short replay

The original V1 runtime and V2 freeze03 actors and dependencies must be available. Use Linux with EGL and the same MuJoCo 3.17.0 wheel as the accepted simulation. From the repository root on leaf:

```bash
source mujoco_sim/vial_fast_rgb_v1/env.sh
job=$(mktemp -d "$FAST/replay.XXXXXXXX")
cd "$job"
printf 'source,destination,angle_deg\nAG3,BG3,-92.25\n' > one.csv
probe "fast_$(basename "$job")" python -m vial_fast_rgb_v1.run \
    --route scan --tips stock --workers 1 --orders one.csv \
    --out order --record AG3_BG3
```

The output directory must be new. An optional CSV uses `source,destination` for direct transfers and adds `angle_deg` for scan transfers. Print angle is simulator-only initialization. A slice is selected with `--start` (inclusive) and `--stop` (exclusive). The default set is the 140 original open orders. Repeated source and destination pairs require separate output directories. A rejected case stops the run. Check `summary.json` and the completed rows in `orders.csv` before counting cases.

## Choose a compute path

- Default `--device cpu` uses the original TorchScript arithmetic and GPU rendering. This is the reference-preserving option for validation.
- Optional `--device graph` captures the Pick and Place actors in CUDA graphs in each worker. Each actor uses one pinned input transfer and one pinned output transfer per decision. Numerical results can differ from CPU inference. Keep its evidence separate. Both modes leave the one-shot label orientation actor on the CPU and expose only wrist and overhead images to it.
- Fork after loading the CPU scene, before creating CUDA and EGL resources. The worker builds a single EGL context for all fixed camera views. Each viewport starts at the original pixel origin. Update only the printed texture and angle between scan orders. The independent scanner still decodes the settled observation, with only a string crossing into the supervisor.
- A small wrapper compiles the station's existing `vial_task/native.c` contact function with the installed MuJoCo headers. It reads solved contacts at every 720 Hz step and delegates rejected contacts to the original diagnostic function. It does not use the vector stepper as a substitute for the full inventory, retention and terminal checks.
- The two paths share the same four checkpoints. No depth, simulator pose or device imagery enters a policy. The original motion planner, controller, solver and stop conditions remain in force.

## Reproduce an open run

Use a fresh directory and record the same subsets when comparing execution times. Once the short controls pass, select one device and run the routes sequentially. The existing station verifier checks the complete 140-order suites.

```bash
source mujoco_sim/vial_fast_rgb_v1/env.sh
job=$(mktemp -d "$FAST/check.XXXXXXXX")
cd "$job"
mkdir logs
device=cpu
for route in direct scan; do
    if [[ "$route" == direct ]]; then old="$BASE/grid01"; else old="$OUT/grid03"; fi
    mapfile -t record < <(find "$old" -mindepth 2 -maxdepth 2 -name states.npz -printf '%h\n' | awk -F/ '{print $NF}' | sort)
    bash "$src/vial_fast_rgb_v1/measure.sh" "$route" \
        python -m vial_fast_rgb_v1.run --tips stock --route "$route" --workers 16 \
        --device "$device" --out "$route" --record "${record[@]}"
done
python -m vial_scan_wt_v2.verify_top --direct direct --scan scan \
    --scanner "$OUT/register01/actor.pt" --out verified.json
python "$FAST/parity.py" direct scan
```

The command timer in `logs/<run>/time.txt` includes Python startup and process teardown. The runner's `summary.json` starts after imports. `usage.dat` columns are Unix time, cgroup CPU microseconds, periods, throttled periods, sampled working memory bytes, total GPU memory MiB and GPU activity percentage. The RAM estimate excludes the file cache. GPU readings cover the device, so compare isolated workloads. Full-order actions and numerical evidence use the original evaluation file formats.
