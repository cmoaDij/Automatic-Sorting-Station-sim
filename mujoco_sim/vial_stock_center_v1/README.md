# Stock gripper, interior pick and place

Use this entry point for the original gripper on the two 10 by 10 racks. The accepted cells on each rack are rows B, C, D, E, F, G, H and J, columns 2 through 9. The station skips I. Both ends are checked. The full outer ring stays populated. Each reset places the single vacancy at the requested destination and starts the arm at the same survey pose.

## Run on leaf

From the project root, choose a new output directory for each run. The optional replay needs EGL and FFmpeg with libx264.

```bash
cd mujoco_sim
source vial_stock_center_v1/env.sh
run="$OUT/test_$(date +%s)"
timeout -k 2s 56s python -m vial_stock_center_v1 --tips stock \
  --source A/F5 --destination B/F6 --record --out "$run"
timeout -k 2s 56s python -m vial_stock_center_v1.movie --tips stock "$run"
timeout -k 2s 56s python -m vial_stock_center_v1.batch --tips stock \
  --recording "$run" --out "${run}_native"
```

Use `--until pickup` for a short check. Only a complete `place` run counts as a transfer. The movie is an offline third-person replay. The controller uses simulated geometry, payload pose and support checks. The parallel wrapper is a joint command sampler. Its encoder observations exclude the simulated loads returned separately in diagnostics. It does not infer task success from a zero fault code.

## Coverage runs

On the tested Linux host, run one bounded group at a time. Indices refer to the ordered bidirectional list in `sweep.py`, with an exclusive stop. Use a fresh prefix.

```bash
set -e
prefix="$OUT/coverage_$(date +%s)"
for start in 0 24 48 72 96 120; do
  stop=$((start + 24))
  if (( stop > 128 )); then stop=128; fi
  timeout -k 2s 56s python -m vial_stock_center_v1.sweep --tips stock \
    --start "$start" --stop "$stop" --workers 12 --out "${prefix}_$start"
done
timeout -k 2s 56s python -m vial_stock_center_v1.sweep --tips stock \
  --start 0 --stop 12 --workers 12 --mixed --out "${prefix}_mixed"
```

## Physical assumptions

* The stock collision meshes, registered scene files, 199 dynamic vials, contact filters and original transfer checks are retained. The simulated working lids start at 145 degrees. The stop at the open end of each hinge moves by 20 degrees relative to the registered 125 degree opening. Positive joint motion still closes the lid. The spare lid is unchanged. Use `--lid-deg` on the single-order CLI for comparisons from 125 through 145 degrees. The hardware opening limit remains unverified.
* Straight front-to-front paths use the registered stock plan. For orders touching the rear half, the arm uses a 2 degree roll and 10 mm grasp depth. A fixed smooth arc offsets world Y by at most -0.10 mm during lift, returning to zero at the end. After the hold, it rotates to 4.5 degrees while rising for transit. If a vertical approach is unreachable 3 mm above the destination, a 1.2 degree tilt is removed during entry.
* No PPO weights are loaded. The earlier slim-gripper packages are separate. The tested orders and fitted arc are development evidence under nominal simulation conditions.
