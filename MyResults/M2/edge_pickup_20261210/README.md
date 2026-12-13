# M2 edge-slot extraction

The nominal 11.8 mm fixture ran in Isaac Sim 5.1 with PhysX Direct GPU PGS at 480 Hz and arm commands at 120 Hz. The standard physical cycle started with a seated test vial and occupied adjacent cells. A pass required two loaded fingers above the divider and immediately before release, then sustained floor contact with positive CAD wall clearance after withdrawal. [Contract](contract.json) · [Previous 200-slot check](../short_checks_20261210/README.md)

## Results

| Verification | Result |
| --- | --- |
| Fresh sweep of the selected routes | 173/200 passed on the first attempt across two fresh simulator starts. |
| Additional passes in targeted fresh-batch retries | 23 addresses recovered, including B/K2 at 0.42 N per slider. |
| Observed full-cycle passes across these runs | 196/200. A/A1, A/A10, B/A1 and B/A10 remained open. |

The individual search recovered 31 of the 35 failures in the earlier short checks. Changing the batch exposed repeatability gaps in the first selected route for several addresses. The CSV records the first-attempt result and identifies each targeted recovery. [200-address results](slots.csv) · [Machine-readable summary](summary.json) · [Targeted recovery routes](recovered_routes.json) · [Full sweep A](verify_shard0/grip_slots.json) · [Full sweep B](verify_shard1/grip_slots.json) · [Focused retry](retry/grip_slots.json) · [B/K2 retry](k2_retry/grip_slots.json)

## Short extraction

- At A/A1 the seated floor reaction rose from about 0.034 N to 0.56 N during closure. Both finger loads dropped to zero about 40 ms into lift. The shaft base rose only 0.065 mm at the final lift checkpoint.
- At B/K2 the shaft leaned about 2.3° after closure with approximately 2.14 N lateral slot-wall load. The two finger loads disappeared while the bottom was still well below the mouth.
- At A/F5 the floor unloaded and both measured finger loads stayed positive through the same initial motion. [Short extraction plot](short_extraction.png) · [Joint, vial and force samples](baseline/grip_slots.json)

The force trials kept the 7 mm jaw command and used lower per-slider effort limits. A 0.65 N limit recovered seven previously failing red column-10 addresses on their baseline routes in the candidate sweep. Several K-row addresses also needed a new collision-checked grasp pose. Slower lift, lifting during closure and an initial live shaft-alignment trial were tested separately. [Effort sweep](force_sweep/grip_slots.json) · [Geometry variants](geometry_sweep/grip_slots.json) · [Combined checks](combined_sweep/grip_slots.json)

## Hinge-side corners

A/A1, A/A10, B/A1 and B/A10 failed the full cycle in the fresh all-neighbor batch. The original jaw routes also failed at these addresses with the registered occupancy. A10 variants designed with the adjacent cells clear sustained an opposed grasp above the divider on both racks. Those isolated trials still failed seated placement. Replaying the same new routes against the dense geometry found contact with adjacent cap lips on every approach. With the originally vacant B/B10, three of six B/A10 variant trials extracted and retained the vial through the pre-release checkpoint. They still failed supported seating. A/A1 and B/A1 remained blocked at pickup in the isolated control. [Authored occupancy](authored_neighbors/grip_slots.json) · [Isolated cycles](isolated_corners/grip_slots.json) · [Geometry conflicts](corner_dense_clearance.json) · [B/A10 authored-occupancy retest](b_a10_authored/grip_slots.json)

## Reproduction

The selected file contains a route for every address. The four unresolved entries carry their original route and are marked `unresolved_baseline`. Run the same two shards from fresh simulator starts for the full comparison.

```bash
root=MyResults/M2/edge_pickup_20261210
runner=tasks/automatic_sorting_station/run_m2.sh
export OMNI_KIT_ACCEPT_EULA=YES
"$runner" gpu-sweep --gpu-pgs --envs 50 --arm-gravity-control --shards 2 --shard 0 \
  --grip-routes "$root/selected_routes.json" --output /tmp/m2_edge_shard0
"$runner" gpu-sweep --gpu-pgs --envs 50 --arm-gravity-control --shards 2 --shard 1 \
  --grip-routes "$root/selected_routes.json" --output /tmp/m2_edge_shard1
```

The closed-loop alignment trials used simulation pose references. The code checks passed 19 tests and 10 subtests. All physical evidence here is from simulator runs. Physical robot validation remains pending. [Research and controls](research.json) · [Runner options](../../../tasks/automatic_sorting_station/README.md#edge-slot-extraction-checks)
