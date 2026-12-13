---
name: sim-test-short-first
description: Use for simulation debugging, local verification and full acceptance in the Real2Sim2Real sorting-station repository. Reproduce failures with a bounded, single-case run and reserve full runs for acceptance after the short checks pass.
---

# Short-first simulation testing

## 1. Reproduce, fix and retest

Use short tests by default. Budget **30–60 seconds of wall time per invocation**, including simulator startup, scene loading, reset, stepping and shutdown. Finish earlier as soon as the question is answered. **60 seconds is a hard ceiling.** Use previous launch-to-exit timings to size the case. If it would exceed the budget, reduce it before launching. Guard the entire simulator process group with a wall-clock timeout that leaves time for termination.

1. Name the suspected fault, the earliest step at which it can be observed and the signal that distinguishes failure from success. Run one environment, one scene, one fixed seed and at most one episode truncated to the relevant phase. For a runner without a seed option, pin the authored scene, initial pose, inventory and command sequence. Disable rendering and recording for nonvisual tests. For a visual fault, enable only the camera and frames that supply the evidence.
2. Use CLI overrides and a fresh scratch output directory. Keep production defaults, physics settings and success criteria intact. If the runner lacks a suitable cutoff, use a temporary probe outside maintained code. For contact-dependent M2 tests, start a fresh scene and replay the shortest necessary lead-in. A mid-contact pose snapshot omits PhysX contact history. Preserve the registered GPU PGS profile of 480 Hz physics and 120 Hz commands.
3. Evaluate the failure condition where the state is sampled. Capture the phase, simulation step and relevant state. On the first reproduction, nonfinite value, divergence or relevant solver error, flush the triggering sample or traceback and stop immediately. Record the termination reason, elapsed wall time and exit status. A timeout or a run that never reached the diagnostic is inconclusive. Use its last sample to narrow the next run. If no faithful case fits, report what remains unverified.
4. Apply the fix and rerun the same short case with the same inputs. Require the expected transition and the relevant short controls to pass. For a local investigation, stop here. Reserve full episodes, full horizons, multi-scene evaluation and the 200-address M2 sweep for acceptance.

### M2 pickup example

From the repository root, use the registered A/F5 scene and route to check whether the tube clears the slot under opposed finger contact. This entry point disables rendering and exits after pickup.

```bash
set -eo pipefail
trial=$(mktemp -d)
printf 'Evidence directory %s\n' "$trial"
OMNI_KIT_ACCEPT_EULA=YES /usr/bin/time -f 'wall_s=%e exit=%x' -o "$trial/timing.txt" \
  timeout --signal=TERM --kill-after=2s 58s \
  tasks/automatic_sorting_station/run_m2.sh sort --backend gpu-pgs --lift-only \
  --scene MyResults/M2/inner_grip/shaft_11p8/station.usda \
  --grip-routes MyResults/M2/corner_grip_20261210/registered_sort_route.json \
  --contact-rack A --contact-slot F5 --output "$trial/lift" 2>&1 | tee "$trial/lift.log"
```

Require a clean exit and `status == "lift_verified"` in `$trial/lift/report.json`. Read `$trial/timing.txt` for the wall time. One fresh Isaac Sim 5.1 run on an RTX 5880 Ada took 30.6 s from launch to exit, including 13.5 s in pickup.

For grip loss, compare both finger loads with the calibrated minimum through lift and hold, and inspect tube motion relative to the fingers. For insertion, capture the tube-bottom pose before opening, minimum wall clearance during descent and sustained floor support after withdrawal. A pickup-only run ends before these placement checks. With `run_m2.sh gpu-sweep`, pair `--envs 1` with both `--contact-rack` and `--contact-slot`. The environment count alone still schedules multiple addresses.

## 2. Run full acceptance once

When the task calls for full acceptance and all relevant short checks pass, run the same candidate **once** under the normal acceptance configuration. Restore the required horizons, parallelism, scenes, sensors and inventory. Keep the station's sealed evaluation and existing pass criteria intact. Check that each reset restores the expected poses and inventory, then inspect physics and task state across the full horizon. Sample host RSS and GPU memory after warm-up and at comparable points through the run. Check for sustained growth, allocation failures and dropped PhysX contacts.

Stop acceptance on the first new failure. Preserve its case, seed or fixed inputs, phase, step and diagnostic. Reduce it to a reproduction within 60 seconds and return to stage 1 before attempting acceptance of a corrected candidate. Report the short-test outcome and the full acceptance outcome separately, with their measured wall times.
