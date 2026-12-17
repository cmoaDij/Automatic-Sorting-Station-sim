# Stock gripper workstation

**I3 passed all 140 development transfers in Isaac Sim 5.1.0.** The privileged controller used seed 0, the
full station, the original gripper and 199 independent dynamic vials. The 8 × 8 interior test covered 64
matching addresses in both directions and six different-address routes in both directions. A learned
policy, a sealed evaluation and physical validation are still pending.

[Interactive review](../outputs/isaac_stock_center_v2/I3_REVIEW.html) · [Results by order](../outputs/isaac_stock_center_v2/transfers.csv) · [Run report](../outputs/isaac_stock_center_v2/RUN_STATE.md) · [GPU measurements](../outputs/isaac_stock_center_v2/GPU_PERFORMANCE.md) · [Reproduction](../outputs/isaac_stock_center_v2/REPRODUCE.md)

## Choose the code by task

| Task | Entry point | What it contains |
|---|---|---|
| Inspect the station | [Original scene notes](README.md) and [station.usdc](station.usdc) | The V4 handoff before the first GPU run. Use the reports above for current results. |
| Inspect I0–I2 | [v1](v1/README.md) and [I2 replay](../outputs/isaac_stock_center_v1/Contact_review.html) | Registration, wrist and overhead cameras, the continuous A/F5 → B/F6 transfer and the 16-station control. I3 still uses [visual.usda](v1/visual.usda). |
| Reproduce I3 | [v2](v2/README.md) | Start here for [task generation](v2/orders.py), [simulation](v2/trial.sh) and [offline checks](v2/offline.sh). |
| Schedule workers | [v2_2](v2_2/README.md) | The two-process-per-GPU launcher and its CPU placement rules. |
| Inspect single-process limits | [v2_1](v2_1/README.md) and [v2_3](v2_3/README.md) | Shared material definitions for 160 stations and the collision stack experiment for 192 stations. |

The suffixes identify separate experiments. The frozen I3 run used [stock_i3_01](../outputs/isaac_stock_center_v2/candidates/stock_i3_01/candidate.json).
Keep version paths intact. The [original task specification](PROMPT.md) and scene notes are frozen inputs.
The code and result links refer to this workstation. The [reproduction guide](../outputs/isaac_stock_center_v2/REPRODUCE.md)
explains how to unpack the source and evidence on a different machine.

## Find a recorded experiment

The [key results folder](../outputs/isaac_stock_center_key_results) groups
[transfers](../outputs/isaac_stock_center_key_results/01_transfers),
[successful camera runs](../outputs/isaac_stock_center_key_results/02_success_videos),
[controls and failures](../outputs/isaac_stock_center_key_results/03_controls_and_failures) and
[performance data](../outputs/isaac_stock_center_key_results/04_performance).
These local shortcuts point to the original files. Use the release archives for a portable copy.

| Question | Evidence |
|---|---|
| Which order ran where? | Read `run` and `lane` in [transfers.csv](../outputs/isaac_stock_center_v2/transfers.csv). [033](../outputs/isaac_stock_center_v2/033_I3_worker0) and [034](../outputs/isaac_stock_center_v2/034_I3_worker1) each hold 70 trials. |
| What does a missed grasp look like? | Compare [B/J9 → A/B2](../outputs/isaac_stock_center_v2/media/reverse_corner_success.mp4) with the [open-finger control](../outputs/isaac_stock_center_v2/media/reverse_corner_failure.mp4). The judge rejected the latter at step 842. Both are separate camera runs. |
| Which layout was faster on the same work? | [Speedups](../outputs/isaac_stock_center_v2/speedups.csv) compare the same 128 orders. [Four workers](../outputs/isaac_stock_center_v2/peak_dual.json) reached 804.30 transfers/h on a separate set of 416 shorter routes without rendering. |
| Where are failed starts and early trials? | [All 64 I3 launches](../outputs/isaac_stock_center_v2/attempts.csv) include the [material limit](../outputs/isaac_stock_center_v2/intake/material_v1/README.md) and [collision stack failure](../outputs/isaac_stock_center_v2/intake/stack_v1/README.md). [I0–I2](../outputs/isaac_stock_center_v1/RUN_STATE.md) has its own [32 launches](../outputs/isaac_stock_center_v1/attempts.csv). |

The numbered folders contain the commands, source snapshots and raw traces for individual runs.
Use the version directories above for development. The `intake/` snapshots, intermediate figures and
checkpoint notes belong to the [evidence manifest](../outputs/isaac_stock_center_v2/EVIDENCE.sha256).

## Next task · I4 observation and reset checks

Use new directories `isaac_stock_center/v3/` and `outputs/isaac_stock_center_v3/`. Keep training disabled
while checking the observation path. [v2](v2/main.py) limits video to one station, the [physics replicas](v2/replicas.py)
share a location, and [reset](v2/rig.py) acts on the whole world. Measure rendering throughput separately.

1. Align the raw wrist RGB from [028](../outputs/isaac_stock_center_v2/028_bundle_BJ9_AB2/data/wrist.mp4)
   and [029](../outputs/isaac_stock_center_v2/029_bundle_open/data/wrist.mp4) with each run's `frames.jsonl`.
   Both cameras recorded 640 × 480 at 30 Hz. Compare the [closing](../outputs/isaac_stock_center_v2/028_bundle_BJ9_AB2/data/00786_close_wrist.png)
   and [open](../outputs/isaac_stock_center_v2/029_bundle_open/data/00786_close_wrist.png) fingers at step 786.
   The last [029 frame](../outputs/isaac_stock_center_v2/029_bundle_open/data/frames.jsonl) is at step 834.
   The [rejection at 842](../outputs/isaac_stock_center_v2/intake/open_control.json) falls between camera samples.
   Keep this event in the independent judge. Supply only wrist RGB, an RGB-detected crop, image history
   and the structured address command to the actor. Exclude simulator poses, contacts and phases from
   preprocessing, planning and switching.
2. Run a short single-station check, then two simultaneous opposite corner routes, A/B2 ⇄ B/J9.
   Inspect each camera for other stations, stale frames and mixed histories. Reset one station at the
   episode boundary and verify that the other station's motion, inventory and frame sequence continue.
3. Repeat with four distinct orders. Save per-station frames, timestamps, reset events, GPU memory and
   throughput. Retain the original contact and inventory checks and verify that an open gripper still
   fails. Review the recordings before any later training of separate recurrent Pick and Place policies
   with asymmetric PPO.
