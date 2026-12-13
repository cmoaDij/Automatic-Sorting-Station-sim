# M2 workstation short checks

The registered 11.8 mm workstation ran in Isaac Sim 5.1 on RTX 5880 Ada with PhysX GPU PGS at 480 Hz and joint commands at 120 Hz. The tests used the existing GPU shaft and box collision representations. This simulation campaign covered all 200 nominal addresses and the lid and exchange checkpoints below.

## Tube slots

| Check | Rack A | Rack B | Evidence |
| --- | ---: | ---: | --- |
| Centered release into the slot, with 20 supported samples inside the CAD walls | 100/100 | 100/100 | [Floor loads and clearances](floor_pgs/gpu_slots.json) |
| Pickup, return with opposed finger load, and supported seating after withdrawal | 79/100 | 78/100 | [Baseline cycles](grip_pgs/grip_slots.json) |
| The same physical cycle including checked grip refits | 83/100 | 82/100 | [Refit cycles](grip_refit/grip_slots.json) |
| Correct live RGB decode at the staged scanner | 100/100 | 100/100 | [Reader attempts and frames](scanner_verified/scanner_slots.json) |

The physical jaw tests used a test vial and up to eight occupied adjacent cells in 16 isolated replicas. Each short cycle returned to the same address. The centered floor control started the shaft base 2 mm above the divider. Its smallest sampled upward force was 0.02546 N and its smallest final clearance to the authored CAD walls was 0.13938 mm. Fresh two-replica controls at A/F5 and B/F5 completed the same jaw cycle. [Per-address record](slots.csv) · [Floor configuration](floor_pgs/run.json) · [Jaw configuration](grip_pgs/run.json) · [Two-replica controls](grip_control/grip_slots.json)

The scanner presented each of the 115 authored labels and used existing labeled test vials for the 85 vacant addresses. The raw decoder matched 158/200 across the configured poses. Sampling the original RGB along the known curved label surface brought two staged runs to 200/200. The final run used rectification for 109 presentations. The pose for that correction came from the staged experiment. The continuous physical sort remains verified for A/F5 to A/G5, with the live reader and the normal inventory commit. [Raw reader control](scanner/report.json) · [First rectified run](scanner_rectified/report.json) · [Repeated rectified run](scanner_verified/report.json) · [Continuous sort](../gpu_pgs_20261210/sort/report.json)

The open issues are concentrated at the perimeter. Only one of the 35 remaining jaw-cycle addresses met the pickup criterion in a run. The other 34 failed to clear the mouth with opposed finger load. The failure and contact checkpoints are listed for every address in the CSV.

- Rack A has 17 pending addresses. A1, A10, B1, B10, C10, D10, F10, G10, H10, J10, K2, K3, K4, K5, K6, K8 and K9.
- Rack B has 18 pending addresses. A1, A10, B1, B10, C10, D10, E10, F10, G10, H10, J10, K2, K3, K5, K6, K7, K9 and K10.

## Box handling

| Operation | Result | Evidence |
| --- | --- | --- |
| Close the loaded red box in its original dock | Passed. The lid moved from 125.13° to within 0.001° of closed and all 62 vials remained in their cells after the hand withdrew. | [Red close](close_A/report.json) |
| Close the loaded yellow box in its original dock | Passed. The lid moved from 125.11° to within 0.002° of closed, the dock supported 3.386 N, and all 53 vials remained after withdrawal. | [Yellow close](close_B/report.json) |
| Actively open the spare in the red or yellow dock | Blocked. Both trials registered fingertip load and stayed within 0.79° of closed. | [Red active opening](open_A/report.json) · [Yellow active opening](open_B_force/report.json) |
| Release the yellow spare lid from 97° | Passed as a passive hinge control. The cover reached the 125° stop with zero fingertip load. | [Passive hinge trace](passive_open_B/trace.json) |
| Replace the loaded yellow box | Blocked during removal. The strongest gripper trial reached 7.25 N and 6.94 N on the two body contacts before lift. Both body contacts went to zero at the lift checkpoint, with 2.32 N still carried by the dock. All 53 vials remained in their cells. | [Exchange report](exchange_B_loaded_pinch/report.json) · [Exchange trace](exchange_B_loaded_pinch/trace.json) |

The earlier dual-arm carry still verifies transport of the closed loaded yellow box from its original dock to the perforated plate. The exchange trial starts with the spare on the authored white table and reaches the loaded-box removal checkpoint. A physical spare installation and a continuous close–exchange–open workflow remain pending. [Verified dual-arm carry](../gpu_pgs_20261210/box_carry/report.json)

The GPU buffer checks stayed below configured capacity. The related code checks passed 75 tests and 10 subtests. Physical robot validation remains pending. [Reproduction commands](../../../tasks/automatic_sorting_station/README.md#m2-short-simulation-checks) · [Research and controls](research.json)
