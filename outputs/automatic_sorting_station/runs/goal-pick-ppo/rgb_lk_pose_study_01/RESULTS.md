# RGB-only instructed tube pickup with fixed and free wrist orientation

Two image-only PPO policies started from random weights with seed 704217. The actor receives the previous and current marked wrist color images. Each arm attempted 496 native pickups across 8 training batches. The upright arm recorded policy actions in 494 attempts and the free arm in 494. Both frozen policies are from update 8. The independent test contained 124 fresh native Isaac trials per policy, two per occupied Rack A address.

| Native simulation result | Upright wrist | Free wrist |
|---|---:|---:|
| Independent pickup success | 120/124 (96.77%) | 111/124 (89.52%) |
| Wrong tubes lifted | 0 | 0 |
| Starts confirmed with the RGB-only camera | 124 | 124 |
| Median decisions per completed pickup | 3.000 | 3.000 |
| Unrecovered optical tracking failures | 1 | 6 |
| Visual reacquisitions | 2 | 7 |
| Median peak tilt relative to the commissioned vertical, degrees | 0.006 | 0.692 |
| Largest tilt relative to the commissioned vertical, degrees | 0.010 | 0.789 |
| Visible-decision XY error against simulated target, 95th percentile in mm | 0.545 | 0.762 |
| Largest visible-decision XY error in mm | 4.351 | 6.054 |
| Median peak tilt from gravity, degrees | 1.139 | 1.135 |
| Largest tilt from gravity, degrees | 1.142 | 1.602 |

The two policies both succeeded in 110 trials. Only upright succeeded in 10, only free in 1, and neither in 3. Upright minus free was +7.3 percentage points.

The same instructions, lighting seeds, commanded starting poses and jitter were used in both arms. Both flange poses were recorded for 123/124 paired starts. Their measured XYZ difference had median 0.154 mm and maximum 0.425 mm. Recorded approach headings differed in 0 of those pairs.

## Training and open development

Training batch N sampled random actions from the actor before update N. From batch 5 the two arms used the same mixture of broad and precision continuous exploration, with the exact sampling density replayed in PPO. After update N, each deterministic actor ran on an open 20-case subset (dev) or all 62 addresses (coverage). Whole-rack coverage determined the selected update. Rates are divided by all scheduled attempts, including native motion stops.

| Update | Upright exploratory lifts | Free exploratory lifts | Upright actions | Free actions |
|---:|---:|---:|---:|---:|
| 1 | 1/62 | 0/62 | 222 | 214 |
| 2 | 8/62 | 0/62 | 256 | 242 |
| 3 | 7/62 | 1/62 | 257 | 260 |
| 4 | 14/62 | 0/62 | 254 | 285 |
| 5 | 24/62 | 10/62 | 276 | 273 |
| 6 | 28/62 | 9/62 | 234 | 263 |
| 7 | 39/62 | 10/62 | 243 | 243 |
| 8 | 47/62 | 18/62 | 211 | 225 |

| Open greedy panel | Upright correct | Free correct |
|---|---:|---:|
| dev_002 | 18/20 | 0/20 |
| dev_004 | 20/20 | 0/20 |
| dev_006 | 19/20 | 0/20 |
| dev_008 | 19/20 | 20/20 |
| coverage_005 | 60/62 | 0/62 |
| coverage_006 | 60/62 | 0/62 |
| coverage_008 | 60/62 | 54/62 |

![Matched training and whole-rack validation learning curves](learning.png)

## Failures in the independent test

- Upright wrist recorded predicted collision (2), RGB acquisition failure (1), tracking (1).
  In 0 of 4 failed trials, the native judge recorded a hold on the instructed tube before the trial ended.
- Free wrist recorded tracking (6), predicted collision (6), unexpected contact (1).
  In 1 of 13 failed trials, the native judge recorded a hold on the instructed tube before the trial ended.

## Scope and artifacts

A surveyed slot or a supplied first-frame circle identifies the target once. Lucas–Kanade follows its mouth in raw RGB. The rim outline and the final shaft silhouette are measured in the wrist color image. The two marked decision frames are the only actor input. The controller decodes the lateral action relative to the measured optical target, uses encoders for waypoints and grip feedback for safety. The training critic and reward can read target identity, actual lift and nearby tube motion. Both policies start from the shared upright approach. The free policy also chooses local rotations around all three axes about the fingertip.

A correct trial required bilateral grip, at least 47 mm of target lift, at most 0.6 mm of displacement of any other tube, RGB shaft evidence and motion/contact checks. The scene uses one fixed occupancy, camera calibration, randomized lighting and up to 1.25 mm start jitter per horizontal axis. Each arm has one random initialization. Rates describe this native Isaac simulation. Real-robot motion and real-robot success are untested.

Both extracted CPU packages accepted the K8 and K9 tube-mouth circles in an archived real wrist photograph and returned a finite first command with a nominal open gripper. The static photograph checks nomination and integration. It provides no motion or pickup outcome. [Upright photo replay](../rgb_lk_upright_01/physical_photo_cpu.json) · [Free photo replay](../rgb_lk_free_01/physical_photo_cpu.json). The offline shaft controls measured 66 simulated held-tube color images and 583 empty-jaw images. These checks are separate from the success-rate denominators.

[Study design](intake.json) · [Random initialization](initialization.json) · [Open candidate scores](open_candidates.json) · [Checkpoint selection](selection.json) · [All matched cases](paired_cases.csv) · [Detailed results](summary.json) · [RGB inputs and physical lift audit](sensor_audit.json) · [Marked real wrist image](real_photo/rechecked.png) · [Shaft controls](shaft_open_controls.json) · [Upright package](../rgb_lk_upright_01/instructed_pick.zip) · [Free package](../rgb_lk_free_01/instructed_pick.zip)

One illustrative matched pickup at A1, trial 74642769. The first two panels show the measured rim when visible. The final panel shows the unmarked shaft check on a completed lift or the last decision view before a stop.

![Native wrist observations](native_example.jpg)
