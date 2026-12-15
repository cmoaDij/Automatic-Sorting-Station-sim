# Common-view wrist RGB survey · M2 development v2

**Use the common view for address selection. Reobserve the rack before committing.** The five-view sequence recovered all four vacancies that the first view could not resolve. The worst final XY error was **0.223 mm** on an occupied cell and **0.114 mm** at an opening. A correct address alone cannot certify pickup or insertion. One oblique real photograph produced an unsafe false vacancy.

[Survey review](score/survey.mp4) · [Failures](score/failures.mp4) · [A/F5 → B/F6](score/centerAB.png) · [A/A1 → B/A1](score/cornerAB.png) · [All decisions](score/cells.csv) · [Command pairs](score/pairs.csv) · [Summary](score/summary.json) · [Real photos](real_review/photo_review.mp4)

## What ran

The full station used 199 free vials, a free rack assembly on each side, slim tips, the parked opposite arm and active collisions. CPU MuJoCo 3.17.0 ran at 720 Hz, with 120 Hz commands. GPU 0, an NVIDIA A100, rendered the existing unmarked 640 × 480 wrist camera through EGL. No robot, training or sealed partitions were accessed. This study evaluates observation. Dynamic tracking during archived transfers is a separate experiment.

A single common joint configuration places both racks in one downward frame. The nominal camera center is (230, −71, 1220) mm, about 330 mm above the cap tops. After the first frame two small tilted views use commanded flange shifts (−5, +6) and (+5, −6) mm, pitch about X of ∓0.7° and yaw ∓0.9°. The last two commands bring the optical center over each rack in X. Every scene follows the same order. Only the physics engine moves the live bodies after reset. The renderer copies measured poses onto its own model. A 0.25 s hold follows each movement. Images are 0.5 s apart in these records. The MP4 is a labeled review of discrete observations, including a final overlay on the first image.

- The first three-frame center pilot, the same scene with source identity swapped from A/F5 to A/K10, and an A/A1 corner probe preceded the longer sequence. The three PNG pairs from the swap match byte for byte. Changing the query on one center frame gives A/F5 (135.54, 203.09), A/F6 (158.99, 203.10), B/F5 (490.62, 203.08) px. A/F5 moves to (141.46, 210.11) on the next frame.
- A red-only occupancy check mistook the A/A1 wall for a tube. The revised observer requires a visible cap face for an occupied call. A vacancy requires a visible neutral insert patch inside the projected opening and no corresponding face. Rechecking each rack separately exposed the missing evidence. In strong light, bright components merged. Testing three relative contrast levels and retaining the most separated cap components consistent with an address grid recovered the saturated survey.
- Sixteen five-frame sequences completed. Light multipliers span 0.63–1.30. Commanded rack offsets reach 0.45 mm and 0.35° at reset. The extra four sequences, brightBA, darkAB2, rowAB and rowBA, were collected after adapting the segmenter. They are open development checks. One additional reset, darkAB with B shifted (−0.40, −0.35) mm and +0.32° yaw, failed the unchanged support check at tick zero. B/E5 had no initial floor load on a bounded repeat. There was no motion to replay. The failure video explicitly holds the reset still. darkAB2 tests the same light alone and gives no credit to the failed rack shift.
- Each case used a 55 s process timeout and 2 s termination grace. The first three-view capture took 6.23 s wall time. Completed five-view captures took 5.24–8.33 s including startup. Each successful capture checks all 199 supports on reset and at every survey stop. Captures, command settings and model hashes are stored in each scene folder. The exact first capture revision is archived as pilot_capture.py.

## Address and metrology

| Observer | Occupied correct | Empty correct | Unknown | False empty | Mean / p95 / max XY mm on correct calls |
|---|---:|---:|---:|---:|---:|
| Fixed contrast, first view | 2769/3184 | 10/16 | 421 | 0 | 0.063 / 0.149 / 0.369 |
| Fixed contrast, fused | 3061/3184 | 16/16 | 123 | 0 | 0.079 / 0.273 / 0.537 |
| Adaptive, first view | 3184/3184 | 12/16 | 4 | 0 | 0.060 / 0.094 / 0.240 |
| Adaptive, fused | 3184/3184 | 16/16 | 0 | 0 | 0.053 / 0.089 / 0.223 |

A frame gives all addresses together. These 3200 cells share 16 scenes, with only 16 positive vacancy examples. Each occupied address also serves as a negative control for a vacancy request. The four extra sequences yielded 800/800 correct fused calls. The adaptive fused radial pixel error on the reference image was 0.107 px mean, 0.170 px p95 and 0.432 px maximum. OpenCV 5.1 on a single Windows CPU thread averaged 13.67 ms per frame and 76.84 ms per five-view sequence including fusion. These times exclude image acquisition, simulation, rendering and robot travel.

The observer receives BGR pixels and the known view index, with a static hand-eye model, commanded camera sequence, pitch and nominal cap and mouth plane heights. It adapts the project occupancy disk from real_visual.py and cap-rim reasoning from the older RGB path. It assumes the fixture's left-to-right order and upright orientation. The observer finds the two clouds and indexes their visible rows and columns. It estimates planar translation and rotation from image components, without nominal XY cell centers, masks, special target colors, object IDs, depth, force or per-frame simulator poses. Separate rechecks use the same left-to-right ordering. No target-specific pregrasp enters the survey. Each address receives three shared frames and one rack-specific frame. Valid grids are averaged in XY. Conflicting votes or no resolved content give unknown. This method relies on a dense rack with every row and column visible.

The scorer independently projects actual free-vial tops or live slot mouths. A correct call needs matching content and an XY error below half the pitch, the unambiguous nearest-cell radius. This is an identity test. Millimeter errors are continuous Euclidean distances, evaluated at the final decision time for fused predictions. Pixel errors use the first frame for fused overlays. Some tubes moved during the scan. In brightBA the largest observed change from the first frame was about 0.155 mm. A rigid grid alone cannot correct independent cap displacement.

**34/3200** final estimates exceeded 0.10 mm radially. **19 occupied and one vacant** exceeded 0.10 mm on at least one world axis. Worst occupied was rowAB B/G7 (−0.1923, +0.1128) mm. Worst empty was rowBA A/A10 (+0.1107, −0.0272) mm. score/pairs.csv gives raw world coordinates and final signed residuals for the 16 specified orders. Interim orders*.csv files compare those coordinates with the first frame. Use the final table for comparison. The nominal pose calibration is unusually favorable in this simulator. No measured physical hand-eye, lens or camera timing error is included.

## Real image diagnostic

The two original close-up lighting photographs from RealScene show the same sparse layout (50 A, 11 B). The dense observer assumptions do not hold. A separate diagnostic uses the existing center ArUco print, the fixture pitch, RGB rim circles and per-rack projective fits. The duplicate ID 4 is resolved by relative size on these images. Occupied addresses were transcribed manually before scoring. Overlays mark incorrect predictions in magenta. The printed tag references the fixture, with no addressed target marker.

| Original views | Correct occupied | Correct empty | Unknown | Errors |
|---|---:|---:|---:|---:|
| Both full photos, scored separately | 118/122 | 222/278 | 58 | 2 |
| Retrospectively selecting the more centered view for each rack | 61/61 | 139/139 | 0 | 0 |

In photo 0, B/H10 was falsely reported empty and B/K8 occupied. The sparse fit extrapolates poorly away from the printed tag. Selecting one entire view per rack by distance of the observed grid centroid to image center recovered both cells on these photographs. This choice was developed on the same images. It needs independent data. The photographs are uncalibrated, show a different fill pattern, and cannot support a metric accuracy or robot-success claim. See [raw decisions](real_review/cells.csv), [view selection](real_review/centered.csv), [view 0](real_review/photo0.jpg) and [view 1](real_review/photo1.jpg).

## Next use and reproduction

Require independent near-normal confirmation of the chosen vacancy and keep an abstention path. Compare a local cap-center measurement against the rigid grid when a vial has shifted. Check registration at both planes against reserved calibrated imagery before treating the subpixel numbers as a physical error budget. Reacquire after occlusion. Do not authorize opening from a grid fit.

On leaf use a new output tree under mujoco_sim/runs. Source env.sh. For a single capture use the command below with a fresh path. Repeat with the source, destination, light and optional rack and pose given by the saved config.json files. No seed is needed for the deterministic inputs.

```bash
source env.sh
work=$(mktemp -d -p runs survey.XXXXXXXX)
timeout -k 2 55 python -m vial_rgb_eval_v2.survey --tips slim --source AF5 --empty BF6 --output "$work/centerAB"
```

To recompute the tables on Windows from the repository root, use a new output path for each invocation. The saved scene directories include judge.json for scoring only. The observer is grid.py. The simulation score and the real-photo check are separate processes.

```powershell
$env:PYTHONPATH = 'mujoco_sim'
.venv-mj/Scripts/python.exe -B -m vial_rgb_eval_v2.measure outputs/m2_20261214_v2/rgb outputs/m2_20261214_v2/rgb/recheck
.venv-mj/Scripts/python.exe -B -m vial_rgb_eval_v2.photographs RealScene outputs/m2_20261214_v2/rgb/photo_recheck
```
