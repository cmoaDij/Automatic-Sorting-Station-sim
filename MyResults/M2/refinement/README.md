# Addressed targets, visible surveys and dense pickup paths

Each of the five tested fixture installations has a local, collision-checked pickup and 36 mm lift for all 200 addresses. This is geometric coverage. The jaw dynamics and movement of a free tube are measured separately. The original full-route and box-replacement review remains available in the [earlier M2 results](../README.md).

## Projection and close fitting

At order reset the simulator projects the measured square opening through every planned wrist pose. It applies as much of the requested XY vector as fits, leaving room for the entire pixel around the heatmap peak. A baseline outside that polygon is rejected. The actor receives the registered image and target channel. The box transforms are used only for selecting simulated perturbations and reviewing them.

| One-axis request, both signs | Inside addressed opening, also in crop | Requests shortened |
| --- | ---: | ---: |
| 3 mm | 12,000 / 12,000 | 11 |
| 5 mm | 12,000 / 12,000 | 794 |

Each row covers five simulated fixture poses, three lamp gains, four directions and 200 addresses. The 3,000 zero-bias projections also passed. At red A1 in the nominal installation under the reference light, the baseline ray error was about +1.65 mm and −0.37 mm along the measured box axes. A request for +5 mm on the first rack axis was clipped to +4.25 mm. The −5 mm request in the opposite direction was retained. These values apply to the tested wrist views. [Perturbation table](projection.csv)

The close controller keeps the registered address fixed. It fits the red rim when picking and looks for all four sides and an unobstructed interior when placing. The native reference close views fit red A1, D8, F5, K10 and yellow F5, K10 on their first frame with a requested 5 mm hint offset. At the yellow K10 boundary the RGB divider is ambiguous, so the controller fits the four boundaries of the empty cavity in aligned depth. A failed first view retains the world-space hint while the wrist tries a collision-checked translation. No descent is authorized while the visual fit is unresolved. The yellow F5 occlusion trial began with a foreground object approximately 58.0 mm closer than the opening. A vertical-only move had no in-limit inverse-kinematics solution. A reachable move 12.545 mm sideways and 25.09 mm up exposed the opening. [Original wrist frames and overlays](wrist_review.jpg)

## Fixture and overview

The plate, tags and boxes move together in the four ±5 mm axial installations. The nominal pose uses the supplied real wrist calibration. The simulated wrist survey varies height, lateral position and tilt. The small center ID 4 print is the only required fiducial. Either outer print may be outside the image. The detector disambiguates the 22.5 mm center ID 4 from the 52.5 mm left ID 4 using their calibrated print planes. It uses the four central corners to estimate XY and yaw on the horizontal fixture. Every stocked address must show its own cap. Every empty address must have a visible interior. The reviewer uses instance IDs to identify the cap and metric depth to check the empty sightline. Instance IDs never enter the policy or close fitter. The four center corners must reproject within 1 pixel RMS. A control masking both outer prints reproduced exactly the same pose as the full image, with 0.614 px RMS in both images. Masking only the center rejected the frame even with the outer ID 4 present. [Center-only image](center_only.jpg) · [Mask control](center_control.json)

| Layout | Accepted poses in the reference light | Camera X span | Camera height span | Geometric pickup and lift |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 9 / 20 | 19.2 mm | 34.1 mm | 200 / 200 |
| X −5 mm | 8 / 20 | 19.2 mm | 24.3 mm | 200 / 200 |
| X +5 mm | 7 / 20 | 16.0 mm | 16.7 mm | 200 / 200 |
| Y −5 mm | 7 / 20 | 16.0 mm | 22.0 mm | 200 / 200 |
| Y +5 mm | 10 / 20 | 19.2 mm | 34.1 mm | 200 / 200 |

Across the three gains, 123 of 300 overview settings passed. Among these, 12 lacked the outer ID 3. Rendering at 1280 × 960 before filtering to the 640 × 480 wrist image resolved the small print more consistently. Of 960 GPU registration trials, 959 passed in their initial certified pose and one passed after changing pose. At native 640 × 480 without supersampling, the first review found one zero-bias target at the edge outside the opening and rejected its eight perturbations. The native tiled runner uses the per-installation catalogs by default. Moving to another layout requires a fresh overview and registration. The independent geometry checks were rerun at the displaced installations. [Layout results](results.json) · [Per-address geometry](geometry.csv)

## Cause of the old 70 / 200 result

The previous script held the gripper upright, approached with a 30 mm opening and tried eight yaw offsets. The dense 10 × 10 rack has a 12.545 mm pitch. Fifteen addresses stopped before a valid approach, 81 stopped on descent and 34 reached the grasp pose but had no checked lift. The remaining 70 had local paths. The geometry search now tests multiple joint solutions, entry openings, contact depths, wrist tilts and fingertip offsets. The pickup replay fills both boxes with 200 seated tubes, including ordinarily empty addresses. Each tube starts on the M1 calibrated centerline 17 µm above the floor. The geometric lift carries the chosen tube upright regardless of wrist tilt. Both fingers must reach the requested tube with their CAD, the surrounding stock and the open lids remain in place.

A second pass interpolated the actual commanded joint segments at four times the planning density and sampled the closing sweep at most 0.25 mm apart. It rejected earlier A1 solutions on both boxes for lid contact. Replacement A1 paths were rechecked. The final nominal set passed 28,302 configuration checks across 200 addresses. The offline collision test samples interpolated joint configurations and uses fingertip CAD surfaces. Native PhysX uses the imported fingertip convex decomposition and a freely moving tube. The archive includes the independent replay and the per-layout trajectories. [Executable nominal paths](pick_paths.json) · [Native evidence](evidence.zip)

## Physical grip checks

The nominal local paths were replayed with a freely moving target at 3,840 Hz using continuous collision detection (CCD). The CPU scene had all 200 tubes seated. In the free-space control the simulated virtual gripper master had about −9.81 N of generalized gravity load. With a 3.00 mm position target its steady reading was 15.32 mm before feedforward and 3.00 mm in the compensated control. Applying gravity to the virtual master retains the calibrated six arm drives. Isaac Sim replaces the entire joint-effort vector on each effort setter, so gravity and the two 0.5 N clamp efforts are submitted together.

| Nominal address | Tube displacement at apex | Both fingers on addressed tube at close | Other fingertip contacts during approach and lift |
| --- | ---: | --- | --- |
| Red A1 | +0.003 mm | Yes | Red B1 cap and box wall |
| Red F5 | −0.014 mm | Yes | Red F4 and F6 caps |
| Yellow A1 | −0.102 mm | Yes | Yellow A2 cap and box wall |
| Yellow D8 | −0.006 mm | Yes | Yellow C8, D7 and E8 caps |

All four lost target contact by the apex. The measured flange at closure lay 0.60–0.70 mm below the plan. Red A1 had only 0.33 mm of planned fingertip clearance to the neighboring cap. Replaying its measured close posture against the nominal CAD gave 0.03 mm of overlap. Red F5 and yellow D8 also failed to yield an upright or tilted pickup in a follow-up search with an extra fingertip clearance allowance of 1.3 mm. That allowance was a diagnostic accounting for the observed tracking deviation plus the native finger and tube contact skins. In an auxiliary control, compensating all six arm joints as well reduced the red F5 flange error, yet F5 and red A1 still lost the tube. The four primary trials establish a physical limitation of the tested grasps. No complete physical full-rack success rate has been established. [Physical runs and controls](contact_results.json) · [Measured versus planned clearance](clearance.json)

The final GPU sweep ran 232 replicas on one card, including all 200 nominal addresses and 32 one-factor controls. Nineteen nominal tubes moved upward by more than 25 mm. None met both the lift and return-to-seat endpoint checks. An upward displacement alone gives no evidence of a collision-free bilateral grip.

The full-route result in the original M2 catalog came from the hand-authored expert and collision/physics checks. A condition needed complete scanner connectivity, placement and box exchange. No trained policy or real robot ran in this review. The optical and geometric results do not qualify any complete installation for policy training. [Updated parameter table](rapp.csv)

## Reproduce

Use a new output directory for each run. These commands use the same M1 scene and contact calibration.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
runner=tasks/automatic_sorting_station/run_m2.sh
"$runner" overview --output /tmp/m2-overview-new
"$runner" tiled --overview-catalog /tmp/m2-overview-new/overview.json --output /tmp/m2-tiles-new
"$runner" reobserve --bias-xy-mm 5 0 --occluded-start --output /tmp/m2-hidden-new
"$runner" pickup --grip-routes MyResults/M2/refinement/pick_paths.json --output /tmp/m2-paths-new
"$runner" contacts --grip-routes /tmp/m2-paths-new/pick_paths.json --contact-rack A --contact-slot F5 --output /tmp/m2-f5-new
```
