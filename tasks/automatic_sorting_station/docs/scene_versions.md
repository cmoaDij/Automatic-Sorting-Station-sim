# Sorting station environments

Use **V2 open** for the December workstation with raised docks, the scanned vial with a 12.0 mm shaft and 12.1 mm cap, the adjustable side lamp, white side table and EW-3200 scanner. **V2 placement** reproduces the lower insertion fixture in the supplied package. **V1 baseline** selects the original dual Piper-X workstation. These names identify environments. “V4” in the vial controller and calibration filenames refers to the earlier teaching setup.

The M1 environment opens the clean SDGS visual revision by default. It combines the calibrated V2 station with photo-textured work surfaces, the reconstructed doorway and a fixed reference light. The movable boxes, lids and insertion calibration come from the original M1 layer. [Current M1 scene and review](../../../MyResults/M1_visual/README.md) · [Original M1 calibration](../../../MyResults/M1/REPORT.md)

## Open or run a scene

From the repository root, print the file to open in Isaac Sim 5.1, or start the J6-to-F6 vial transfer with the installed simulator.

```bash
station=tasks/automatic_sorting_station
python3 "$station/scene_path.py" v2 open
python3 "$station/scene_path.py" v2 transport-fill

runner=real2sim/envs/isaac51/bin/python
OMNI_KIT_ACCEPT_EULA=YES "$runner" "$station/run.py" --station-version v2
OMNI_KIT_ACCEPT_EULA=YES "$runner" "$station/run.py" --station-version v2 --layout placement
OMNI_KIT_ACCEPT_EULA=YES "$runner" "$station/run.py" --station-version v1
```

Append `--gui` for a live viewport. The two transport layouts can be opened and played directly in Isaac. Their movable empty red box is configured for the opposite arm. The older cooperative yellow-box controller has a different load, robot assignment and plan.

## Current V2 cap socket

All four V2 layouts use an eight-lobe recess on the top of every red vial cap. The earlier six-lobe mouth measured 4.94 mm across opposite tips and 3.22 mm across opposite valleys in the model. In the current mesh those spans are 7.00 mm and 5.60 mm. They were estimated from the two December box photographs using the nominal 12.545 mm cell pitch. The 12.0 mm shaft and 12.1 mm maximum cap diameter are operator measurements. The blind recess still uses the earlier 0.95 mm depth estimate. Only the mouth and floor outlines changed in the new geometry layer. [Box photographs](../../../RealScene/20261205完善/光照和试管盒完善/) · [Socket mesh layer](../../../real2sim/configs/automatic_sorting_station/versions/v2/eight_lobe_socket/socket.usdc)

The comparison below shows the same occupied red-rack cell in the second photograph and the GPU render. The third panel overlays the modeled mouth on the photo using rack spacing for scale and the observed cap center and rotation for alignment. In a sample of 14 red caps per image, the median apparent tip span was 6.96 mm in box photo 1, 7.08 mm in box photo 2 and 6.67 mm in the render. The corresponding valley spans were 5.73, 5.35 and 5.56 mm. These image estimates use the 95th and 5th percentiles of opposite edge spans and include the effect of blur and shading. [Image measurements](../../../outputs/automatic_sorting_station/versions/v2/open/verification/eight_lobe_socket/image_measurements.json)

![Real cap, eight-lobe render and modeled mouth over the photograph](../../../MyResults/v2_socket_comparison.jpg)

The earlier overview inspected the full yellow rack from 125 mm above a seated cap. The rack photograph comparison uses the second box photograph's estimated camera pose. [Earlier wrist and overview](../../../outputs/automatic_sorting_station/versions/v2/open/verification/eight_lobe_socket/) · [Rack view](../../../MyResults/v2_racks.png)

## Placement wrist lighting for the 100 yellow cells

The December 6 gallery uses the mounted D435 on the V2 open layout. A separate placement preset lowers the local disk intensity from 16000 to 5400 and the yellow divider's transmitted-light texture gain from 4.0 to 0.27. It also reduces the constant contribution to RGB (0.026, 0.031, 0.038). In a comparison at the same 100 arm poses, pixels with all three 8-bit channels at or above 250 occupied 9.00% of the original frames and 0.007% after the lighting change. These fractions refer to the full RGB frames. [Same-pose comparison](../../../MyResults/Wrist_Results/place_wrist_lighting_comparison.jpg) · [Editable USD preset on the stock V2 open layout](../../../MyResults/Wrist_Results/place_wrist_lighting.usda)

For the published images the renderer checks the simulated depth at the projected center of each empty cell. If that ray hits the lid, a neighboring vial or the held vial above the grid, it tries another collision-checked wrist orientation with the same approach clearance. Across the 100 delivered images the ray hit a surface 10.91–15.38 mm beyond the mouth along the camera's optical axis. The mounted camera and recorded jaw command are the same across the set. [All 100 wrist images](../../../MyResults/Wrist_Results/place_wrist_contact_sheet.jpg) · [Opening details](../../../MyResults/Wrist_Results/place_wrist_openings.jpg) · [Per-frame poses and depth](../../../MyResults/Wrist_Results/frames.csv)

To reproduce only the placement wrist frames, run this from the repository root with a fresh output directory.

```bash
export PYTHONPATH="$PWD/outputs/automatic_sorting_station/bench_v2_development/deps${PYTHONPATH:+:$PYTHONPATH}"
OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python \
  tasks/automatic_sorting_station/render_slot_wrist_views.py --skills place --views wrist \
  --output outputs/automatic_sorting_station/versions/v2/open/verification/my_place_wrist
```

## Wrist view at the recorded E9 placement approach

The current wrist gallery shows the mounted D435 immediately before placement. It uses the native 640 × 480 stream, recorded flange orientation and 7.21 mm jaw reading from episode 2. The main wrist frame and station overview show the same arm pose with the full V2 inventory of 115 vials, including the D4 vial staged between the jaws. The separate photo comparison matches the visible yellow-rack loading with a single seated vial at B8. The recording does not measure where the held vial sits between the jaws. Its upright pose uses the earlier insertion replay estimate. [Full V2 wrist](../../../MyResults/v2_wrist.png) · [Station overview](../../../MyResults/v2_scene.png) · [Matched wrist frame](../../../MyResults/v2_wrist_episode2.png) · [Hardware original](../../../insertion_training/insertion_training/episode2/training/observations/attempt_003/precontact.png)

![Hardware D435 and V2 mounted wrist at E9 before contact](../../../MyResults/v2_wrist_comparison.png)

Ten grid intersections in attempt 1 register the recording to the raised V2 fixture. With the measured camera intrinsics and hand-to-camera transform fixed, the fitted translation is (+3.54, −8.97, +4.16) mm in station world axes in addition to the layout height correction. On attempt 3, the mean distance between ten projected intersections and their positions in the real photo fell from 48.7 to 3.8 pixels. This measures image alignment over the visible grid and applies to this playback. [Capture and registration code](../episode2_wrist_view.py) · [Poses and image measurements](../../../outputs/automatic_sorting_station/versions/v2/open/verification/episode2_native_wrist/views.json)

The playback preset increases the diffuse fill over the yellow insert and reduces the shaft's mirror-like reflection. These renderer settings fit the appearance in the wrist photographs. In attempts 2 and 3 the matched render gives median grayscale levels of 253 and 210 in the left and right insert regions. The hardware gives 254 and 210. The right-side mounting hardware still occupies a different part of the image. The nominal support patch in attempt 3 measures 133 in simulation and 54 in the photograph. [Attempt 2](../../../outputs/automatic_sorting_station/versions/v2/open/verification/episode2_native_wrist_attempt2/views.json) · [Open the optional optical preset in Isaac Sim](../../../outputs/automatic_sorting_station/versions/v2/open/verification/episode2_native_wrist/open_wrist_lighting.usda)

To reproduce the views from the repository root, use a fresh output directory. The exported USD opens the normally loaded V2 with the wrist lighting at its original starting pose. The renderer also stages the arm and the vial for the recorded stills. Training and evaluation keep their existing scene bindings. Use `--attempt 1` or `--attempt 2` to select another recorded precontact pose. Use `--view inspection` to reproduce the earlier empty-gripper inspection.

```bash
export PYTHONPATH="$PWD/outputs/automatic_sorting_station/bench_v2_development/deps${PYTHONPATH:+:$PYTHONPATH}"
OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python \
  tasks/automatic_sorting_station/render_socket_views.py --view episode2 --attempt 3 --gpu 0 \
  --output outputs/automatic_sorting_station/versions/v2/open/verification/my_wrist_views
```

## Earlier six-lobe cap and current rack lighting

The default V2 uses a softer light over the scanned red caps. The previous preset lit the floors of the star-shaped sockets almost as brightly as their rims. Lowering the room dome alone reduced the overall brightness but left little contrast at the center of the cap. The current preset lowers the dome from 1100 to 650, the main side emitter from 54000 to 26000, and the simulated rack bounce from 36000 to 15000 in renderer units. Open and placement return the diffuse fill at the box mouth, just below the cap tops. The closed transport layouts keep the fill outside the lids.

The red-plastic socket floor and inner wall use a darker, rougher optical response to approximate light lost inside the recess. The 0.95 mm modeled socket depth and the contact surfaces carry over from the measured-vial revision. The physical socket depth has yet to be measured. In these views the modeled opening appears smaller than the photographed opening. [Editable lighting](../../../real2sim/configs/automatic_sorting_station/versions/v2/cap_lighting/lighting.usda) · [Socket appearance](../../../real2sim/configs/automatic_sorting_station/versions/v2/cap_lighting/vial_appearance.usda)

![Red and yellow caps in the real photograph, previous V2 and current V2](cap_lighting_detail.jpg)

The comparison uses the second box photograph and native 1920 × 1440 RTX images at the same estimated camera pose. At each simulated vial the review samples the center of the socket and the surrounding flat rim, then takes the median rim-minus-center grayscale difference across each rack. On the 0–255 scale, the 62 red-box caps changed from −1 to 35 and the 53 yellow-box caps changed from −1 to 36. The full-box views below also show how much light reaches the empty cells. [Images, sampling results and light settings](../../../outputs/automatic_sorting_station/versions/v2/open/verification/cap_lighting/)

At the recorded episode-2 E9 approach pose, the 640 × 480 simulated wrist camera also resolves the dark star and its surrounding red rim. Both renders use the same sparse diagnostic rack, wrist intrinsics and flange pose. [Earlier wrist frame](../../../outputs/automatic_sorting_station/versions/v2/open/verification/cap_lighting_wrist/previous_wrist.png) · [Wrist frame with the revised lighting](../../../outputs/automatic_sorting_station/versions/v2/open/verification/cap_lighting_wrist/current_wrist.png)

## December side lamp and white table

The front and side photographs place the black spring-arm lamp on the left edge of the wooden workbench. Its long head extends over the red box toward the yellow box. V2 models the clamp, two links, paired tension springs, pivot and luminous strip. The default head tilt is 16 degrees toward the racks. The lamp dimensions and orientation are estimates from the photographs. [Four original photographs](../../../RealScene/20261205完善/光照和试管盒完善/) · [Editable lighting layer](../../../real2sim/configs/automatic_sorting_station/versions/v2/side_lamp/bench_lighting.usda)

| Component | Introduction of the side lamp and current preset |
| --- | --- |
| Room | The first side-lamp preset used 1100 / 620 / 740 for the ambient dome, key and workbench fill. The current cap-visibility preset uses 650 / 520 / 540. |
| Rack lighting | A rectangular emitter replaces the previous episode-2 disk. A second, diffuse area source approximates reflected light inside the racks. Both follow the adjustable lamp head. The older optical fill in the yellow insert is weaker under the new preset. |
| White table | Open and placement gain the same 700 × 320 mm white top and four legs as the existing side-table asset. All four layouts place the top 850 mm above the world origin on the scanner side. Transport already included the table at that position. Open and placement add only the furniture. [Table source](../../../RealScene/20261205完善/TubesSortingSim-scenes-2026-12-05/assets/transport/white_table_layout.usda) |
| Barcode scanner | All four layouts inherit the V1 EW-3200, its stand, reading camera, white illumination and red aiming light at the original pose. The scanner is the small black unit directly in front of the white table in the front view. |

### Compare the photographs and the simulation

The left column shows the original phone photographs. The right column shows Isaac Sim 5.1 RTX renders of V2 open at the six-lobe cap-lighting revision. The outer and center ArUco targets anchor the front and box camera poses. The side view has a single visible marker, supplemented by the bench, rack and lamp landmarks. The four images use approximate phone intrinsics from EXIF. The installed arms and the populated cells follow the simulation layout. In the front view its second arm obscures the middle of the station. The oblique overview shows the lamp, table and scanner together.

![Photographed and simulated station from the front and side](side_lamp_station.jpg)

![Photographed and simulated lighting in both box views](side_lamp_boxes.jpg)

[Unobstructed V2 overview](side_lamp_overview.png) · [Lamp off, reference and double power](side_lamp_gain.jpg)

At the second box viewpoint, six neutral patches per rack sample empty cells visible in both the photograph and the simulation. Values below give their median grayscale level in this run, with the room held fixed for all three new lamp settings. [Sampling coordinates and recorded settings](../../../outputs/automatic_sorting_station/versions/v2/open/verification/cap_lighting/photometry.json) · [Archived side-lamp review](../../../outputs/automatic_sorting_station/versions/v2/open/verification/side_lamp/)

| Empty-cell patches | Real photo | Previous V2 | Current lamp off | Default (1×) | Double (2×) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Red box | 158 | 180.5 | 21 | 137 | 172 |
| Yellow box | 186.5 | 213 | 41 | 198 | 206 |

Isaac Sim 5.1 opened each revised layout, ran 96 CPU PhysX steps and rendered a GPU overview. Open and placement retained 115 vials each. The two transport layouts retained 53 each. The checks covered scene composition, lighting and settling. Robot execution and policy evaluation were outside this review. [Open](../../../outputs/automatic_sorting_station/versions/v2/open/verification/cap_lighting_layout/report.json) · [Placement](../../../outputs/automatic_sorting_station/versions/v2/placement/verification/cap_lighting_layout/report.json) · [Transport](../../../outputs/automatic_sorting_station/versions/v2/transport/verification/cap_lighting_layout/report.json) · [Transport with fill](../../../outputs/automatic_sorting_station/versions/v2/transport-fill/verification/cap_lighting_layout/report.json)

### Adjust the light

Use the following command for a live station run. `--side-light-scale 0` turns the side lamp off, `1` selects the photographed preset and `2` doubles its power. `--light-scale` adjusts the whole environmental rig, including the side lamp. Set it to `1` to keep the room fixed while adjusting the side lamp. The station report records both gains and the effective light intensities. In the Isaac Stage panel, rotate `/World/Lighting/SideLamp/Head` to aim the strip and its reflected fill together.

```bash
runner=real2sim/envs/isaac51/bin/python
station=tasks/automatic_sorting_station
OMNI_KIT_ACCEPT_EULA=YES "$runner" "$station/run.py" --station-version v2 --layout open \
  --gui --light-scale 1 --side-light-scale 0.5
```

To reproduce the six-lobe lighting, scene and gain comparisons in a fresh directory, run the following from the repository root. Add `--revision side_lamp` to reproduce the earlier lighting review. The review holds the simulated state and camera pose fixed across gain settings. The gains describe renderer intensity. The photographs provide no illuminance measurement.

```bash
OMNI_KIT_ACCEPT_EULA=YES "$runner" "$station/review_side_lamp.py" --gpu 0 \
  --output outputs/automatic_sorting_station/versions/v2/open/verification/my_side_lamp_review
```

## Changes from V1

World heights in the table are measured in millimetres from the USD world origin. The seat supports the box. The slot floor supports the vial. The grid top is the insertion reference plane.

| Layout | Box seat / vial floor / grid top | Vials, red + yellow | Geometry and use |
| --- | --- | --- | --- |
| [V1 baseline](../../../RealScene/20261205完善/TubesSortingSim-scenes-2026-12-05/assets/baseline/dual_piper_revision_04/automatic_sorting_station.usda) | 783 / 808 / 833 | 62 + 53 | Original docks, strip dividers, two outer ArUco markers, dual Piper-X arms. The supplied revision 04, revision 03 and CAD revision 06 USDZ match the local baseline byte for byte. |
| [V2 placement](../../../real2sim/configs/automatic_sorting_station/versions/v2/eight_lobe_socket/placement/automatic_sorting_station.usda) | 783 / 790 / 815 | 62 + 53 | Original docks. The 125 × 125 × 30 mm CAD grid has 0.45 mm walls and roughly 12.095 mm clear openings. A seated scanned vial extends about 0.6 mm above the box rim. |
| [V2 open](../../../real2sim/configs/automatic_sorting_station/versions/v2/eight_lobe_socket/open/automatic_sorting_station.usda) | 843 / 850 / 875 | 62 + 53 | Both v3.1 docks open toward world +Y. The right-hand STEP part, mounted at the red box as seen in the photos, carries the small center marker. Both lids are open. |
| [V2 transport](../../../real2sim/configs/automatic_sorting_station/versions/v2/eight_lobe_socket/transport/automatic_sorting_station.usda) | 843 mm dock seat | 0 + 53 | Closed empty red box, updated center fixture, separate thin-wall grid collisions, approximately 140 g red assembly, white transfer table at 850 mm. |
| [V2 transport-fill](../../../real2sim/configs/automatic_sorting_station/versions/v2/eight_lobe_socket/transport-fill/automatic_sorting_station.usda) | Same as transport | 0 + 53 | Adds the supplied RedBoxGraspFill disk light above the grasp region. |

![Red dock and center tag in the baseline, V2 and real video](scene_versions.jpg)

The two simulation crops use the same camera pose. The real frame is from the 15.4-second overview clip at 4 seconds.

The bundle supplies the divider, raised seats, boxes, arms, table and lights. The loose right dock STEP differs from the dock embedded in the bundle. Its CAD height reaches 109 mm above the part datum, compared with 75 mm for the embedded mesh. The separate placement STEP has a 30 mm square print recess and mates to this extension via four 3.3 mm holes on a 19 × 25.2 mm pattern. The V2 open and transport layers install both solids with static mesh collisions. The placement layout preserves the supplied dock and divider and derives its vial-height calibration. Keep the relative directory structure of the source bundle. [Source package notes](../../../RealScene/20261205完善/TubesSortingSim-scenes-2026-12-05/README.txt) · [Photos and clips](../../../RealScene/20261205完善/场景图片与视频/)

The camera reads ID 4 on both the small center print and the large outer red-side print in the real video. The new model estimates the center print's black side at 22.5 mm using its size relative to the recess. During rack registration the wrist software uses the two print heights and sizes to distinguish them. The station keeps the original outer marker coordinates. The supplied USD population seeds the simulated inventory. The real video shows a different loading pattern.

In the source open layout the cells are at 875 mm while the inherited control frame is at 815 mm. V2 aligns the frame and marker coordinates with the cells, updates the floor metadata and derives a separate calibration. Rack-relative teaching heights shift by −18 mm in placement and +42 mm in open, relative to V1. The raised layout keeps the board-mounted overview within reach. During the scripted transfer it plans the held vial 10 mm above the shell and retreats the empty wrist to the checked carry height. Existing collision, grip and placement checks still run. [Open calibration](../../../real2sim/configs/automatic_sorting_station/versions/v2/eight_lobe_socket/open/v4_scene_evidence.json)

## Scanned vial and earlier episode-2 lighting

All four V2 layouts use the operator's measurements of **12.0 mm across the straight shaft** below the red cap and **12.1 mm across the widest cap section**. The earlier scan revision estimated the shaft at 11.5 mm. The 7.3-second handheld scan supplies the two-tier fluted cap, reflective shaft, beveled foot and estimated assembled height of 43.6 mm. Flute count and cap socket depth are visual approximations. Mass (3.5 g) and friction come from the earlier workstation. Each printed label wraps around the measured shaft. [Handheld scan](../../../RealScene/20261205完善/场景图片与视频/11d9380f86ff2a8d3b0f4e876f0eed2d.mp4) · [Editable vial](../../../real2sim/configs/automatic_sorting_station/versions/v2/scan12_1_body12/vial.usdc) · [Scanned-vial RTX render](../../../outputs/automatic_sorting_station/versions/v2/open/verification/measured_body12/physics/vial.png)

The shaft uses a native USD cylinder with a 6.0 mm radius. Isaac Sim 5.1 uses analytic cylinder contacts with its default physics settings. The tapered foot, neck and fluted cap have separate collision meshes. In both rack axes, adjacent cell centers are 12.545 mm apart. With the 12.095 mm CAD opening, the upright shaft has 0.095 mm total clearance or 0.0475 mm per side when centered. The widest cap section exceeds the opening by 0.005 mm. With the foot seated, the cap begins about 30.5 mm above the floor and the divider ends 25 mm above the floor.

A centered gravity release into F6 brought the foot to the slot floor in both vial layouts. After one second the shaft axis at the grid top was offset by (−0.047, +0.047) mm in open and (−0.047, +0.023) mm in placement, using world X and Y. Tilts were 0.003° and 0.072°, respectively. These are simulated contacts with the nominal CAD slot. [Open release](../../../outputs/automatic_sorting_station/versions/v2/open/verification/measured_body12/physics/report.json) · [Placement release](../../../outputs/automatic_sorting_station/versions/v2/placement/verification/measured_body12/physics/report.json)

In a scripted pickup on the 12.0 mm V2 open layout before the side lamp was added, PhysX reported 0.123 N of contact between the J6 vial and the divider during jaw closure. The run stopped before lifting or reaching F6. The contact stream also logged a material face-index warning for this run. The stop used actor identities and the measured contact impulse. The earlier 11.5 mm shaft retains its own trial and scene binding. [12.0 mm pickup](../../../outputs/automatic_sorting_station/versions/v2/open/verification/scan12_1_body12/analytic/j6_f6/report.json) · [11.5 mm pickup](../../../outputs/automatic_sorting_station/versions/v2/open/verification/scan12_1/final/j6_f6_rgbd/report.json)

The preceding episode-2 light preset reproduced the bright left side of the yellow insert in the five original episode-2 wrist photographs. The preset combines overhead light, a local task lamp and a spatially varying diffuse fill on the yellow insert. The fill approximates light scattered by the milky walls and falls off from left to right in rack coordinates. Red caps and the support receive scene lighting. Their intensities are renderer settings. Calibration uses the recorded E9 precontact flange pose, wrist intrinsics and hand-eye transform, with the height shift of the raised rack. The diagnostic has a sparse rack and the view excludes the moving gripper. It compares selected surface regions across the images. [Original wrist frames](../../../insertion_training/insertion_training/episode2/training/observations/) · [Measured image regions](../../../outputs/automatic_sorting_station/versions/v2/open/verification/scan12_1/final/lighting/photometry.json)

The real wrist images have median 8-bit gray levels of 254 on the left insert, 210–211 on the right and 53–54 on the dark support. In the fixed-camera RTX comparison the earlier V2 values were 16, 7 and 39. The episode-2 preset produced 254, 192 and 43 on the 11.5 mm scan revision. The 12.0 mm revision uses the same light and insert material settings. Some right-side shading remains darker than the recording. The red cap remains visible at the reference gain. These samples measure image appearance; they do not give illuminance in lux.

![Real wrist, earlier V2 and revised V2 at reference gain](episode2_lighting.jpg)

For the archived episode-2 preset, use `--light-scale 1` for the reference, `0.5` for half intensity and `2` for double. The gain applies to the environment lights and the insert fill for the current run. The vial learning CLI accepts the same option. A run records the effective intensities. In Isaac's Stage panel, select `/World/Lighting/Episode2TaskLight` to adjust the local lamp's intensity, radius or position independently. To repeat the camera comparison, choose a fresh output directory.

```bash
runner=real2sim/envs/isaac51/bin/python
station=tasks/automatic_sorting_station
export OMNI_KIT_ACCEPT_EULA=YES
"$runner" "$station/run.py" --scene real2sim/configs/automatic_sorting_station/versions/v2/scan12_1_body12/open/automatic_sorting_station.usda --gui --light-scale 0.5
"$runner" "$station/review_episode2_lighting.py" --gpu 0 \
  --output outputs/automatic_sorting_station/versions/v2/open/verification/my_light_review
```

## What to collect next

| Question | Capture on the December station | Use in the simulation |
| --- | --- | --- |
| How much space does the shaft actually have? | Measure the assembled height and height to the cap shoulder. Measure the inside width of several cells in both axes, and the span between the centers of widely separated cells. Photograph the readings and identify each cell. | Replace the video-derived dimensions and compare the printed part with the 12.545 mm CAD pitch and 12.095 mm clear width. |
| What shape is hidden by the hand? | Take a sharp side view, cap-top view and foot view of the same vial. Add an oblique orbit with the vial stationary, a scale target in view and an unobstructed silhouette. | Refine the foot taper, cap flutes and label wrap. Reserve a second angle for a check after fitting. |
| How does the light vary across the rack? | With exposure and white balance locked, capture original wrist color and aligned depth over the left, center and right cells of each box. Include an empty view and a capped vial at each position. Record pose, timestamp, intrinsics, exposure, gain and lamp setting. Include a gray card in a separate exposure reference. | Separate surface color from illumination and check that the new lighting holds away from the episode-2 E9 view. |
| What causes contact during pickup? | Record a synchronized wrist view and fixed side view of a normal pickup and placement. Log source and destination cells, flange pose, jaw opening, available current or force channels and the actual outcome. Include a naturally occurring contact or failed trial if available. Weigh the vial in the state used for the run. | Compare cap centering, tilt, lift clearance and contact timing. Use the measured mass in the rigid-body model. |

The repository's workflows describe calibrated views, held-out silhouettes and using observed motion to check contact physics. [Object reconstruction](../../../real2sim/skills/reconstruct-object/SKILL.md) · [Capture and metric placement](../../../real2sim/skills/twin-capture/SKILL.md) · [Calibration from observed motion](../../../real2sim/skills/calibrate-observed-physics/SKILL.md)

## Isolated training and testing

This example shows the three isolated learning entry points. Inspect the pickup report before fitting an imitation checkpoint. The current scan revision requires successful new demonstrations. The scripted J6 pickup above stopped on contact. The `train` and `development` directories use different seeds. Eight optimizer updates exercise the training interface. Use the checkpoint's development report to inspect its actual outcome.

```bash
runner=real2sim/envs/isaac51/bin/python
skills=tasks/automatic_sorting_station/vial_learning
trial=outputs/automatic_sorting_station/versions/v2/open/campaigns/j6_smoke
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONPATH="$PWD/outputs/automatic_sorting_station/bench_v2_development/deps${PYTHONPATH:+:$PYTHONPATH}"
common=(--station-version v2 --layout open --gpu 0 --skill pick --source J6 --destination F6 --atomic-servo)
"$runner" "$skills/native_run.py" "${common[@]}" --mode expert --seed 113 --output "$trial/train/pick_113"
"$runner" "$skills/train_reinflow.py" --station-version v2 --layout open --skill pick --mode bc \
  --data "$trial/train" --device cuda:0 --steps 8 --output "$trial/weights/pick"
"$runner" "$skills/native_run.py" "${common[@]}" --mode eval --seed 5013 \
  --pick-checkpoint "$trial/weights/pick/policy.pt" --output "$trial/development/pick_5013"
```

The version-aware learning path uses the station's ReinFlow vial pickup and placement policies. Use the same version and layout for collection, training, development and final evaluation. A campaign name resolves below the selected environment, so `rack_trial` identifies independent campaigns on V1 and V2.

```bash
runner=real2sim/envs/isaac51/bin/python
skills=tasks/automatic_sorting_station/vial_learning
for phase in experts train development; do
  "$runner" "$skills/campaign.py" "$phase" --station-version v2 --layout open --run rack_trial --gpus 0 --atomic-servo
done
```

Run `campaign.py heldout` with the same arguments when the final candidates have been selected. It uses the existing freeze and held-out protocol. For rack-wide local experiments, `atomic_cases.py`, `native_run.py` and `train_reinflow.py` also take `--station-version` and `--layout`. A collision or failed visual check can leave a scheduled case without usable demonstration rows. The trainer requires successful demonstrations covering all skill phases. [Policy workflow and schedule format](vial_reinflow.md)

| Output under `outputs/automatic_sorting_station/versions/<version>/<layout>/` | Contents |
| --- | --- |
| `runs/<workflow>/` | Individual station runs, trajectory, wrist images and outcome |
| `campaigns/<name>/expert/`, `rollouts/`, `weights/` inside that campaign | Training demonstrations, on-policy samples and checkpoints |
| `campaigns/<name>/development/` | Open development scores and observations |
| `campaigns/<name>/freeze.json` and `heldout/` | Frozen configuration and final test results |
| `verification/` | Local commissioning evidence and small learning smoke tests |

Explicit artifact paths must resolve inside the selected namespace. The campaign pins its scene layers, CAD package and calibration. Episode reports, schedules, training receipts and checkpoints record their environment. The trainer and policy loader check those records, including when someone copies a file into a different version directory. Historical commands without a version retain their original scene and output defaults. Old untagged checkpoints remain readable through the historical workflow. Box-policy campaigns and observation-pose PPO checkpoints remain tied to their original task scenes.

## Commissioning results for the original December V2, before the vial and lighting revision

Isaac Sim 5.1 opened V1 and all four V2 layouts and advanced each by 240 CPU PhysX steps with RTX rendering. V2 open and placement each contained 115 vials. Both transport layouts contained 53 vials in the yellow box and an empty red box. Transport testing covered scene loading and settling. A robot carry is still untested. [V1](../../../outputs/automatic_sorting_station/versions/v1/baseline/verification/rack_view/report.json) · [Placement](../../../outputs/automatic_sorting_station/versions/v2/placement/verification/rack_view/report.json) · [Open](../../../outputs/automatic_sorting_station/versions/v2/open/verification/idle/report.json) · [Transport](../../../outputs/automatic_sorting_station/versions/v2/transport/verification/idle/report.json) · [Transport with fill light](../../../outputs/automatic_sorting_station/versions/v2/transport-fill/verification/idle/report.json)

The scripted J6-to-F6 transfer released the vial onto the target floor in all three vial environments. Final horizontal error was 0.221 mm in V1 baseline, 0.285 mm in V2 open and 0.048 mm in V2 placement. On open, the largest displacement of any other vial was 0.0015 mm. A fixed-wrist F1 expert trial on the raised rack stopped when the collision check predicted a finger would hit the red box. [Baseline transfer](../../../outputs/automatic_sorting_station/versions/v1/baseline/verification/commissioning/j6_f6/report.json) · [Open transfer](../../../outputs/automatic_sorting_station/versions/v2/open/verification/commissioning/j6_f6/report.json) · [Placement transfer](../../../outputs/automatic_sorting_station/versions/v2/placement/verification/commissioning/j6_f6/report.json) · [F1 collision](../../../outputs/automatic_sorting_station/versions/v2/open/verification/expert/pick_112/report.json)

For the V2 open learning integration, the J6 expert lifted the vial 51.1 mm on seed 113. A CUDA imitation fit used its five recorded decisions for eight optimizer updates. On development seed 5013 the saved policy loaded and executed. The pickup failed during descent when the simulator measured 7.21 N between a finger and the target vial. These are individual development trials. Sealed policy evaluation and physical robot validation remain pending. [Expert pickup](../../../outputs/automatic_sorting_station/versions/v2/open/verification/commissioned_train/pick_113/report.json) · [Training receipt](../../../outputs/automatic_sorting_station/versions/v2/open/verification/weights/smoke/training.json) · [Development result](../../../outputs/automatic_sorting_station/versions/v2/open/verification/development/pick_5013/report.json)

## Rebuild the V2 layers

The layout files in this checkout are ready to open in this workspace. To rebuild, run this from `real2sim/` with the local STEP conversion environment. Use a fresh output directory. The builder writes relative references to the December source and preserves its originals.

```bash
PYTHONPATH=../outputs/setup/station_v4/ocp ../.venv/bin/python \
  configs/automatic_sorting_station/agent/build_december_station.py \
  --output sessions/automatic_sorting_station/december_rebuild_01
```

The builder uses the repository's Open CASCADE STEP tessellator and converts millimetres to metres. The left and right labels in the supplied filenames refer to the CAD parts. The red and yellow labels in this guide refer to the actual boxes in the assembled scene. [Builder](../../../real2sim/configs/automatic_sorting_station/agent/build_december_station.py)

For the 12.0 mm scan and episode-2 lighting derivative, run the next command from `real2sim/`. The builder reads the December layers and writes a fresh complete set of overlay scenes. The versioned policy loader fingerprints the new geometry, lighting, underlying layers and calibration, so a previous V2 checkpoint cannot silently run on the changed scene.

```bash
../.venv/bin/python configs/automatic_sorting_station/agent/build_scanned_vial.py \
  --output sessions/automatic_sorting_station/scan12_1_body12_rebuild_01
```

To rebuild the first side-lamp scenes, run this command from `real2sim/`. The builder references the measured-vial scenes and extracts the furniture solids from the packaged transport table. The versioned loader fingerprints these layers in addition to their underlying scene and calibration. Use an explicit archived scene path to replay a campaign that was recorded before the side lamp.

```bash
../.venv/bin/python configs/automatic_sorting_station/agent/build_side_lamp_station.py \
  --output sessions/automatic_sorting_station/side_lamp_rebuild_01
```


To rebuild the six-lobe cap-lighting revision from `real2sim/`, use the following command. The loader keeps the previous side-lamp scenes available through their explicit USD paths and fingerprints the new appearance and lighting layers for new runs.

```bash
../.venv/bin/python configs/automatic_sorting_station/agent/build_cap_lighting.py \
  --output sessions/automatic_sorting_station/cap_lighting_rebuild_01
```

To rebuild the eight-lobe socket derivative from `real2sim/`, use the command below with a fresh directory. Named V2 runs fingerprint the new socket layer and its parent scenes. To replay a campaign bound to the six-lobe cap, pass its original `cap_lighting/<layout>/automatic_sorting_station.usda` path.

```bash
../.venv/bin/python configs/automatic_sorting_station/agent/build_eight_lobe_socket.py \
  --output sessions/automatic_sorting_station/eight_lobe_socket_rebuild_01
```
