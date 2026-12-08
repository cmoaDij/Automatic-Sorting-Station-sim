# M2 GPU prescreen and RAPP table

The M2 review covers both 10 × 10 boxes at five fixture positions and three side-lamp gains. The nominal fixture and reference lamp are grounded in the supplied station. The ±5 mm offsets along X or Y and the 0.85× and 1.15× side-light gains are simulated. The 19 SDGS photographs show one fixed lamp. The four offset USD layers move the plate, docks, printed markers, boxes, lids and tube inventory together. The arms and scanner stay fixed. [Operating contract](CONTRACT.md) · [Clean M1 scene](../M1_visual/README.md) · [M2 reference USD](station.usda)

The later [Follow-up on projection, observation and all 200 local pickups](refinement/README.md) includes the certified overview poses, bounded perturbations and revised local trajectories. The figures below describe the original expert-script review.

## Results

The working-area catalog has zero admitted conditions. All 3,000 unbiased order projections landed in the intended physical cell. All 960 tiled lane registrations across the 15 settings passed the 1 px RMS criterion. The original two-tag taught pose failed at both X offsets at all three gains. A shared recovery pose registered all 15 settings in the single-station 0.6 s hold test. The single-tag left view passed all 15 at its taught pose.

| Fixture offset | Clear pick and 36 mm lift paths | Clear place descents | Stable dense releases in CPU CCD | GPU lift and return endpoints |
| --- | ---: | ---: | ---: | ---: |
| Reference | 70/200 | 80/200 | 104/200 | 0/70 tested |
| X −5 mm | 69/200 | 80/200 | 92/200 | 0/69 tested |
| X +5 mm | 70/200 | 81/200 | 109/200 | 1/70 tested |
| Y −5 mm | 70/200 | 87/200 | 98/200 | 1/70 tested |
| Y +5 mm | 67/200 | 74/200 | 100/200 | 0/67 tested |

None of the five layouts produced a complete collision-checked path between a slot and the scanner using the tested grasps and exits. Both opposite-arm rim approaches failed on each layout with the primary parked. The isolated scanner J6 rotation passed all ten tested offset and tilt settings. Of 346 GPU jaw cycles with a feasible approach, two passed the lift and return endpoint check. The CPU CCD replays for these candidates, red E2 at Y −5 mm and yellow J4 at X +5 mm, both measured less than 0.001 mm of lift and no fingertip contact at the apex. The four reference D8/F5 CPU cycles also ended with their tubes still seated. In the J4 replay the measured flange was 4.06 mm above the commanded height at jaw closure.

The two D8 tubes seated with positive floor contact when released on the centerline with their neighbours present. Shifting the starting position by −80, −40, +40 or +80 µm along station X produced zero stable seats in eight trials. The failed tubes ended 16.6–17.5 mm above the floor. Only the centered setting passed at both D8 sites. The interval between zero and 40 µm is unresolved.

A 3 mm one-axis projection bias retained the correct address in 11,901 of 12,000 checks. At 5 mm this fell to 9,412 of 12,000. The median pixel shifts were 12.09 and 20.09 respectively. In the one-factor marker test, all ten final survey images still passed at 5 px of horizontal or vertical motion blur. At 9 px, five passed horizontal blur and three passed vertical blur. Seven real capture groups supplied 19 attempts and 31 unique image/telemetry pairs. The median age of the available RGB frame was 16.98 ms.

See the [working-area map](review/working_area.png), [original wrist RGB and target channels](review/wrist_examples.jpg), [3,000 slot and condition records](review/slots.csv) and [working-area catalog](review/catalog.json). Each map panel shows the red box followed by the yellow box. Rows run from A to K with I omitted. Columns run from 1 to 10 in each box. Green indicates a pass for that particular check. Grey marks cases blocked before that check. A cell centered in the wrist crop, a tube resting on a floor, and a completed jaw cycle are separately recorded.

The RAPP table reports each tested perturbation, its units, source, denominator and criterion. Read the matched baseline count for friction, controller gains, tilt, lateral offset and neighbour load. A missing positive baseline leaves the corresponding physical range unresolved. Training settings can be drawn only from the admitted catalog. Hand-eye perturbations are simulated sensitivity measurements. The recorded real camera-to-flange transform remains the reference. [RAPP CSV](review/rapp.csv) · [Discrete tested settings and real timing](review/rapp.json) · [Native evidence archive](review/evidence.zip)

## Reproduce

Run from the repository root using new output directories. Each native process uses one visible GPU. The full review can run serially on one card. The delivered review also scheduled independent scene and parameter jobs on separate cards. Physics and camera products within any one job each use its single card.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
export CUDA_VISIBLE_DEVICES=0
tasks/automatic_sorting_station/run_m2.sh parallel --envs 64 --output /tmp/m2-parallel-new
tasks/automatic_sorting_station/run_m2.sh full /tmp/m2-native-new /tmp/m2-review-new
```

The native tiled sensor produces 640 × 480 RGB per wrist. Once the real ArUco detector registers a lane, the measured encoder pose and calibrated optics project the order target. A fixed 160 × 160 crop carries RGB and a Gaussian with σ = 10 input pixels. Consecutive images form the eight-channel observation. Returning to a new order clears that lane's history. A target outside the crop produces a zero heatmap and a false visibility bit. This sensor covers the downward station task views. For views including the reconstructed door hardware the full M1 sensor supplies the depth-tested Gaussian composite. [Live wrist interface](../../tasks/automatic_sorting_station/m2_tiled.py) · [Batched projection](../../tasks/automatic_sorting_station/m2_observation.py)

Collision-dependent measurements use identical scene geometry for all three light settings within a layout. Optical measurements are repeated under every light. The route and PhysX columns distinguish an infeasible approach, a tested failed action, and a check that was never run. Each dense-release CCD run drops alternating cells in two waves of 100 tubes. The separate corner, centre and wrist-jaw checks retain seated neighbours. The GPU preliminary contact endpoint and CPU continuous contacts have separate columns. [Method, controls and backend limitations](RESEARCH.md)
