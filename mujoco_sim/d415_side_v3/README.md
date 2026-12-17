# D415 two-piece side stand

Print **BasePost** and **Head** once each, at 100% scale in millimeters. Each has a STEP solid and an STL alternative. The 70 × 70 × 309.6 mm BasePost is a continuous mast on a flat flange. The 83.3 × 100.2 × 81.3 mm Head fixes the V4 view at 30° down and 120.4004° counterclockwise from +X. Both parts have changed since V2. Use the matching V3 pair.

Use `Mount_only.step` to inspect the two assembled prints. `D415_assembly.step` adds the reference housing, USB plug and simplified hardware. Keep the seating faces, key, holes and nut pockets clear of support material. The upright BasePost requires 309.6 mm of usable build height.

## Assembly

1. Point the clipped flange corner toward the outer plate corner (+X, −Y) at the scanner end of the arm-side plate. Use holes 2 and 4 counted from each edge on the 25 mm grid. Insert four M6 × 20 screws from above with 1.6 mm washers. The Ø6.6 clearance holes form a 50 × 50 mm square. Nominal thread projection through the 10 mm flange is 8.4 mm.
2. With the head off the mast, slide the camera into the cradle. Press the back against both pads with USB outboard. Insert the 1/4-20 UNC tripod screw from below. A 5 mm neck and 5 mm threaded tip project 4 mm through the 6 mm seat. Confirm the actual projection and available depth on the camera and plate. Neither physical thread depth has been measured.
3. Slide the head groove along the offset rib until the lower edge seats on the shoulder. Hold an M5 locknut in each hex pocket on the mast, metal bearing face against the pocket floor and nylon ring outward. The pocket is 8.5 mm across flats and 6 mm deep. The nut is 8 mm across flats and 5 mm thick.
4. From the head side, insert two M5 × 25 socket head screws with one 1 mm flat washer under each head. The round counterbores are Ø14 × 7 mm. The hex pockets prevent the nuts from turning. Start both screws before tightening with a 4 mm hex key. Connect the cable last.

The M5 length is measured from the flat underside of the head. The 30 mm joint has 17 mm of material between the recessed bearing faces. Each screw passes through a 1 mm washer, 17 mm of print and a 5 mm nut, leaving 2 mm past the nut. The nut sits 1 mm inside the outer wall, so the tip projects 1 mm beyond the mast. Use the washer on the screw side only. The seat is flat and does not take a countersunk head.

## Verification

The assembly origin is the center of the flange underside. Add (481.5, −409.5, 773) mm to place it in V4. The nominal RGB center is (413.175, −362.209, 1105.975) mm. CAD checks cover the reimported STEP parts, STL closure, screw stack, nut insertion, driver access and the pose derived from the seat and pads. The CPU MuJoCo replay checks the plate mesh and six recorded trajectories using convex print hulls and hardware envelopes. These are nominal geometry checks. Actual print fit, stiffness, cable routing and camera calibration remain untested.

## Rebuild

Use a new output folder with the original V1 simulation and V4 recordings under `outputs`. Run from the repository root with Python 3.12, CadQuery 2.6.1, trimesh 5.2.5, NumPy, SciPy and MuJoCo 4.1.0.

```sh
python mujoco_sim/d415_side_v3/build.py outputs/d415_rebuild_v3/CAD outputs/m2_d415_side_v1/Simulation/camera.json
python mujoco_sim/d415_side_v3/check_station.py outputs outputs/d415_rebuild_v3/CAD
```
