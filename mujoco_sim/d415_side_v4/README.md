# D415 side stand with a split mast

Revision 4 restores the V2 split position. Both joints now use M5 × 25 screws. The V3 camera head fits this version unchanged.

## Parts to print

Print one of each part in millimeters at 100% scale. Choose either STEP or STL for each print. The files already have the orientations below. Use the two assembly files only for reference.

| Part | Contents | Print envelope X × Y × Z, mm |
|---|---|---|
| Base | Flange and lower mast, upright | 70 × 70 × 155.6 |
| Post | Upper mast, flat with nut pockets down | 163.8 × 163.8 × 30 |
| Head | Fixed camera cradle, identical in shape to V3 | 83.3 × 100.2 × 81.3 |

The 197.6 mm post lies diagonally at 45° to reduce the square bed area. This rotation only affects print placement. On a long rectangular bed, turn the flat part in the plane to occupy 197.6 × 34 mm. Allow space for any brim or supports. Clear the four hex pockets, bores, grooves and contact pads after printing. Support the projecting camera tray as needed.

## Installation

1. Point the clipped corner of the base toward the outer plate corner (+X, −Y) at the scanner end. Use holes 2 and 4 counted from each edge on the 25 mm grid. Fit four M6 × 20 socket screws from above with 1.6 mm flat washers. The nominal projection through the 10 mm flange is 8.4 mm.
2. Slide the grooved end of the post over the base rib until the shoulder seats. The raised rib on the other end points up. Hold two M5 locknuts in the hex pockets with their nylon rings outward. Insert two M5 × 25 screws from the round recesses, with one 1 mm washer under each screw head. Start both screws and tighten with a 4 mm hex key.
3. Attach the D415 to the detached camera head. Keep the back against both pads and the USB end outboard. Insert the 1/4-20 UNC screw from below. Its 5 mm neck and 5 mm threaded tip project 4 mm through the 6 mm seat. Check the available thread depth on the real camera and plate before tightening.
4. Lower the head onto the upper rib and seat it against the shoulder. Use the remaining two M5 × 25 screws, washers and locknuts in the same way as the lower joint. Connect the cable last. The keyed joints set the orientation.

Each M5 × 25 screw crosses a 1 mm washer, 17 mm of printed material and a 5 mm locknut. The tip reaches 2 mm beyond the nut. Use flat bearing heads. The round recess is Ø14 × 7 mm and the hex pocket is 8.5 mm across flats and 6 mm deep. The nut is 8 mm across flats. Both recesses open to the outside.

## Checks and rebuild

The nominal view is 30° down at 120.4004° counterclockwise from +X, with RGB center (413.175, −362.209, 1105.975) mm. The assembly origin is the center of the flange underside. Add (481.5, −409.5, 773) mm to place the assembly in the V4 station. The build checks STEP solids, STL closure, tool access, fastener fit and the reconstructed optical pose. MuJoCo checks the plate mesh and sampled clearances on six recorded trajectories with convex print hulls and hardware envelopes. Physical fit, print quality and real camera calibration remain untested.

Use a new output folder. From the repository root with V1 simulation assets and V4 trajectories under `outputs`, use Python 3.12, CadQuery 2.6.1, trimesh 5.2.5, NumPy, SciPy and MuJoCo 4.1.0.

```sh
python mujoco_sim/d415_side_v4/build.py outputs/d415_rebuild_v4/CAD outputs/m2_d415_side_v1/Simulation/camera.json
python mujoco_sim/d415_side_v4/check_station.py outputs outputs/d415_rebuild_v4/CAD
```
