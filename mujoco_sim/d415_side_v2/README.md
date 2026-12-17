# D415 side stand, revision 2

The cradle fixes the V4 SideD415 view at 30° down and 120.4004° counterclockwise from +X. The keyed joints and the two back pads set the orientation. Mount the camera on the **detached head** so the post cannot obstruct the screwdriver.

## Print three parts

Print one each of `Base`, `Post` and `Head` in mm at 100% scale. Each STEP has a matching STL. The largest part is 197.6 mm long. `Mount_only.step` shows the assembled prints. `D415_assembly.step` also includes the camera envelope, plug and simplified fasteners. Use the assemblies for reference only. Do not mix V1 and V2 parts.

Keep the bottom of the base, shoulders, keys, seating surface and two back pads free of support residue. The base can stand on the flange. The post has a continuous flat side at −X for printing on its side. Support the overhanging cradle if printing by extrusion. Each key has 0.25 mm clearance per side and 0.4 mm depth relief. The shoulder and broad mating face carry the joint load. No printed thread or threaded insert is needed.

## Hardware

| Location | Quantity and size | Fit |
|---|---|---|
| Plate | 4 × M6 × 20 socket screws, 4 × M6 flat washers | Ø6.6 through the 10 mm flange. A 1.6 mm washer leaves 8.4 mm in the tapped plate. |
| Post joints | 4 × M5 × 40 socket screws, 8 × M5 flat washers, 4 × M5 locknuts | Ø5.5 through the 30 mm joint. Two 1 mm washers and a 5 mm locknut leave 3 mm past the nut. |
| D415 | 1 × 1/4-20 UNC tripod screw, 5 mm neck + 5 mm threaded tip | Ø7 through a 6 mm seat. The 10 mm under-head length gives 4 mm projection without a washer. |

The simulated plate is 13 mm thick. Confirm the actual M6 thread, hole grid and usable depth before installation. Measure the tripod screw projection through the printed seat and confirm the camera socket can accept it. The D415 insertion limit is unverified. The reference screw has a slotted Ø16 head. The checked insertion path allows a Ø26 envelope for the first 32 mm below the detached seat.

## Assembly

1. At the scanner end of the arm-side plate, point the clipped base corner at the outer plate corner (+X, −Y). Use holes 2 and 4 counted from both edges on the 25 mm grid. Tighten the four M6 screws from above with a 5 mm hex key.
2. Fit the post onto the lower shoulder. Engage the offset key and press the flat faces together. Insert two M5 screws from the +X side with washers on both sides. Use a 4 mm hex key and an 8 mm wrench on the exposed nuts.
3. With the head off the post and USB unplugged, slide the camera into the tray from above along the back pads. The front lips sit below the lenses. Hold the back flush against both pads, with the USB end outboard. Insert the tripod screw from below and tighten it while the seat is fully accessible.
4. Seat the assembled head on the upper shoulder. Fit the last two M5 screws, washers and nuts just like the lower pair. Connect the cable and route it outboard. To remove the camera with a long driver, remove the head first.

## Reference and checks

The assembly origin is the center of the flange underside. Add (481.5, −409.5, 773) mm to place it in the station without rotation. The nominal RGB center is (413.175, −362.209, 1105.975) mm. The four bolt centers are 50 mm apart in each direction. Their nominal plate coordinates combine X = 456.5 or 506.5 with Y = −434.5 or −384.5 mm.

The build reads the STEP files back, checks the solids and tool paths, and reconstructs the camera pose from the tripod bore and the back-pad normals. The CPU MuJoCo check replaces the old support in memory, checks all four holes against the plate mesh, and replays six recorded paths. Its gap values cover sampled poses, convex print hulls, fastener envelopes and the original housing and plug models. Printed fit, stiffness, thread depth, cable routing and real camera calibration are untested.

The [D415 specification](https://www.realsenseai.com/product-family/d415-family/) identifies the bottom thread. The [housing model](https://github.com/realsenseai/realsense-ros/blob/ros2-master/realsense2_description/meshes/d415.stl) puts the bore 10.18 mm from the back, or 9.87 mm from the front, consistent with the [ROS camera description](https://github.com/realsenseai/realsense-ros/blob/ros2-master/realsense2_description/urdf/_d415.urdf.xacro). The [5 + 5 screw dimensions](https://ukcameraequipment.co.uk/product/14-c-ring-screw-for-camera-tripod-quick-qr-monopod-quick-release-uk-seller/) refer to the shaft. Hardware envelopes follow [ISO 4762](https://www.fasteners.eu/standards/ISO/4762/), [ISO 7089](https://www.fasteners.eu/en/standards/ISO/7089/) and [DIN 985](https://www.fasteners.eu/standards/DIN/985/).

## Rebuild from the repository root

Use a fresh output folder. The local run used Python 3.12, CadQuery 2.6.1, trimesh 5.2.5, NumPy, SciPy and MuJoCo 4.1.0. Keep the original V1 camera package and V4 recordings under `outputs`.

```sh
python mujoco_sim/d415_side_v2/build.py outputs/d415_rebuild/CAD outputs/m2_d415_side_v1/Simulation/camera.json
python mujoco_sim/d415_side_v2/check_station.py outputs outputs/d415_rebuild/CAD
```
