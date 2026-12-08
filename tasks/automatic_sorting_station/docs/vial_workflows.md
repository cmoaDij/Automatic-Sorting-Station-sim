# Vial transfer, motion and cameras

Run the commands from the repository root. [Station guide](../README.md)

## Complete sorting cycle

Use `--scan --video` to run the inspection, pickup, scan, placement, and inventory
update with a camera recording. FFmpeg with H.264 encoding is required for `--video`.

```bash
OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python \
  tasks/automatic_sorting_station/run.py --scan --video
```

The robot observes the destination from a rack-aligned waypoint and moves along the
rack axes to inspect the source. The wrist keeps the same rack-squared yaw from
observation through pickup and lift. In that pose the D435 is on the rack-facing
side of the wrist. The source approach checks nearby jaw openings around 11 mm
and chooses a clear descent between the neighboring tubes.

At the scanner, the controller places a band of the tube inside the optical field.
It reads an EW-3200 frame at entry, then turns the held tube by 12 degrees per view
until the reader returns the requested identity. The planner checks the entire
motion to each view. A blocked direction can be retraced to try the other direction.
If the reachable angles produce no match, the run stops before committing inventory.
The tube label's initial azimuth is an independent test input and the scanner motion
uses the RGB read result to stop searching.

The controller restores the forward wrist angle at the scanner station. The arm
carries the vial to the destination with the same yaw it used for pickup.

Both rack lids open to at least 125 degrees from closed in the simulation. The
hinge transform carries the CAD mesh and its collider together.

After verified placement, the task writes `inventory.json` with the prior and new
location, scan time, update time, and current occupancy of both racks for this run.
The main view in `sorting_cycle.mp4` shows both arms from the first robot base's
left side, facing the EW-3200 reading window. The recording also shows the live wrist
view, scanner image, and record update. The raw reading image is saved as `scanner_read.png`.
Each attempted view is saved as `scanner_trial_*.png`. The scan report lists the
measured turn, angle and decoded identity for every attempted view.

The following run sets up a vial with the QR initially hidden from the scanner.

```bash
OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python \
  tasks/automatic_sorting_station/run.py --scan --video --initial-vial-yaw-deg 145
```

## Motion

The state machine observes the scene, approaches the source, centers over its red rim,
descends vertically, closes and tests the grip with an 8 mm lift. It raises the vial clear
of the rack, travels to the other rack, aligns to two pairs of slot dividers, lowers
vertically into the opening, releases the vial, retreats and verifies seating. The simulator checks that
the picked vial has left the fingers and the source slot, rests on the destination rack floor and spans the
requested opening. The report keeps center offset, height error and tilt as diagnostic measurements.

The arm's translational and joint cruise targets are twice those in the previous
recorded cycle. For example, the scanner approach and transfer use 0.144 m/s,
and the angular target limit is 0.88 rad/s. The controller ramps the pace at both
ends of each checked path and supplies position and velocity targets to the
PhysX drives. The gripper and scanner use their task-specific timing.

The world vertical defines downward tool orientation. The Piper-X SDK flange's positive
Z axis points along world negative Z in the pick and place poses. The jaw direction
starts along a rack axis. In a complete sorting cycle, wrist reorientation occurs at
the scanner. The planner uses the authored USD joint frames and limits, works in
metres and radians, and checks sampled joint and Cartesian motion against the link,
fixture, camera, rack and vial collision models. PhysX contact reports and measured
joint positions provide runtime guards.

The forward stance uses a 6 mm axial adjustment toward the fingertips on the
simulated D435 mount. The bracket, housing, colliders, and optical frame move
together. The task reads the adjusted RGB hand-eye transform from the running
stage and records the forward offset and camera angle at pickup and placement.

The task checks the archived survey posture for collision. If the wrist bracket
overlaps the fourth link there, the simulation initializes at a checked standby
pose above the racks before motion starts. Coarse alignment uses the calibrated
rack frame when the stationary wrist view cannot see both ArUco tags. Live D435
RGB frames drive the fine XY corrections at both racks.

The native PhysX run uses a 0.25 N closing effort per slider during the hold, on top of
the gripper position command. This simulation setting was selected with short
physical lift probes. It is a joint effort command. The test uses PhysX vial poses to
measure lift, estimate the held tube's offset for collision planning, and verify the
outcome. Contact and tool geometry are simulated with the existing USD rig.

## Verification

`report.json` gives the outcome and terminal state, wrist alignment residuals,
physical grip evidence, motion check count, and measured vertical error. The run also
records measured joints, jaw travel, flange and vial motion in `trajectory.csv`,
along with the D435 and workstation snapshots.

Run the same task with an injected coarse XY error to exercise corrections at both racks.

```bash
OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python \
  tasks/automatic_sorting_station/run.py --initial-xy-error-mm 1.5 -1.0
```

## Original transfer to the perforated plate

The opposite Piper-X pushes the loaded cover past its balance point. A passive hinge lets the cover settle.
Both arms approach above the closed cover, contact the opposed faces of the box body, and maintain a measured
squeeze while raising it out of the locating dock. They move it 190 mm toward the opposite arm and lower it onto
the adjacent perforated plate. The controller waits for plate contact before releasing. It measures the final
placement, support load, lid angle, and number of retained vials.

Build a separate USD layer and run the full task from the repository root. Use a fresh directory.

```bash
box_trial=outputs/automatic_sorting_station/cooperative_box_run
.venv/bin/python tasks/automatic_sorting_station/cooperative_scene.py \
  --output "$box_trial/model/cooperative_box_trial.usda"
OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python \
  tasks/automatic_sorting_station/cooperative_box.py \
  --scene "$box_trial/model/cooperative_box_trial.usda" \
  --output "$box_trial/run" --video
```

`report.json` records the first finger proximity and the first load-bearing lid contact separately. `contact_trace.csv`
records simulated cover angle, box pose, squeeze forces, and support forces. `box_transfer.mp4` shows an overview and a
detail view. A report with `status: incomplete` identifies the physical or planning guard that stopped the trial.

The moving box, passive lid, and 53 vials are separate physical bodies. The model uses the CAD shell volumes, a
polymer density estimate of 900 kg/m³, and the authored vial masses. The loaded mass is about 0.358 kg. The dock
and body static friction coefficients are 0.44 and 0.40, respectively, and the dynamic coefficients are 0.374 and
0.34. The revised hinge pose was fitted to the opened scene and the clearance of the closed CAD cover over the
vials. These parameters describe the simulation trial. The physical workstation has yet to supply measured values.

## White-table transfer and wrist views

The white top is 700 × 320 × 14 mm, fitted from the reference image using the green lid footprint for scale.
The photo-based layout places the short end beside the barcode scanner and runs the long edge along the
perforated plate. The four feet sit on the wooden worktop. The position and height are estimates. The green box
uses the yellow box's STEP shell and closed lid dimensions and carries the same nominal handling mass.

```bash
scanner_table=outputs/automatic_sorting_station/scanner_side_table_run
.venv/bin/python tasks/automatic_sorting_station/cooperative_scene.py \
  --white-table --seat-idle-cover --output "$scanner_table/model/cooperative_box_trial.usda"
```

The recorded two-arm transfer uses the `transfer-trial` layout and a seated idle red lid to clear the aisle.

```bash
table_trial=outputs/automatic_sorting_station/white_table_run
.venv/bin/python tasks/automatic_sorting_station/cooperative_scene.py \
  --white-table --white-table-layout transfer-trial --seat-idle-cover \
  --output "$table_trial/model/cooperative_box_trial.usda"
OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python \
  tasks/automatic_sorting_station/cooperative_box.py \
  --scene "$table_trial/model/cooperative_box_trial.usda" \
  --output "$table_trial/rollout" --video
```

The white-table trial doubles the nominal robot movement rates and retains the contact and seating guards.
The open hinge rests at its mechanical stop during approach. The opposite arm keeps its jaw axis parallel
to the hinge and pushes the top face through the full angular travel. The near-seat damper has zero spring
stiffness and zero target velocity. The report records the force near the mechanical seat, the angle bands
traversed under pressure, and the longest interval between force samples. Both arms then hold the box by
applying opposed lateral force. Release follows destination load detection. Video includes the side overview,
contact detail, and the two wrist camera streams.

To exercise the return direction, build a closed scene with `--park-yellow-xy-m 0.240 0.215` and
`--closed-bench`. Pass `--transfer table-to-dock` to the runner. It visually distinguishes the green payload
from the stationary yellow box and uses measured six-degree load pose for docking alignment. The calibrated dock
has a narrow insertion clearance. The controller checks the seating height and reduces the two holding forces
together while centering the box before the final retreat.

## V4 vial sequence

Use `--real-sequence` with the accepted station. The mode runs the two V4 observation poses, a dual-marker
occupancy survey, single-ID-4 refinement on the rack plane, and the original taught near-image pixels.
The simulated TCP depth is aligned to the documented 113 mm. The collision-checked camera bracket keeps its
6 mm axial standoff and the RGB projection uses the original hand-eye optical center. The simulation uses a
damped rack coupling for the jaw sliders. The 7 mm grip command maps to 5.9 mm in the CAD tip coordinates to
register the contact section. The two slider efforts total 1 N. Inspection and release commands keep their
documented apertures.

EAIK 1.2.2 must be available in the Isaac Python environment. A task-local dependency directory and
`PYTHONPATH` may be used for a separate installation.

```bash
vial_demo="$scanner_table/vial_station"
.venv/bin/python tasks/automatic_sorting_station/white_table.py \
  --box-trial "$scanner_table/model/cooperative_box_trial.usda" \
  --output "$vial_demo/automatic_sorting_station.usda"
OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python \
  tasks/automatic_sorting_station/run.py --scene "$vial_demo/automatic_sorting_station.usda" \
  --real-sequence --source F1 --destination H2 --empty-fixture-slot \
  --placement-parallax-px 2.31 16.17 --video --gpu 3
```

The archived source snapshot has a tube at H2. The fixture flag deactivates that tube inside the simulation
session before the independent camera survey. F1 is a candidate source with clearance for the specified
13 mm approach. The near-view reference comes from F4. Aligned placement saves the measured flange pose
to `destination/aligned_pose.json`. Scanner receipt and placement verification write to the run-local SQLite
database. The trace contains PhysX joint effort in N·m. The simulation articulation has no motor electrical model.

`white_table.py --box-trial <white-table trial> --output <new station USD>` adds the table to the
dedicated vial-picking scene. `--placement-parallax-px` registers the rendered near-view feature to the
teaching coordinates. The H2 commissioning study used a raw-minus-teaching offset of
`(2.31, 16.17) px` from measured simulated grip geometry and the H2 divider plane. The run report
preserves both raw and registered features. The coordinate registration applies to this scene and camera setup.
The verified run with the code initially facing away used `--qr-label-yaw-deg 70 --scanner-down-tilt-deg 50`
with a fresh output directory. This reader calibration reduces the side load at the jaws during the rotary
scan. The code is read from the rendered scanner image, then the arm returns to its checked transport pose
before following the saved placement pose.
