# Loaded-box handling and contact

Run the commands from the repository root. [Station guide](../README.md)

### Grip-force residual trials

`--grip-residual PATH` selects the legacy load-cell study in simulation and loads its frozen Q table. The policy
observes downward drift between the box and encoder pad frames, signed upward hand load and the previous
force offset. It starts after the trial lift has been verified. A modest positive offset is applied through
the existing bilateral clamp controller while the original motion and collision checks run. New force
requests expire when synchronized observations stop. The offset returns toward zero after the slip rate
stabilizes and is cleared before release or when the move stops.

The experiment uses case-local calibration for a 1.4 N maximum offset, a 13 N force-target limit, a
13.5 N measured force stop when boosting and independent per-hand reserve. Default V4 invocations keep
the baseline controller. A physical driver opting in through `prepare_station` must implement a
non-actuating `set_grip_force_offset` request with its commissioned actuator bounds and timeout.

On the native two-arm scene with the tagged replacement fixture, add `--lid-commissioning` to
exercise the same controller through `close_lid`. Placement must be verified before the opposite
arm can push the old cover. The D435 arm then moves to an oblique view that resolves the body
and lid tags independently. The run saves the new RGB-D observations and stops before the old
box transfer. `--video` records the vial and lid actions in the same run.

`loaded_replacement_scene.py` derives a cooperative trial with a distinct green body, passive
hinge and 100 individual vials. The derivative includes body and lid tag mounts and the expected
load. Select `--open-source` when the same scene will be used to observe and pick in the red rack.
The original cooperative commissioning scene may start with the red lid seated to clear the aisle.

Use `--box-replacement` to run all six skills on the scanner-side tagged scene with an open red rack.
The default box plan contains the scanner-side wrist approaches, carry waypoints and green lid contact
geometry. Pass a plan path after `--box-replacement` to use a different commissioned calibration.

```bash
replacement_trial=outputs/automatic_sorting_station/replacement_commissioning
.venv/bin/python tasks/automatic_sorting_station/cooperative_scene.py \
  --scene real2sim/sessions/automatic_sorting_station/dual_piper_revision_03/automatic_sorting_station.usda \
  --white-table --white-table-layout scanner-side --seat-idle-cover \
  --green-center-xy-m .632064 .176053 --output "$replacement_trial/base/cooperative_box_trial.usda"
.venv/bin/python tasks/automatic_sorting_station/loaded_replacement_scene.py \
  --scene "$replacement_trial/base/cooperative_box_trial.usda" --open-source --table-goal .790294 .060566 \
  --output "$replacement_trial/fixture/automatic_sorting_station.usda"
OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python \
  tasks/automatic_sorting_station/run.py --scene "$replacement_trial/fixture/automatic_sorting_station.usda" \
  --v4-skills --box-replacement --source F1 --destination H2 --empty-fixture-slot \
  --offline-selector --video --output "$replacement_trial/run"
```

Both arms share one motion clock during transport. The D435 measures the trial lift and tracks box
motion at both calibrated pad contact points. The wrist estimates must agree at the load center and
the measured grasp sites. For the yellow box, the native drive uses the calibrated dock plane with the
measured center and heading during the grip approach. It establishes a stable squeeze before taking
the trial reference and makes bounded corrections from the D435 and encoder estimates of the contact
points during the lift and carry. The station checks grip stability, settling height,
and vertical force at the hands before release. The green lid acceptance uses a wrist view of the
open stop and D435 measurements of the 100 vial rims. A stopped trial retains its recording as
`sorting_cycle_partial.mp4` and saves the last observed state and guard in `skills.jsonl` and
`report.json`.

For the green-box leg, use `--green-box-transfer --offline-selector` with a separately staged scene
where the yellow box is parked and the dock is vacant. The same controller checks those conditions in
RGB-D before attempting the transfer. On the scanner-side markerless station, the default staged
route slides the box to a supported tabletop overhang when needed. The centerline plan keeps the
box center 19 mm inside the table edge for the underside grasp. The two arms lift together,
approach from the table side, and land with the box already pointing along the slot. At the same wrist
attitude, the controller compares the settled vertical effort 5 mm above the rail with the effort
at the measured rim. A sustained drop of at least 15 percent of the payload weight confirms that
the rail has begun to take load. The controller measures settling and individual hand loads during
the grasp change. The side grips use the measured underside center to correct lateral lag before
leveling. If a corner is still on the rail when the nominal guide ends, the arms adjust the box
over the slot and turn it down about its observed low edge before withdrawing. The original carry
is available with `--green-placement direct`.

After supported release, the primary wrist presses the middle of the closed lid using rotary-effort
feedback. It withdraws and checks the four bottom corners against the registered dock floor in fresh
RGB-D views. `--open-after-green-transfer` continues through lid opening and the 100-slot contents
check. `--v4-skills --box-replacement` runs the full station sequence. A paused carry, a rail
handoff, and an isolated test on a box that starts in the dock are separate experimental outcomes.

Native `--green-box-transfer` runs write slip, jaw travel, wrist effort, approach deviations,
predicted collisions and unexpected physical contacts to `transfer_events.jsonl` and continue.
The full native replacement sequence enters the same mode when the arms start the effort-controlled green-box transfer.
During a temporary camera occlusion the arms can finish a registered insertion stroke from joint
feedback. The missing pose is logged, and the controller obtains new RGB-D views after releasing
the box. A box aligned over the slot can be pressed while one edge still stands above the floor.
The rigid bodies, contacts and gravity stay live. A recovered slip can precede a successful
placement. The run records the trial lift and verifies the final box location, seating press and
four bottom corners. When opening is requested, its result and the 100 observed occupied slots determine the
episode outcome. A failed skill and a run with zero executed actions both retain their records.

The default green-box drive uses two arm encoders, rotary-joint effort, jaw travel and RGB-D. It
projects compensated rotary effort through each pad's translational Jacobian and uses the signed
vertical estimates to confirm unloaded hands before release. A real transport needs calibrated
gravity and friction compensation and time-aligned feedback. The simulation report's
`box_moves.GreenBox.physx_contact_audit` is a diagnostic witness. It records low normal force during
lift and carry, including the first crossing of the theoretical static friction requirement.
`green_physx_audit.jsonl` keeps native box poses and signed pad contact at the observation times.
`green_transfer_audit.json` snapshots the final reason, the last available physical grip-force
sample with its timestamp, each hand's relation to the static reference, and all vial origins.
`seating_press.jsonl` records the commanded approach and effort estimate. The independent
`seating_press_audit.json` records simulator fingertip contact. The offline and online trainers
read the sensor, executed-action and outcome journals in `vision_torque/`. The separate scripted
opening sweep uses simulator fingertip-to-lid contact feedback to follow the lip.

The native runs `observe_bottom_ppo_near_01` and `observe_bottom_ppo_far_01` under
`outputs/automatic_sorting_station/vlm_skills/green_box_carry_training_03/` used the same frozen
`all_action_ppo/round_00/update/policy.json`. The arms slid the loaded box 8.16 mm and 58.14 mm
along the table, respectively. Peak relative grasp slip reached 12.38 mm and 12.16 mm. After
pressing, the largest corner-to-floor errors were 0.088 mm and 0.109 mm. Both final wrist images
show all 100 slots occupied with the lid open at 125.03°. Each run's `vision_torque/outcome.json`
identifies the checkpoint. `bundles/green_box_verified_pair.zip` in the same study contains the
frozen source, weights and sensor evidence for both trials.
