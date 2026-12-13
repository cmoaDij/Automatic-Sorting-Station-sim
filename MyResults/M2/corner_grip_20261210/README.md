# Hinge-corner extraction and measured return

The final 11.8 mm station with the thin-tip concept completed **196/200 addresses on the first attempt**. Five targeted recovery attempts covered the remaining four addresses, giving **200/200 addresses with an observed complete cycle**. Both A1s and both A10s passed on their first attempt. Every cycle used the seated starting pose, a 0.5 s hold above the opening, same-slot return, release and withdrawal. Every immediately adjacent cell was occupied and no neighbor was temporarily relocated. The tests ran in Isaac Sim 5.1 Direct GPU PGS at 480 Hz with 120 Hz commands on RTX 5880 Ada. Physical robot validation is pending. [Final 200-address ledger](final_replay/slots.csv) · [All 205 attempts](final_replay/attempts.csv) · [First-pass routes](final_replay/routes.json) · [Successful recovery routes](final_replay/successful_recoveries.json)

| Campaign | First attempt | Coverage including recoveries |
| --- | ---: | ---: |
| Original registered fingers and archived checkpoint criterion | 173/200 | 196/200 |
| Thin-tip development catalog and sustained retention criterion | 191/200 | 200/200 |
| Independent full run of the final assembled thin-tip catalog | 196/200 | 200/200 |

The final catalog incorporates the nine development recoveries and the two measured-wall A10 paths. All 200 addresses were rerun in five fresh processes, each containing a single batch of 50 simulated stations. The simulated arm and jaw targets can be replayed from the catalogs. Online sensing uses native simulation poses and contacts. [Final catalog preparation](prepare_final.py) · [Development ledger](slots.csv) · [Original measurements](../edge_pickup_20261210/README.md) · [Experiment contract](contract.json)

## Final matched results

These six routes passed at one station and again in the final 50-station batch. Each pair shared the same starting configuration, immediately adjacent inventory, force limit, physics ticks and commanded joint and jaw targets. The single-station B/A10 measurement generated the frozen B/A10 path. Each pair has an identical command hash. [Twelve matched records, pre-opening poses and hashes](final_replay/matched.csv) · [Raw final 50-station records](final_replay/measured_0/grip_slots.json)

| Address | Minimum transit wall margin, single / 50 (mm) | Lowest final floor load, single / 50 (N) |
| --- | ---: | ---: |
| A/F5 | -0.03035 / -0.04266 | 0.0289 / 0.0320 |
| B/K2 | -0.11295 / +0.00742 | 0.0335 / 0.0262 |
| A/A1 | -0.07398 / -0.05513 | 0.0340 / 0.0324 |
| B/A1 | -0.06024 / -0.07974 | 0.0347 / 0.0336 |
| A/A10 | +0.29878 / +0.00054 | 0.0342 / 0.0335 |
| B/A10 | +0.14662 / +0.12779 | 0.0337 / 0.0339 |

In the final full run, the pre-opening B/A10 base was at (−0.170, +0.508, −26.596) mm in the slot frame, about 2.00 mm above the floor. The A/A10 base was at (−0.284, +0.336, −26.569) mm. A/A10's **+0.00054 mm** minimum sampled transit margin leaves little simulated clearance. Across the 200 successful cycles, **137 had a nonpositive conservative transit margin**, with a minimum of −0.209 mm. All 200 had positive final CAD clearance and upward floor load in each of the last 20 post-withdrawal samples. The lowest final load was 0.0235 N. The wall values bound the immersed CAD profile at 120 Hz. They allow possible wall contact during the feed. [Full-run measurements](final_replay/attempts.csv) · [Summary](final_replay/summary.json)

A/A7, A/D8 and A/F4 missed the return-pose criterion on the first pass. They recovered once each with a checked wider entry at A/A7 and shallower contact at A/D8 and A/F4. A/D6 first exceeded the 0.85 mm pad-thickness limit on lift (0.866 mm). A shallower contact reduced this to 0.515 mm but return drift was 0.877 mm. The remaining recovery used that measured hold to plan a 1.236° correction above the mouth. It passed 374 geometric path checks, then a fresh GPU run measured 0.731 mm maximum return base drift and at least 0.0327 N of final floor support. [First recovery and geometry](final_replay/recovery_geometry_refined.json) · [First recovery records](final_replay/recovery1_refined_0/grip_slots.json) · [A/D6 measured route](final_replay/recovery2_measured_0.json) · [A/D6 completed cycle](final_replay/recovery2_measured_0/grip_slots.json)

## Grip calibration

The unloaded A/F5 control followed the loaded trajectory with the vial parked out of reach. Both finger readings were zero throughout all 200 lift, hold and return samples. With the original fingers and the loaded successful route, the weaker finger stayed above 0.5819 N. For the registered 3.5 g vial, the mean static cap/pad friction is 0.615 and an equal opposing pinch requires 0.0279 N per finger to support gravity on two vertical faces. The calibrated lower limit is 0.028 N per finger at every measured 120 Hz sample. This force calculation supplies an initial scale. The pose and floor measurements distinguish actual support from two fingers pushing down on the bevel. [Calibration and historical records](calibration.json) · [Empty control](jaw_cal_empty/grip_slots.json) · [Loaded control](jaw_cal_loaded/grip_slots.json)

The pose check follows the vial base and cap center relative to the midpoint of the two **measured finger bodies**. The maximum permitted displacement is one modeled pad thickness, 0.85 mm, relative to the first airborne hold sample throughout lift, hold and return. Each phase also reports the full quaternion change and the base displacement relative to the flange. Independent force-limited sliders can move together relative to the flange. This distinction affected the first B/A1 screening result. In the historical B/A10 runs, one pre-opening reading was 1.04 × 10⁻³⁰ N. Only two of the three previously counted trials met the calibrated force limit at both archived checkpoints. Both had zero final floor load and final base heights of 34.03 and 48.23 mm above the floor. The archive cannot establish continuous retention between those checkpoints. [Retention calculation](../../../tasks/automatic_sorting_station/m2_retention.py) · [Historical GPU records](../edge_pickup_20261210/b_a10_authored/grip_slots.json)

## A1 contact and hardware

At both A1 slots the rim is 3.00 mm above the cap top. The lowest open-lid vertex is 17.16 mm above the mouth, with the cap top 15.00 mm above it. The nearest lid vertex to the cap top is approximately (−9.55, +9.31, +17.83) mm in station axes. We checked 240 poses targeting the lateral cap on each rack with the original finger geometry. None cleared the approach, closure and extraction checks. Rejections name the affected rim, lid, neighboring tube, robot part or IK constraint. [Measured geometry and rejection counts](stock_side_geometry.json)

The original pressure centers were at 43.59–43.60 mm from the vial base, on the top bevel. At closure the summed finger normal along the vial axis was −0.384 N on A/A1 and −0.748 N on B/A1. The measured floor reactions rose to 0.487 and 0.707 N respectively. Both original grips lost effective opposed load at 33.3 ms. At 133.3 ms the vial base had risen just 0.056 and 0.032 mm. [Native contact points, normals and friction anchors](stock_a1/grip_slots.json)

The derivative adds a rigid extension ending 22 mm beyond the original tip reference, a 1.0 mm steel backing and a 0.85 mm pad. The blade is 2.2 mm wide and the exposed pad is 3.75 mm long. Each finger gains 1.022 g with its center of mass and inertia updated. The rack, lid, cap, vial, friction coefficients and solver use the registered assets. Physical stiffness, fasteners, manufacturability and load rating remain unverified. [USD derivative](tip_concept/station.usda) · [Dimensions and mass properties](tip_concept/design.json) · [Tip builder](build_tip_concept.py)

Tilting the wrist about the closing axis lets both pads reach the lateral cap at comparable height. The measured pressure centers on the two racks were 41.07–41.22 mm above the base. At 133.3 ms both vials had risen 3.74–3.75 mm with the floor unloaded. Each pair supplied about 0.0365 N of upward axial friction at that sample. The wrench record includes each pad's torque about the vial base, calculated from the measured contact and friction points. These results characterize the applied extraction load, with external disturbance capacity still unmeasured. [Force and rise plot](a1_contacts.png) · [Wrenches](a1_wrenches.json) · [A/A1 trajectory](measured_single_A_A1/grip_slots.json) · [B/A1 trajectory](measured_single_B_A1/grip_slots.json)

## A10 return

The unilateral nominal shaft clearance is (12.095 − 11.8)/2 = 0.1475 mm. For a centered straight rod over the 28.6 mm guide, a 0.296° tilt consumes that clearance. The two exterior shell faces at a hinge corner lie farther out than the inner dividers, so the planner can also use the midpoint of the measured CAD faces. The carried pose, base and slot frame are read from native simulation. The planner pivots about the measured base above the mouth, aligns the axis, feeds along the slot axis to a planned release height of 2 mm and withdraws. It checks the loaded path, opening and unloaded exit against the fixture and stock. A live run holds the jaw closed when the grip, projected clearance or pre-opening pose fails. The continuous F5→G5 procedure provided the geometry for this approach. [Planner](../../../tasks/automatic_sorting_station/m2_guided_return.py) · [Return-path replay](../../../tasks/automatic_sorting_station/m2_verify_pick.py) · [Related work](research.json)

With the registered fingers and the original partly occupied B/A10 inventory, the three extracted configurations already intersected the A9 cap in the CAD straight-rise check at the observed apex. The fresh live test inhibited opening in all six original-finger trials. The thin-tip full-rack runs retained all neighboring tubes in their cells without temporary staging. [Original grip measurements](stock_ba10/grip_slots.json) · [Measured apex collision checks](stock_apex_checked.json) · [Fresh original-finger stop reasons](live_stock_ba10/grip_slots.json)

In the single-station B/A10 live run the base was 7.42 mm above the mouth when measured, at 0.126° to the slot axis. The CAD-midpoint plan passed 374 configuration checks. Its pre-opening base was (−0.022, +0.430, −26.594) mm in slot coordinates, about 2.01 mm above the floor. The minimum sampled transit wall margin was **+0.147 mm** and the lowest post-withdrawal floor load was **0.0337 N**. A registered-center control also completed the cycle with +0.006 mm minimum margin. [CAD-midpoint run](live_midwall_ba10/grip_slots.json) · [Registered-center control](live_final_ba10/grip_slots.json)

With 50 simultaneous simulated stations, the reported B/A10 lane used a new live measurement, completed the CAD-midpoint return with a +0.170 mm minimum transit margin and maintained at least 0.03399 N of floor support after withdrawal. The simulator stepped the other 49 replicas with their own observations and commands. The short-test output reports the requested lane. A/A10 had a different rim constraint. Its original live candidate predicted blade contact with the high-Y rim and inhibited opening. A later symmetric 0.35 N contact passed the live test and gave +0.084 mm minimum transit margin in the eight-candidate experiment. [50-station B/A10 live trace](live_midwall_ba10_50/grip_slots.json) · [A/A10 inhibited route](live_midwall_aa10/grip_slots.json) · [A/A10 live alternatives](live_aa10_routes/grip_slots.json)

The two successful measured-wall paths were frozen for command-identical comparison. At A/A10 the minimum wall margin was +0.299 mm with one station and +0.007 mm with 50 stations. At B/A10 it was +0.147 mm and +0.190 mm respectively. All four replays had positive floor support after withdrawal. The 0.007 mm result leaves very little measured margin even with the thin tips. [Two measured-wall routes](a10_midwall_replays.json) · [A/A10 single replay](midwall_replay_aa10_single/grip_slots.json) · [B/A10 single run](live_midwall_ba10/grip_slots.json) · [50-station replays](midwall_replays_50/grip_slots.json)

## Development comparison before final assembly

The six comparisons used one fresh simulator per single station and one fresh 50-station simulator for the matched parallel trials. The target scale of 50 comes from the previous full-rack campaign. Each address used the same pregrasp, stock arrangement, arm targets, jaw commands, drive limit and timing on both scales. The command digest records targets, jaw setpoints, force limit and physics-step counts. Gravity compensation uses live joint state. Previous trial states were never used to resume a contact simulation. [All 12 measurements and command hashes](matched.csv) · [Exact run selection](matched_inputs.json) · [Isaac Sim contact-state limitation](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/physics/physics_resources.html)

| Address | Single / 50 cycles | Minimum transit wall margin, single / 50 (mm) | Lowest final floor load, single / 50 (N) |
| --- | --- | ---: | ---: |
| A/F5 | pass / pass | −0.030 / −0.143 | 0.0289 / 0.0314 |
| B/K2 | pass / pass | −0.113 / −0.014 | 0.0335 / 0.0301 |
| A/A1 | pass / pass | −0.074 / −0.130 | 0.0340 / 0.0342 |
| B/A1 | pass / pass | −0.060 / −0.114 | 0.0347 / 0.0344 |
| A/A10 | pass / pass | −0.077 / −0.005 | 0.0302 / 0.0336 |
| B/A10 | pass / pass | +0.004 / −0.069 | 0.0310 / 0.0339 |

The first 200 attempts ran only after these matched checks passed. Five new processes each stepped 50 simulated replicas through one batch. The first-pass catalog uses the same bounded jaw and trajectory controller at every address. The six controls replay fitted measured returns. The other 194 use collision-checked side grasps with a nominal return. Commands within each local replica operate on a single target and every immediately adjacent tube, up to eight. Each independently simulated neighborhood includes three, five or eight occupied adjacent cells according to its position in the rack. [First-pass catalog](full_routes.json) · [Geometry for the other 194 addresses](other_geometry.json) · [First-pass preparation](prepare_full.py)

A/A7 and A/E10 failed the return pose check. Seven other addresses retained the tube but missed positive final wall clearance. A/E10 and those seven passed fresh returns fitted from their measured held poses. The proposed corrected withdrawal on A/A7 predicted a cap collision, so its recovery used the shallower checked contact at a 0.48 N per-slider effort limit. A/A7 passed. The ledger preserves all nine first failures. The development catalog contains one physically observed route per address. The independent confirmation uses the measured-wall A10 routes described above. [Recovery geometry](recovery_geometry.json) · [Recovered routes and first-pass successes](verified_routes.json)

The development campaign’s passing cycles had positive upward floor force and positive final CAD clearance in all 20 samples after withdrawal. The lowest measured floor force across the 200 successful cycles was 0.0236 N. **139 of the 200 successful cycles had a nonpositive conservative transit margin**, as low as −0.208 mm, so wall contact during the feed remains possible. The transit measure clips each radial CAD band to the part inside the guide and bounds the transverse envelope. It is sampled at 120 Hz. A negative value indicates potential interference at a sampled pose. [Per-attempt pre-opening poses, wall margins and support](attempts.csv)

The registered-finger continuous GPU sort also picked A/F5, scanned the vial, returned it to A/G5 and committed the verified placement under the revised opposed-load checks. All 20 floor samples were positive, mean support was 0.03434 N and the minimum final CAD margin was 0.1116 mm. [Continuous sort report](registered_sort_regression/report.json) · [Scanner image](registered_sort_regression/scanner_+00.png) · [21 host-side regression tests](final_replay/code_tests.log)

## Replay

From the repository root, choose a new output location for each simulator process. The commands reproduce a single-station live B/A10 and the final catalog batch containing the six control and corner addresses.

```bash
d=MyResults/M2/corner_grip_20261210
runner=tasks/automatic_sorting_station/run_m2.sh
export OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0
"$runner" gpu-sweep --gpu-pgs --envs 1 --arm-gravity-control --jaw-diagnostic \
  --scene "$d/tip_concept/station.usda" --grip-routes "$d/full_routes.json" \
  --grip-candidates "$d/ba10_tip_guided_candidates.json" --output /tmp/new_m2_live_ba10
"$d/final_replay/run.sh" measured_0 /tmp/new_m2_matched
```

The observations used for online alignment and floor support are native simulator states and contact tensors. Using the same prototype on a physical robot requires a manufactured tip, verified dimensions and a real pose and contact observer. The local knowledge store records this procedure as a candidate for transfer. [Procedural record](knowledge/assess_vial_grip_and_fit_return_above_guide/0002.json)
