# M2.2 and M2.3 on the continuous inventory

[Light contact and force decisions](CONTACT.md) · [Actual development coverage and prospective matrix](../nominal_orders_20261213/PILOTS.md)

[Reproduction](REPRODUCE.md) · [Shifted pickups](SHIFTED.md) · [Live scanner](scannedSort/motion.png) · [Wall slide](slide.png) · [Experiment log](PLAN.md) · [First compression](compression.png) · [Single-vial transfer](transfer.png) · [Rim and support comparison](rim.png) · [Raw-data review](review.py) · [Earlier five-neighbor study](../guide_exit_20261212/README.md)

## Current development results

* [A/K3 guided return](#continuous-ak3-return-with-the-original-terminal-criterion) completed a 2,892-step continuous local lift and in-place placement with five neighbors, 20/20 support, +19.173 µm terminal clearance and 1.003 µm movement. The [force and motion plot](k3RingSeated/comparison.png) compares the original failed projection and smooth handoff.

* [A/A10 to B/A10](#corner-braking) completed a nominal 199-vial direct transfer with 20/20 support and 299.13 µm terminal clearance. [A/F7 to B/F7](../nominal_orders_20261213/README.md#af7-to-bf7-with-a-live-departure) completed a sparse direct transfer with one opening transient and [a full 199-vial direct transfer](af7Dense/placement_result.json) with 20/20 support and 104.855 µm minimum wall clearance. The [release](af7Dense/release.png) showed a four-tick floor unloading while both fingers retained pressure. Each order retained the original body. These are different controllers, fixtures and trials.

* [A/B1 to B/F6, Y +5 mm](CONTACT.md#completed-ab1-recovery-under-the-unloaded-observer) completed the continuous 199-vial direct order through withdrawal in 908.74 s. The original outline recovered during the existing opening dwell. All 20 terminal samples were supported with 68.61 µm minimum wall clearance and all 198 other vials in their original cells. The [release trace](yb1Observed/release.png) keeps the 30 strict outline flags. [A/K3](#k3-pressure-controls-and-guided-entry) has separate short evidence of guided wrist rotation during insertion.

* [Clearing the 18 mm source rail](elevated_contact.png) during vertical rise reproduced an earlier stop in a three-neighbor control at 1,769 (48.57 s). The same control continued to the first lateral command at 1,884 (53.64 s) after separating the source rise from free transport in the observer. In the labelled 199-vial case the ten loaded steps were over before translation. [Forces, distances and impulse](elevated_contact.json) are retained for both inventories. No motion, force or collision geometry was changed for this comparison.

* [All four corner departures](corner_racks.png) now include 60 held commands and 140 loaded departure commands in the 199-vial calibration. The [A/A1 control](centerCarryAA1/cycle/stop.json) repeated [2,900 original poses](centerCarryAA1/prefix.json) with the wrist correction and then applied the B/A1 flight program. Peak foot and cap movements were 0.414 mm and 13.29 µm during departure, with at least 98.15 mN opposed loading. The full run took 322.55 s and had no neighbor contact. [Per-flight values](corner_racks.json) distinguish the 480 Hz normal readings from 120 Hz displacement observations. These runs have a common B/F6 vacancy, with contact-specific controls on each corner.

* [Three nominal corner departures](corners_departed.png) completed a full approach with 199 vials, 60 hold commands and the 140-command loaded pitch. [The original B/A1 and the centered control](corners_departed.json) matched [all 3,012 poses before the change](centerCarryBA1/matched.json). The final slider midpoint fell from +0.678 to +0.033 mm and the weaker pad minimum during flight increased from 71.98 to 103.81 mN. Peak foot travel was 0.602 mm with either program. The centered run took 321.30 s. [B/A10](balanceFullBA10/cycle/stop.json) matched the [2,900 earlier poses](balanceFullBA10/prefix.json) and completed the departure in 324.18 s including the pickup. Its maximum foot drift was 0.481 mm, cap drift 22.89 µm and minimum normal 55.66 mN in flight. None of the three addresses touched a neighboring vial during departure. The subsequent A/A1 control completed its departure too.

* [B/F5 to A/F6](bf5Recover/placement_result.json) completed a sparse direct transfer with one [transient during opening](bf5Recover/release.png). A weak sample outside the original height band was followed by real floor reaction on the next physics tick and 20/20 support after withdrawal. The [paired trace](support_recovered.png) shows the earlier wait and the separate effect of opening. No scanner was used.
* [A/A10](balanceFullAA10/cycle/stop.json) completed 140 loaded departure commands with 199 vials. The 150 mN grasp limit transitioned to 100 mN over 12 commands after the hold. All [2,900 pre-departure frames](balanceFullAA10/prefix.json) matched the earlier hold. Peak foot motion was 0.485 mm, peak cap motion 0.018 mm and the minimum opposing load at command samples was 95.45 mN during departure. The [upper rail check](balanceFullAA10/rail.log) and the other 198 bodies showed no interference. This trajectory ends after one pitch.

* [Both A10 corners](corners_loaded.png) completed the full nominal 199-vial rise and 60 holds. Their different approaches both use slider centering at the wrist turn. Only B/A10 raises the ceiling at the turn. [Measured clearances and opposing reactions](corners_loaded.json) come from the uninterrupted runs.

* [Labelled A/F5 to B/F6](../nominal_orders_20261213/README.md#completed-199-vial-optical-transfer) completed an uninterrupted 199-vial order, including [optical read and transfer](labelDenseSort/motion.png), [release](labelDenseSort/release.png) and independent [inventory verification](labelDenseSort/order_result.json). The final 20 samples were supported. No other body changed cells.
* [B/A1 before and after effort restoration](restored.png) and the [paired corner controls](response.png) show the difference between a brief low force and a sustained change of grip. B/A1 cleared all 140 loaded departure commands. The [A/F6 direct transfer](af6Direct/placement_result.json) is a separate new sparse source with no reader visit.

* The [native shaft query and audit](HULL.md) distinguish the 64 submitted vertices from the 62 returned by PhysX. All 12 shifted departures and the optical completions retained positive immersed shaft margins in the new audit. The [plot](hull_detail.png) explains a different result at A/A10.
* The [labelled orders](../nominal_orders_20261213/README.md) include a completed B/F6 to A/F5 sparse optical transfer and 200 geometry-screened pickup candidates. The [force controls at B/A1](#departure-force-and-grip-angle-at-ba1) isolate a different motion after the corner turn.

* The [12 shifted pickups and departures](SHIFTED.md) cover six cells with X +5 mm and Y +5 mm installations. All entered a 0.5 s hold and independently repeated it before a loaded rise and translation. Nine meet the original pickup criteria. Three pass only with the separately reported guided-motion interpretation. These departures stop after one lateral pitch.
* See the [B/K6 contact](impact.png), [grip load comparison](force.png), [wall slide](slide.png) and [cross-rack scan, release and recovery](#cross-rack-scan-and-weight-transfer). The new interpretation retains the original rejection record. A simulator-only read of a stored body transform is used for the measured return. The QR observation is an actual rendered read.
* [Nominal stock and routing](../nominal_orders_20261213/PLAN.md) is a separate development fixture. The early M2.1 stock contains duplicate labels among the reference vials and is useful for contact mechanics. Use a unique label per addressed source in the prospective sweep.

## What changed

The new [runner](full.py) takes the calibrated passive startup straight into arm motion. In the original M2.1 derivative each 199-vial test uses both moving boxes, all cells except B/F6 occupied, and the original target body in its addressed slot. For example, Y A/K3 uses Rack_A_R10_C03. The one-vial test uses Rack_A_R06_C05 throughout, even after it reaches A/G5. All active stock comes from the M2.1 fixture before first contact. The only pose initialization after the passive check is of the open robot. Subsequent efforts and joint targets act only on the robot. No attachment, via-point replay of a vial state, material, shape, friction, gain or aperture change is used.

Each fresh run checks the uncommanded 50-step history and joins every pose by prim path across the transition to robot control. The [observer](../../../tasks/automatic_sorting_station/m2_startup.py) projects all 576 authored foot points against the moving box plane. The per-tick stock file contains all 199 vial positions and attitudes, both boxes and every gap. The target file also contains the immersed CAD profile, clipped submitted GPU shaft prism, signed contact reports, finger forces, floor reaction, nearby motion and pair loads. A negative signed side separation still stops an attempt when the reconstructed prism clears. Geometric samples are post-integration. Contact points refer to the preceding frame. Do not read a submicrometre negative distance as a measurement of material indentation.

The non-cloned arm uses the same [GripProbe](../../../tasks/automatic_sorting_station/m2_grip.py) with an explicit station root. The launcher copies the previous [native motion observer](../grip_insertion_20261212/native.py) and resolves its two replica paths to the non-cloned workstation. Every trial saves the exact scripts it ran. The first launches used the passive sort registry verbatim. Omitting construction of its unused mixed-stock scanner planner cut one-source startup from about 23 to 18 seconds. The first 2,208 motion poses in [sparseSupport](sparseSupport/cycle/stock.jsonl) and [sparseRelease](sparseRelease/cycle/stock.jsonl) matched. Four sums of finger loads differed at the last place. The original scenes and saved trials are preserved.

## Full inventory, 480 Hz GPU PGS, 120 Hz robot, 32 partitions and 255 minimum position iterations

These are uncut **shifted pickup** attempts starting at pregrasp. Each accepted pickup requires 60 measured airborne hold commands, each finger carrying at least 28 mN, and both ends within 0.85 mm of their first airborne hold positions in the measured finger frame. The weaker pad column is the minimum from lift. The side columns distinguish the submitted GPU shaft from signed solver separation. Contacts with the target and either finger are monitored on all vials within 30 mm initially. Displacement of the other 198 is measured in their own box frames. Full inventory remains active even outside the contact neighborhood.

| Installation | Pickup | Lift mm | End motion mm | Weaker pad mN | Floor µm | Prism µm | Signed side µm | Final tilt ° | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Y +5 mm | [A/K3](pickupYK3/cycle/stop.json) | 36.030 | 0.791 | 76.50 | 16.650 | 4.695 | 4.319 | 2.897 | 128.75 |
| X +5 mm | [A/K3](pickupXK3/cycle/stop.json) | 36.045 | 0.722 | 74.94 | 16.646 | 4.444 | 3.928 | 3.223 | 122.16 |
| X +5 mm | [A/B1](pickupXB1/cycle/stop.json) | 36.017 | 0.118 | 69.47 | 5.088 | 0.763 | 0.518 | 0.451 | 129.75 |
| Y +5 mm | [A/B1](pickupRetainedYB1/cycle/stop.json) | 36.011 | 0.201 | 75.36 | 6.267 | 1.522 | 0.974 | 0.419 | 107.41 |
| X +5 mm | [A/K2](pickupXK2/cycle/stop.json) | 36.034 | 0.814 | 76.38 | 16.761 | 3.127 | 3.480 | 2.917 | 120.71 |

The first three held the base at least 7.39 mm above the opening. Peak monitored neighbor force was zero. Maximum displacement of any other vial across these five pickups was 15.466 µm or less. The two first compression histories through 396 and 380 matched the corresponding Y K3 and X B1 uncut stock traces. In Y K3 the simulator process returned zero and recorded all 1,140 ticks. The parent shell was edited while running and returned 2. This invocation anomaly remains separate from the recorded physical result. The [X](pickupXK3/time) and [B1](pickupXB1/time) launcher and simulator exits were clean.

The previous [GuideExit](../../../tasks/automatic_sorting_station/m2_guide_exit.py) reorients the arm during emergence without applying a kinematic constraint to the vial. The K3 grip has equal 42.493 mm contact heights and a 16° wrist inclination. B1 uses 38° and a measured 53.445 µm closing correction along rack X. The effort ceiling ramps from 100 to 125 mN per slider over commands 17–30 and trims to 85 mN in flight. Differential feedback uses slider encoders. Actual pad reactions can exceed an effort command. At X B1 both pads briefly read zero on 366 while the floor carried 33.63 mN. Continuous opposed forces are required on takeover, not inferred from the effort setting. The A/K3 held tilt is too large to assume a straight return will fit.

### Y A/B1 remains sensitive to contact history

* The [original 199-vial trial](pickupYB1/cycle/stop.json) stopped at 770. The X-low mouth returned 0.759 mN with −0.001245 µm separation. The prism still cleared by 0.494 µm before integration and 1.116 µm after. Both opposed fingers were loaded. The signed value is far below the float32 spacing near the floor. It is a numerical warning and a rejection under the existing rule.
* At the end of the ramp on 432 the jaw was 10.211894 mm wide. While the command continued toward 7 mm, the actual width stayed near 10.2118 mm and wall reaction rose from 4.41 mN to 7.29 mN at 600. The [overlap program](../../../tasks/automatic_sorting_station/m2_contact_motion.py) starts the arm at the end of the ramp. It retains all width targets, 72 ascent commands, and 60 holds. At 32/64 the [early rise](loadLocalYB1/cycle/stop.json) failed at 461. A [53.445 µm early translation](counterLocalYB1/cycle/stop.json) at the same timing completed all holds.
* A short 199-vial comparison starts the arm open at the grasp pose and retains 60 open ticks before closing. This removes 252 initial open ticks. The first 164 lift ticks showed a mean lateral reaction reduction from 1.826 to 1.483 mN, and a prism margin increase from 2.345 to 4.094 µm. The [uncut comparison](pickupCounterYB1/cycle/stop.json) still stopped at 570, with −0.0981 µm reported and +0.360 µm preceding prism clearance. At this same rise the uncut base was −88 µm along rack Y versus +84 µm after the shorter approach. An open-pose start can change actual arm tracking at first contact, even with identical vial coordinates. No abbreviated attempt can count as a full pickup.

* A direct change before jaw contact would hit the cap lip on approach step 46. Increasing the entry gap to preserve pad clearance hit the handling rail on step 39. Both are rejected at CAD. Turning about the loaded line by −0.072° crossed the signed side criterion at 493 in a local diagnostic.
* [Retaining the pulse](retained/full.json) keeps the original descent and the first 14 closure commands. It stops returning the wrist toward X-low during the rise in normal force. The constant 53.445 µm command is continuous with the translated lift. The planned departure passed the original 137 CAD configurations, 180 squeeze checks and 216 loaded aperture checks. The five-neighbor control completed 960 ticks in 40.79 s. In the 199-vial open-start control the mean wall load over 164 ascending ticks decreased from 1.483 to 1.124 mN. In the uncut comparison at step 432, the lateral load decreased from 4.41 to 0.15 mN. At step 570 the prism clearance was 1.83 µm rather than 0.68 µm. This program passed the [uncut 199-vial pickup](pickupRetainedYB1/cycle/stop.json) including all 60 holds. A single submicrometre margin is inadequate evidence of tolerance to installation error.

### Loaded departure

The [pitch path](carry.py) starts from the measured in-hand pose and checks 141 poses at two widths before motion. Each physical trial repeats pickup on a fresh inventory. A changed live base, axis or in-hand orientation cancels departure. A matching grip continues under the same physics history for 28 vertical commands and 112 toward the reader. Both segments span the rack pitch of 12.545 mm. There is no decoder or inventory commit in this test.

| Installation | Pickup | Actual base rise mm | Actual horizontal travel mm | Peak post-hold end drift mm | Weaker pad at command samples mN | Wall s |
|---|---|---:|---:|---:|---:|---:|
| Y +5 mm | [A/K3](carryYK3/cycle/stop.json) | 12.547 | 12.590 | 0.290 | 81.71 | 178.31 |

### Two distinct release-of-guide failures

The [Y A/K2 pickup](pickupYK2/cycle/stop.json) had positive foot, shaft and reported side margins. At first hold on tick 904, the base moved 0.923501 mm in the finger frame relative to tick 616. The minimum opposing reaction was 77.26 mN. From 616 to 904 the in-hand roll was 1.240370° versus 1.043408° on the prior 32/64 neighborhood control. [Late wrist motion](follow.py) preserves all but the final 4 mm of the lifted path and turns around the measured pinch. The 592-step diagnostic timed out at 529 in 57.39 s. A 472-step fresh open start with the loaded overlap reproduced excess rotation at 32/255 in 52.10 s. Its displacement was 1.121699 mm. Adding the full-stock roll difference of 0.196962° reduced this to 1.004201 mm in 52.58 s.

On [X B/K6](pickupXK6/cycle/stop.json), the first contact at step 826 was between the carried vial and B/J6. The force matrix peak component was 1.226 mN with neither finger touching the neighbor. The base was already 0.543 mm above the mouth. X at that moment was −1.010 mm in the box frame, compared with −0.682 mm on the matched 32/64 load trim. The first-hold neighborhood reduction at 32/255 produced −0.760 mm at equal lift time without a pair force. This difference precludes credit for a reduced control.

## A/F5 to A/G5, nominal one-source development order

The registered 8-partition, minimum-1 scene is used **only for the sparse runs**. Its single-vial M2.1 support passed. The 199-vial registered reset had previously failed and is excluded. No numbers are pooled between the two solver profiles. The F5 grip and single gravity update during hold follow the archived uprightSeat route. The [plan](sparse.py) uses the measured end-of-hold base and attitude. At the first return command the observer changes the aperture origin from F5 to G5 on the same moving box. The simulator keeps the original vial, in-hand state, floor, contact history and arm. G5 and F5 are adjacent, so this order cannot serve as a dense acceptance pair.

[Centered placement](seatG5/cycle/stop.json) completed all 3,000 physical motion ticks in 58.60 s. The lift was 36.002 mm, maximum pickup end motion 0.171 mm and loaded transfer motion 0.0395 mm. The 64 lateral and 144 vertical commands passed 790 CAD checks with a peak of 42.52 mm/s. The projection check above the mouth gave 98.742 µm of clearance. The base entered on 1577. Floor reaction first appeared on 2147. On 2208 the floor carried 43.346 mN with 35.650 µm geometric gap before opening. The 30-command width ramp is the gradual unload. The monitored drive can only advance along prechecked vertical increments while the two pads still carry the load and the predicted remaining gap is at least the registered 17 µm rest distance. All nine opening ticks without positive floor load retained both pads above threshold. The gripper reached zero opposing loads before its 70-command vertical withdrawal. All 20 final 30 Hz observations had actual upward support, minimum wall clearance 0.123922 mm, minimum axis Z 0.9999999999 and two-end excursion 0.914 µm.

The centered trial had no measured side reaction during placement. The [offset](entry_offset/cycle/trace.jsonl) uses +100.127 µm from the prior F5 rim deflection. The [inclination](entry_tilt/cycle/trace.jsonl) preserves the new 0.0648° grip. The [combined trial](entry_combined/cycle/trace.jsonl) applies both. All three passed the full-depth projection and reached the 2 mm feed band. The original straight-shaft, attitude, grip and contact checks apply throughout.

| Entry condition | Tilt at immersion ° | Peak lateral rim force mN | Minimum immersed prism µm |
|---|---:|---:|---:|
| Center and align | 0.0074 | 0 | 136.958 |
| Measured X bias | 0.0072 | 84.787 | 26.853 |
| Retain tilt | 0.0709 | 0 | 119.874 |
| Bias and tilt | 0.0741 | 71.081 | 19.916 |

In the offset trial at tick 1651 the reported point was about 0.031 mm above the rim with a 119.44 mN upward component. Base X rose from 104.3 to 120.5 µm before returning to 94.7 µm. It reached 109.5 µm before the final feed. With combined bias and tilt the base reached 83.0 µm at 1651 and 105.1 µm before the feed. Brief contact followed by downward progress is observed. Sustained wall-induced correction is not established. No real-device tolerances follow from these simulation trials.

### Weight transfer and withdrawal

The three perturbations used separate entry, support and opening diagnostics before each uncut seating attempt. None of the four releases had a substep with both missing floor support and a weak opposing pad. There was no scripted tube correction. The [comparison](rim.png) shows the signed X tilt, changing X position, rim force, and the actual 30 Hz terminal floor loads. The 6.962 µm minimum in the combined condition occurred after entry while still gripped. It is smaller than both the entry minimum and final clearance.

| Continuous placement | Opening trial s | Floor before release mN | End drift after hold mm | Minimum immersed prism µm | Supported | Final side mm | End excursion µm | Total s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Centered](seatG5/cycle/stop.json) | See [timing](sparseRelease/time) | 43.35 | 0.0395 | 122.127 | 20/20 | 0.123922 | 0.914 | 58.60 |
| [X bias](seat_offset/cycle/stop.json) | 53.67 | 63.27 | 0.0786 | 26.393 | 20/20 | 0.032974 | 0.288 | 56.98 |
| [Held tilt](seat_tilt/cycle/stop.json) | 55.10 | 64.41 | 0.0760 | 110.034 | 20/20 | 0.114774 | 0.627 | 58.58 |
| [X bias and tilt](seat_combined/cycle/stop.json) | 53.20 | 51.31 | 0.0446 | 6.962 | 20/20 | 0.031586 | 1.316 | 59.62 |

## Scope

The 200-address nominal acceptance still has **0/200 sparse pickups, 0/200 sparse insertions, 0/200 dense pickups and 0/200 dense insertions** credited. This work uses development orders and selected installations. Direct transfers, a reader visit within A and a cross-rack scanner order are reported separately below. Simulator-only signals include actual grip transforms, all native contact forces, global stock poses, projected clearances and support checks. The robot commands require calibrated joint tracking, slider position and velocity, and independent effort limits. Their hardware availability is unverified. No PPO training, learned correction, sealed evaluation or physical operation occurred.

## Effect of the operator's contact clarification

The first [B/K6 replay](pairPickupXK6/cycle/stop.json) retained strict two-end retention and observed through incidental contact. All 826 shared steps, including stock positions and the pose and load trace, agree with the previous run up to its early stop. The [contact history](impact.png) and [pair analysis](impactXK6.json) identify B/J6 as the other body. Seven loaded ticks between 826 and 833 produced a peak normal vector norm of 1.227 mN and 7.603 µN s of accumulated normal impulse magnitude. The B/J6 cap moved 8.87 µm at most and recovered to within 0.013 µm at step 904. Its peak tilt was 0.0120°, its least prism margin was 141.78 µm and all 79 ticks since contact had actual upward support. The original stop hid a different issue. B/K6 had a strict two-end difference of 1.155994 mm at the first hold, referenced back to the very first lifting command.

The [functional derivative](functional.patch) keeps these strict measurements and reports the effect of motion while guided separately. During immersed pickup the held cap stays within 0.85 mm of the first hold. The free base is still checked against the actual aperture, floor, neighbors, orientation and contact sensors. At and above the opening, and on every transport and return command, both ends must satisfy 0.85 mm. At 480 Hz an unsupported loss of both contacts stops immediately. [GripInterval](../../../tasks/automatic_sorting_station/m2_retention.py) compares each pad's normal impulse with 28 mN times the unsupported duration of each 120 Hz command. Every substep below the original limit remains visible. The original terminal support rules still apply. The later opening allowance is restricted to a confirmed seat and is documented below. This is a simulation diagnostic interpretation of the operator's guidance. There is no assigned real impact tolerance. For contacts inspect the complete force history and recovery of the neighbor. Neither a successful hold nor a short approach certifies a complete sort.

In the Y K2 force-only uncut attempt, 67 mN reduced the displacement to 0.893267 mm, still above the original criterion. The additional 0.196962° follow at the same force gave 0.942425 mm. In the former case the cap moved by 0.0244 mm at most, and after emergence both ends stayed within 0.1483 mm through the first hold sample. At X K6 the corresponding distances were 0.0410 and 0.1927 mm. The subsequent 60-command holds and independent departures are in the shifted results.

### Does stronger grip solve the rotation?

[Measured force and motion](force.png) · [Per-run numbers](force.json) · [Force-weighted contact heights](loaded.py)

These 32/255 controls have the same five-neighbor inventory, open-start dwell, all width targets and the earlier rise at full load. Both prescriptions start at a 100 mN slider limit, reaching 125 mN by the thirtieth width command. The 650 mN version uses the 85 or 67 mN trim, then raises effort over lift commands 49 to 60 after measured guide unloading. The other profiles reach the indicated value by command 48. The plot uses the first lifted pose so identical early motions overlap. The table and the original gate measure the larger end displacement relative to first hold. The number in the cap column compares the first lift with first hold. Forces are means of the last twelve lift commands on the two fingers. Motion clips end at the first hold, with no credit for carrying or release.

| Case | Final command mN | Measured L/R mN | Normal Z mN | Cap displacement mm | Original two-end maximum mm |
|---|---:|---:|---:|---:|---:|
| Y A/K2 | 67 | 64.7 / 68.7 | −9.3 | 0.0161 | 0.556 |
| Y A/K2 | 85 | 87.7 / 89.6 | −10.5 | 0.0263 | 1.122 |
| Y A/K2 | 125 | 136.6 / 121.6 | −19.2 | 0.0163 | 0.948 |
| Y A/K2 | 650 late | 685.6 / 706.5 | −53.7 | 0.0500 | 2.031 |
| X B/K6 | 49 | 53.2 / 53.6 | −1.8 | 0.1594 | 1.149 |
| X B/K6 | 67 | 72.0 / 72.0 | −9.0 | 0.0740 | 0.718 |
| X B/K6 | 125 | 124.3 / 140.9 | −23.0 | 0.0237 | 1.741 |
| X B/K6 | 650 late | 713.1 / 700.5 | −50.2 | 0.0688 | 1.969 |

The late 650 mN Y A/K2 grip reduced jaw width to 10.1366 mm, compared with 10.1703 mm at 67 mN. The two mean contact heights were 42.620 and 42.619 mm. The nonzero normal loads during that measurement window were below the 42.95 mm bevel transition. The pads supplied a downward normal component and an opposing upward friction component (83.54 mN). The corresponding summed vertical components at 67 mN were −9.25 and +38.90 mN. A harder pinch can increase opposing contact loads while barely changing the net vertical reaction. Cutting X B/K6 to 49 mN also worsened free grip motion. These comparisons favor the 67 mN command on these two screened trajectories. They give no conversion to motor current on the physical gripper.

## Full-stock hold after the force and contact comparisons

The following attempts start with the original open pregrasp, 50 passive samples and all 199 vials. The original column measures both ends from takeover. The free column measures both ends from first emergence through hold. Force is the minimum of both pads over all unsupported lift and hold ticks. The last three cases exceed the original criterion during guided rotation. Their free and hold measurements qualify under the explicit functional interpretation only. No trial in the table requires a waiver of low normal force in free motion.

| Installation | Pickup | Rise mm | Original mm | Free mm | During hold mm | Weaker pad mN | Final tilt ° | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| X +5 mm | [A/K5](outcomeXK5/cycle/stop.json) | 36.032 | 0.830 | 0.269 | 0.269 | 77.36 | 2.934 | 123.28 |
| Y +5 mm | [A/K5](outcomeYK5/cycle/stop.json) | 36.031 | 0.812 | 0.163 | 0.161 | 75.17 | 2.900 | 121.40 |
| Y +5 mm | [A/K2](outcomeYK2/cycle/stop.json) | 36.031 | 0.893 | 0.180 | 0.180 | 58.63 | 3.075 | 121.56 |
| X +5 mm | [B/K6](outcomeXK6/cycle/stop.json) | 36.022 | 1.156 | 0.210 | 0.210 | 58.20 | 3.227 | 124.41 |
| Y +5 mm | [B/K6](outcomeYK6/cycle/stop.json) | 36.012 | 1.006 | 0.265 | 0.209 | 58.40 | 3.069 | 121.83 |

In the continued X B/K6 experiment, B/J6 remained supported for 315 of 315 ticks since contact, including 20 evenly spaced terminal observations. The maximum range of its ends over those 20 samples was 3.657 µm. There was no lasting displacement of practical significance in this one observed contact. This does not define a universal impact threshold or confirm safe sorting of the target after the hold.

## Resolving the last two shifted holds

[All 12 trajectories](SHIFTED.md) · [Guide reactions](column.png) · [C10 planner](column.py) · [Reusable motion](../../../tasks/automatic_sorting_station/m2_guide_exit.py)

The two original B/C10 trajectories stopped against the low-X divider around 11 to 12 mm of rise. Starting the arm after the 30th squeeze command reduced the negative geometric readings while preserving every jaw setpoint. The full history still failed. At the measured 42.493 mm grip height the cap had moved toward low X. A smooth offset in the opposite direction peaks at the sixth lift waypoint and returns to zero by the twelfth. Its amplitude is measured on each original failed lift. The new motion retains the screened guide exit and the 100, 125 and 85 mN schedule. The [reusable version](feedback.log) reproduced all original successful float32 lift commands.

| Installation | Original prism µm | Early lift prism µm | Measured correction µm | Corrected prism µm | Signed µm | Pad mN | End mm | Hold mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| X +5 mm | [−0.237](outcomeXC10/cycle/stop.json) | [−0.084](earlyXC10/cycle/stop.json) | +101.194 | [2.830](trackXC10/cycle/stop.json) | 3.047 | 77.25 | 0.812 | 0.088 |
| Y +5 mm | [−0.226](outcomeYC10/cycle/stop.json) | [−0.024](earlyYC10/cycle/stop.json) | +98.993 | [1.890](trackYC10/cycle/stop.json) | 1.988 | 78.42 | 0.428 | 0.174 |

Nine uncut holds meet the original measurements. The three exceptions are Y A/K2 and both B/K6 installations. Each still met the two-end rule after emergence. In all 12 selected trials both pads stayed above the original 28 mN limit during every measured unsupported tick. The corrected C10 cases needed motion compensation. The short 199-vial trials alone incorrectly suggested that overlap was sufficient. These data establish individual examples for six addresses with two installations. They leave repeatability and loaded returns to be measured separately.

## Optical transport and same-vial seating

[Rendered scanner and contact history](scannedSort/motion.png) · [Development order result](scannedSort/order_result.json) · [F5 return grip](finiteReader/cycle/stop.json) · [Continuous order](scannedSort/cycle/stop.json)

The first optical transport attempt stopped at [tick 3,865](readerReturn/cycle/stop.json). The opening projection had mistakenly extended a divider across the scanner workspace. At this tick, a bound enclosing the tilted vial was already separated by at least 223.93 and 111.71 mm from the actual box footprints. The [finite projection](projection.log) uses both live box transforms, the full axis swept by the maximum radius, and both rack contact filters. Only after lateral disjointness from both boxes are the extrapolated side and floor readings inapplicable. The raw signed plane value is retained in the logs. Every actual rack reaction during free scanner transport is a stop. The 1,320-tick short check took 48.09 s. All physical transforms and the multisets of pad patches matched the previous control. Floating-point normal sums differed by up to 0.23842 µN.

In the 223.76 s uncut reader trial, the actual F5 tube tilted to about 86.2° for a rendered view at 6,772 and returned under grip to 23.857 mm above the rack. Its measured tilt on return was 0.0588°. [Planning](sparse.py) used the resulting live orientation and position, with 930 CAD checks and 42.44 mm/s peak descent speed. The combination of [entry-dependent feed](feed.py) and [support-dependent release](release.py) reproduced five archived physical command sets and [465 complete control samples](check_seat_cad.log). Both IK routines run at the actual transitions in the scanner order. They pause the simulation clock during computation. Real-time feasibility on the station remains unmeasured.

The uncut repeat completed **14,432 physical ticks in 276.39 s**. The original tube stayed in the scene and passed [the same grip and stock comparisons](scannedSort/prefix.json) through the 12,296th step. The first [rendered frame](scannedSort/cycle/reader_1.png) was blurred. The [second frame](scannedSort/cycle/reader_2.png) at the same physical pose decoded A0605. Hydra reported a missing NuRec volume field for the environment background. The vial, gripper, QR and scanner housing were visible. The [host check](read_order.py) independently decoded the saved images at the authored contrast and localized the same body using the final moving-box transform. A local inventory receipt was written only after all seating checks passed.

At first immersion the X and Y deviations were −2.15 and −3.71 µm. No lateral reaction occurred on this centered descent. Grip displacement after hold peaked at 0.0706 mm. The first upward support occurred at 13,574. At 13,640 it measured 63.22 mN with 32.20 µm gap. Ten unsupported opening substeps retained both opposed pads. After vertical withdrawal all 20 observations had upward support, the minimum wall clearance was 0.12394 mm and the maximum terminal end excursion was 0.927 µm. The final base was 13.95 µm along X and −23.54 µm along Y relative to G5. This is one continuous adjacent-cell sparse demonstration at the registered 8/1 profile. It cannot certify a dense order, a nominal coverage campaign or transfer to hardware.

## Sliding under a measured lateral reaction

The larger offset is the observed [X peak](seat_offset/cycle/trace.jsonl) at tick 1,652 in the earlier biased F5 to G5 return. The [vertical trial](seat_rebound/cycle/stop.json) aligns the angle above the mouth and retains the requested 120.518 µm commanded X bias. No further X or Y correction is commanded. The aborted opening controls ended at ticks 2,328 and 2,260 in 57.36 and 57.30 s. Neither counts. The [clean transition](unloadedControl/time) took 52.16 s with both fingers unloaded under positive floor support.

The [slide and release curves](slide.png) and [integrated reaction](slide.json) show a different regime from the initial rim touch. During the final nominal 2 mm vertical feed, 99 of 188 ticks had a nonzero side reaction with a 2.648 mN peak. The force-weighted contact point was 21.74 mm inside the X-high wall. The net lateral impulse along rack X was −200.48 µN s. This is a physical passage alongside the divider, followed by a supported release. At the end of opening the angle fell to 0.00020° from 0.03970° immediately before it. The 3,012-tick uncut trial took 59.63 s with 20/20 floor samples, 10.365 µm least final side clearance and 0.166 µm terminal motion. The final X displacement was +137 µm. Stable seating did not require centering, and the data do not attribute all righting torque to the wall.

Keeping the incoming grip tilt with the same offset gave [321 loaded ticks out of 330](support_rebound_tilt/cycle/trace.jsonl) during the last part of entry and feed. At confirmed support the angle was 0.2254°, with X-high pushing back by 12.49 mN. The [quarter-second release](unload_rebound_tilt/cycle/stop.json) stopped on the fifth opening tick at −2.358 µm prism clearance, even with a round-shaft margin of +1.069 µm. The [half-second release](slowTilt/cycle/stop.json) at the same starting pose stopped on the thirteenth at −0.825 µm. Both failures occurred near the same requested jaw width of 7.018 mm. Keeping sustained side loading during release is a different problem from a glancing touch in free flight.

## Departures under the contact interpretation

All 12 fresh starts retained both ends within 0.85 mm from emergence through departure. Maximum post-hold displacement ranged from 0.208 to 0.487 mm. The [pair records](contacts.json) extend the original X B/K6 observation through 875 ticks after contact began. B/J6 had upward support on all 875, including all final 20 observations, and 0.14745 mm terminal wall margin. Its largest cap excursion was 8.87 µm. The peak reaction was 1.227 mN compared with a settled upward load of about 34.3 mN. The 14.58 ms of loaded steps delivered 7.60 µN s of normal impulse magnitude. These measured effects support the classification of this particular contact as light. The other 11 departures showed no monitored pair load.

The [pair observer](neighbor.py) distinguishes a brush by either finger from a vial-to-vial contact. It follows the affected body in its own rack coordinates. A crossing of the floor or wall, negative reported pair separation or removal from the guide remains a stop. Inspect peak force, impulse, length of contact, transient and residual motion and final support together. No measured limit for a hard impact on the physical station is available. Flag contacts for review even when the final state passes. Require a separate [20-sample outcome](impact.py) on every affected neighbor. There was no need for a finger-contact exception in the 12 selected departures.

## Natural insertion and measured relief

[Measured bias](seat_measured/cycle/stop.json) retains the observed 109.477 µm X offset and the current grip angle. Vertical insertion and opening completed in 75.22 s with 20 supported terminal samples, 27.54 µm minimum side margin and 0.201 µm terminal motion. Together with the four earlier entries and the upright 120.518 µm case this gives six individual vertical trials, all from A/F5 to A/G5. They are one address pair, with no scan and no dense inventory.

The larger offset combined with the actual inclination previously crossed the prism on opening. The [arm-only relief](../../../tasks/automatic_sorting_station/m2_guided_return.py) uses the measured excursion and direction of the wall reaction to shift inward by 33.054 µm over the first 25 feed commands. At support the X-high reaction fell to zero, tilt fell from 0.2254° to 0.0855° and the prism margin increased to 33.657 µm. This is active correction. It needs a comparable contact observation on a real system. The first diagnostic reached the unload but timed out at shutdown. The [short repeat](reliefTransition/time) finished through step 2,264 in 51.69 s. The [continuous run](seat_relief/cycle/stop.json) completed 3,016 ticks in 62.17 s with 20/20 floor reactions, 56.120 µm final clearance and zero resolved terminal excursion. The failed vertical releases remain recorded.

## Cross-rack scan and weight transfer

[Scanner motion](crossHandoff/motion.png) · [Release curves](crossHandoff/release.png) · [Original stop](crossSort/cycle/stop.json) · [Comparison](crossHandoff/prefix.json) · [Verified body and read](crossHandoff/order_result.json)

The nominal one-vial order keeps A/F5's Rack_A_R06_C05 in continuous contact, reads A0605 at tick 6,772 and transfers to B/F6. The cross-rack return uses 2,870 aperture and loaded configurations and the current B frame. The actual inclination after the reader was 0.0588°. At alignment the full-depth projection cleared by 0.14442 mm. The first support occurred at 17,455, reaching 61.781 mN before release at 17,516. There was no divider load.

The prior rule stopped at tick 17,545 when the floor read zero and the pads read 9.575 and 27.507 mN. The [opening observer](release.patch) allows such a reading only on a commanded opening after positive measured support with the tube still in the original seated height and wall envelope. It keeps every raw weak tick. Before withdrawal the floor must again carry load. All 20 terminal samples and the original motion and clearance checks remain mandatory. This rule never permits a lost grip in flight.

The [short release control](handoffControl/time) took 48.37 s. The repeat matched all 17,545 preceding physical poses. Of the 15 opening ticks without floor load, 14 had adequate opposing loads. The remaining event lasted 2.083 ms at a 21.787 µm foot gap. On 17,546 the floor reaction was 45.985 mN. After withdrawal all 20 samples were supported, with 119.486 µm minimum wall margin and 0.085 µm end motion. The uncut run took 332.70 s for 18,308 ticks at 8/1. This is a functional sparse result with a recorded strict release flag. The QR was read from the second rendered frame. The missing NuRec background field warning applies to this render too.

## Nominal corner pickup

A/A1 crossed the reconstructed X-low prism at step 1,830 by 0.296 µm in the [uncut replay](nominalAA1Hold/cycle/stop.json). The measured cap moved outward by 100.035 µm during lift. Compensating by translation moved the foot outward in the local comparison. [Turning about the grasp instead](pivot.py) gave a positive 5.606 µm margin at that step on the full 199-vial fixture. The minimum was only 0.200 µm. The [wrist trial](wristFullAA1/cycle/stop.json) completed 2,900 steps in 264.85 s with a 36.045 mm rise, 0.678 mm maximum drift and at least 81.5 mN opposing reaction. The base cleared the divider but a taller outer shell still exerted 0.263 mN at hold. Check separation on departure independently.

[Comparison of both A1 corners](corner_contact.png) · [Selected readings](corner_contact.json) · [Controller and CAD check](preload.py)

In B/A1 the unmodified full approach stopped at 1,274 with −0.774 µm post-step foot clearance and a +4.946 µm pre-step solver report. The 199-body control using the last 128 descent ticks instead of all 1,132 open ticks gave +5.679 µm minimum. The shortened descent changed contact history. In the matched shorter comparison, a smooth vertical lead from command 8 increased this to +9.459 µm. The command follows the original first lift segment for 125.75 µm over the remaining closing stroke. By closing command 20 it requests 17 µm of lift. Both sliders keep the original 60 to 125 mN effort ramp.

With the full approach restored, at 1,274 the foot now cleared by 15.614 µm. Pad forces were only 0.79 and 0.00 mN during a 33.03 mN floor reaction. They recovered to 109.23 and 97.92 mN one tick later. First loss of floor support occurred at 1,289. This is a supported transient during closure, separate from the B/F6 opening allowance. There was no neighboring vial force at either original corner stop.

The [uncut B/A1 pickup](risingFullBA1/cycle/stop.json) completed 2,900 steps in 258.28 s. Rise was 36.034 mm, peak two-end displacement 0.551 mm, motion after emergence 0.070 mm and minimum opposing load under unsupported carry 98.57 mN. Both pads first touched at 1,230. Even with 1.667 µm minimum reported wall separation, the minimum post-step reconstructed prism clearance was only +0.039 µm. This is an observed pickup, with little numerical margin. Neither A1 hold establishes loaded return or repeated performance.

### Outer frame above the guide

The [frame analysis](shell.py) uses the actual transformed handling-collision meshes. Outer walls extend 18 mm above the interior divider. For the two low sides of A1 their inner faces are 6.5475 mm from center. A single wall test limited to the below-mouth shaft missed the upper part of the vial. [Per-part distances](envelope.log) clip the commanded fixture's 32-sided shaft and the authored convex outlines of cap, neck and foot to this upper band. The outline check is independent of the cooked solver reports. It is a conservative support-plane comparison and does not measure deformation.

In the 32/32 three-neighbor control, the first negative signed reading (−0.442 µm) was at 1,011 and 9.229 mm above the mouth. The below-mouth shaft still cleared by 21.923 µm. The cap envelope at this tick crossed the lower Y side by 0.891 µm. The 8/1 diagnostic had instead stopped at tick 660 on the high-Y side of the lower guide. The reduced trials did not establish a departure. Both 32/255 pregrasp-to-hold runs kept positive clearance to the high frame. Minimum upper-band shaft, cap and foot clearances in µm were 6.705, 2.943 and 6.737 at A/A1 and 6.080, 1.678 and 6.890 at B/A1. A/A1's final measured shaft margin was 7.181 µm. Both final bases still lie within the height range of the outer frame.

## First full-inventory optical return

The original [199-body trial](denseCrossSort/command) matched all 1,140 pickup poses, read A0605 from the second frame at step 6,772 and returned to the source hover at 12,296. The [independent image check](denseCrossSort/read_review.log) and [motion comparison](denseCrossSort/grip_check.json) cover only that part of the order. The weaker finger carried at least 1.183 N at the sampled commands and the maximum end motion from first hold was 0.0751 mm on this round trip. The live return to B/F6 cleared 2,870 CAD configurations. The guard ended simulation during return at step 13,744. The [process observer](denseCrossSort/process.json) confirmed SIGTERM after 2,201.17 s, following earlier loss of the parent shell. No final receipt or placement credit applies. The full pair sensors and 32/255 solve took about 0.16 s per tick in this run. The subsequent [labelled order](../nominal_orders_20261213/README.md) has a separate startup and an uncut watchdog based on measured full-stock throughput.

## Departure force and grip angle at B/A1

[Comparison curves](departure_load.png) · [Displacements at equal lift](departure_load.json) · [Full-stock comparison](risingCarryBA1/prefix.json)

The three local 32/32 trials with three neighbors reproduced the same 1,768 vial poses through hold. The 125 mN continuation stopped after 104 more physical ticks. The 250 mN smooth ramp stopped after 92, at 0.926 mm foot motion but only 26.1 µm cap motion. Both pads carried at least 249 mN at this latter stop. The lever arm between the cap and the base magnifies a small rotation. Increasing effort did not prevent this rotation.

| Departure effort | Foot motion at command 23 | Peak through stop | Elapsed s | Outcome |
|---|---:|---:|---:|---|
| [125 mN](risingShortExit/cycle/stop.json) | 0.654 mm | 0.918 mm | 52.36 | Stopped at 1,872 |
| [250 mN](firmShortExit/cycle/stop.json) | 0.926 mm | 0.926 mm | 50.02 | Stopped at 1,860 |
| [85 mN](trimShortExit/cycle/stop.json) | 0.169 mm | 0.304 mm | 51.45 | Reached 1,912 |

Each commanded departure used the same 12-command smooth force transition and the first 36 motion commands, including the complete 12.545 mm vertical rise. The 85 mN case reached 19.97 mm above the divider, beyond the top of the handling frame. The minimum sampled pad reaction was 77.83 mN. The full-stock 32/255 repeat matched the reference through step 2,900. At this point the foot was at Y −0.454 mm, with no measured outer-wall load. The corresponding open-start trial still had a 0.228 mN reaction at Y +0.532 mm. In both, decreasing effort rotated the base inward. On the full run the base moved 0.871 mm in the measured jaw frame by step 2,956 with 30.37 µm cap motion. That [attempt](risingCarryBA1/cycle/stop.json) remains rejected. All immersed native shaft samples stayed positive. The [105 mN local check](balancedShortExit/cycle/stop.json) subsequently reached 1,912 with a maximum 0.651 mm excursion in 50.14 s.

The [105 mN full-stock move](balancedCarryBA1/cycle/stop.json) cleared the first rise. At ticks 3,119 to 3,122 the pads dropped below 28 mN across a command boundary. The measured impulses were sufficient and the controller continued. The vial then slipped 0.376 mm down the fingers, its cap moved 0.386 mm and its foot excursion reached 0.876 mm at 3,164. No neighbor force was recorded. This is a real retention problem for the simulated grip even after allowing the weak transient. The [follow-up control](compactBA1/cycle/stop.json) omitted 56 stationary open ticks in addition to the approach and retained the full 0.5 s hold. It completed in 56.26 s with 0.682 mm peak two-end motion. The [66-command timed attempt](balancedLateral/time) was inconclusive at 1,967 ticks.

[Measured slip](slip.png) shows axial motion at the cap in the original hold frame. At 0.105 N the first two swings moved the base while the cap stayed within about 0.02 mm axially. At 3,119 to 3,122 the weaker pad fell to 6.44 mN. The slider width abruptly went from 10.210 to 10.086 mm. Axial slip reached 0.383 mm before the 0.85 mm end limit stopped movement. This distinction matters when evaluating incidental contacts.

## A/A10 turn at 6.3 mm rise

The [precision review](HULL.md) identified a single ambiguous native shaft contact. With the original 150 mN drive and 199 vials, [every pose and pad sum](sideAA10Hold/prefix.json) through 1,747 repeated. After the ambiguous reading on 1,746 the measured gap became +0.044 µm, then +0.666 µm. [Continuing the motion](sideAA10Hold/cycle/stop.json) exposed a second crossing at 1,836. The force at the low-X wall was 1.081 mN, with +1.485 µm separation in the prior pose. The submitted prism still had +39.33 µm clearance but the native solid was at −1.092 µm. Both [sensitivity probes](sideAA10Hold/precision.log) stayed negative. No credit is assigned for this trial.

### Local slider feedback and effort restoration

[Matched contact curves](response.png) · [Numerical comparison](response.json) · [Tracking and held motion](turn_motion.log) · [Elevated frame audit](native_shell.log)

The A/A10 8/1 local control reproduces an X-low stop at 1,754. At 1,744 the dense control had a commanded base movement of −5.2 µm in X, a +10.3 µm change in tracking error and a remaining −162.0 µm including movement of the fingers relative to the flange. A 150.44 µm nominal correction about the grasp point during the pivot passed 577 CAD and 584 loaded checks. Its observed effect faded as the grip moved. The slider alternative keeps the original path, 150 mN mean drive limit and measured slider mass. After 1,696, it uses joint positions and velocities to vary the two effort limits in opposite directions with a 0.1 s settling reference. This assumes independent drives and access to both encoders. The actual mean joint position in this test agreed with reconstruction from the finger frames within 0.041 µm. The checks use the simulator's contact data. The control does not use that ground truth to move a vial.

| A/A10 local turn | Minimum native clearance during observation, µm | Last physical step | Wall s | Result |
|---|---:|---:|---:|---|
| [Original grip](turnControlAA10/cycle/stop.json) | −1.658 | 1,754 | 38.80 | Stop |
| [Counterrotation](turnLocalAA10/cycle/stop.json) | −0.209 | 1,769 | 38.41 | Stop |
| [Differential slider feedback](centerLocalAA10/cycle/stop.json) | +2.191 | 1,876 | 39.99 | Early turn only |

The three approaches match through all 1,696 pre-turn poses. At 1,754, the feedback variant has +6.622 µm clearance and both pads above 157 mN. The minimum observed opposing reaction from 1,697 is 133.28 mN. The geometric and physical checks here apply to the start of the turn only. The separate native outer-frame reconstruction retained positive margins in the two successful A1 199-body pickup histories.

For B/A1, both 32/32 local controls used the same three neighbors and matched all 1,824 poses through the end of the vertical rise. The restored program increased both slider limits over the first 12 horizontal commands. The horizontal part ends after 28 commands in this test. The earlier 66-command timeout remains inconclusive. Each full attempt uses all 112 horizontal commands.

| B/A1 local treatment | Minimum opposed mN, 480 Hz | Peak foot mm | Peak cap mm | Wall s |
|---|---:|---:|---:|---:|
| [Hold 105 mN](compactBalance/cycle/stop.json) | 3.815 | 0.754 | 0.362 | 53.34 |
| [Restore 125 mN](compactRestore/cycle/stop.json) | 74.041 | 0.539 | 0.015 | 50.62 |

Neither trial contacted a neighbor. The stronger restored case no longer has the two low force ticks at 1,912 and 1,913, although the slider midpoint still moved to −1.594 mm. The joint limits are 0 to +35 mm and −35 to 0 mm. With a 7 mm target width the independent commands are ±3.5 mm. At 10.21 mm actual width and 1.59 mm midpoint offset, the closer finger is only about 0.015 mm away from its commanded position. That is distinct from the physical travel limit.

The [slider comparison](slider_initial.json) also locates the weak event in the contact patch. In the 105 mN case the nearest slider's estimated position error reached 2.19 µm at the same command as the force minimum. The normal-weighted heights on the two pads reached 43.01 and 42.99 mm, near the upper bevel that begins at 42.95 mm. The gap narrowed by 0.105 mm in two commands. In the restored run the corresponding heights were 42.60 and 42.71 mm and the gap narrowed by only 0.0014 mm. These are simulated observations. The position error in those archives is reconstructed from the actual moving jaw frame and width. New measurements include the slider encoders independently.

### Retention through the corner departure and approach to the receiving cell

The [199-vial B/A1 departure](restoreCarryBA1/cycle/stop.json) repeated [all 2,900 pickup poses](restoreCarryBA1/prefix.json) and completed the full 140 commands, including a 12.545 mm rise and one pitch toward the reader. The minimum clearance from the floor was 6.780 µm and the peak drift relative to first hold was 0.551 mm in pickup and 0.602 mm in departure. No neighbor reaction occurred. Reinstating the 125 mN effort from the start of horizontal travel raised the weakest sampled normal from 6.44 to 71.98 mN during the first 550 ms. The [axial cap motion](restored.png) changed from 0.383 to 0.020 mm. The [encoder and patch report](restoreCarryBA1/slider.json) puts both load centers below the start of the bevel. The isolated [watchdog](restoreCarryBA1/process.json) finished in 316.78 s with code zero. Its parent timer had gone away and an independent simulator exit code is unavailable. The physical record ends before scanning.

The slider midpoint still traveled from −1.596 to +0.678 mm. This common motion can leave a vial steady between the fingers and still prevent a safe open. With the [measured grip](restoreCarryBA1/yaw.json) above the original vacant B/F6 cell, 12 of the 5° yaw samples permitted all four aperture checks at 2 mm over the floor. None did at the 17 µm seat. A [separate geometric prediction](restoreCarryBA1/ordered_yaw.json) used the original in-hand grip with the planned B/A1-to-A/A1 order and 198 authored obstacles. The raised rail limited access. No body was changed in a simulated grip.

The geometric planner normally includes a 120 µm reserve on the fingers. At the midpoint of the four measured faces, (−0.25, −0.25) mm relative to the A/A1 lattice point, the [finer screen](restoreCarryBA1/corner_yaw.json) found a held aperture at 43.5–45.5° from the carried orientation. The fixed 10.75 mm open position still failed the planning reserve. [Exact surface queries](restoreCarryBA1/surface_yaw.json) predicted no hit at full opening at sampled 44, 44.5, 45 or 45.5° with a centered grip. Reopening symmetrically from the observed offset still predicted an actual hit. These are isolated configurations, with no test yet of the complete sweep, released body clearance, pad reaction, stable seating or withdrawal. They justify centering trials and preserving the distinction between reserve warnings and physical contact.

### Full approach through the A10 wrist turn

In [A/A10](centerFullAA10/cycle/stop.json) all [1,696 poses before intervention](centerFullAA10/pre_turn.json) matched the earlier 199-vial trial. Differential feedback from the slider encoders preserved a 150 mN mean ceiling. The baseline had stopped at 1,836 with a resolved negative native gap. The controlled pickup completed 2,900 ticks in 272.44 s, with +4.617 µm floor gap, +2.388 µm immersed native shaft gap and +5.038 µm against the upper rail. Both pads loaded on 1,230. The weaker pad reached a minimum of 90.88 mN. Rise was 36.039 mm and final tilt 0.502°. The strict peak was 0.670 mm, falling to 0.015 mm once clear. All 60 holds completed. No neighbor reaction was measured. This confirms pickup only.

Under a separate shortened 32/32 local approach, [unmodified departure](shortRiseAA10/cycle/stop.json) gave 0.995 mm base motion and only 21.26 µm cap motion at command 24. [Blending to 105 mN before restoring 150 mN](restoreRiseAA10/cycle/stop.json) reduced the drift to about 0.105 mm at the same point. The base then reached 0.855 mm at command 39. Both are recorded as failed departures. No result from 32/32 is credited as full inventory.

The [B/A10 control](nominalBA10Hold/cycle/stop.json) at 100 mN stopped on 1,826 with −2.429 µm native gap. Both pads were loaded at 111 and 93 mN. The outer launcher closed earlier, and the isolated timer recorded simulator exit zero after 165.41 s. The following three-neighbor controls preserve the original lead. They use the 8/1 profile.

| B/A10 limit | Center after 1,696 | Result | Wall s |
|---|---|---|---:|
| [100 mN](baseTurnBA10/cycle/stop.json) | No | Side crossing at 1,820 | 41.43 |
| [100 mN](centerTurnBA10/cycle/stop.json) | Yes | Side crossing at 1,957 | 43.99 |
| [150 mN](strongTurnBA10/cycle/stop.json) | Yes | Side crossing at 1,669 before feedback | 39.95 |
| [100 to 150 mN from turn](loadedTurnBA10/cycle/stop.json) | Yes | Cleared through 2,300, native minimum +0.592 µm | 51.70 |

The [full-stock staged turn](loadedFullBA10/cycle/stop.json) matched 1,696 initial poses of the failed 199-vial control, then increased the ceiling over the next 12 commands. At 1,826 its native gap was +7.987 µm. Minimum floor, immersed shaft and elevated rail gaps were +5.278, +2.349 and +5.854 µm. Both pads loaded at 1,230. From lift the weaker pad stayed at or above 37.82 mN. The 35.910 mm rise and 60 holds took 270.95 s, with 0.666 mm peak drift, 0.014 mm after emergence, 0.557° terminal tilt and no neighbor reaction. The full and reduced trials use different inventories and solver settings. The full comparison tests the combined intervention. No independent full-stock effect is attributed to either centering or higher effort alone.

### From planning reserve to actual contact

The turning hypothesis has been refined since the yaw-only screen above. The [original open withdrawal](restoreCarryBA1/elevated_pivot.log) met the high side of the lid at check 584. The [new order prediction](restoreCarryBA1/turn_feed.log) first enters upright, turns 45° about the foot at 6.3 mm above the floor and descends another 4.3 mm. After the final feed the open fingers withdraw vertically to 6.3 mm, undo the turn and ascend. That check used a centered predicted grip with all 198 other vials. The loaded return and exit passed 3,534 geometric checks, followed by 55 feed and 272 withdrawal commands. The only warning consumed part of the 0.12 mm finger reserve at A/B1 cap Lip_10. Its actual surfaces still cleared. The [opt-in planner](../../../tasks/automatic_sorting_station/m2_pick.py) records those pairs without permitting an intersection or changing ordinary self, arm, payload or lid checks. No contact force is inferred from these geometric queries. The centered release and the entire sweep remain unverified in physics.

On a separate 32/16 three-neighbor reduction the [centered pair](center16Ramp/cycle/stop.json) had −0.097 mm common motion 100 ms after the start of lateral translation against −0.944 mm on the [restored effort control](base16Rise/cycle/stop.json). Weakest reaction at this point was 125.18 mN and foot motion 0.090 mm. This shortened control completed in 50.37 s. The extended controls timed out before the later weak-contact interval. The prediction above must be recomputed from any new live grip.

### Departure from the A/A10 hold

The [85 mN reduced control](flight16AA10/cycle/stop.json) reversed the direction of rotation, with 0.904 mm foot motion and 0.183 mm cap motion by command 16 in 49.58 s. The original 150 mN pushed the foot in the opposite direction by command 24. A [100 mN flight limit](balance16AA10/cycle/stop.json) ramped over 12 commands after the 150 mN hold reached all 40 departure commands in 53.51 s. Peak base movement was 0.402 mm. Peak cap movement was 0.026 mm. The lower normal load remained above 54.17 mN. The 32/16 and 32/32 local runs matched all 1,768 poses through the end of hold, but they are still separate solver conditions.

### Measured grip and receiving clearance

The [completed B/A1 lateral control](center16Lateral/cycle/stop.json) matched all 1,824 pre-feedback poses on the 32/16 reduction. At tick 1,916 the center of the sliders was −0.058 mm instead of −1.593 mm. The weakest pad was 123.06 and 124.03 mN at 1,912 and 1,913. The entire prefix completed in 50.40 s. This is independent of the two shorter, timed-out attempts.

The [three-aperture prediction](restoreCarryBA1/turn_three_widths.log) made 4,844 loaded and withdrawal checks at B/A1 to A/A1 with a centered grip. The [original measured aperture](restoreCarryBA1/actual_fit.log) still predicts a collision at withdrawal pose 570 against the X-low rail. The [measured A/A10 grip](balanceFullAA10/actual_fit.log) reached 4,850 checks in the corresponding B/A10 return, followed by 55 feed and 273 withdrawal commands. It used part of the 120 µm reserve on B/A9, with no predicted intersection. Both return checks use a separate predeclared order with the destination vacant. They are kinematic checks only.

### Interpreting contact after pickup

For this development controller an incidental touch initiates a pair review. The raw [force, contact point and recovery record](impact.py) measures the normal impulse and the maximum and final excursion of each affected body relative to its own moving box. An upward reaction is measured independently of the geometric gap. The [inventory receipt](read_order.py) requires the original transferred body in the intended destination, every other body in its own slot and a 20-sample terminal check on each touched vial. Keep the measured magnitude and the recovery together for review. No general impact limit for the hardware has been established.

The [normal impulse test](../../../tasks/automatic_sorting_station/m2_retention.py) preserves 28 mN on each unsupported pad over a control interval. A momentary loss of load during opening can only be observed after actual floor reaction in the seating band. The [opening observer](release.patch) preserves weak samples and records a temporary departure from the original band. It requires renewed seating before withdrawal. These observations are available in simulation. The planned robot commands are grip limits, arm joint targets and jaw widths. The planner's body transforms, divider and pad reactions, surface clearances and terminal identities need corresponding sensing or estimation before deployment.

## Using the shifted pickups for return to B/F6

[Distance by yaw](carryYB1/finger_distances.json) · [Position comparison](carryYB1/bias_fit.json) · [Biased trajectory](carryYB1/diagonal_fit.log) · [K3 preflight](carryYK3/reconstructed_feed.log) · [Reconstructed encoders](pitch_slider_check.log)

The earlier Y +5 mm A/K3 and A/B1 pitch records include measured width and transforms in both the finger and flange frames. Their older transport format omits the two slider coordinates. Reconstructing the common position from those two relative frames agreed with direct encoder logging within 0.068 µm per slider over 560 controls on four corner departures. This is a numerical cross-check for the host prediction. Each new live attempt uses the two measured sliders. No predicted tube pose is used for physics.

| Original Y +5 mm departure | Observed tilt | Return checks | Extra reconstructed aperture checks | Final 2 mm feed | Open withdrawal |
|---|---:|---:|---:|---:|---:|
| A/K3 to B/F6 | 2.968° | 3,150 | 1,388 | 55 | 68 |
| A/B1 to B/F6 with offset | 0.615° | 3,400 | 1,513 | 55 | 72 |

For A/B1 the predicted aperture was clear at 2 mm above the floor. At a 17 µm seat the measured grip overlapped B/F7 Lip_15 by 2.769 µm and the 10.75 mm opening overlapped B/G6 Lip_10 by 76.353 µm. Of 72 yaw samples 38 were reachable there. Even the best open orientation (−90°) had 76.308 µm predicted overlap. The two blocking caps lie in perpendicular directions. [A geometric search](receiver_bias.py) balanced the outer finger and round shaft clearances along the opposite diagonal. The robot goal shifted by −117.719 µm on each rack axis. Predicted minimum hand clearance was 29.77 µm and shaft clearance 29.78 µm. Both neighbors still use the planning reserve. These values test the fit of the specific grip and opening in CAD. They are neither a measured physical tolerance nor proof of insertion.

The [order builder](pitch_return.py) retains the original loaded departure, then discards the projected feed. The simulation remeasures the actual body after the dwell, at entry and before release. Each direct order uses the original calibration vacancy with 198 other tubes. Some calibration labels are duplicates, so only the body identity is verifiable on this route. There is no optical claim.

### K3 rotation in long travel

[Long and reduced trajectories](yk3_window.png) · [Control data](yk3_window.json) · [Full first stop](yk3Direct/cycle/stop.json) · [Joint comparison](yawWindow.log)

The 199-body Y +5 mm order crossed the 0.85 mm end-motion guard in free transport at 4,220 (436.67 s). At this instant the pads supplied 88.08 and 83.29 mN without neighbor load. The cap displacement was 0.01545 mm while the foot moved 0.85685 mm. Relative tilt changed by 1.143°. The grip pivots around the cap. The high motion was built from eight IK intervals with a common ease-in and ease-out. The norm of commanded joint acceleration reached 1.845 and 2.170 rad/s² at 3,744 and 4,144. The largest change in foot position per command followed the former. Cubic interpolation reduces the peak commanded acceleration norm to 0.0641 rad/s² with the same duration and endpoint but changes intermediate flange positions by up to 0.333 mm.

The [reduction](flight_window.py) uses a new complete grip in a 32/16 contact neighborhood. The six trials reproduced all 1,140 poses from this local grip. After 28 upward commands they accelerate above the source into a short window of relative flange movement around the earlier high-path transition. This changes the initial conditions and cannot attribute the entire long-travel swing to acceleration. It tests the effect of restoring effort on a real angled grip. Only the departure limit and interpolation differ in the following controls.

| Effort after 12 commands | Linear peak foot motion | Cubic peak foot motion | Wall seconds, linear and cubic |
|---|---:|---:|---:|
| 85 mN | 0.289 mm | 0.294 mm | 44.71 / 44.57 |
| 125 mN | 0.235 mm | 0.270 mm | 46.00 / 46.16 |
| 300 mN | 0.912 mm, stopped | 0.912 mm, stopped | 46.43 / 47.72 |

Both 300 mN cases stopped at 1,200 with 314.58 and 316.63 mN pad normals. The rise was still vertical and identical. This is a repeated failure before the interpolation changes, with no evidence of a difference between interpolators at that effort. The 125 mN cases improved on the 85 mN peak in this window. The low peaks do not establish long distance retention.

### Inclined support at the corner

[Measured A/A10 to B/A10 arrival](aa10RailDirect/arrival.png) · [Exit rail](elevated_contact.png) · [Receiver rail](aa10RailDirect/receiving.log) · [Foot comparison](foot_observation.png) · [Numerical reconstruction](foot_observation.json)

The labelled 199-vial transfer reached the B/A10 guide after a 0.268° measured alignment with 196.70 µm of projected shaft clearance. The minimum pad during loaded travel was 91.36 mN. The outer rail retained at least 25.94 µm of cap clearance in the receiving contour audit. No measured neighbor reaction occurred. The loaded transfer stopped before opening at 9,084 (909.32 s). The real foot was supported over the previous 60 ticks. Its tilted center remained too high for the original seat check.

The same decision was reproduced by A/F6 using a fresh 6 N pickup and the observed inclination as a wrist goal. The [provisional handoff](af6EdgeDwell/prefix.json) matched all 2,104 baseline poses (54.42 s). The first [physical opening](af6FootOpening/cycle/stop.json) stopped at 2,166 (56.16 s). No credit was given. At 2,166 the 576-point foot crossed by 2.026 µm, but [the original PhysX cooking result](../contact_origin_20261212.SPJN9G/cooked.sbS0hV/shapes.json) still cleared by 16.024 µm at exactly the same pose. The reported separation +16.897 µm agrees with the preceding +16.902 µm hull clearance. The [reconstruction](foot_fit.py) checks the source mesh hash and exact local transform and independently reproduces the outline distance on all feed, dwell and opening samples. The 16-vertex contact hull and the original foot give different support envelopes as the tilted object rolls. No shape, timestep or material changed. The sign of the outline is preserved even when the solver reports support.

### Improving the actual bottom clearance before opening

[Matched failed and corrected opening](level_opening.png) · [Gaps](level_opening.json) · [Original entry](af6LevelSupport/entry.json) · [Replay to support](af6LevelOpen/support.json) · [Corrected A/F6 trace](af6LevelOpen/cycle/trace.jsonl)

The [feed correction](../../../tasks/automatic_sorting_station/m2_guided_return.py) uses the measured axis, actual in-hand transform and lowest point. Over the initial 25 commands of the last 2 mm the arm turns the occupied shaft about its mid-height in XY. It keeps the vertical reference at the actual foot and compensates for the rise of the bottom outline as the tube rights itself. Every revised goal and the empty-hand path are rechecked. The passive phase, extraction, actual 0.548° inclination at 2 mm, full 6 N slider ceiling and first 1,780 poses match the earlier control. The original strict seating criterion takes over before opening. This is active final alignment in a local control, separate from the earlier passive wall-slide result.

At 2,024 the foot cleared by 32.428 µm and its center by 36.599 µm, with 104.94 mN upward reaction and 0.0516° tilt (51.26 s). The new opening repeated those 2,024 poses and reached 2,216 (52.54 s). Throughout opening and dwell the minimum outline clearance was +7.432 µm, improved from −2.026 µm. Both pads reached zero force, with 34.33 mN upward load, +16.986 µm foot gap and 0.00024° tilt after dwell. This short control ends before withdrawal and gives no terminal placement credit.

The [B/A10 preflight](aa10Pivot.log) identified an XHigh rail interference during opening when using the same pivot. A [cap pivot](aa10Cap.log) kept the hand between the rails, clearing all 55 feed and 271 withdrawal commands. Vertical motion continues to reference the measured bottom. These are specific geometric comparisons. The initial rejected A10 path is in [the uncorrected lever calculation](aa10Leveled.log).

The second [199-body K3 crossing](yk3LoadedDirect/cycle/stop.json) with the same motion and an increase from 85 to 125 mN over 12 departure commands matched all 1,140 pickup poses. It took 443.68 s. Foot excursion at 4,220 improved to 0.681 mm but it stopped at 4,352 with 0.86446 mm at the base, 0.01775 mm at the cap. The drift was mostly rotation about the closing axis, with a 1.156° component in the fingers. Both fingers remained loaded and there was no contact with another vial. The functional treatment of incidental contact and short force fluctuations cannot resolve this sustained angular error.

The [cap-pivot control](cap_opening.png) used a fresh A/F6 approach at the observed B/A10 entry inclination. Its actual 0.3864° entry became 0.0213° before opening, with a 35.117 µm outline gap and 95.19 mN support (51.83 s). The [opening](af6CapOpen/cycle/stop.json) repeated all 2,024 previous poses. Over the next 192 physics steps the gap remained at least +11.712 µm and upward support was continuous. At 2,216 the fingers had unloaded, the floor carried 34.34 mN and tilt was 0.00019° (53.96 s). This test stops before withdrawal and has no corner or placement credit.

### K3 above the source

[Matched rotation curves](k3_roll.png) · [Common endpoint](k3_roll.json) · [Robot goals](turn_window.py) · [Contact reduction](turn_compare.py)

Use the same 32/16 pickup, local stock and 28 upward commands. A turn at half of the original 2.794° correction runs over 72 commands around the observed pinch. Intersect the four traces after 54 commands at 1,468. Positive roll denotes rotation in the fingers opposing the righting motion. The gravity arm uses the real mass center and the line through the two centers of normal pressure.

| Motion | Roll in fingers ° | Gravity arm mm | Inclination ° | Last step | Wall s |
|---|---:|---:|---:|---:|---:|
| [Stationary](k3Fixed/cycle/stop.json) | −0.134 | 0.328 | 2.236 | 1,540 | 56.89 |
| [Lateral only](k3Slide/cycle/stop.json) | −0.143 | 0.345 | 2.227 | 1,468 | 48.96 |
| [Turn only](k3Rotate/cycle/stop.json) | 0.355 | 0.096 | 1.585 | 1,540 | 47.41 |
| [Both](k3Both/cycle/stop.json) | 0.368 | 0.119 | 1.598 | 1,468 | 46.93 |

Turning the occupied gripper changed the roll at this instant by 0.489° without translation and 0.510° with translation. The change from adding lateral motion at fixed turn was at most 0.013°. This points to partial angular transmission from the fingers during the change of inclination. There is no corresponding loss of both contacts. The accelerated window does not give the long-duration drift or a dense order result.

### A/B1 to B/F6 on Y +5 mm

[Arrival and retention](yb1Direct/arrival.png) · [First 1,520 matched ticks](yb1Direct/flight_start.json) · [Release comparison](yb1_opening.png) · [Contact and outline distances](yb1_opening.json) · [Physical stop](yb1Direct/cycle/stop.json)

The calibration order retained all 199 bodies with B/F6 vacant. There was no reader visit. All recorded positions, orientations and finger forces through 1,520 matched the earlier uncut [A/B1 departure](carryYB1/cycle/stop.json). At 6,840 the observed axis was 0.2640° from vertical, the foot offset was (−1.38, +38.21) µm and the projected clearance was +67.13 µm. Across departure, crossing, descent and loaded support the two-end peak was 0.348 mm. The weaker finger carried at least 74.34 mN.

At 7,632 the gap was 1.993 mm and the actual inclination 0.222°. The full stock cleared the measured feed and opening prediction, with two reserve warnings. On 7,888 the original loaded seat check succeeded after 60 consecutive positive upward reactions. The foot gap was 27.77 µm, with a 40.40 µm center height. All 109 subsequent opening ticks retained support. After both fingers unloaded, the vial rolled through upright to 0.2442° of tilt and stopped at 7,997 in 862.17 s. The current foot center was 18.23 µm above the plane. The 576-point outline was −1.502 µm and the actual cooked envelope +17.332 µm above it. At that tick there was no pad, side or neighbor load. Upward reaction was 34.30 mN. This is a contact-model discrepancy during settling with a failed original outline check. There is no withdrawal or final placement credit.

The [level correction screen](yb1Direct/leveled.log) replays all 199 poses at 7,632. Rotating around the cap in XY preserves the loaded grip position. All 55 new feed and 72 exit commands cleared. B/F7 Lip_15 and B/G6 Lip_10 consumed the same planning reserve.

## What limits rotation on the K edge

[Righting and tilt](k3_motion.png) · [Constant load controls](k3_righting.png) · [Pair response](axisTouch/brush.png) · [Rib and valley clearance](k3Valley.log)

The five-neighbor 32/16 diagnostic kept the actual K3 pickup, lift and 0.5 s hold, then rose 12.545 mm into free space. A 39-command wrist correction from 2.214° plus 15 stationary commands made it possible to reproduce the airborne roll in under 60 s. This isolates the turn. The original 199-body load history and long traverse cannot be inferred from it.

| Correction | Slider limit mN | First rejected step | End excursion mm | Minimum tilt ° | Wall s |
|---|---:|---:|---:|---:|---:|
| [Measured grip](k3CapRoll/cycle/stop.json) | 85 | 1424 | 0.862 | 0.980 | 49.60 |
| [Center of percussion](k3Inertia/cycle/stop.json) | 85 | 1412 | 0.871 | 1.208 | 45.72 |
| [Measured grip](k3Roll67/cycle/stop.json) | 67 | 1404 | 0.859 | 1.185 | 43.69 |
| [Measured grip](k3Roll125/cycle/stop.json) | 125 | 1384 | 0.878 | 1.581 | 45.67 |
| [Delayed ramp](k3Timed/cycle/stop.json) | 85 to 67 | 1420 | 0.862 | 1.068 | 44.79 |
| [Stationary flange origin](k3Wrist/cycle/stop.json) | 85 | 1464 | 0.877 | 0.639 | 49.56 |

The minimum angle in the final row was temporary. The limit was reached after the arm stopped turning, with both pads still loaded. The control using a different pivot did not reduce the rebound enough to sustain alignment. This also explains why stronger grip on departure can delay the failure of the actual 199-vial crossing without eliminating it.

The [16° centered-rib prediction](centeredK3/side.checks) gave simultaneous contact at 42.950 mm. Both pads started at 357. Through 612 the minimum foot gap was +6.525 µm and the final reactions were 138.37 and 141.34 mN. The [32/64 test through first hold](k3CenterLift/cycle/stop.json) nevertheless reached 1.421 mm free-end motion at 824 relative to 904. The measured pressure center was still 0.292 mm off-axis at 612 and 0.382 mm at 900. The earlier straight grip had offsets of 0.405 and 0.371 mm respectively. A centered geometric first contact did not keep the force distribution centered.

The [alternate approach](k3Valley/side.checks) engages the cap at the 25° heading between two ribs. A 10.75 mm entry and 18° wrist inclination give 42.15 mm predicted contact height. The smallest of four measured geometric clearance samples along the closing path was +106.27 µm to the K4 lip. This consumes some of the normal 120 µm planning reserve. The steepest contact in the [screen](k3Valleys/side.checks) gave only +2.31 µm to the rail. All physical stock, the force schedule, hardware and the original intersections remain active.

## Distinguishing downward motion from wrist travel

The [first A10 cap correction](aa10Correct/arrival.png) matched the previous [8,768-step entry](aa10Correct/entry.json) with 199 bodies, then stopped at 8,948 in 923.43 s. Its minimum inclination of 0.105° occurred with 312 µm still to descend. By command 45 the angle was 0.401°, with only +29.916 µm left and no floor force. A 20-command delay places the same 25-command correction nearer the observed first upward reaction.

On the sparse [angle-matched A/F6 control](af6LateSupport/cycle/stop.json), the old decision withheld command 38 at 2,028 (49.18 s). It bounded 3D flange travel and angular motion at 99.996 µm despite just 16.804 µm maximum predicted downward travel and 85.497 µm available above rest distance. The [directional calculation](foot_step.py) transforms all 576 foot vertices through four nominal arm substeps in the measured floor frame. The held transform is used only to plan the next arm target. The [recorded comparison](projected.log) still blocks the genuinely excessive 46th command at the old B/A10 stop. The post-step test still measures the free body.

[Projected support](af6LateProjected/cycle/stop.json) followed the previous control exactly through [1,900 ticks](af6LateProjected/prefix.json), when the first extra wait became unnecessary. It reached support at 2,024 in 52.20 s. The loaded foot was +33.644 µm above the floor at 0.0419°, with 98.60 mN upward reaction. The [new opening](af6LateOpen/cycle/stop.json) matched [all 2,024 poses](af6LateOpen/prefix.json) and reached the first open dwell at 2,145 in 52.92 s. Floor force was positive during 120/120 opening steps, minimum outline clearance +13.99 µm. Both fingers were unloaded at the end. This control is limited to opening in the one-body fixture.

### K3 pressure controls and guided entry

The five-neighbor Y +5 mm controls below use the same 18° valley placement and 125 mN loaded ceiling. These are 32/64 closure diagnostics with the unmodified guard active. All failed before the end of closure.

| Single change from preceding control | First stop | Observation at the stop | Wall seconds |
|---|---:|---|---:|
| [100 mN onset](k3ValleyClose/cycle/stop.json) | 378 | Foot −0.766 µm | 28.62 |
| [11.86% lead on the first 2 mm](k3ValleyUp/cycle/stop.json) | 398 | Foot −1.890 µm and side crossing | 24.95 |
| [60 mN onset](k3ValleyLow/cycle/stop.json) | 409 | Foot +12.724 µm but shaft −1.337 µm | 25.41 |
| [Center sliders from 360](k3ValleyBalance/cycle/stop.json) | 400 | Shaft −0.586 µm | 24.70 |
| [Half of 0.206° wrist correction](k3ValleyPitch/cycle/stop.json) | 402 | Shaft −0.384 µm | 25.85 |
| [Full correction](k3ValleyFull/cycle/stop.json) | 401 | Shaft −4.244 µm | 28.90 |

At 376 in the first case the two finger friction components summed to −18.59 mN along Z. Their normal components contributed another −3.72 mN. After the upward lead, lowering effort prevented the same foot crossing but did not prevent angular motion. Center feedback reduced common slider motion at 392 from −60.2 to +0.9 µm while increasing the base offset from +86 to +121 µm. The half pulse increased clearance at 396 but only postponed the crossing. The valley control was discontinued.

[Measured trajectory and reactions](k3FootDwell/guide.png) · [Contact points](k3FootDwell/guide.json) · [Local geometry](k3TaperEntry/profile.json) · [199-body projection](taper_receiver.log)

The original 85 mN airborne grasp is a separate control. Keep the measured inclination over the guide and target the first full-diameter section, 6.1 mm up the tapered foot. After this section arrives, rotate the wrist around that moving section during the next 6.1 mm of insertion. This uses the measured vial frame, which is a simulator observation. No force is applied directly to the vial.

The Y +5 mm local A/K3 scene retained its five immediate neighbors at 32/16 with 480 Hz physics and 120 Hz commands. Every test began from a fresh pickup and included the full half-second hold. The [inclined entry](k3FootFirst/cycle/stop.json) stopped as planned at 1,340 in 42.87 s, with the base 6.011 mm inside and 2.508° inclination. The [turn](k3FootTurn/cycle/stop.json) reached 1,468 in 44.38 s with 0.318° remaining. With [15 additional stationary commands](k3FootDwell/cycle/stop.json), the inclination settled at 0.252° at a depth of 12.201 mm in 44.25 s. Peak motion at either end was 0.212 mm and the weaker pad remained above 77.61 mN. The stock had no pair load and moved at most 2.10 µm.

There were 128 lateral load samples. The first at 1,304 was on the outer rail 18 mm above the mouth. Peak load was 4.311 mN at a different location, 3.025 mm inside the guide. Minimum signed contact separation was +3.051 µm. Minimum native shaft clearance was +3.029 µm. This is physical contact during an **active** wrist maneuver. It does not establish passive alignment, floor support, or the same response at B/F6 where the outer rail is absent.

### Corner braking

The [delayed A10 correction](aa10LateReturn/arrival.png) retained the earlier 8,768 observations, ending at 8,952 after 911.72 s. Inclination at the stop fell to 0.286° from about 0.401° with early leveling. The 32.513 µm gap had no upward reaction. With 17 µm rest distance the remaining downward allowance was 15.513 µm. The [measured projection](aa10LateReturn/foot.log) showed 25.396 µm fall for the next arm command, 18.779 µm for the current setpoint and 11.307 µm for its predecessor. A static command can still drive the lagging wrist down. The new controller can brake once at the preceding screened goal and must reconsider any skipped target in order. It preserves support and position checks.

An [offline replay](brake_replay.log) proposed the first different command only at 8,952. The sparse 8/1 [A/F6 control](af6BrakeSupport2/prefix.json) through 2,024 took 48.09 s and matched the prior non-braking path. This control does not reproduce the corner's delayed tracking.

The [uncut A/A10 to B/A10 order](aa10Braked/placement_result.json) completed 10,616 steps in 1,052.96 s on the labelled 199-vial nominal fixture with no scanner visit. [Every observed state through 8,952](aa10Braked/prefix.json) matched the prior stop. The controller returned to setpoint 45 for two commands and measured 4.389 mN floor force at 8,960. At 9,020 it confirmed support at +28.899 µm and 0.161°. During the [opening](aa10Braked/release.png) the floor unloaded at 9,035 and 9,036. Both pads still exceeded 94.48 mN. Minimum outline distance in opening was +7.001 µm. No post-unload outline exception was necessary.

The earlier [source rail brush](elevated_contact.png) was present for ten ticks through 2,910 with peak 0.748 mN, ended before horizontal motion and had no measured adverse outcome. The [whole transfer](aa10Braked/arrival.png) retained the same body after a 36.039 mm lift. Two-end displacement during pickup was at most 0.670 mm and during subsequent transport and feed 0.485 mm. The target had 20/20 upward support samples and 299.126 µm minimum side clearance after withdrawal. There was zero motion at recorded precision during this window. The other 198 bodies retained their original locations with no direct pair load, maximum displacement 2.818 µm and +16.690 µm minimum floor gap. This is a functional corner order with an observed rail touch, in its own installation and controller.

### Sliding while both pads retain load

[Matched trajectory comparison](k3_slide.png) · [Measured slide](k3FootSlide/slide.json) · [Translation control](k3FootShift/slide.json) · [Native geometry](HULL.md)

In the original five-neighbor 32/16 grip, a 0.124 mm wrist translation was intended to center the tilted shaft. It instead pivoted about the loaded wall and increased inclination from 0.252° to 0.453° in 47.98 s. The 6.1 mm ring moved less than 1 µm in X. An estimate extending a 5.9 mm radius cylinder all the way down to the bottom predicted −17.17 µm before this adjustment. The full profile of the actual tapered end retained +6.31 µm. That estimate uses the same axial sections as the per-step clearance check, projected to floor depth with the measured inclination. A synthetic 10 µm further shift in the same direction is correctly rejected by the [geometry test](../../../tasks/automatic_sorting_station/test_m2_guide_exit.py).

With no lateral adjustment the [same 1,528 states](k3FootSlide/prefix.json) led to 244 more contact samples under vertical descent ending at 1,772 in 48.59 s. Insertion depth increased from 12.201 to 26.541 mm, reaching 2.034 mm from the floor. The lateral reaction peaked at 2.883 mN, minimum native gap was +4.798 µm and the weaker pad stayed above 81.785 mN. There was no neighboring load. The tilt ended at 0.303°. This is a vertical wall slide following an active entrance. It did not, by itself, straighten or seat the tube.

The [vertical feed](k3SlideSeat/cycle/stop.json) reached 1,966 in 55.31 s with a −0.205 µm native side gap. The [cap pivot](k3CapContact/cycle/stop.json) reached 1,958 in 51.26 s with −0.050 µm. The [midpoint pivot](k3MidContact/cycle/stop.json) reduced inclination to 0.030° but stopped at 1,956 with a −0.511 µm round margin and −0.968 µm native margin in 52.38 s. All started from the same uncut history and stopped before support. These are actual native shape readings at this solver resolution. They are different from the unloaded B1 outline discrepancy, and do not establish a hardware limit.

### What force and contact explain at A/K3

[Measured loads and wall clearance](k3GuidedLoads.png) · [Components and timings](k3GuidedLoads.json) · [Finger distances](final_space.log) · [Actual divider plane](k3Plane.json) · [Calculation](guide_plane.py)

The following controls are in the Y +5 mm **five-neighbor** scene with 32 partitions and 16 minimum position iterations. They retain the same physical grip and 0.5 s hold. The original 32/255 full-stock evidence is separate. The 14.4 mm wall slide covers steps 1,529–1,772, with no attempt to reset the vial. The X and Y columns integrate absolute normal force on each face over those 244 steps. These are guide loads, with no detected neighbor load. The drive setting is a per-slider command and the opposing pad reactions are measured separately.

| Setting | Minimum weaker pad, mN | X impulse, µN s | Y impulse, µN s | Both walls, ticks | Tilt at feed | Wall time |
|---|---:|---:|---:|---:|---:|---:|
| [85 to 60 mN after the turn](k3SoftSlide/cycle/stop.json) | 52.73 | 174.08 | 501.51 | 192 | 0.318° | 49.56 s |
| [Constant 85 mN](k3FootSlide/cycle/stop.json) | 81.79 | 298.07 | 215.44 | 120 | 0.303° | 48.59 s |
| [85 to 125 mN from turn onset](k3FirmSlide/cycle/stop.json) | 119.26 | 287.61 | 73.45 | 80 | 0.292° | 49.42 s |

The 125 mN case cut the Y wall impulse during the slide and kept both pads loaded. The [subsequent landing](k3FirmContact/cycle/stop.json) stopped at 1,964 (52.31 s) with a native X margin of −0.723 µm and a positive foot gap of 28.26 µm, versus −0.205 µm in the original 85 mN feed. In both cases the floor was still unloaded. The [60 mN follow-up](k3SoftContact/time) timed out at 1,880 in 57.45 s before the critical interval. The low-force landing is unverified.

The position controls did not resolve this transition. A [bias during entry](k3EarlyDwell/cycle/stop.json) delayed the negative X wall reaction for three ticks, then increased inclination from 0.252° to 0.382° (51.48 s). A [five-command lateral correction](k3BrakeDwell/cycle/stop.json) shifted the 42 mm point by 109.27 µm in X but shifted the wide ring by just −0.12 µm and increased inclination to 0.453° (46.02 s). The previous slower motion reached the same inclination. [Pausing above the floor](k3PauseTest/cycle/stop.json) reproduced all 1,940 prior observations. After the pause the final X gap reached −2.789 µm at 2,022 (55.33 s). The finger distance calculation used actual joints and sliders with the measured dense reference stock. Its minimum fixture and other-cap distances were 364 and 383 µm. It is a geometry check, separate from measured reactions in the local scene.

The nearest cube in the station is Wall_0_8. Its wall coordinate is −6.047500004 mm versus −6.047500000 mm on the visible contour. The closest native vertex at the earlier cap-pivot stop reached −0.050 µm against both representations. The last signed solver reaction reflected the preceding position at a different point on that flat. At the final 52 loaded samples the patch's median Y offset from the most exposed vertex was −1.174 mm and median separation excess was 0.240 µm. At the 2 mm entry the measured shaft heading was about 0.014° away from its pre-contact direction, enough to affect the flat by about 0.29 µm across that distance. The archived negative readings remain failures. This is a polygonal contact-model effect to investigate in simulation. It supplies no dimensional tolerance for a physical tube.

A correction of −0.014368° about the vial axis improved the agreement between reported patches and reconstructed vertices. The median discrepancy at the negative X divider fell from +0.240 µm to [−0.008 µm](k3BrakedPlane.json). The first run stopped at 1,948 without a clean launcher exit. Its [matched trace](k3HeadingBraked/prefix.json) led to the [braked feed](k3HeadingBraked/cycle/stop.json) at 1,954 in 53.04 s. At that point the physical finger loads were 81 and 93 mN, the foot was still 28.18 µm above the floor, and the native ring clearance was −0.433 µm. The sign survives the change of measurement point. This is an unresolved side interaction before support. It cannot be attributed to a weak finger or neighbor impact.

### Earlier correction around the first full-diameter ring

[Matched wall forces and pose](ring_reaction.png) · [Values from all three runs](ring_reaction.json) · [Unmodified receiver rejection](nomK3Pitch/taper.log) · [Modified nominal receiver geometry](nomK3Pitch/lead.log)

A 2.523° measured inclination at nominal A/K3 leaves a geometric conflict at B/K3 when the original correction waits until the 6.1 mm ring reaches the mouth. At the top of the 18 mm rail the projected body extends 47.65 µm through the actual YLow surface. There is no free-space planning reserve on this tube-to-receiver pair. Starting the turn 3.05 mm sooner clears the predicted rail. In a Y +5 mm A/K3 physical re-entry this change still allowed the foot to drift laterally before the divider could guide the wide ring. At 1,407 the conservative immersed contour crossed by 11.37 µm. There was no side reaction at the time and the wide cylindrical section was still above the guide. This is a failed entry screen, with no measured force spike.

Combining the 1.242 mm minimum advance at the measured nominal inclination and the 2.662 mm maximum estimated from the earlier lateral drift gives a test at their midpoint, 1.952 mm. All three local in-place trials matched the complete first 1,140 poses through the 0.5 s hold. Each kept the same five neighbors, Y +5 mm, 480 Hz PGS, 120 Hz commands, 32 partitions and scene minimum 16. The arm rotates the gripped body while it descends. This is active alignment followed by physical wall contact.

| Advance | Upper rail load ticks | Peak lateral mN | Minimum opposing mN | Final depth mm | Last angle ° | Observation |
|---|---:|---:|---:|---:|---:|---|
| 0 | 12 | 4.311 | 77.61 | 12.201 | 0.252 | Turn and dwell complete |
| 3.050 mm | 0 | 0 | 80.13 | 5.854 | 1.613 | Stopped at the entrance, 41.15 s |
| 1.952 mm | 0 | 2.736 | 74.32 | 10.248 | 0.252 | Turn and dwell complete, 48.31 s |

In the 1.952 mm control there were still 122 side reactions with at least +3.050 µm native clearance. No neighbor reaction was registered. The nominal geometric alternative passed 2,910 crossing, 363 turn and 210 vertical checks plus the predicted 55 feed and 68 withdrawal commands. Geometry does not qualify a K3 placement. Neither local outcome is a nominal cross-rack result.

The [iteration comparison](k3Open16/authored.log) found 32 requested position iterations on the actors themselves. The shortened 16 and 24 controls gave identical final holds, so the scene minimum alone is insufficient to infer a convergence effect. With the full approach and a scene minimum of 40, pickup took 38.54 s and the same 2 mm entry took 51.68 s. The subsequent 57.53 s launch timed out at 1,932. It is inconclusive for the final 0.127 mm.

### Grip load while sliding against a divider

[Actual force and clearance curves](slide_effort.png) · [Per-window measurements](slide_effort.json) · [Matched 1,528 steps](k3HighGuide/prefix.json) · [Matched 1,760 steps](k3BeforeFeed/prefix.json)

All comparisons use Y +5 mm, A/K3 and the same five-neighbor diagnostic, with 32 partitions, a scene minimum of 16 position iterations, actor requests of 32 and the 1.952 mm early turn. Each run starts before contact. The 85 mN hold remains unchanged until the stated trigger. No other vial or floor supplied a measured reaction in either comparison window. X and Y impulses are the time integral of the absolute face-normal force components, using every physics step.

| Window at 480 Hz | Effort program | End pad loads mN | X / Y impulse µN s | Peak wall mN | Final native gap µm |
|---|---|---:|---:|---:|---:|
| 1,529–1,558 | 85 mN | 84.3 / 93.3 | 44.07 / <0.001 | 0.935 | +5.908 |
| 1,529–1,558 | Ramp toward 650 mN | 553.1 / 568.6 | 124.26 / <0.001 | 3.318 | −0.515 |
| 1,761–1,808 | 85 mN | 84.5 / 95.0 | 65.06 / 3.17 | 1.327 | +5.614 |
| 1,761–1,808 | Ramp to 60 mN | 56.3 / 67.6 | 53.79 / 56.83 | 2.223 | +5.430 |

The [high-effort trial](k3HighGuide/cycle/stop.json) reached the first signed native crossing in 42.98 s, during the eighth of twelve ramp commands. It did not reach steady 650 mN. The foot remained 17.969 mm above the floor and the round profile still had +0.092 µm clearance. The [late reduction](k3BeforeFeed/cycle/stop.json) ended above the floor in 55.90 s. Reducing one face reaction did not reduce the overall side loading. These tests concern a specific inclined slide. A ceiling of 6 N works with the different straight grip and slower lift at B/F6.

The [original 85 mN vertical feed](k3LeadContact/cycle/stop.json) ran 54.42 s to step 2,001. The opposing loads remained 80.94 and 93.84 mN. Minimum outline gap to the floor was +28.14 µm with no upward support at that instant. At the wall the round contour read +0.084 µm, the submitted prism −0.012 µm, the cooked prism −0.108 µm and the prior contact patch +0.420 µm. The live and preceding configurations must be distinguished. This is an interrupted slide with neither a dropped vial nor a completed placement.

### Why a small side force was insufficient to establish support

[Two wrist rotations and a passive observation](CONTACT.md#which-wrist-motion-relieves-the-wall-at-ak3) · [Last 62 steps at the divider](k3BrakeDwellTest/response.png) · [Reproduction](REPRODUCE.md#wrist-motion-with-observed-grip-rotation-during-the-final-2-mm)

A cap pivot perpendicular to the closing direction reduced X impulse by 17.0% between steps 1,809 and 1,940 while preventing a second Y contact over that interval. Even with both pads loaded, the ring shifted less than the commanded angle predicted. The previous-target brake did not restore support. Keeping that target for the observation left 22.02 µm to the floor at the first reaction on the other side, with zero vertical force from the three near-floor patches. This is a local Y +5 mm finding. It cannot qualify A/K3 to B/K3 on the nominal station.

### Inspecting the part of a tilted rim inside the guide

[Signed distances, matched poses and the physical mesh](CONTACT.md#a-tilted-ring-spanning-the-mouth) · [Mouth cross sections](partial_rim.png)

At two stopped poses, the conservative whole-ring test counted overhangs above the actual top of a divider. Clipping the outer envelope to the wall exposed 20.54 and 29.24 µm of clearance. The repeat trials then identified a second discrepancy within three physics steps. The original 576-vertex foot entered the nominal divider surface before the 16-vertex PhysX foot carried a meaningful reaction. These cases illustrate why a lack of force is insufficient evidence of clearance. None changed the collision geometry.

### Rest height, grip angle and the last commanded step

[Matched turn comparison](k3_level_height.png) · [Distances on the real solver hull](k3MeasuredResponse/response.png) · [Measurement and limitations](CONTACT.md#which-bottom-surface-carries-load) · [Nominal transfer forecast](nomK3Pitch/along_level.log)

At an inclination near 0.63° the closest point on the solved foot is about 24 µm higher than on the input outline. The gripper can be carrying all the weight, even very close to the floor. With the projected turn displacement and the same 1,808 previous physical steps, a rotation about the middle of the immersed length reduced tilt to 0.1125° and the offset to 4.234 µm by 1,940 (53.17 s). All original force and physical checks were met up to that point. On an extension, the first new feed after a wait produced a signed side flag on step 1,993, before confirmed support. At this step the minimum native margin was −0.302 µm under 0.501 mN of lateral reaction. The solver body was still 38.22 µm above the floor.

The separate nominal B/K3 forecast based on the nominal 199-body pickup reached the 55 final feed and 68 withdrawal checks. It recorded a reserve-only warning between the first finger and the low Y outer wall of the receiver. All actual hand motion still requires independent inspection. Neither a host projection nor a local turn is a completed cross-rack order.

### Continuous A/K3 return with the original terminal criterion

[Contact comparison](k3RingSeated/comparison.png) · [Independent terminal replay](k3RingSeated/comparison.json) · [Pivot and unloading controls](CONTACT.md#turning-around-the-first-full-ring) · [Reproduction](REPRODUCE.md) · [Raw terminal record](k3RingSeated/cycle/stop.json)

This is an **in-place local physical result** on the Y +5 mm installation. The other five vials remain free. The scene uses 480 Hz GPU PGS, 120 Hz control, 32 partitions and minimum 16 position iterations with 32 requested on the actors. It is a separate diagnostic fixture from the 199-vial 32/255 nominal station. Each run began before jaw contact. The 35.958 mm rise and 60-command hold led into a local guided return with the actual vial. No camera or cross-rack transfer occurred.

The wrist turned the vial upright by moving around the first full-width shaft section at 6.1 mm. The 85 mN mean slider limit was retained through actual support. A 100 ms effort reduction to 35 mN preceded a 250 ms eased opening and the vertical withdrawal. The lighter effort is only for unloading on a supporting floor. The first 2,300 physical states match the separate [short opening trial](k3RingSeated/prefix.json).

| Local observation | [Midpoint with width ramp](k3ClockSeat/cycle/stop.json) | [First ring with effort and width ramps](k3RingSeated/cycle/stop.json) |
|---|---:|---:|
| Signed side gap, minimum during final approach and loaded dwell | −0.621 µm | +1.181 µm |
| Peak divider load over that interval | 2.390 mN | 15.035 mN |
| Divider impulse over that interval | 411.49 µN s | 1,102.91 µN s |
| Final full-cylinder clearance | −4.434 µm | +19.173 µm |
| Final native side gap, minimum over 320 ticks | +6.275 µm | +19.037 µm |
| Maximum terminal motion | 2.180 µm | 1.003 µm |
| Floor readings after withdrawal | 20/20 | 20/20 |
| Verdict under the original terminal check | Failed | Passed |
| Wall time | 49.75 s | 50.26 s |

The positive terminal margin comes with more divider force during alignment. The guide material was unchanged. Every floor reading during the new unloading and opening interval was positive. The full run has zero neighbor load and minimum outline height +9.811 µm. Endpoint drift peaked at 0.485 mm. There was no weak-pad flag, negative side exception or opening exception. The table compares two complete programs. The separate controls in CONTACT.md identify the effect of changing the pivot before the force ramp. The simulator supplied the measured axis and support reaction. Real grip and support sensing remain unverified.
