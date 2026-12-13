# M2.2 pickup and M2.3 live return, 12 December 2026

[Decision log](PLAN.md) · [Computed evidence](evidence.json) · [Pickup plots](pickup.png) · [Load transfer](handoff.png) · [Exit moments](moments.png) · [Entry and release plots](insertion.png) · [Rim contact comparison](rim.png) · [Prior motion controls](../contact_calibration_20261212/MOTION.md)

## Scope and decision

Use these results for controller development. The most complete local result is [A/F5 with a measured rim response](#light-wall-contact-with-a-vertical-approach), followed by 20 supported samples. The most complete edge insertion is [Y +5 mm A/B1](#edge-return-from-the-measured-hold), through 14.505 mm of immersion. The lateral component on the Y +5 mm A/K3 neighbor was still 3.008 mN in the selected lower-eccentricity trial. The K row still needs a grip that clears both the shaft guide and the adjacent caps. The registered scene, the passive 32/255 derivative, dimensional and material priors and previous results remain unchanged. No learned actions, sealed tests, external publication or hardware operations were used.

The scripted fixtures are independent Isaac Sim 5.1 GPU PGS processes. Each one uses a single fixed reset, gravity compensation, 480 Hz physics and 120 Hz commands. No scene record is overwritten. The shell creates a new directory per run, saves the route, local layer and command, and guards the whole simulator group with a 57 s timeout and 2 s kill allowance. Shell status zero indicates a recorded observation. Read the reason in cycle/stop.json for the physical outcome. The four initial instrumentation errors in verifyYK3, verifyYB1, nativeYK3 and nativeYB1 have no physical verdict.

Each translated local scene retains the target and all five immediate neighbors. The F5 fixture retains all eight. The existing local harness parks unused bodies before the episode. This gives evidence about nearby stock only. Full-stock geometry checks use all CAD cells. Full-stock contact history requires a separate run. The target is free under gravity. Only initial robot joints are initialized in the motion runner. All subsequent commands target the robot. The same vial stays in the scene throughout pickup, return, opening, withdrawal and settlement. There are no target pose writes, attachment constraints or in-flight restarts.

| Nominal stock and role | Independently accepted addresses | Scope |
|---|---:|---|
| One vial, pickup | 0/200 | Pending |
| One vial, insertion | 0/200 | Pending |
| 199 vials, pickup | 0/200 | Pending |
| 199 vials, insertion | 0/200 | Pending |

There are **0 of 800 nominal role and stock combinations credited** in this study. No scanner sort was accepted. Local shifted installations, same-cell returns and the previous four nominal corner controls are separate evidence. The six-address failure set is still open, so full acceptance has not started. Earlier CCD screens and other inventories are excluded.

## What the instruments measure

* The native runner reads the free rack frame, measured vial transform, floor support, two finger loads, divider contact points, signed separations, neighboring foot gaps, displacement and target/finger-to-neighbor contact matrix after every fetch. Reported force points refer to the preceding frame. Reaction values are in N. The maximum absolute component of the pair matrix detects loaded neighbor contacts. The independent CAD clearance check covers planned motions. Unloaded proximity alone does not register as force.
* The signed foot height is the minimum projection of all 576 authored vertices onto the moving floor. The round immersed CAD profile and the actual GPU shaft are checked separately. The 11.8 mm body has 147.5 µm nominal clearance on each side of the 12.095 mm guide. The 12.1 mm cap stays above the guide. The registered GPU mesh circumscribes the cylinder with 32 faces, giving a maximum radial excess of 28.548 µm. The new monitor clips its two rings and longitudinal edges against the guide planes. The independent readback in [prism.py](prism.py) reconstructs this from the authored cylinder and logged full attitudes.
* A negative clearance remains a failure. The float32 spacing near the roughly 0.85 m floor is about 0.060 µm. The sign of a sub-spacing observation is retained without interpreting its size as a resolved physical indentation. A small geometric floor gap and a solver separation at a contact point are different measurements. The native foot is cooked from the authored points. The wall material remains compliant.
* Finger normal loads must reach 0.028 N each under unsupported carry. The observer checks every unsupported physics tick, the 120 Hz commands from first unloading, and the full lift and hold. A weak control after first unloading stops the motion even if floor contact resumes. Substep dips during renewed support are listed separately. Both ends are compared in the measured finger midpoint frame against first airborne hold, including unsupported closure samples. The existing 0.85 mm limit is the pad thickness. A maximum evaluated at first hold can refer to an earlier step. The 60 measured 120 Hz holds must all be above the mouth.
* The earliest controls used [the original development probe](exploratory/probe.py) and 120 Hz jaw readings with a partial native observer. The dedicated [native runner](native.py) adds neighbor sensors and observes the full episode. Runs predating the full attitude channel do not establish a positive prism margin. A later stricter observation takes precedence. The time files measure simulator launch through exit. Trace and sample files contain physics indices rather than video frame numbers.

## M2.2 findings

The original 12 CAD alternatives failed in the 32-partition, 64-position-iteration local controls. Nine first crossed the floor and three exceeded retention. On Y +5 mm A/K3 and A/B1 the original first gaps were −1.725 and −3.031 µm. With the inherited 0.06 to 0.125 N ramp the gaps were −0.133 and −0.006 µm. The previous 32/255 force controls also crossed. The archived 6 N and 0.65 N camera data are useful evidence of the size of the effect, but their actions differed. No new policy inference or training was needed.

The jaw uses two physical sliders. The simulated drive gains remain 18,000 N/m and 42.4264 N s/m with 6 N maximum. The inner pads remain at 9,000 N/m, 11.225 N s/m and 0.80/0.65 static/dynamic friction. Foot and floor rest offsets are 5 and 12 µm. Contact offsets remain 90 µm per surface. A ceiling on the slider drive does not equal the measured contact reaction.

### Why the floor crossed

At Y K3 step 380 in edgeRampYK3 the first two load-weighted heights were 42.951 and 42.619 mm. The upper patch was on the bevel transition. The combined axial components of normal force and friction were −9.4 and −9.4 mN. Floor support was about 53 mN against a roughly 34 mN weight. There was no significant lateral load yet. In balanceYK3 the same heights were 42.949 and 42.621 mm. With an upward lead, friction contributed **+15.8 mN** while the normal component was still −8.5 mN, and support dropped to 27 mN. At 384 the corresponding changes were −17.7 to +26.6 mN for friction and 58 to 12 mN for support. The lead changed the load direction early enough to unload the floor. It did not remove the later twisting moment.

At B1 step 364 edgeRampYB1 measured heights 42.948 and 42.422 mm, about −10.5 mN axial normal and −22.4 mN friction. The replacement rotates the corrected corner TCP onto the side. The [onset geometry](side_y/AB1.checks) gives 42.452 mm on both sides. The live step 352 heights were 42.458 and 42.463 mm. At step 364 the two axial contributions were −4.1 and +3.0 mN. A slower squeeze on the old bevel path alone still crossed. These are local cause-and-effect controls. They do not calibrate force from a real drive current.

### Control and exit

The [command generator](../../../tasks/automatic_sorting_station/m2_contact_motion.py) uses the 7 mm hardware closing target. The K-row family starts with 0.06 N, rises to 0.085 N over commands 17–30 of 60 and trims to 0.067 N over 12 commands after mid-lift. The arm eases through half the checked first 2 mm segment starting at closure command 12. At Y K3 a higher 0.125 N ceiling gave 1.609 mm motion, 0.085 N gave 1.081 mm, and constant 0.06 N lost a pad at 724. A 0.070 N trim looked acceptable over the original lift samples, but actual earlier transfer yielded 1.023 mm. The 0.067 N control still touched a neighbor on step 833. A checked diagonal offset on guide exit avoided that contact but another arose at step 1081. The two force-limited sliders can move together. The measured midpoint moved from −0.214 to +1.322 mm. Opposed differential effort feedback uses the 25 g slider inertia and a 0.10 s critically damped response, 40 N/m and 2 N s/m. It preserves the mean ceiling, with correction limited by the remaining load reserve. Hold centering starts after the 904 reference. Every change is tested on actual loads and end motion.

On the B1 and C10 side grips the ceiling rises from 0.06 to 0.125 N. The lead begins at command 4 of 60 on the Y grip, with the ramp at 17–30 on B1 and 13–26 on C10. X C10 uses command 7 and 13–26 with hold centering. [Full CAD transport prefix checks](transport.py) use the measured vial in the flange at the end of the hold. A matching live grasp is required on replay. The test rises one more 12.545 mm pitch and moves toward the scanner. The slower prefix includes 20 of 112 lateral commands, about 1.06 mm. It ends before the scanner.

### Twelve translated cases

The original column is the diagnostic in [M2.1](../contact_calibration_20261212/MOTION.md). A negative value there is first observed floor depth. A positive value in mm is failed endpoint motion. The next two columns describe the replacement trajectories on independent local resets. Where a historical trace continued past a newly identified side issue, its 60 holds describe the motion only. No such trace qualifies as a collision-free pickup. Solver separation is a signed contact observation, not a reconstruction of minimum geometric distance. The new live prism measurement is explicitly marked.

| Installation | Address | Previous result | Local replacement or control | Further observation |
|---|---|---:|---|---|
| X +5 mm | A/K2 | −1.289 µm | [halfXK2](halfXK2/cycle/stop.json) 0.8514 mm | Failed motion. At 0.0825 N [middleXK2](middleXK2/cycle/stop.json) the reconstructed prism minimum was −8.643 µm. |
| X +5 mm | A/K3 | −0.848 µm | [halfXK3](halfXK3/cycle/stop.json) 35.697 mm lift, 60 holds, 0.820 mm | Minimum reported wall separation −6.780 µm. Excluded. |
| X +5 mm | A/K5 | −1.765 µm | [halfXK5](halfXK5/cycle/stop.json) 35.793 mm, 60 holds, 0.727 mm | Reported −7.44 µm. Excluded. |
| X +5 mm | B/K6 | 2.625 mm | [balanceXK6](balanceXK6/cycle/stop.json) 1.353 mm | The [smaller diagonal](halfXK6/cycle/stop.json) also touched a neighbor at 827. |
| X +5 mm | A/B1 | 3.001 mm | [preXB1](preXB1/cycle/stop.json) 35.922 mm, 60 holds, 0.731 mm | Minimum prism clearance +0.592 µm. One reported separation of −2.254 µm remains unresolved. [Longer vertical rise](slowRiseXB1/cycle/stop.json) reached 1308, 0.404 mm. |
| X +5 mm | B/C10 | −8.576 µm | [centerXC10](centerXC10/cycle/stop.json) 35.974 mm, 60 holds, 0.790 mm | Minimum prism clearance +0.843 µm. [Additional lift](carryXC10/cycle/stop.json) stopped at 1232 with 0.909 mm. |
| Y +5 mm | A/K2 | −1.308 µm | [balanceYK2](balanceYK2/cycle/stop.json) 35.853 mm, 60 holds, 0.805 mm | Reported −7.24 µm. Excluded. |
| Y +5 mm | A/K3 | −1.725 µm | [balanceYK3](balanceYK3/cycle/stop.json) 35.767 mm, 60 holds, 0.825 mm | [Live prism](onset64YK3/cycle/stop.json) crossed by 1.505 µm at 393. The earlier [further lift](carryYK3/cycle/stop.json) also failed at 1200. |
| Y +5 mm | A/K5 | −1.572 µm | [halfYK5](halfYK5/cycle/stop.json) 35.832 mm, 60 holds, 0.674 mm | Reported −7.04 µm. Excluded. |
| Y +5 mm | B/K6 | 2.826 mm | [balanceYK6](balanceYK6/cycle/stop.json) 1.089 mm | [Removing the Y exit correction](flatYK6/cycle/stop.json) touched a neighbor at 833. |
| Y +5 mm | A/B1 | −3.031 µm | [repeatYB1](repeatYB1/cycle/stop.json) 35.848 mm, 60 holds, 0.456 mm | +5.024 µm prism minimum. Slow prefix reached 1332 with 0.377 mm transport motion. |
| Y +5 mm | B/C10 | −2.884 µm | [repeatYC10](repeatYC10/cycle/stop.json) 35.919 mm, 60 holds, 0.559 mm | +3.180 µm prism minimum. Slow prefix reached 1332 with 0.336 mm transport motion. |

The first X B1 control, [checkXB1](checkXB1/cycle/stop.json), failed a [fresh 480 Hz replay](repeatXB1/cycle/stop.json) at 380 as floor reaction resumed at 35.42 mN while one pad unloaded. A 0.10 N onset with the same rise timing and 0.125 N loaded ceiling kept both pads above threshold from the first unloading, with minima of 30.31 and 29.18 mN. The minimum foot gap was 9.121 µm, the rotation 1.295° and the round guide margin +0.551 µm. At 390 the solver gave one −2.254 µm separation at the rim near (−6.050, 0.982, 0) mm with a 0.079 mN lateral component. The reconstructed preceding prism margin was +6.031 µm. Do not certify uninterrupted geometric clearance from these conflicting signals.

The higher-rate review found temporary weak pads during renewed floor support on Y B1 (381), Y C10 (379, 381, 385) and X C10 (377, 381). All unsupported samples in the three named later runs had opposed load and all 120 Hz carry checks passed up to the stated boundary. The minimum unsupported pairs were 28.70/29.72, 58.85/59.44 and 51.58/57.04 mN, respectively. Report these interruptions explicitly for any interpretation requiring continuous contact from first touch. These three holds had no measured neighboring contact, no neighbor extraction and at most 6.1 µm relative neighbor displacement. In the X C10 earlier path the actual bottom moved to −1.645 mm in rack X by 1140. [B10 obstructed the measured extension](slow_x.log). Centering left −0.308 mm and the [new geometric extension](adjusted_x.log) cleared. The subsequent slip still blocks transport.

The Y B1 fast and slow lateral programs take the same line. The [fast control](carryYB1/cycle/stop.json) crossed 0.85 mm at step 1272 with 0.946 mm motion. With four times the translation duration the first 20 commands reached the same path fraction as the first five fast commands, with 0.377 mm maximum through that point. The prior upward segment and grip were held fixed.

The X B1 [first extension](carryXB1/cycle/stop.json) reached 0.866 mm at 1256 on the first lateral command. Increasing just the 12.545 mm vertical duration from 28 to 42 commands reduced vertical maximum motion from 0.787 to 0.404 mm. The later horizontal part remains open. The analogous [X C10 comparison](slowRiseXC10/cycle/stop.json) still failed, reaching 0.8553 mm at 1260. This is above the original limit.

### Load transfer on A/B1

At Y +5 mm [0.10 N onset](preYB1/cycle/stop.json) still produced a short load dip at 379 while the floor carried 22 mN. The resulting lift was 35.931 mm, with 0.714 mm endpoint motion and only 0.134 µm prism clearance. The 0.06 N control retains the better clearance and endpoint motion on this installation. With that same control at [32/255](onset255YB1/cycle/stop.json) the floor stayed positive, but a control at 380 saw only 20.49 and 26.26 mN. The run stopped with 9.03 mN renewed support. Minimum reported wall separation was −1.718 µm. The earlier 32/64 pickup is not certified under the M2.1 solver profile.

The [Y](smooth_y/AB1.checks) and [X](smooth_x/AB1.checks) metered closures used the 10.4945 mm CAD touch and 10.168 mm compressed widths. With the original command 4 lead, the loader stopped on [Y at 396](smoothYB1/cycle/stop.json) and [X at 400](smoothXB1/cycle/stop.json) when one or both pads went below the minimum. Both cases had renewed floor contact. Starting the rise at command 10, six commands ahead of metered contact, led to the same problem on [Y at 404](timedYB1/cycle/stop.json) and [X at 400](timedXB1/cycle/stop.json). The loaded pads must remain above threshold even on a control tick when the floor comes back.

The [load transfer comparison](handoff.png) applies the earlier C10 effort ramp at 13–26 to the B1 grip with no change to the upward lead, closing stroke, joint commands or forces at the endpoints. Dotted traces indicate readings before first floor unloading. In [32/255](phase255YB1/cycle/stop.json) the loss of opposition disappeared through step 444. Including all substeps with renewed floor contact, the minima since unloading were 28.50 and 31.11 mN. Unsupported minima were 51.00 and 46.64 mN. Minimum foot and GPU shaft gaps were 13.544 and 6.658 µm. The [32/64 control](phase64YB1/cycle/stop.json) had a −2.367 µm shaft margin and −0.514 µm round bound at 377. The same timing cannot be credited across these two configurations. The 32/64 hold and return below use the original 17–30 schedule.

A [longer 32/255 run](transfer255YB1/time) timed out at 537 before the intended first lift segment. The shorter [fresh replay through all 60 width commands](close255YB1/cycle/stop.json) reached step 552 in 51.63 s. Its first 444 native observations matched phase255YB1 exactly. The control logs differed only by ordering of individual contact records at 432 and 440. The 7 mm drive command produced an actual 10.170 mm jaw width. Minimum shaft clearance through 552 was 6.125 µm and the minimum floor gap remained 13.544 µm. Neither pad fell below 28 mN after first unloading. There was no detected neighboring contact. The stationary squeeze interval from 553 to 612 and the subsequent lift and hold are unverified under 32/255.

### Additional causal controls at A/K3

* The 32/64 and [32/255](onset255YK3/cycle/stop.json) force programs were identical. Both retained positive foot gaps of 8.617 and 7.663 µm. The prism still crossed by 1.505 µm at 393 and 0.319 µm at 394. Increasing position iterations did not solve this dynamic failure.
* Equal onset heights at 42.950 mm with the 13° lean reversed the direction of guide impact under mirrored yaw. Both failed. The 40 mN squeeze, delayed ramp, shorter rise and signed 55 µm arm corrections moved the first fault but retained a negative side margin. The [metered closing stroke](meterYK3/cycle/stop.json) approached the measured contact and compression widths of 10.2975 and 10.1834 mm at commands 16 and 30. It delayed impact to step 437. Peak compression-stage commanded width speed dropped from about 10 mm/s to 1.47 mm/s. The last approach to 7 mm occurs after contact under force limitation.
* [Equal-height side pickup](levelYK3/cycle/stop.json) with 16° lean gave +72.86 µm shaft clearance after closing. At 612 the arm started to lift and floor support was 67.3 mN. At 620 the floor load was zero. At 632 the signed shaft margin was −0.045 µm. The [lower initial acceleration](gentleStartYK3/cycle/stop.json) moved this to −0.318 µm at 634. Hold and carriage are unverified on both.

* At the same pinch and a 0.10 N initial ceiling [preYK3](preYK3/cycle/stop.json) kept the straight prism at +0.549 µm or better. The minimum foot gap was +9.278 µm. The minimum reported separation was +2.108 µm. After the straight shaft left the guide the round foot bound crossed at 801 by 18.909 µm. Easing the 0.125 N ceiling to 0.085 N in flight [cleared this bound](trimLevelYK3/cycle/stop.json) but the free vial loaded J3 at 806. The measured base was at (−0.670, +0.386, −2.687) mm relative to the mouth. The neighboring force matrix had a 3.897 mN component against the target.
* The [diagonal](levelShiftYK3/cycle/stop.json), [single-axis](axialShiftYK3/cycle/stop.json) and [0.067 N airborne control](lightAirYK3/cycle/stop.json) still touched J3 at 806, 807 and 808. A [0.961° counter-rotation](pivot_y/full.checks) about the cap also [contacted J3 at 807](pivotYK3/cycle/stop.json). At 804 the relative base drift from 612 increased from 0.666 to 1.026 mm. The wrist changed angle but the base remained near the same edge. The [tangent search](tangent_y.log) hit the rail on more centered 16° grips. The 14° grip with lower eccentricity touched the bevel at 42.94997 mm, and the [high preload](leanYK3/cycle/stop.json) drove the foot to −1.588 µm at 385. The experimental controls use the same physical geometry and materials throughout.

* In [a second geometry search](torque_y/contact.jsonl) only 12 of 270 initial poses cleared the local CAD obstacles and two of those put both contacts at or below the previously measured 42.621 mm. The smallest geometric eccentricity among these was 0.490 mm, at 42.493 mm on each side. The [checked grasp](torque_y/minimum.checks) still [touched J3](axisYK3/cycle/stop.json) at 805, with base (−0.681, +0.209, −2.870) mm. Reducing tangent offset alone did not remove the tilt. Moving the 0.240 mm outward translation earlier in [a guided rise](guided_y/AK3_240.checks) from 2 to 20 mm of commanded height [delayed contact to 812](guidedYK3/cycle/stop.json), at (−0.764, +0.413, −1.697) mm and 1.426° tilt. The neighbor carried a 2.674 mN force component. No withdrawal or scan can be credited.

### Rotation as the last guide reaction disappears

[Measured moments](moments.json) and [angular impulse](moments.png) use the [live mass properties](moments.py) of the free body. PhysX reported a mass of 3.500 g, center height 24.761 mm and Y inertia of 5.458 × 10⁻⁷ kg m². The sample uses the normal points and friction anchors from the preceding frame. Forces are applied by PhysX only. For each contact the moment is the cross product of the lever arm from the preceding mass center and the reported reaction. The independent estimate uses the finite difference of angular momentum calculated from world angular velocities and the rotated inertia tensor. Gravity has zero moment about the mass center.

Both [K3](torqueYK3/cycle/stop.json) and [B1](torqueYB1/cycle/stop.json) reproduced their earlier poses and axes through their respective stops, with no floor support over the measurement intervals. The time windows below end before first contact with J3. They were selected from the original force trace. The vertical line in the plot marks the last K3 guide reaction at 787 on both panels. Each value below is the mean rack Y component in µN m.

| Trial and steps | Two pads | Guide | Sum | Angular momentum change per second |
|---|---:|---:|---:|---:|
| K3, 721–759 | +28.390 | −28.240 | +0.150 | +0.313 |
| K3, 760–787 | +26.125 | −26.058 | +0.067 | +0.194 |
| K3, 788–804 | +6.102 | 0 | +6.102 | +6.227 |
| B1, 760–787 | +0.202 | 0 | +0.202 | +0.072 |
| B1, 788–804 | −1.322 | 0 | −1.322 | −1.411 |

At K3 during 788–804 the pad normal moments contributed −351.416 µN m on Y while the friction anchors contributed +357.518 µN m. Their small difference had the same sign as the measured angular acceleration. The angular velocity reached +0.371 rad/s on Y by 804, while at B1 it was −0.086 rad/s. The loss of the balancing guide reaction exposes an off-center pinch. The measured moment has horizontal components (+4.010, +6.102) µN m, nearly parallel to the line joining the contacts. The contact and angular momentum estimates are close, with a 0.125 µN m Y residual in this interval. The result describes this modeled contact, with no inferred change in material properties.

The [braking controls](brake_y.log) retained the measured grasp, moved outward while rising from 18 to 26 mm and started decelerating before loss of guide force. For [0.240 mm](brakeYK3/cycle/stop.json) and [0.320 mm](brakeLongYK3/cycle/stop.json) the measured mean Y rate over 788–804 dropped to 2.565 and 1.921 µN m. However, the angular velocities at 787 had already reached +0.077 and +0.109 rad/s, versus −0.033 rad/s in the straight control. They both loaded J3, at 811 and 812. Reducing the late impulse alone did not prevent the collision.

The [pre-lean calculation](prelean.py) uses the line between measured force centroids and the live mass center to predict the wrist lean that would put weight under the pinch line. The unloaded prediction of 1.810° reached the YLow housing in CAD. The measured 1.361° rotation about the nominal foot, from 14 to 22 mm commanded lift, passed CAD. In [massYK3](massYK3/cycle/stop.json) the estimated axis at the mouth moved from −78 to −147 µm on Y at 752. The round bound was +0.007 µm and the GPU shaft margin −0.427 µm. Compensating the 69.379 µm change with the robot alone [reversed the contact side](restoredYK3/cycle/stop.json). The round bound at 782 was +0.062 µm and the prism margin −0.564 µm. Both approaches were rejected before the guide stopped carrying the moment.

### Longer pad contact at A/K3

The [earlier angular support search](../../M4/development/k3_angular_support.265FCs/README.md) used a 0.65 N slider limit. Here the [symmetric taper screen](taper_pair.py) kept the rib-aware, translated, full-density CAD checks and tested 56 poses at 18–24° tilt. Four allowed a first touch below the bevel on both sides. The [longest prediction](taper_y/pair.checks) had 0.815 mm nominal overlap with the straight cap section and first touches at 42.118 mm. The predicted length does not guarantee a loaded patch of this length. The 0.10, 0.125 and 0.085 N stages follow the 16° comparison.

With [stationary closure](taperYK3/cycle/stop.json), normal and friction loads at 356 contributed −8.2 and −19.9 mN axially. Support reached 63 mN and floor clearance became −0.160 µm at 382. Both pads first touched at 352 as on B1. [Applying the B1 rise](leadTaperYK3/cycle/stop.json) kept the normal component at −8.0 mN while changing the friction component to +17.1 mN. Floor support fell to 25 mN, but the shaft struck the guide at 365 with −2.996 µm clearance. Neither trial reached the moment measurement window.

## M2.3 live A/F5 insertion

Use the registered PGS configuration for this series, the authored nominal stock with eight immediate neighbors and the F5 grip from the registered control. This is the original 6 N drive ceiling. The tilted returns use a smooth width command with monitored unloading. Actual contact loads are measured separately. The baseline lift and half-second hold remain live in every trial. The held base is at (+0.126416, −0.063751) mm with 0.2137° of tilt. These are observations from this simulator fixture. There is no inferred hardware tolerance.

The inherited center controls already gave 20/20 positive reactions in both upright and tilted entry. In the new series the reference check compares the live base, axis and orientation in the flange. It changes no object state. CPU replay uses commanded robot joints with full CAD stock. The first comparison uses the previous return timing. The separate shorter placement series uses 144 return commands with 49.04 mm/s peak flange speed and a 55-command guarded feed. It preserves the last 30 feed commands. Neither uses a camera or scanner. Approaches are vertical after alignment.

| Entry condition | Observation | Conclusion |
|---|---|---|
| [Measured XY, actual tilt](actualResidual/cycle/stop.json) | Peak 7.038 mN inward at 1612. Round-profile minimum +5.644 µm. Tilt rose from 0.212° to 0.327°. | Rubbed through 26.6 mm. This prefix stops before seating. |
| [Radius along X, actual tilt](entryAxial/cycle/stop.json) | 0.14158 mm bias. Reaction peaked at 37.046 mN. Tilt initially decreased then rose to 0.320°. A signed point reached −5.03 µm. | Transient deflection. Excluded from physical success. |
| [Same radius, upright](entryHorizontal/cycle/stop.json) | Peak 44.151 mN. Negative CAD bound at 1622. | Blocked. |
| [X component, upright](prismUpright/cycle/stop.json) | +0.126416 mm. First strong rim response 32.615 mN at (6.031, 0.537, 0.089) mm relative to the mouth. 20/20 final support. | Rejected after the shaft audit despite seating. |
| [Y component, actual tilt](seatYFinish/cycle/stop.json) | −0.063751 mm. Negligible lateral force. Guarded opening, withdrawal and stable seating. | Local supported return. |
| [Measured deflected X, actual tilt](seatXFinish/cycle/stop.json) | +0.100127 mm from the preceding upright rim response. Peak lateral force 6.826 µN. | Local supported return. No evidence of substantial guiding force. |
| [Measured deflected X, upright command](uprightSeat/cycle/stop.json) | +0.100127 mm. 32.601 mN rim reaction, 2.169 mN late guide reaction. Minimum GPU shaft margin +2.458 µm. | Contact followed by supported return, stable after withdrawal. The first deflection was transient. |

The round/shaft discrepancy is resolved in the upright control. At tick 1876 the round wall clearance was +0.278 µm but the clipped GPU prism overlapped by 4.746 µm. The tick 1877 contact report gave −4.733 µm, consistent with the preceding-frame convention. This is much larger than coordinate roundoff. At tick 1426 the large inward force was already present at a **positive** separation of 90.93 µm, within the combined contact distance. The existence of a solver reaction alone cannot establish geometric penetration. The calibration parameters and collision geometry were left intact.

### Light wall contact with a vertical approach

The [first replay](uprightRim/cycle/stop.json) reached open hold in 51.68 s. The [independent replay](uprightSeat/cycle/stop.json) continued through withdrawal and 20/20 supported samples at step 2748 in 52.52 s. Both replays started at pickup with the same live residual as the tilted return. The robot oriented the held vial nearly vertically before descent. The two measured base and orientation histories were identical through 2148. A one-step difference in summed pad readings on tick 631 was about 0.060 µN. No tube pose or velocity was set.

* At 1365 the bottom entered with 0.00369° tilt. At 1426, near the start of the straight shaft, the rim produced an inward 32.601 mN component at (6.005, 0.537, 0.089) mm and positive 99.04 µm point separation. X decreased from 101.106 to 81.831 µm, then rebounded to 101.913 µm at 1432. With the same bias and retained grasp tilt it moved from 101.005 to 86.886 µm with just 0.00683 mN of lateral force. The difference in these one-step displacements is about 5.16 µm. The measured tilt and arm motion also differ between these controls. Attributing the entire 19.28 µm displacement to the wall would be unjustified.
* At 1835 the lateral reaction reached 2.169 mN at the deeper guide, approximately (6.043, 0.472, −22.220) mm. The live minimum prism gap was 2.458 µm at 1866. The following solver point minimum was 2.474 µm. Round minimum clearance was 7.428 µm. The base moved from X 146.8 µm at 1866 to 102.6 µm at the first floor load at 1887. The arm continued its planned vertical descent with no lateral correction. Actual tilt rose during the interaction and was still 0.1233° at release. The [contact traces](rim.png) show a controlled insertion with a brief rub. They do not demonstrate reliable, sustained self-centering.
* At 1956 the floor carried 64.05 mN, the lowest point was 24.04 µm above it and the base center was 34.00 µm high. The maximum endpoint motion from the first hold during the loaded return was 0.121 mm. Opening used the unchanged 30 width commands at fixed arm height. During 1975–1984 the floor unloaded while both pads still carried at least 133.98 mN. The stationary open interval and vertical withdrawal followed. Terminal wall clearance was 82.594 µm, terminal motion 2.379 µm and final tilt 0.00173°. Maximum neighboring base motion was 8.569 µm without a detected finger or target contact on any neighbor. The two tilted returns below needed guarded feed during release.

### Supported release and withdrawal

In [seatY](seatY/cycle/stop.json) the first supported hold ended with 48.99 mN on the floor. At fixed arm height the foot rose to 53.38 µm and the grip and support were both below requirements at 1989. A [closed effort reduction](preloadY/cycle/stop.json) instead raised the foot to 63.36 µm. [Refeeding with lower effort](handoffY/cycle/stop.json) crossed the wall. The closed preload branch remains excluded.

The new release uses the measured supported state, then a smooth 30-command width increase. Only while both fingers still carry at least 28 mN and support is outside its band can the robot take the next prechecked vertical feed increment. The flange travel plus rotational lever-arm bound must leave the 17 µm combined rest distance. The [Y](followY_prefix.log) and [X](followTouch.log) checks covered 186 and 155 joint/width combinations respectively, truncating at the first predicted rigid-payload floor contact. In the successful traces the arm made five or four small downward corrections. The controller monitors actual loss of both support sources on every physics tick, including opening. An interval of zero floor reaction occurred while opposed grip remained sufficient. Confirm zero finger load before withdrawal. Wait 18 open commands, retract vertically over 70 commands, then assess the 20 equally spaced terminal samples from 80 control commands. There is no additional correction to the released vial.

| Registered local return | Y residual | Deflected X |
|---|---:|---:|
| Final step and wall time | 2752, 55.44 s | 2812, 54.15 s |
| Opposed grip to seating, maximum endpoint motion after hold | 0.072 mm | 0.100 mm |
| Minimum immersed round clearance during placement | 27.207 µm | 28.100 µm |
| Minimum immersed GPU shaft clearance during placement | 26.820 µm | 22.693 µm |
| Base-center height before release | 45.351 µm | 44.569 µm |
| Lowest foot point before release | 27.164 µm | 23.921 µm |
| Floor load before release | 48.99 mN | 55.48 mN |
| Tilt before release | 0.225° | 0.256° |
| Supported terminal samples | 20/20 | 20/20 |
| Minimum terminal shaft margin using the existing final check | 53.269 µm | 119.816 µm |
| Terminal two-end excursion | 2.426 µm | 2.463 µm |
| Maximum nearby base motion | 8.561 µm | 8.559 µm |

The successful entries did not straighten the tube substantially during descent. Most straightening took place as the load transferred and the fingers opened. No result demonstrates reliable passive wall guidance, scanner return, edge insertion or full-inventory placement. Contact reports, free-body poses and the precise ground clearance used for guarded feed are simulator observations. The measured slider/velocity feedback needs independent actuator and encoder capability on the real gripper. The current geometry and effort schedules are deterministic robot commands. No physical sensing equivalence has been established.

### Edge return from the measured hold

The [edge planning script](edge_return.py) uses the station return and full-stock replay functions with each actually held vial. There are 374 checks per geometric approach and 288 more at the two jaw widths before retiming. Y B1 reached the center between measured guide faces at (0,−0.25) mm. [Y C10](return_y.log) was obstructed by the rail at (0,+0.25) and (0,+0.125) mm. The lattice point (0,0) cleared. [X C10](return_x.log) cleared at (0,+0.25) mm.

The first [B1 attempt](edgeMouthYB1/time) timed out after 57.37 s while still 5.64 mm above the slot. The follow-up uses the [station arm time law](entry_timing.py) with its 0.18 s ramp, 0.54 rad/s ceiling and a checked maximum flange speed below 50 mm/s. At each reset the held measurements must match the stored reference before issuing any return movement.

An audit found that the early diagnostic runner logged actual immersion without applying the station's separate projected full-depth test at the end of alignment. The [alignment review](align.py) reconstructs the exact preceding measurement at the first command that reaches the alignment waypoint. The new runner applies that test before issuing the command and checks the 2 mm feed-start band before feeding. A failed projection invalidates further motion as qualification evidence. The projection uses the current held attitude. Actual wall overlap is measured separately. The three registered F5 returns above had positive projections of 39.816 µm upright, 63.320 µm for the tilted Y residual and 43.549 µm for the tilted X residual. Measured feed-start gaps were 2.0274, 2.0282 and 2.0278 mm.

| Local return | Held tilt | Full-depth round projection above mouth | Result |
|---|---:|---:|---|
| [Y B1](rampYB1/cycle/stop.json) | 0.284° | +4.936 µm at 1176 | First 0.703 mm of rounded tip entered. Continued in a separate guarded replay. |
| [Y C10](rampYC10/cycle/stop.json) | 0.231° | −393.823 µm at 1172 | Excluded before descent. The historical 0.679 mm of tip entry gives no credit. |
| [X C10](rampXC10/cycle/stop.json) | 0.640° | −276.995 µm at 1184 | Excluded before descent. The historical 0.513 mm of tip entry gives no credit. |

The [guarded Y B1 replay](guardedYB1/cycle/stop.json) repeated the alignment check online and reached 6.791 mm immersion at step 1336 in 48.93 s. The minimum immersed prism margin on return was 73.997 µm. At cutoff it was 75.262 µm, with 0.0343° tilt. Lateral reaction was negligible. Maximum endpoint motion after hold was 0.162 mm.

The [half-depth replay](middleYB1/cycle/stop.json) completed through step 1412 in 51.64 s. The bottom entered 14.505 mm of the 28.6 mm guide. The final tilt was 0.0708° and the final GPU shaft margin was 140.152 µm. Over the descent the minimum prism margin was 73.997 µm. Minimum normal forces on return were 133.31 and 123.37 mN. Maximum endpoint motion after hold was 0.231 mm. No neighboring contact or material lateral reaction was detected. This is a free vertical approach with the actual live vial from the same hold.

Two longer pre-release attempts, [deepYB1](deepYB1/time) and [depthYB1](depthYB1/time), timed out at 1167 and 1329. Neither establishes greater depth. The pickup, 60 holds and alignment are replayed from the start for each horizon. No edge feed, release or seated withdrawal was verified.

## Verification and remaining work

The [index](evidence.json) pairs the 12 original failure records with their respective 32/64 controls in `translated_comparison`. The 138 fresh simulator processes include 111 native observations with a recorded stop and 18 early diagnostic observations. Many end at the first physical failure. Four early instrumentation errors and five timeouts remain inconclusive. The longest measured process including termination was 57.53 s. All local runs used GPU 0 or 1. No run used more than one GPU. At most two ran concurrently. The [27 CPU tests](tests4.log) cover the motion schedule, measured retention, terminal support and the existing grip and insertion checks.

The final [online F5 replay](verifiedRim/time) timed out after 57.36 s at step 2576 during terminal sampling. All logged base positions, axes, wall forces and floor reactions matched the complete uprightSeat run up to that step. Its incomplete samples have no terminal verdict. The independent [CPU command replay](check_commands.py) re-executed the current control logic on seven archived histories separately, including both guarded B1 prefixes. It verified every return command, width, phase and effort against the log and recovered all 20 samples and identical terminal decisions for each of the three complete F5 returns. It also [stopped both rejected C10 returns](check_commands_7.log) at the original pre-descent boundary. This adds no GPU or inventory coverage.

1. **K3 exit.** Reduce torque around the loaded contact line while preserving guide clearance. The late braking, pre-lean, translations and counter-rotation failed. The first targets for a changed grip are reduced angular velocity at 787 and low angular impulse during 788–804.
2. **B1 and C10 handoff.** Keep the tilt and offset history through a feedback-controlled alignment above the mouth. At C10, separate flange tracking from slider movement before any descent. For B1 the earlier 32/255 ramp resolved initial load transfer, but the full lift remains unverified at 255 iterations. Validate release at an edge before attempting any scanner return or full stock.
3. **Stock and installation.** Preserve the nominal one-vial and 199-vial matrix and the distinct source and destination requirement. None of the local trials is a station acceptance run. Sustained wall guidance with an initially tilted tube remains open. A new run on physical hardware is outside the scope of this work.

## Reproduction

Run from the repository root. The shell inherits the repository environment, selects one GPU and creates an independent layer from the requested installation. Use a fresh name for every replay. A nonzero process exit, missing stop record or timeout is inconclusive. Earlier experiments may reach stricter stops on the current observer. Use the original logs to inspect historical outcomes. The saved route is a robot program and an expected starting measurement, never a way to initialize an in-flight payload.

```bash
source env.sh
N=MyResults/M2/grip_insertion_20261212
D=MyResults/M2/contact_calibration_20261212
T=tasks/automatic_sorting_station
run_id=$(date +%Y%m%d_%H%M%S)
bash "$D/host.sh" -m unittest test_m2_contact_motion test_m2_retention test_m2_insertion test_m2_grip_command
PROFILE=64 taskset -c 0-47,96-143 bash "$N/diagnose.sh" 0 "k3_${run_id}" y A/K3 "$N/compareYK3.json"
PROFILE=255 taskset -c 0-47,96-143 bash "$N/diagnose.sh" 0 "k3_high_${run_id}" y A/K3 "$N/compareYK3.json"
PROFILE=64 taskset -c 0-23,96-119 bash "$N/diagnose.sh" 0 "torque_k3_${run_id}" y A/K3 "$N/torqueK3.json"
PROFILE=64 taskset -c 24-47,120-143 bash "$N/diagnose.sh" 1 "torque_b1_${run_id}" y A/B1 "$N/torqueB1.json"
PROFILE=255 taskset -c 24-47,120-143 bash "$N/diagnose.sh" 1 "phase_${run_id}" y A/B1 "$N/phaseB1.json"
PROFILE=255 taskset -c 24-47,120-143 bash "$N/diagnose.sh" 1 "close_${run_id}" y A/B1 "$N/phaseCloseB1.json"
PROFILE=64 taskset -c 24-47,120-143 bash "$N/diagnose.sh" 1 "phase64_${run_id}" y A/B1 "$N/phaseHoldB1.json"
PROFILE=64 taskset -c 0-23,96-119 bash "$N/diagnose.sh" 0 "taper_${run_id}" y A/K3 "$N/taper_y/pair.json"
PROFILE=64 taskset -c 0-23,96-119 bash "$N/diagnose.sh" 0 "lead_taper_${run_id}" y A/K3 "$N/taper_lead/live.json"
PROFILE=64 taskset -c 0-47,96-143 bash "$N/diagnose.sh" 0 "exit_${run_id}" y A/K3 "$N/trimLevelYK3.json"
PROFILE=64 taskset -c 0-47,96-143 bash "$N/diagnose.sh" 0 "b1_${run_id}" y A/B1 "$N/slowY/checkYB1.json"
PROFILE=64 taskset -c 0-47,96-143 bash "$N/diagnose.sh" 0 "c10_${run_id}" y B/C10 "$N/slow_c/earlyYC10.json"
PROFILE=64 taskset -c 0-23,96-119 bash "$N/diagnose.sh" 0 "edge_${run_id}" y A/B1 "$N/guarded_y/checkYB1_100.json"
PROFILE=64 taskset -c 24-47,120-143 bash "$N/diagnose.sh" 1 "middle_${run_id}" y A/B1 "$N/middle_y/checkYB1_100.json"
PROFILE=64 taskset -c 0-23,96-119 bash "$N/diagnose.sh" 0 "restored_${run_id}" y A/K3 "$N/restored_y/live.json"
PROFILE=64 taskset -c 24-47,120-143 bash "$N/diagnose.sh" 1 "deep_${run_id}" y A/B1 "$N/deep_y/checkYB1_100.json"
PROFILE=registered taskset -c 0-47,96-143 bash "$N/diagnose.sh" 0 "rim_${run_id}" nominal A/F5 "$N/upright_feed/upright_touch.route"
PROFILE=registered taskset -c 0-47,96-143 bash "$N/diagnose.sh" 0 "seat_y_${run_id}" nominal A/F5 "$N/seatY_finish.route"
PROFILE=registered taskset -c 0-47,96-143 bash "$N/diagnose.sh" 1 "seat_x_${run_id}" nominal A/F5 "$N/touch_finish.route"
bash "$D/host.sh" "$N/summary.py" "k3_${run_id}" "b1_${run_id}" "seat_y_${run_id}" "seat_x_${run_id}"
```

The CPU screen and measurement commands below use the saved development trials. The mirrored B1/C10 path comes from the archived corner side grip, the K row from the original oblique family and the alternate equal-height pinch. The controller fields and actual joint paths are in each run's route.json. The pressure, motion and contact logs are under cycle. All generators below use fresh output names except the plotter, which rebuilds the local PNGs from the archived data.

```bash
bash "$D/host.sh" "$N/transfer.py" "side_${run_id}" y A/B1=sideLeadB1.json B/C10=sideLeadB1.json
bash "$D/host.sh" "$N/egress.py" "offset_${run_id}" y A/K3=trimLevelYK3.json
bash "$D/host.sh" "$N/egress.py" "guided_${run_id}" y --guided A/K3=torque_y/minimum.json
bash "$D/host.sh" "$N/pivot.py" "pivot_${run_id}"
bash "$D/host.sh" "$N/tangent.py" "tangent_${run_id}"
bash "$D/host.sh" "$N/rib_balance.py" "torque_${run_id}"
bash "$D/host.sh" "$N/egress.py" "brake_${run_id}" y --brake A/K3=torque_y/minimum.json
bash "$D/host.sh" "$N/prelean.py" "mass_${run_id}"
bash "$D/host.sh" "$N/prelean.py" "restore_path_${run_id}" --recenter
bash "$D/host.sh" "$N/taper_pair.py" "taper_path_${run_id}"
bash "$D/host.sh" "$N/transport.py" "vertical_${run_id}" x --slow-rise centerXC10 preXB1
bash "$D/host.sh" "$N/transport.py" "carry_${run_id}" y --slow-prefix checkYB1 earlyYC10
bash "$D/host.sh" "$N/edge_return.py" "edge_return_y_${run_id}" y checkYB1 earlyYC10
bash "$D/host.sh" "$N/edge_return.py" "edge_return_x_${run_id}" x centerXC10
bash "$D/host.sh" "$N/entry_timing.py" "timing_y_${run_id}" y checkYB1_100 earlyYC10_0
bash "$D/host.sh" "$N/entry_timing.py" "timing_x_${run_id}" x centerXC10_100
bash "$D/host.sh" "$N/entry_timing.py" "straight_${run_id}" y checkYB1_100 --shaft
bash "$D/host.sh" "$N/entry_timing.py" "middle_route_${run_id}" y checkYB1_100 --middle
bash "$D/host.sh" "$N/entry_timing.py" "deep_route_${run_id}" y checkYB1_100 --entry
bash "$D/host.sh" "$N/entry_path.py" "entry_${run_id}" y_only after_touch upright_touch
bash "$D/host.sh" "$N/short_seat.py" "feed_${run_id}" "entry_${run_id}" y_only after_touch upright_touch
bash "$D/host.sh" "$N/inspect_trial.py" edgeRampYK3 balanceYK3 edgeRampYB1 checkYB1
bash "$D/host.sh" "$N/prism.py" prismUpright uprightSeat seatYFinish seatXFinish repeatYB1 repeatYC10
bash "$D/host.sh" "$N/summary.py" onset64YK3 onset255YK3 levelYK3 preYK3 trimLevelYK3 repeatYB1 repeatYC10 centerXC10
bash "$D/host.sh" "$N/check_commands.py"
bash "$D/host.sh" "$N/evidence.py" > "/tmp/m2_${run_id}.json"
bash "$D/host.sh" "$N/inspect_moments.py" > "/tmp/moments_${run_id}.json"
bash "$D/host.sh" "$N/moment_plot.py"
bash "$D/host.sh" "$N/handoff_plot.py"
bash "$D/host.sh" "$N/curves.py"
```
