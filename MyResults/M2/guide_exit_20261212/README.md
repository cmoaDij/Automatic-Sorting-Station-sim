# M2.2 edge extraction and M2.3 return to the source slot

[Decision log](PLAN.md) · [Native evidence](evidence.json) · [Guide exit](exit.png) · [Compression and inventory](compression.png) · [Earlier local experiments](../grip_insertion_20261212/README.md) · [Original twelve controls](../contact_calibration_20261212/MOTION.md#twelve-translated-dense-paths)

## What was reproduced

Each of the twelve translated cases now has an individual pickup trajectory and a fresh, independent repeat through step 1332. This is local evidence under GPU PGS at 480 Hz with 120 Hz robot commands, 32 solver partitions and 64 minimum position iterations. Each case keeps the target and **all five immediately adjacent vials** throughout the run. The physical records are specific to these neighbors, robot installation and program. The full CAD screen uses all rack positions. A separate 199-vial startup demonstrated that this 32/64 configuration cannot qualify the full inventory.

Every selected replay has 60 stationary physics observations, 60 measured airborne hold commands (0.5 s), an additional 12.545 mm commanded rise and the first 20 of 112 lateral commands toward the scanner, about 1.06 mm. The smallest base-center height during hold was 7.337 mm above the mouth. No monitored neighboring vial registered force against either finger or the target. Maximum relative neighbor displacement was 5.853 µm. Contact-and-motion history is continuous. The only commanded bodies are the arm and its two sliders. The runner checks the final measured grip from the pickup run before extending the fresh replay. It never writes that grip to the vial.

All rows passed the existing two-end 0.85 mm test against the first airborne hold in the measured finger frame. Both finger normal forces stayed at or above 28 mN even during renewed support after first unloading. The lowest floor vertex, the immersed round profile, the clipped GPU shaft and the reported side separations stayed nonnegative. These observations do not establish repeatability under arbitrary mounting or physical tolerances. The least prism clearance was only 0.261 µm on X A/B1. Only 0.015 mm of the retention allowance remained on X B/C10.

## Results by installation and controller

The prior column gives the original first negative floor gap in µm or the rejected endpoint excursion in mm. The positive clearance columns are minima in µm. Pad is the weaker native minimum in mN from first load transfer through hold. End is maximum endpoint motion relative to the first hold. Carry is the corresponding maximum after step 1140. Tilt is relative to the slot axis at the end of hold. The linked files identify the selected commands, with raw physics and robot samples in the adjoining cycle directory.

| Installation | Address | Prior | Route | Floor | Prism | PhysX side | Pad | Lift mm | End mm | Carry mm | Tilt ° |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| X +5 mm | A/K2 | −1.289 µm | [postXK2](postXK2/route.json) | 16.948 | 5.211 | 5.782 | 75.570 | 36.028 | 0.668 | 0.286 | 2.708 |
| X +5 mm | A/K3 | −0.848 µm | [postXK3](postXK3/route.json) | 16.907 | 6.190 | 6.494 | 75.008 | 36.039 | 0.829 | 0.457 | 3.156 |
| X +5 mm | A/K5 | −1.765 µm | [postXK5](postXK5/route.json) | 16.903 | 6.193 | 6.497 | 75.230 | 36.032 | 0.806 | 0.330 | 2.927 |
| X +5 mm | B/K6 | 2.625 mm | [carryTrimX](carryTrimX/route.json) | 16.192 | 5.439 | 6.436 | 54.038 | 36.019 | 0.698 | 0.354 | 2.881 |
| X +5 mm | A/B1 | 3.001 mm | [slideB1X](slideB1X/route.json) | 2.053 | 0.261 | 0.830 | 31.583 | 36.035 | 0.397 | 0.289 | 0.253 |
| X +5 mm | B/C10 | −8.576 µm | [slideColumnX](slideColumnX/route.json) | 16.722 | 2.515 | 2.708 | 75.947 | 36.053 | 0.835 | 0.240 | 3.270 |
| Y +5 mm | A/K2 | −1.308 µm | [postYK2](postYK2/route.json) | 16.951 | 6.565 | 6.325 | 76.544 | 36.030 | 0.777 | 0.295 | 2.834 |
| Y +5 mm | A/K3 | −1.725 µm | [carry](carry/route.json) | 16.906 | 6.152 | 6.473 | 76.911 | 36.038 | 0.792 | 0.137 | 3.039 |
| Y +5 mm | A/K5 | −1.572 µm | [postYK5](postYK5/route.json) | 16.901 | 6.173 | 6.510 | 75.300 | 36.031 | 0.729 | 0.324 | 2.832 |
| Y +5 mm | B/K6 | 2.826 mm | [carryTrimY](carryTrimY/route.json) | 16.193 | 6.526 | 7.164 | 52.856 | 36.014 | 0.824 | 0.283 | 3.091 |
| Y +5 mm | A/B1 | −3.031 µm | [slideB1Y](slideB1Y/route.json) | 2.752 | 7.281 | 0.762 | 43.214 | 35.963 | 0.401 | 0.450 | 1.019 |
| Y +5 mm | B/C10 | −2.884 µm | [slideColumnY](slideColumnY/route.json) | 15.278 | 2.610 | 2.618 | 77.652 | 36.043 | 0.783 | 0.262 | 3.412 |

These are twelve separate demonstrations. The route, installation and controller differ by row. The [readback](results.py) verifies the measured base, quaternion, floor, shaft and neighbor forces sample by sample against the first 1140 steps of each transport run. Maximum difference in summed finger loads was below 15 nN. It separately reconstructs the physical shaft using the [independent prism calculation](../grip_insertion_20261212/prism.py). The 32-sided shaft is wider than the round 11.8 mm CAD section by up to 28.548 µm in radius. The 12.1 mm cap stays above the guide. Keep the 12.095 mm opening and the original side bounds at the outer shell.

The [station retention check](../../../tasks/automatic_sorting_station/m2_retention.py) compares both ends against the first airborne hold at step 904. A second diagnostic compares against the **start of lift** at 616. The two references answer different questions. In the Y A/K3 example the station maximum was 0.792 mm, but motion relative to step 616 reached 1.355 mm during emergence. On X B/C10 it reached 1.375 mm. This swing and the remaining inclination matter for re-entry. No reference was reset during transport.

## Mechanical findings

### A/K3

[Guide exit curves](exit.png) show four matched controls on Y +5 mm. The earlier [force and moment study](../grip_insertion_20261212/README.md#rotation-as-the-last-guide-reaction-disappears) found that the closing couple had been balanced by the guide. After the final guide reaction, that couple rotated the foot into J3 even though the floor was already clear. All four commands use a shallow 16° inclination and equal CAD heights of 42.493 mm. The nominal bevel transition is 42.95 mm. Mass is 3.500 g. The measured center height is 24.761 mm.

| Y +5 mm A/K3 intervention | Angular velocity about rack Y at 804, rad/s | First rejection |
|---|---:|---|
| [Straight lift](../grip_insertion_20261212/torqueYK3/cycle/stop.json) | 0.371 | J3 at 805 |
| [Outward translation](../grip_insertion_20261212/brakeYK3/cycle/stop.json) | 0.244 | J3 at 811 |
| [Lean about rising foot](roll/cycle/stop.json) | 0.137 | J3 at 822, base still 0.059 mm below mouth |
| [Lean and translation](mix/cycle/stop.json) | 0.088 | 1.143 mm relative excursion at first hold, clear of J3 |
| [Combined with 0.764° follow](half/cycle/stop.json) | 0.088 | No fault through 60 holds, [repeated independently](repeat/cycle/stop.json) |

1. Use the measured opposed contact centers at step 760 to define a horizontal rotation axis in the rack frame, approximately (0.490, 0.872, 0). [line_turn.py](line_turn.py) computes a 1.186° rotation from the center of mass and pinch geometry. Turn about the nominal rising foot over 14–22 mm of travel. The IK solutions are robot targets. The actual foot remains free.
2. Translate the wrist 0.240 mm outward over 18–26 mm of travel. The 0.320 mm combination hit the YLow rail in the dense [CAD screen](mixed.log).
3. The measured in-jaw rotation of the combined control was 1.528° about the finger X axis. Rotate the wrist about the observed cap contact center over the final 6 mm of lift. [Full compensation](full/cycle/stop.json) touched J3 at 841. Half the measured rotation cleared it. On X A/K3 the transferred motion reached 1.106 mm. The additional measured 0.420° roll over the last 4 mm reduced this to 0.829 mm.
4. The reusable [GuideExit](../../../tasks/automatic_sorting_station/m2_guide_exit.py) preserves the separate IK operations. The [replication script](replicate.py) verifies the resulting Y A/K3 float32 commands against the original. The mirror transforms the rotation axis as an axial vector and swaps fingers. [B/K6](trimxK6/cycle/stop.json) still loaded J6 on both installations at 85 mN of flight effort. Using the 67 mN in-flight limit moved the base at step 824 away from J6 by 305 µm in rack X on X and 110 µm on Y. The alternative side and the extra early lean each touched J6.
5. [A quarter-turn of the same edge frame](column.py) worked on B/C10 after a new IK, wrist, stock and loaded aperture check. On Y the endpoint excursion was 0.904 mm. The measured extra 0.148° late turn reduced it to 0.878 mm. Applying the X A/K3 late turn of 0.420° reduced it to 0.783 mm. The X version uses the original half-follow. The prior X C10 control exceeded 0.85 mm during the additional vertical rise. The new grip retained the vial through that rise and short lateral move.

### A/B1

[Compression and support curves](compression.png) distinguish a negative solid clearance from a negative PhysX contact separation. Both reject a candidate. A submicrometre observation is model evidence with limited precision. It does not establish material indentation of that size. Float32 spacing near the 0.85 m floor is about 0.060 µm. The signed point and solid distances also refer to different parts of the contact update.

All four direct transfers of the K3 pose were outside the arm's inverse kinematics limits. The [diagonal search](diagonal.py) checked 135 apertures on each installation at the existing 45° heading. Only the 38° and 39° inclinations at the 0.239 mm tangent and 1.396 mm depth cleared the screening poses. At 38° the two CAD contact heights are both about 42.461 mm. The earlier 39° early-lift grip had intermittent unloading during renewed support. At 38° the Y grip can squeeze at fixed arm height with no commanded early rise. Holding the 39° geometry fixed on X did not cure the problem.

At step 366 on X, the [stationary 38° grip](diagX/cycle/stop.json) had a +4.342 µm minimum floor gap but −0.283 µm shaft clearance. The vial was leaning toward the X-low divider. The maximum measured arm tracking error at 364 was below 2 µrad. Lowering the initial limit to 60 mN left a negative reported separation of −1.971 µm, although [softX](softX/cycle/stop.json) completed a 0.201 mm hold and retained a +0.596 µm prism margin. The 80 mN and [metered closing](meterX/cycle/stop.json) controls still crossed the wall. The new [signed separation observer](strict.py) terminates immediately on this extra fault. Earlier histories were checked for the same condition in readback.

The [compression correction](compression.py) uses the 53.445 µm change in actual jaw width from 356 to 360 as the robot displacement scale. Increase a positive rack-X offset from closure command 9 to 14 and restore it to zero by 30. The estimated 223 µm full cap correction intersected the divider in CAD. The shorter stroke cleared all 180 width and loaded checks. At step 364 its prism margin improved from 7.82 to 25.24 µm. During the whole [X pickup](strokeX/cycle/stop.json) it stayed narrowly positive. The [Y pickup](diagY/cycle/stop.json) used no pulse on 32/64. The Y 32/255 comparison below cleared with the same pulse.

### What the controller can measure

The [motion generator](../../../tasks/automatic_sorting_station/m2_contact_motion.py) commands 7 mm ultimate gap. The side grips start at 10.60 mm on the K family or 10.75 mm on B1. Each slider starts with a 0.100 N ceiling, ramps to 0.125 N over closing commands 17–30 of 60, then trims to 0.085 N over 12 commands from the lift midpoint, except for B/K6 at 0.067 N. The mean ceiling is preserved by differential feedback starting at the first lift boundary, step 612. This uses the two slider positions and velocities, a 25 g slider mass and a 0.10 s critically damped response. It assumes both encoders and independent effort limits can be exposed by the hardware. That availability is unverified.

The mass center, contact patches, normal and friction forces, live vial quaternion, floor support, prism clearance, neighbor contact matrix and exact held-transform checks come from simulation. The compensation schedules are offline joint targets. A real implementation would require measured pose and grip estimates with characterized errors before authorizing descent. No stiffness, damping, friction, collision, physical dimension or real-robot control changes were made. The initial registered USD and prior studies are unchanged.

## Whole-inventory comparison and limits of transfer

The [passive launcher](stock/start.sh) creates a separate layer per start. It preserves the original 11.8 mm fixture and stock method, filling all cells except B/F6. It reads all 576 points of every foot relative to its moving box floor. The first sample has no readable contact force. All 199 vials had upward reactions even at the first negative gaps on 32/64.

| Installation | Solver partitions / minimum position iterations | Last tick | Minimum gap µm | Positive reactions | Wall s |
|---|---|---:|---:|---:|---:|
| X +5 mm | [32 / 64](stock/x64/cycle/report.json) | 3 | −2.098 | 398/398 | 21.84 |
| Y +5 mm | [32 / 64](stock/y64/cycle/report.json) | 3 | −2.150 | 398/398 | 21.63 |
| X +5 mm | [32 / 255](stock/x255/cycle/report.json) | 50 | 16.960 | 9751/9751 | 24.46 |
| Y +5 mm | [32 / 255](stock/y255/cycle/report.json) | 50 | 16.962 | 9751/9751 | 25.30 |

A1 through A5 in both racks crossed on the two 32/64 starts. No whole-inventory dynamic test followed those failed starts. The original registered solver also crossed in a separate [local Y B1 control](b1Reg/cycle/stop.json) at 8. On 32/255, three **five-neighbor** diagnostics have further evidence. None has a 0.5 s hold on this profile.

| Installation and case | Last action | Min foot µm | Min prism µm | Measured observation |
|---|---|---:|---:|---|
| Y +5 mm [A/K3](k3Close255/cycle/stop.json) | End of 60 closing commands at 552 | 16.830 | 142.227 | Floor still supports 18.91 mN |
| X +5 mm [A/B1](strokeXStart/cycle/stop.json) | First two lift commands at 620 | 2.768 | 1.930 | Zero floor force at 620, fingers 130.42 / 133.89 mN |
| Y +5 mm [A/B1](strokeYStart/cycle/stop.json) | First two lift commands at 620 | 5.451 | 2.649 | Zero floor force at 620, fingers 132.51 / 125.70 mN |

The uncorrected [Y A/B1 comparison](diagY255/cycle/stop.json) stopped at 366. The solver reported −1.722 µm at the X-low wall with 22.159 mN lateral force. The actual clipped prism still had +3.733 µm at that tick. The same short positive X correction as on the X installation left 12.972 µm of prism clearance at 366. Signed separation stayed positive through 620 on this trajectory. The confirmed 32/255 time through 620 was 56.95 s on X and 55.11 s on Y. A full pickup on this profile cannot be inferred from the faster 32/64 results.

## M2.3 return with the live vial

Every same-site trial starts by closing on the physical target. The reference for the geometry screen is the measured grip at step 1140. The runner first verifies that the live grasp matches. Before descending it projects the two ends of the straight shaft over the full 28.6 mm guide height. The plan can change the arm targets only. The tests are direct returns from hold. They do not include a scanner visit.

| 32/64 installation | Alignment result | Outcome |
|---|---:|---|
| Y +5 mm [A/K3](alignYK3/cycle/stop.json) | −302.173 µm at 1268 | Blocked above the opening. A [smooth stop](hoverStop/cycle/stop.json) exceeded 0.85 mm at 1252. |
| Y +5 mm [A/B1](alignB1/cycle/stop.json) | −193.807 µm at 1268 | No descent. The guide midpoint was blocked by the XLow rail, the half-offset was clear in CAD but failed in motion. |
| X +5 mm [A/B1](mouthB1X/cycle/stop.json) | +80.913 µm at 1268 | Entered at 1366 with 0.1085° tilt. Reached 3.033 mm depth and 0.1049° tilt at 1396. |

On X B1 the actual base moved from (−0.241, −0.423) mm at the end of hold to (−0.067, −0.302) mm at 1268. At the mouth it was (−0.034, −0.342) mm. At the end of the checked descent it was (−0.023, −0.335) mm. Peak measured motion in the gripper during return was 0.279 mm. Both fingers stayed above 78 mN during these return commands. The rounded foot still had 0.607 mm profile clearance. There was no measured wall reaction and the straight shaft had not entered the guide at 1396. Nothing in this trace proves self-centering, support, release or withdrawal. Two longer attempts ended at wall-clock limits. Their available pose and clearance samples matched the shorter completed trial.

The prior [nominal A/F5 live rim reaction](../grip_insertion_20261212/README.md#light-wall-contact-with-a-vertical-approach) measured 32.601 mN at step 1426, with a short 19.28 µm inward movement and rebound. It completed 20/20 supported terminal samples after withdrawal. The measured X bias was 100.127 µm. A matched tilted trial also moved inward with very little wall load. This is evidence of a light rub and eventual seating, with the cause of sustained correction still open. The earlier [Y A/B1 entry](../grip_insertion_20261212/README.md#edge-return-from-the-measured-hold) reached 14.505 mm with a different grip and a transient supported pad dip. It does not extend the new B1 entry.

## Verification boundary

| Nominal role | Sparse | Dense |
|---|---:|---:|
| Accepted pickup addresses | 0/200 | 0/200 |
| Accepted insertion addresses | 0/200 | 0/200 |

No nominal combination is credited to this work. All 800 remain unverified for full acceptance. The twelve shifted cases were planned and tested separately. They cover six distinct addresses in two installations. Neither the four earlier corner controls nor nominal F5 counts toward this matrix. No scan round trip, sealed evaluation, training, publication or real robot operation occurred.

The most useful next check is the first 32/255 lift under the full supported inventory. It needs the same uninterrupted physics history, measured grip and 0.5 s hold. The five-neighbor 620-step runtime already approaches the short-run limit. Preserve the actual startup, position iterations, contact monitoring and time limits when reducing simulator overhead. For insertion, measure the first straight-shaft interaction on the X B1 return, then the supported release. At K3 the live attitude changes enough during alignment to prevent descent even when the planned rigid payload clears. The return motion must first reduce that angular excursion without a pose reset.

## Reproduction

Use the repository root and a fresh name for each run. The runner selects the current checkout, starts one headless Isaac Sim 5.1 replica and limits the simulator group to 57 seconds plus two for termination. GPU IDs 0 and 1 were used, at most two concurrently. Read the time file and cycle/stop.json together. A clean process exit can describe a detected physical fault. The first 66 local motion launches and four 199-vial starts were all below 60 s including startup and shutdown. Three motion timeouts were inconclusive. The longest was 57.47 s. The first Y C10 follow run completed in the simulator but its parent shell was edited in flight and produced a parse error afterward. Its two clean independent replays were [riseColumnY](riseColumnY/time) and [slideColumnY](slideColumnY/time).

```bash
source env.sh
D=MyResults/M2/contact_calibration_20261212
N=MyResults/M2/grip_insertion_20261212
G=MyResults/M2/guide_exit_20261212
id=$(date +%Y%m%d_%H%M%S)
bash "$D/host.sh" -m unittest test_m2_guide_exit test_m2_contact_motion test_m2_retention test_m2_insertion test_m2_grip_command
bash "$D/host.sh" "$G/results.py" | cmp - "$G/evidence.json"
```

The [30 host tests](tests.log) use CPU fixtures. The [plots](plot.py) use the actual saved GPU traces. To regenerate geometric screens from the recorded loads, use the following examples. The K3 equality check covers all float32 ascent commands. The diagonal scan and compression screen are separate because the latter uses the measured fault from the stationary grasp.

```bash
bash "$D/host.sh" "$G/replicate.py" "check_y_$id" y A/K3 A/K2 A/K5 B/K6
bash "$D/host.sh" "$G/phase_match.py" "match_x_$id" xK3 xK3
bash "$D/host.sh" "$G/edge_screen.py" "side_y_$id" y A/B1 B/C10
bash "$D/host.sh" "$G/column.py" "rotate_y_$id" y "side_y_$id/BC10_2.json"
bash "$D/host.sh" "$G/phase_match.py" "match_y_$id" columnY xK3
bash "$D/host.sh" "$G/diagonal.py" "diagonal_x_$id" x
bash "$D/host.sh" "$G/compression.py" "pulse_x_$id" diagX
bash "$D/host.sh" "$G/compression.py" "pulse_y_$id" diagY255
bash "$D/host.sh" "$N/transport.py" "../guide_exit_20261212/carry_$id" x --slow-prefix ../guide_exit_20261212/strokeX
bash "$D/host.sh" "$N/edge_return.py" "../guide_exit_20261212/entry_$id" x ../guide_exit_20261212/strokeX
```

Use the route links in the table to replay a particular local case, substituting its installation letter and address. Each example below is independent. Keep the stock and controller evidence separate.

```bash
PROFILE=64 taskset -c 0-23,96-119 bash "$G/diagnose.sh" 0 "k3_$id" y A/K3 "$G/carry/route.json"
PROFILE=64 taskset -c 0-23,96-119 bash "$G/diagnose.sh" 0 "b1_$id" x A/B1 "$G/slideB1X/route.json"
PROFILE=64 taskset -c 0-23,96-119 bash "$G/diagnose.sh" 0 "mouth_$id" x A/B1 "$G/mouthB1X/route.json"
PROFILE=255 taskset -c 24-47,120-143 bash "$G/diagnose.sh" 1 "load_$id" y A/B1 "$G/strokeYEnd/route.json"
taskset -c 0-23,96-119 bash "$G/stock/start.sh" 0 x 64 "check_x64_$id"
taskset -c 24-47,120-143 bash "$G/stock/start.sh" 1 y 255 "check_y255_$id"
```

The evidence index enumerates local motion directories. Compare the original archive before creating additional local runs. Retain failed trajectories, logs, command lines and time records when creating derivatives.
