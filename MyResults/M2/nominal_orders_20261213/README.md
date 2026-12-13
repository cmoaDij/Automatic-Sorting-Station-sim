# Labelled orders and reciprocal transfer development

[Actual development coverage and prospective matrix](PILOTS.md)

[Initial decisions and hypotheses](PLAN.md) · [Order list](nominal/orders.json) · [Grip and side reaction](lift.png) · [Raw comparison](lift.json) · [Full inventory and scanner results](../full_contact_20261212/README.md)

The registered scene and M2.1 contact calibration remain unchanged. The 199-body M2.1 fixture populates missing slots from a single body reference, which duplicates A0101 among the additions. The [new derivative](stock.py) keeps 115 existing bodies and adds 85 internally referenced bodies with their own QR mesh UVs and expected identities. It points each initial slot relation at the moving box. It uses the same geometry, mass, support depth, mesh, pads and materials. The registered sparse configuration runs at 8 partitions and minimum 1 position iteration. [Dense](nominal/dense.usda) inherits M2.1's 32 and 255 overrides. Both use 480 Hz GPU PGS and 120 Hz control. The two profiles are always reported separately.

## Coverage and inventory

The list contains 200 distinct cross-rack orders. F5 and F6 exchange columns, preserving the established B/F6 vacancy for A/F5. Other addresses retain their row and column. The role pairing avoids deleting a source neighbor or freeing a destination neighbor. The planned sparse order has just the source. Dense orders start with every position occupied except the specified destination. The same source prim must be tracked after picking. The manifest proposes two fresh starts per order for repeatability. It is a development plan, pending qualification of the controller before the acceptance run. No pilot is a retroactive pass. The nominal acceptance matrix is still 0/200 credited in each of the four categories.

The [label test](nominal.log) checked addresses and decoded all 200 image tiles at the UV extents from the USD. This is a host check, independent of the actual rendered scanner. The early fixture and labels folders are incomplete generation attempts. The pilot host stage-selection attempt also failed when different inventory edits persisted across USD opens in one Python process. [Session-layer selection](prepare.py) isolates these tests. The [corrected check](center.log) exercised both inventory sizes for A/F5, B/F6 and B/A1, including a vacant prototype address. The two centered pickup approaches each cleared 127 CAD configurations. The [A/F5 sparse control](../full_contact_20261212/orderAF5Moment/prefix.json) matched all 50 startup states and 760 motion transforms under the new labels. One of the sums of pad force differed by 0.119 µN.

## B/F6 pickup under load

The original 6 N drive ceiling gave [a wall crossing](../full_contact_20261212/orderBF6Hold/cycle/stop.json) at 626. The [reproduction](../full_contact_20261212/orderBF6Repro/prefix.json) matched all 626 physics samples. The last positive solver separation was 42.463 µm before integration. Following the step, both the round profile and the GPU collision prism crossed the side by 10.158 and 13.864 µm respectively. Floor clearance was still 54.78 µm. This was the first measured side reaction. It occurred during the first 0.1 mm of unloading the base.

Each comparison starts with the same source, passive phase, complete open approach and original width program. Values at 612 are measured on the last squeeze dwell tick. The two slower and lower-force controls below continued to the same commanded position, about 17.5 mm above the floor. Time values include launch and exit. The controls deliberately end early and have no holding credit.

| Controller | Pad normal sums at 612, N | Y projections, magnitudes at 612, N | Minimum prism, µm | Loaded side ticks | Stop tick | Wall s |
|---|---|---|---:|---:|---:|---:|
| [6 N](../full_contact_20261212/orderBF6Moments/cycle/stop.json) | 0.893 / 1.030 | 0.596 / 0.630 | −13.864 | 1 | 626 | 32.62 |
| [0.65 N](../full_contact_20261212/orderBF6Limited/cycle/stop.json) | 0.893 / 1.030 | 0.596 / 0.630 | −9.458 | 1 | 626 | 30.65 |
| [6 N, twice the lift duration](../full_contact_20261212/orderBF6Slow/cycle/stop.json) | 0.893 / 1.030 | 0.596 / 0.630 | +14.455 | 152 | 908 | 38.92 |
| [0.30 N](../full_contact_20261212/orderBF6Half/cycle/stop.json) | 0.456 / 0.484 | 0.284 / 0.291 | +42.065 | 0 | 760 | 37.84 |

The slider command, the sum of patch-normal magnitudes and the projected force along the closing direction are distinct. Contact normals on this pinch have different directions. At 612 the normal-force-weighted heights were 36.37 and 36.41 mm above the base, below the 42.95 mm bevel reference. The combined downward component was 73.27 mN, despite both pad centers being below the top bevel. At 622 the left and right friction components along vertical were 92.22 and 13.60 mN. About X, the finger friction moment of +676.0 µN m opposed −534.4 µN m from their normals. The remaining +141.5 µN m measured angular momentum rate preceded the Y displacement. The foot moved from +13.9 to +198.4 µm over four ticks. There was no wall force until 626.

At 0.65 N the first 624 poses and reaction sums were unchanged. The 0.30 N condition was selected from half the lower projected closing load. It reduced the X angular momentum rate at 622 to +23.5 µN m and Y offset at 626 to +123.8 µm. The stronger program also worked by doubling the time along the same path. Its early peak angular velocity remained high. Slower motion changed the timing of contact and improved geometric clearance without eliminating the lateral load. The results do not justify a single force limit for every slot.

| Uncut B/F6 pickup | Lift mm | Minimum opposing N | Peak two-end mm | Once clear mm | During hold mm | End tilt ° | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| [6 N, slower](../full_contact_20261212/orderBF6SlowHold/cycle/stop.json) | 36.004 | 0.864 | 0.186 | 0.0040 | 0.0034 | 0.0655 | 45.14 |
| [0.30 N, original speed](../full_contact_20261212/orderBF6HalfHold/cycle/stop.json) | 36.005 | 0.417 | 0.090 | 0.0070 | 0.0012 | 0.0474 | 38.96 |

Both fresh starts met the original 0.85 mm and 28 mN conditions and all 60 hold commands. These are two programs on one sparse source. The original-speed program had the larger shaft margin and no observed side reaction while carrying ample opposing load. Its measured grip was used for the scanner pilot. The [optical preflight](../full_contact_20261212/orderBF6Optical/prefix.json) reproduced all 1,140 pickup poses and continued to tick 1,200 in 46.02 s. The [reader path](bf6Carry.log) passed 6,826 loaded checks. The [hover prediction](predicted.log) passed 2,870 checks. The latter is an offline rigid estimate used only for collision screening. At the actual transition the original vial and the measured in-hand state determine each plan. The planner reads simulation-only contact, position, orientation and support signals. Validating an equivalent observation on the physical robot remains open.

## Reproduction

From the repository root, use fresh names. The stage generator writes a new derivative and validates its tiles. The pilot scripts load the checked-in `nominal` derivative. Compare the fresh stages with those files first. A stage in the same parent directory keeps the same relative asset references.

```bash
D=MyResults/M2/contact_calibration_20261212
W=MyResults/M2/full_contact_20261212
O=MyResults/M2/nominal_orders_20261213
tag=replay_$(date +%Y%m%d_%H%M%S)
bash "$D/host.sh" "$O/stock.py" "$O/${tag}stock"
diff -qr "$O/nominal" "$O/${tag}stock"
bash "$D/host.sh" "$O/prepare.py" "${tag}routes" B/F6 A/F5
r="$O/${tag}routes"
export FUNCTIONAL=1
bash "$W/full.sh" 1 "${tag}original" sparse B/F6 "$r/BF6_moment.json" 626
bash "$W/full.sh" 1 "${tag}limit" sparse B/F6 "$r/BF6_limit_moment.json" 760
bash "$W/full.sh" 1 "${tag}slow" sparse B/F6 "$r/BF6_slow.json" 908
bash "$W/full.sh" 1 "${tag}half" sparse B/F6 "$r/BF6_half.json" 760
bash "$W/full.sh" 1 "${tag}control" sparse A/F5 "$r/AF5_moment.json" 760
bash "$D/host.sh" "$W/prefix.py" sparseHold "${tag}control"
```

The first two commands with B/F6 are separate fault reproductions. Inspect the physical stop reason in each `cycle/stop.json` and the launcher status in `time`. A clean exit can record a physical rejection. Each diagnostic has a 58 s process guard and one second for forced termination. Run uncut commands once only after the corresponding checks pass. The second planner uses the actual chosen hold for clearance checks. Use fresh names on each run. No production inventory is written.

```bash
bash "$W/full.sh" 1 "${tag}slowHold" sparse B/F6 "$r/BF6_slow.json" accept-pickup
bash "$W/full.sh" 1 "${tag}grip" sparse B/F6 "$r/BF6_half.json" accept-pickup
bash "$D/host.sh" "$W/reader.py" "${tag}grip" "${tag}optical.json" A/F5
bash "$D/host.sh" "$O/hover.py" "${tag}grip" "${tag}optical.json"
bash "$W/full.sh" 1 "${tag}onset" sparse B/F6 "$W/${tag}optical.json" 1200
bash "$D/host.sh" "$W/prefix.py" "${tag}grip" "${tag}onset"
bash "$W/full.sh" 1 "${tag}sort" sparse B/F6 "$W/${tag}optical.json" accept-sort
```

After an uninterrupted supported seat, re-decode the stored pixels and confirm that the measured source body is in the new cell. Use the saved 480 Hz history for the plots.

```bash
bash "$D/host.sh" "$W/read_order.py" "${tag}sort"
bash "$D/host.sh" "$W/scanner_plot.py" "${tag}sort"
bash "$D/host.sh" "$W/settling.py" "${tag}sort"
```

## B/F6 to A/F5 after the reader

[Rendered frame](../full_contact_20261212/orderBF6Sort/cycle/reader_2.png) · [Re-decoded pixels](pixels.log) · [Flange tracking](error.log) · [Reconstructed slider motion](midpoint.log) · [Stopped before descent](../full_contact_20261212/orderBF6Sort/cycle/stop.json)

The 0.30 N attempt read B0606 at 8,140 and returned at 15,032 with 0.0464° tilt. Peak two-end displacement in the finger frame during the round trip was 0.0631 mm. The live trajectory passed 2,870 checks at 42.44 mm/s. The alignment check stopped the arm at 19,168 after 389.94 s with the foot still 23.857 mm above the mouth. The projected worst clearance through the full depth was −0.468 µm. This was a predicted interference, with no actual wall contact or insertion. The outer launcher terminated during the return. The independent timer and simulator continued and recorded exit 0 and the physical rejection.

The [midpoint reconstruction](midpoint.py) uses both measured rotations to express the finger midpoint in flange coordinates. From the returned hover to the new aperture the base moved only +1.341 µm along the closing axis in the finger frame. Both fingers together moved −153.040 µm relative to the wrist. The base therefore moved −151.723 µm in the flange. Between these endpoints arm tracking changed by 4.51 µm. Rigidly propagating an earlier measured grasp to a new position does not account for movement of both sliders when the drives are force-limited. A firm grasp with small slip can still miss an opening.

The full-width alternative keeps a 6 N effort ceiling. Slower acceleration is retained to avoid the immediate lift failure seen with the same force at ordinary speed. Its [optical short test](../full_contact_20261212/bf6StrongOptical/prefix.json) reached 1,488 in 54.10 s. All 1,428 initial poses and unordered contact patches matched the independent hold. Small differences in floating-point reductions are recorded separately. This optical comparison changes lift timing and grip effort together. The earlier pickup-only controls isolate timing and force.

```bash
bash "$D/host.sh" "$W/reader.py" "${tag}slowHold" "${tag}strong.json" A/F5
bash "$D/host.sh" "$O/hover.py" "${tag}slowHold" "${tag}strong.json"
FUNCTIONAL=1 bash "$W/full.sh" 1 "${tag}strongPrefix" sparse B/F6 "$W/${tag}strong.json" 1488
bash "$D/host.sh" "$W/prefix.py" "${tag}slowHold" "${tag}strongPrefix"
FUNCTIONAL=1 bash "$W/full.sh" 1 "${tag}strongSort" sparse B/F6 "$W/${tag}strong.json" accept-sort
bash "$D/host.sh" "$W/check_read.py" "${tag}strongSort"
bash "$D/host.sh" "$O/midpoint.py" orderBF6Sort "${tag}strongSort"
bash "$D/host.sh" "$O/return_error.py" orderBF6Sort "${tag}strongSort"
```

### Completed reciprocal transfer under higher effort

[Slider and base comparison](midpoint.png) · [Motion and camera](../full_contact_20261212/bf6StrongSort/motion.png) · [Pad and floor curves](../full_contact_20261212/bf6StrongSort/release.png) · [Final inventory](../full_contact_20261212/bf6StrongSort/order_result.json) · [Matched 1,488-tick prefix](../full_contact_20261212/bf6StrongSort/prefix.json)

The 6 N ceiling with doubled lift duration completed 21,332 motion ticks in 461.57 s. This is a ceiling on each slider drive. The actual weaker pad reached a minimum of 0.864 N in pickup and 1.157 N at measured carry commands after hold. The tube tilted to 86.21° for reading. The second image decoded B0606 at 8,428. The saved pixels reproduced that read. A missing background field warning did not obscure the code. At 15,320 the scanner round trip was over. From there to 19,456, the jaw midpoint changed +0.018 µm relative to the flange along the closing axis compared with −153.040 µm before. The vial base shifted −3.921 µm in the flange. The full-depth projection improved from −0.468 to +145.655 µm. These signed values compare the endpoints of this motion, not absolute accuracy of a real robot.

At first immersion the X and Y errors were −4.48 and −2.57 µm. Clearance to the clipped prism stayed at least 97.55 µm through insertion, with zero divider load. Initial upward support occurred at 20,474. At 20,540 it was 46.47 mN before opening. Both pads retained adequate load on all 14 opening ticks when the floor read zero. After vertical withdrawal the original B/F6 body was at A/F5 with 20/20 supported samples, 129.987 µm minimum terminal wall clearance and 0.552 µm maximum end excursion. Peak post-hold motion in the gripper was 0.0802 mm. Neither a force exception nor a guided-motion exception was needed here. One sparse development order cannot validate generalization to dense transport.

```bash
bash "$D/host.sh" "$O/align_plot.py" orderBF6Sort "${tag}strongSort"
bash "$D/host.sh" "$W/read_order.py" "${tag}strongSort"
bash "$D/host.sh" "$W/scanner_plot.py" "${tag}strongSort"
bash "$D/host.sh" "$W/settling.py" "${tag}strongSort"
```

## Labelled dense order from A/F5 to B/F6

[300-tick comparison](../full_contact_20261212/orderAF5DenseShort/prefix.json) · [Full pickup comparison](../full_contact_20261212/orderAF5DenseHold/prefix.json) · [Scanner path](dense_reader.log) · [Hover estimate](dense_hover.log) · [Feed and opening geometry](dense_entry.log)

All 199 bodies retained their positions and orientations through the same samples as the earlier fixture. There were 50 passive ticks before each motion. The 300-tick onset took 47.40 s. The uncut pickup took 152.41 s. The largest difference in summed pad force was 0.238 µN and all unordered contact patches matched. Both fingers first touched at 493. The minimum opposing load was 1.246 N and the minimum shaft margin was 2.025 µm. The held vial rose 36.010 mm, with 0.1293 mm maximum end motion and 0.00125 mm of motion through all 60 holding commands. No monitored pair force occurred. The other 198 bodies moved at most 10.07 µm relative to their respective boxes.

The 5,458 loaded checks produced the same scanner commands as the earlier unlabelled order. The rigid return estimate passed 2,870 geometry checks. The previous single-vial B/F6 entry and support samples were screened against these 198 bodies to test the planner. Those estimates supply no state to the physics solver. Both live entry and support must be measured anew.

```bash
export FUNCTIONAL=1
bash "$W/full.sh" 1 "${tag}denseStart" nominal A/F5 "$r/AF5_short.json" 300
bash "$D/host.sh" "$W/prefix.py" denseCenterOnset "${tag}denseStart"
bash "$W/full.sh" 1 "${tag}denseHold" nominal A/F5 "$r/AF5.json" accept-pickup
bash "$D/host.sh" "$W/prefix.py" denseCenterHold "${tag}denseHold"
bash "$D/host.sh" "$W/reader.py" "${tag}denseHold" "${tag}dense.json" B/F6
bash "$D/host.sh" "$O/hover.py" "${tag}denseHold" "${tag}dense.json"
bash "$D/host.sh" "$W/check_dense_entry.py" "${tag}denseHold" "${tag}dense.json"
python3 - "$W/${tag}dense.json" "$W/${tag}short.json" <<'PY'
import json, sys
with open(sys.argv[1]) as plan:
    [row] = json.load(plan)
with open(sys.argv[2], "x") as short:
    json.dump([row | {"open_prefix_ticks": 252}], short, indent=2)
PY
bash "$W/full.sh" 0 "${tag}opticalStart" nominal A/F5 "$W/${tag}short.json" 252
bash "$D/host.sh" "$W/prefix.py" denseReaderOnset "${tag}opticalStart"
bash "$W/full.sh" 0 "${tag}denseSort" nominal A/F5 "$W/${tag}dense.json" accept-sort
```

### Completed 199-vial optical transfer

[Same-body receipt](../full_contact_20261212/labelDenseSort/order_result.json) · [Path and actual optical image](../full_contact_20261212/labelDenseSort/motion.png) · [Weight transfer](../full_contact_20261212/labelDenseSort/release.png) · [Matched motion](../full_contact_20261212/labelDenseSort/old_prefix.json) · [Native shaft replay](../full_contact_20261212/labelDenseSort/hull.json)

One A/F5 to B/F6 order completed 18,308 physics ticks after a 50-step uncommanded start. The [measured run time](../full_contact_20261212/labelDenseSort/time) was 2,889.90 s with process exit 0. The [outer shell](../full_contact_20261212/labelDenseSort/launcher.json) had returned 143. Its isolated child session continued to normal completion. The 13,744 poses available before the previous unlabelled trial timed out all matched. The maximum difference among the summed normals was 0.238 µN. No dropped contact or capacity error appeared in the full GPU log. The later resident memory increases coincide with the live planning stages. The final resident memory was 7,109,180 KiB and the GPU allocation reported by Torch held at 22 MiB. Total device use around the last two samples was 10,102 MiB.

The original A0605 prim rose 36.010 mm and held for 60 commands. Peak in-hand end motion was 0.1293 mm through pickup, 0.00842 mm above the opening and 0.0751 mm after hold. The tilt at presentation reached 86.235°. The second real scanner frame decoded A0605 at 6,772. Independent decoding from the saved image confirmed that code. The renderer warned of a missing NuRec background field. The code and the held body were visible. The optical observation does not validate the background appearance.

At 12,296 the arm had returned to the source hover. The live plan cleared 2,870 checks. The projected margin over B/F6 was 144.16 µm. The base first entered at step 16,852 with offsets −4.43 and +8.97 µm. There was no measured divider reaction on this insertion. The submitted immersed prism had 98.24 µm minimum clearance in insertion. Across both pickup and placement the native hull retained at least 2.026 µm. The floor first reacted at 17,446 and carried 76.08 mN before opening. Three opening ticks had no floor reading while both pads were loaded. No unsupported weak tick occurred. The base origin rose briefly above the terminal height band under grip. After vertical withdrawal there were 20/20 supported samples with 128.904 µm minimum wall clearance. The computed end excursion was 0.0042 µm, below the resolution for making a physical accuracy claim.

The final independent inventory check resolved **all 199 original bodies** against the two moving racks. Only the ordered body changed cells. The 198 other bodies had at least 16.57 µm floor clearance, at most 10.07 µm displacement and zero measured contact with the target and pads. No relaxation was needed for this order. This is one nominal dense development order.

```bash
bash "$D/host.sh" "$W/check_read.py" "${tag}denseSort"
bash "$D/host.sh" "$W/shaft_audit.py" "${tag}denseSort/hull.json" "${tag}denseSort"
bash "$D/host.sh" "$W/read_order.py" "${tag}denseSort"
bash "$D/host.sh" "$W/scanner_plot.py" "${tag}denseSort"
bash "$D/host.sh" "$W/settling.py" "${tag}denseSort"
```

## Nominal pickup geometry

[Source-addressed routes](approaches.py) · [All 200 geometry checks](approach/pickup.jsonl) · [Configuration counts](approach.log)

The labelled stage has one body per address. The geometry check uses an identical reference mesh at the active source and an obstacle at each of the other 199 positions, including the distant future vacancy. This is a CAD calculation only. The physics runner selects the original addressed prim and starts with the work order's exact vacancy. The source QR, payload identity, arm and gripper are unchanged. For the four hinge corners the catalog uses the measured A/A1 wrist program, the B/A1 early rise, the A/A10 staged load and the original B/A10 mirrored path. B/F6 uses the slower lift. The corner and force experiments remain subject to physical qualification.

All 100 approaches on each rack passed, with **27,556 CAD configurations across 200 approaches**. This check covers the approach, closing stroke and nominal held transform under lift. It supplies no scanner or placement result. A/A10 in this catalog subsequently failed the dynamic shaft observation, illustrating why an available trajectory is only a candidate. New derived controls have their own evidence directories. Do not submit this catalog as accepted physics.

```bash
bash "$D/host.sh" "$O/approaches.py" "${tag}approach"
```

## Direct transfer without a scanner visit

The direct command uses the same loaded height over the source as on the reader return. The gripper rises vertically, holds for 15 control periods, then plans again from the measured grip. The measured wrist, vial and stock are used for checking or planning, never to set a gripped body pose. The order retains the live return, descent, support, release and withdrawal. Its receipt contains body positions and no optical reading. The simulation's vial pose, contact patches and exact other bodies are privileged measurements.

```bash
bash "$D/host.sh" "$W/reader.py" orderBF6SlowHold "${tag}direct.json" A/F5 --direct
bash "$D/host.sh" "$O/hover.py" orderBF6SlowHold "${tag}direct.json"
FUNCTIONAL=1 bash "$W/full.sh" 1 "${tag}directStart" sparse B/F6 "$W/${tag}direct.json" 1628
bash "$D/host.sh" "$W/prefix.py" orderBF6SlowHold "${tag}directStart"
FUNCTIONAL=1 bash "$W/full.sh" 1 "${tag}direct" sparse B/F6 "$W/${tag}direct.json" accept-direct
bash "$D/host.sh" "$W/prefix.py" "${tag}directStart" "${tag}direct"
bash "$D/host.sh" "$W/read_order.py" "${tag}direct"
bash "$D/host.sh" "$W/settling.py" "${tag}direct"
```

[Direct B/F6 to A/F5 record](../full_contact_20261212/directBF6/placement_result.json) · [Grip and support](../full_contact_20261212/directBF6/release.png) · [Matched 1,628-step rise](../full_contact_20261212/directBF6/prefix.json)

With the same slower 6 N drive, the sparse direct transfer completed 7,704 physical steps in 194.03 s, against 21,332 steps and 461.57 s with the optical visit. Maximum measured movement of either end after the initial hold was 0.0776 mm. Floor support was 57.096 mN before release, then dropped to zero while both pads were still loaded. It returned as the jaws opened. The final 20/20 samples were supported, with 123.861 µm minimum wall clearance and 0.944 µm movement. The body after release was the original B/F6 prim in A/F5. This controller comparison adds no new address.

### Adjacent source A/F6

[Short control](../full_contact_20261212/af6SparseContact/prefix.json) · [Hold](../full_contact_20261212/af6SparseHold/cycle/stop.json) · [Direct start](../full_contact_20261212/af6DirectOnset/prefix.json)

The 6 N baseline, original speed and new sparse A/F6 grip sustained at least 1.146 N opposed load. The 1,140-step hold trial lasted 46.61 s. Peak end movement was 0.268 mm including the guide, 0.0186 mm once clear, with 0.242° actual tilt after holding. The 760-step short check took 36.21 s. A prior [shell status anomaly](../full_contact_20261212/af6SparseShort/launcher.txt) is kept separately. All 50 initial and 760 moving poses matched. The direct rise cleared 104 configurations and a rigid transfer prediction passed 2,620 geometry checks. The 1,200-step short command reached the loaded rise in 38.06 s.

```bash
export FUNCTIONAL=1
bash "$W/full.sh" 1 "${tag}af6Short" sparse A/F6 "$O/approach/AF6.json" 760
bash "$W/full.sh" 1 "${tag}af6Hold" sparse A/F6 "$O/approach/AF6.json" accept-pickup
bash "$D/host.sh" "$W/reader.py" "${tag}af6Hold" "${tag}af6.json" B/F5 --direct
bash "$D/host.sh" "$O/hover.py" "${tag}af6Hold" "${tag}af6.json"
bash "$W/full.sh" 1 "${tag}af6Start" sparse A/F6 "$W/${tag}af6.json" 1200
bash "$D/host.sh" "$W/prefix.py" "${tag}af6Hold" "${tag}af6Start"
bash "$W/full.sh" 1 "${tag}af6Direct" sparse A/F6 "$W/${tag}af6.json" accept-direct
```

[Completed A/F6 to B/F5](../full_contact_20261212/af6Direct/placement_result.json) · [Observed force transfer](../full_contact_20261212/af6Direct/release.png) · [Startup and rise comparison](../full_contact_20261212/af6Direct/prefix.json)

The original A/F6 body reached B/F5 after 6,936 ticks in 167.31 s. Before insertion the projected full-depth margin was 140.70 µm. The base crossed the mouth at step 5,462 with horizontal offsets −4.60 and −3.64 µm. No divider reaction occurred during insertion. Maximum end motion after hold was 0.0577 mm in the jaw. The floor first reacted at 6,069 and carried 105.70 mN before opening. Support persisted on every opening tick. All 20 post-withdrawal samples were supported, with 109.51 µm minimum wall clearance and 0.151 µm maximum motion. This is a new direct order, without a camera read. No contact exception was needed.

```bash
bash "$D/host.sh" "$W/prefix.py" "${tag}af6Start" "${tag}af6Direct"
bash "$D/host.sh" "$W/read_order.py" "${tag}af6Direct"
bash "$D/host.sh" "$W/settling.py" "${tag}af6Direct"
```

## B/F5 handoff and arm settling at A/F6

The new 8/1 sparse B/F5 control stopped at 626 in 32.41 s. The [first lift](../full_contact_20261212/bf5Takeover/cycle/stop.json) exceeded the native shaft boundary by 21.652 µm with opposed loads of 0.990 and 1.233 N. The [slower lift](../full_contact_20261212/bf5Slow/cycle/stop.json) preserved 6 N, all 612 squeeze poses and all lift waypoints. It doubled the duration of the rise and completed 908 ticks in 36.95 s. The [uncut pickup](../full_contact_20261212/bf5SlowHold/cycle/stop.json) matched that prefix and completed 1,428 in 41.05 s. Rise was 36.002 mm, peak drift 0.185 mm, minimum pad load 0.857 N, native gap +2.448 µm and 60 hold commands. The departure control ran through 1,500 in 48.06 s.

The [first direct transfer](../full_contact_20261212/bf5Direct/cycle/stop.json) reached A/F6 and stopped in the final feed after 6,328 physics ticks and 145.86 s. Neither a divider nor a neighbor was pressing on the vial. Both pads remained loaded above 1.1 N. At 42.968 µm over the floor, the original guard left 25.968 µm of admissible travel over the 17 µm rest offset. [Offline projection](../full_contact_20261212/bf5Direct/projection.log) gave 32.897 µm for the next setpoint and 21.590 µm for completing the previous motion. Even the vertical component for the next step was excessive. The measured flange was still tracking its target.

The [waiting action](../full_contact_20261212/settle.patch) can repeat an already admissible setpoint. It rechecks the same conservative bound at each command and stops waiting on actual reaction, ability to resume, loss of clearance or the existing 15-command settling duration. It cannot open the fingers based solely on height.

The local control uses a fresh A/F6 grip in its own cell, selecting the label from an existing order only. The first entry reached 1,780 in 47.45 s. The original 55-command feed confirmed support after 46 commands in 56.04 s. The last unloaded command was 42. On that observed state the first inadmissible command was 46. Offering these two endpoints in succession reproduced the [original stop](../full_contact_20261212/af6Guard/cycle/stop.json) after 1,948 in 48.86 s. The [corrected control](../full_contact_20261212/af6WaitSupport/cycle/stop.json) matched [the entire prefix](guard_support.log). A single extra 8.33 ms command yielded 26.66 mN upward reaction. On step 2,076 it reached 103.86 mN with 32.08 µm gap and confirmed support in 48.71 s. The reduced control ends before opening. No same-cell trial or shortened command list counts as a cross-rack delivery.

### Observed weight transfer and the opening interval

On the [uncut B/F5 wait](../full_contact_20261212/bf5Wait/cycle/stop.json), all [6,328 original poses](bf5_wait_history.log) matched. The [force and clearance curves](../full_contact_20261212/support_wait.png) show the difference from the blocked decision. The same 8.33 ms hold at the existing setpoint produced 41.399 mN upward reaction on step 6,332. The opening started from 54.552 mN and 23.591 µm gap on step 6,392. The vial rose during opening. Its base height above the floor reached 82.54 µm on 6,420, then fell to 58.43 µm on 6,421. The pads were then at 26.09 and 15.68 mN with no floor reaction and a positive native gap. The old criterion stopped there after 163.01 s.

In the [revised observer](../full_contact_20261212/release.patch), a weak opening tick can be observed pending recovery only after the existing supported seat has been measured. The vial must remain upright in the guide without a floor or side crossing. The two ends must remain within 0.85 mm of the supported pose when the pads and floor are weak. A lift, transport, unseated feed or withdrawal cannot use that exception. A height reading is never taken as support. Both the original 47.5 µm band and an upward reaction must be recovered before the arm withdraws. Record every weak tick and any excursion outside the original seat band. Retain all 20 terminal checks. The [old decision replay](../full_contact_20261212/rebound_check.log) confirms that the recorded sample is still unsupported. The [in-place opening](../full_contact_20261212/af6OpenLoad/cycle/stop.json) reached 2,136 after 56.97 s with both pad normals zero, 16.58 µm floor gap and 34.73 mN upward reaction. The latter used a shortened feed and a different source.

The [complete B/F5 to A/F6 order](../full_contact_20261212/bf5Recover/placement_result.json) ended at tick 7,184 in 172.34 s on GPU PGS 8/1. The [original 6,421 poses](bf5_recovery_prefix.log) and summed forces matched. The opening lost floor load for 20 physics ticks. Only the last of them also had weak pads and lay outside the original seat band. At 6,422 the floor again supplied 18.28 mN. The arm withdrew after confirmed weight transfer. All 20 final samples of the original B/F5 body in A/F6 showed support, with 125.51 µm minimum side clearance and 1.68 µm of terminal motion. The [release trace](../full_contact_20261212/bf5Recover/release.png) shows this transient and [the longer trace](../full_contact_20261212/support_recovered.png) includes the one-command wait. This is a functional direct placement. It retains a strict exception and has no reader or dense inventory credit.

### Reproducing the direct B/F5 case

Use a new tag. The direct trial uses no camera. All earlier diagnostics and uncut attempts remain in their own directories. Reproduce the rejected commands before the corresponding treatments. A nonzero process code or a timeout is inconclusive.

```bash
source env.sh
O=MyResults/M2/nominal_orders_20261213
W=MyResults/M2/full_contact_20261212
D=MyResults/M2/contact_calibration_20261212
tag=feed_$(date +%Y%m%d_%H%M%S)
export FUNCTIONAL=1
bash "$W/full.sh" 1 "${tag}takeover" sparse B/F5 "$O/approach/BF5.json" 760
bash "$W/full.sh" 1 "${tag}slow" sparse B/F5 "$W/slowBF5.json" 908
bash "$W/full.sh" 1 "${tag}hold" sparse B/F5 "$W/slowBF5.json" accept-pickup
bash "$D/host.sh" "$W/reader.py" "${tag}hold" "${tag}direct.json" A/F6 --direct
bash "$D/host.sh" "$O/hover.py" "${tag}hold" "${tag}direct.json"
bash "$W/full.sh" 1 "${tag}start" sparse B/F5 "$W/${tag}direct.json" 1500
bash "$W/full.sh" 1 "${tag}blocked" sparse B/F5 "$W/${tag}direct.json" accept-direct
bash "$D/host.sh" "$W/feed_projection.py" "${tag}blocked"
bash "$D/host.sh" "$W/local_feed.py" af6SparseHold "${tag}entry"
bash "$W/full.sh" 1 "${tag}entry" sparse A/F6 "$W/${tag}entry.json" 1781
bash "$D/host.sh" "$W/feed.py" "${tag}entry" "${tag}load"
bash "$W/full.sh" 1 "${tag}load" sparse A/F6 "$W/${tag}load.json" 2061
bash "$W/full.sh" 1 "${tag}guard" sparse A/F6 "$W/af6Guard.json" 1949
bash "$W/full.sh" 1 "${tag}wait" sparse A/F6 "$W/af6Wait.json" 2077
bash "$D/host.sh" "$W/prefix.py" "${tag}guard" "${tag}wait"
bash "$D/host.sh" "$W/release.py" "${tag}wait" "${tag}window"
bash "$W/full.sh" 1 "${tag}unload" sparse A/F6 "$W/${tag}window_unloaded.json" 2137
bash "$D/host.sh" "$W/handoff_check.py"
bash "$W/full.sh" 1 "${tag}order" sparse B/F5 "$W/bf5Wait.json" accept-direct
bash "$D/host.sh" "$W/prefix.py" bf5Wait "${tag}order"
bash "$D/host.sh" "$W/feed_wait.py" "${tag}plot" "${tag}order"
bash "$D/host.sh" "$W/read_order.py" "${tag}order"
bash "$D/host.sh" "$W/settling.py" "${tag}order"
```

The B/F5 wait route is the original direct route with the wait action enabled. The opening observer is copied by the launcher, separately from those physical commands. Compare the [original observer](../full_contact_20261212/bf5Wait/release.patch) with the [current observer](../full_contact_20261212/release.patch). The two local guard route files retain feed entries 1–42 and 46–55, with waiting enabled only on the second. Their label selector names the original A/F6 work order for inventory selection. They are strictly in-place tests and have no destination credit.

## Nominal corner orders

The [corner dispatcher](../full_contact_20261212/corner_order.py) selects the matching catalogue path, applies the calibrated effort schedule and changes only the label and initial vacancy between the calibration and the ordered pickup. An ordered hold must complete before planning the transfer. The 140 departure targets are screened at the commanded aperture, the measured width and the two actual slider coordinates. The dispatch check matched the joint and effort targets of [two early departures](../full_contact_20261212/departure_dispatch.log) and [two centered departures](../full_contact_20261212/centered_dispatch.log). On each new physical order the arm must reproduce its own grip. The program waits for 15 controls above the source and computes the rest of the motion with the measured payload. A predicted pose is never assigned to the physical vial.

| Source and destination | Source aperture midpoint, mm | Return checks | Feed and withdrawal commands | Surface review |
|---|---:|---:|---:|---|
| [B/A1 to A/A1, original](../full_contact_20261212/restoreCarryBA1/actual_fit.log) | +0.678 | Stopped on withdrawal at 570 | Unreached | Intersects X-low rail |
| [B/A1 to A/A1, centered](../full_contact_20261212/centerCarryBA1/actual_fit.log) | +0.033 | 4,844 | 55 and 271 | A/B1 Lip_10 inside planning reserve |
| [A/A10 to B/A10](../full_contact_20261212/balanceFullAA10/actual_fit.log) | +0.044 | 4,850 | 55 and 273 | B/A9 Lip_01 inside planning reserve |
| [B/A10 to A/A10](../full_contact_20261212/balanceFullBA10/actual_fit.log) | +0.035 | 4,910 | 55 and 294 | Clear at all sampled apertures |

The four screens above use the actual calibration departure and the intended vacancy with 198 other vials. They are independent geometric predictions. The face midpoint (±0.25 mm in each direction depending on the corner) follows the wider low or high outside faces of the corner cell. Neither this bias nor the 45° yaw is an assumed tolerance for the robot.

The labelled A/A10 source with B/A10 vacant passed [the 284-step onset](../full_contact_20261212/orderAA10Onset/cycle/stop.json) in 45.12 s and [the complete hold](../full_contact_20261212/orderAA10Hold/cycle/stop.json) in 265.52 s. The original A0110 body rose 36.039 mm with all 60 samples held, both pads above 90.87 mN during lift and hold, and no measured reaction with stock. The [actual aperture check](corner_aa10.log) covered 423 configurations of the loaded pitch.

### Replaying labelled corner checks

Use a new tag for every run. Each diagnostic uses a single GPU and includes startup and shutdown within its watchdog. Continue only after the corresponding physical checks pass. The second short run activates contact reporting on all 198 other bodies.

```bash
source env.sh
W=MyResults/M2/full_contact_20261212
D=MyResults/M2/contact_calibration_20261212
tag=order_$(date +%Y%m%d_%H%M%S)
export FUNCTIONAL=1
bash "$D/host.sh" "$W/corner_order.py" balanceFullAA10 "${tag}pick"
bash "$W/full.sh" 1 "${tag}onset" nominal A/A10 "$W/${tag}pick_onset.json" 284
bash "$W/full.sh" 1 "${tag}hold" nominal A/A10 "$W/${tag}pick.json" accept-pickup
bash "$D/host.sh" "$W/corner_order.py" balanceFullAA10 "${tag}direct" --hold "${tag}hold"
bash "$W/full.sh" 1 "${tag}pairs" nominal A/A10 "$W/${tag}direct_onset.json" 284
bash "$D/host.sh" "$W/prefix.py" "${tag}onset" "${tag}pairs"
```

The [all-pair control](../full_contact_20261212/aa10DirectStart/prefix.json) repeated all 284 startup-motion observations and both pad reactions with the 198 additional paths monitored in both racks. It took 45.77 s. A direct order uses the arm-only alignment and entry trajectory. The measured yaw and vertical feed use the actual payload and both moving rack frames throughout.

```bash
bash "$W/full.sh" 1 "${tag}send" nominal A/A10 "$W/${tag}direct.json" accept-direct
```

### Different vacancies and real starting poses

[Elevated rail response](../full_contact_20261212/elevated_contact.png) · [Original A/A10 decision](../full_contact_20261212/aa10CornerDirect/cycle/stop.json) · [Matching prefix](../full_contact_20261212/aa10RailDirect/old_decision.json)

The original A/A10 order stopped immediately after the hold, on a 0.551 mN lateral reaction with +6.639 µm signed separation. The opposed normals were 150.78 and 158.04 mN. The base still had to rise past the outer rail. The [source contact rule](../full_contact_20261212/CONTACT.md) preserves the strict event while observing the end of the rise. The complete 199-vial departure lost this contact before the lateral command. This follows a separate reduced 32/16 control.

On [B/A1 with A/A1 empty](../full_contact_20261212/orderBA1Hold/cycle/stop.json), the first base position differed by only 0.0135 µm from the calibration inventory. At hold, X differed by approximately 0.101 mm. The labelled grip passed all 60 holds after 36.033 mm of lift, with 0.578 mm maximum end excursion and 0.2964° tilt (262.97 s). The [departure check](corner_ba1.log) used this measured hold at all 423 configurations. The all-pair compression check took 44.19 s. The [loaded pitch](../full_contact_20261212/orderBA1Pitch/cycle/stop.json) reached 3,460 steps after 312.06 s. Peak departure motion was 0.478 mm at the foot and 15.28 µm at the cap. The measured slider center was +0.03288 mm at the end. [Rechecking that actual aperture](../full_contact_20261212/orderBA1Pitch/actual_fit.log) cleared 4,844 configurations, 55 feed and 272 withdrawal commands. A/B1 Lip_10 used part of the planning margin. There was no physical transfer in that departure trial.

## Moving the two edge controls to nominal installation

[Re-solve](edge_order.py) · [Geometry](y_nominal.log) · [A/K3 grip](../full_contact_20261212/nomK3Hold/cycle/stop.json) · [A/B1 contact](../full_contact_20261212/nomB1Start/cycle/stop.json)

The re-solve maps the Y +5 mm approach, lift and moving closure corrections between the real USD frames. It uses the arm inverse kinematics at every waypoint. The extra 278 and 247 configuration checks include the width commands on each lift as well as the full entry width and the earlier measured width. These paths are alternative development programs. The geometric catalog and the nominal order list are unchanged. A/K3 uses the opposite B/K3 vacancy and A/B1 uses B/B1.

| Source | Onset seconds | First pad steps | Minimum source floor gap µm | Minimum prism µm | Neighbor load |
|---|---:|---|---:|---:|---|
| A/K3 | 38.03 | 110 / 110 | 15.991 | 144.035 | None |
| A/B1 | 41.51 | 98 / 98 | 5.814 | 6.904 | None |

The complete A/K3 grip in 124.25 s reached a 36.020 mm rise with 0.364 mm peak two-end excursion, 0.137 mm after emergence, 0.087 mm maximum at hold and 2.432° final tilt. Both pads stayed above 75.49 mN during carry. All 60 hold commands passed, with no reaction on another tube. This measured grip differs from the shifted one and needs its own return.

```bash
bash "$D/host.sh" "$O/edge_order.py" "${tag}edges" carryYK3 carryYB1
export FUNCTIONAL=1
bash "$W/full.sh" 0 "${tag}nomK3Start" nominal A/K3 "$O/${tag}edges/AK3_onset.json" 220
bash "$W/full.sh" 0 "${tag}nomB1Start" nominal A/B1 "$O/${tag}edges/AB1_onset.json" 220
bash "$W/full.sh" 0 "${tag}nomK3Hold" nominal A/K3 "$O/${tag}edges/AK3.json" accept-pickup
bash "$W/full.sh" 0 "${tag}nomB1Hold" nominal A/B1 "$O/${tag}edges/AB1.json" accept-pickup
```

[The complete A/B1 grip](../full_contact_20261212/nomB1Hold/cycle/stop.json) ended after 960 steps (104.34 s). Its 36.016 mm rise and 60 held commands maintained at least 74.23 mN on both pads, 4.680 µm floor gap and 1.032 µm prism clearance. Peak motion was 0.143 mm and the final tilt 0.4096°. No neighbor reaction occurred. The loaded pitch preflight for each edge now includes the commanded opening, actual width and actual individual slider coordinates on the 141 arm configurations.

[The A/B1 departure](../full_contact_20261212/nomB1Pitch/cycle/stop.json) completed 1,520 motion steps in 157.64 s with the original 199 labelled bodies. Two-end displacement peaked at 0.421 mm after the hold. The weaker pad reached 72.64 mN. No other tube had a measured reaction with the gripper or the carried tube. The B/B1 vacancy was still empty at the cutoff.

```bash
bash "$D/host.sh" "$W/carry.py" "${tag}nomB1Hold"
FUNCTIONAL=1 bash "$W/full.sh" 0 "${tag}nomB1Pitch" nominal A/B1 "$W/${tag}nomB1Hold_departure.json" accept-carry
```

### B/B1 receiver with the actual A/B1 grip

[Center](../full_contact_20261212/nomB1Pitch/return.log) · [Solid check](../full_contact_20261212/nomB1Pitch/surface.log) · [Orientation screen](../full_contact_20261212/nomB1Pitch/yaw.json) · [Loaded and open clearances](../full_contact_20261212/nomB1Pitch/bias.log)

At the hold and departure the occupied stock was unchanged. The planned center return passed 2,710 loaded checks and 1,168 additional positions at the measured slider pair. During the final 2 mm a finger would intersect the B/B2 cap even with the 120 µm clearance reserve removed for this pair. At rest the worst predicted overlap is 10.477 µm with the measured sliders and 103.807 µm with the fully open fingers. The latter involves B/C1. The measured and entry apertures remain obstructed at the center on the 5° yaw screen. Rotating the wrist around the vertical axis at this stage provides no clear nominal pose.

The [diagonal search](../full_contact_20261212/nomB1Pitch/bias_fit.json) moved the projected arm target away from the two caps. At the sampled optimum the two offsets are both −131.403 µm. This predicts a +108.571 µm measured-finger margin, +16.087 µm when open and +16.097 µm under a circular shaft model. These numbers describe the rigid projection, before accounting for the live orientation, the prism and physical contacts. The A/B1 to B/F6 calibration order on Y +5 mm has a different vacancy and clearances.

```bash
bash "$D/host.sh" "$W/pitch_return.py" "${tag}nomB1Pitch" --feed
bash "$D/host.sh" "$W/pitch_return.py" "${tag}nomB1Pitch" --feed --surface
```

Both center commands stop with a predicted collision. For the corrected candidate use the same departure record with its original inventory.

```bash
bash "$D/host.sh" "$W/yaw_return.py" "${tag}nomB1Pitch" B/B1
bash "$D/host.sh" "$W/receiver_bias.py" "${tag}nomB1Pitch"
bash "$D/host.sh" "$W/pitch_return.py" "${tag}nomB1Pitch" --feed --surface --bias --direct "${tag}nomB1Diagonal"
```

The [complete diagonal screen](../full_contact_20261212/nomB1Pitch/diagonal.log) cleared the 2,710 loaded configurations, 1,168 additional aperture checks, 55 final feed and 72 empty exit commands. B/B2 Lip_15 and B/C1 Lip_10 consumed part of the planning reserve. This is geometry evidence only.

### Nominal K3 departure

[Original 1,140 steps](../full_contact_20261212/nomK3Pitch/start.json) · [Physical result](../full_contact_20261212/nomK3Pitch/cycle/stop.json)

The 199-vial labelled scene retained B/K3 as the only vacancy. With a 36.020 mm pickup and 0.5 s hold, both fingers stayed above 75.49 mN. Peak endpoint motion after the hold was 0.198 mm over the 140 departure commands. Minimum signed foot clearance was 16.585 µm. There was no reaction against the other tubes. The 1,700-step trial took 176.55 s. Its 2.432° hold inclination is relevant to the next stage. This result covers a loaded departure only.

```bash
bash "$D/host.sh" "$W/carry.py" "${tag}nomK3Hold"
FUNCTIONAL=1 bash "$W/full.sh" 0 "${tag}nomK3Pitch" nominal A/K3 "$W/${tag}nomK3Hold_departure.json" accept-carry
bash "$D/host.sh" "$W/prefix.py" "${tag}nomK3Hold" "${tag}nomK3Pitch" --through 1140
bash "$D/host.sh" "$W/pitch_return.py" "${tag}nomK3Pitch" --feed --direct "${tag}nomK3Return"
```

The [nominal K3 return screen](../full_contact_20261212/nomK3Pitch/receiver.log) used the measured 2.523° angle after departure. It cleared 2,710 return checks, 1,168 additional configurations at individual slider positions, 55 feed goals and 68 withdrawal commands at centered B/K3. This is a rigid prediction for collision planning. The real vial can rotate in the fingers. The interrupted Y +5 mm takeoffs do not establish nominal return stability.

## Direct departures for unseen straight grips

[Route builder](live_order.py) · [Live inventory check](../full_contact_20261212/live_rise.py) · [Recorded grip controls](live_controls.log) · [A/F7 CAD](live_af7.log)

A direct route normally stores an exact preflight grip. The opt-in straight departure stores only a screened upward arm trajectory. It reaches the same registered scanner clearance height with a 0.072 m/s limit and a 0.54 rad/s joint speed limit. The host screen includes nominal stock at both closed and open widths. Before commanding the rise the physical trial needs all 60 holds. The measured aperture, both individual slider positions, the closing command, the actual grip pose and the current stock are then checked against all the arm targets. A saved grip is still compared exactly on all historical routes.

The generated commands matched the 52 A/F6 and 50 B/F6 positions in the earlier direct controls exactly. Reconstructing the slider midpoint was necessary for the historical host comparison only. Live runs read both positions directly. These checks do not add placement or pickup credit.

```bash
O=MyResults/M2/nominal_orders_20261213
D=MyResults/M2/contact_calibration_20261212
W=MyResults/M2/full_contact_20261212
bash "$D/host.sh" "$O/live_order.py" --compare af6Direct directBF6
bash "$D/host.sh" "$O/live_order.py" AF7 "${tag}rise"
```

### A/F7 to B/F7 with a live departure

[Short run](../full_contact_20261212/af7First/cycle/stop.json) · [Rise comparison](../full_contact_20261212/af7Direct/prefix.json) · [Arrival](../full_contact_20261212/af7Direct/arrival.png) · [Force and support](../full_contact_20261212/af7Direct/release.png) · [Same-body receipt](../full_contact_20261212/af7Direct/placement_result.json)

The nominal one-vial 8/1 preparation preserved the registered straight grip at the 6 N drive ceiling. The uncut control with all 60 held commands and the first screened rise target took 48.92 s. At 1,144 actual finger loads were 1.338 and 1.466 N. The 199-body geometry check is separate. The complete single-vial transfer repeated these poses through 1,144 with maximum change 0.238 µN in force reductions. It then rose to the same 1.060614 m clearance as the historical scanner corridor without an optical visit. Two-end displacement was at most 0.1104 mm. First projected clearance was +143.71 µm. Upward support was confirmed at step 6,356 before easing the width open.

Of 20 opening ticks without floor load, one at 6,385 had the weaker pad under 28 mN. At +55.81 µm the two pad loads were 7.78 and 32.53 mN. Support returned on the next tick at 19.27 mN. At 7,148 after withdrawal all 20 samples retained upward load, minimum side clearance was 132.66 µm and movement 0.0595 µm. The 182.69 s single-vial transfer was a functional completion with one flagged release. The original same-body receipt does not establish dense placement.

```bash
FUNCTIONAL=1 bash "$W/full.sh" 0 "${tag}first" sparse A/F7 "$W/${tag}rise.json" 1144
bash "$D/host.sh" "$O/hover.py" "${tag}first" "${tag}rise.json"
FUNCTIONAL=1 bash "$W/full.sh" 0 "${tag}direct" sparse A/F7 "$W/${tag}rise.json" accept-direct
bash "$D/host.sh" "$W/prefix.py" "${tag}first" "${tag}direct" --through 1144
bash "$D/host.sh" "$W/read_order.py" "${tag}direct"
bash "$D/host.sh" "$W/settling.py" "${tag}direct"
```

The [dense receiver preflight](af7_dense_screen.log) uses the measured sparse grip, uninterrupted sparse entry and location at support with the 198 measured non-target bodies of the shortened dense onset. It checks actual slider positions and detects the end of usable feed before the next target would intersect the floor. These predictions never supply body states to a simulation. The early full-stock closure is separate from the uncut order.

```bash
FUNCTIONAL=1 bash "$W/full.sh" 0 "${tag}onset" nominal A/F7 "$W/af7Onset.json" 300
bash "$D/host.sh" "$O/direct_check.py" "${tag}onset" "${tag}direct"
FUNCTIONAL=1 bash "$W/full.sh" 0 "${tag}dense" nominal A/F7 "$W/${tag}rise.json" accept-direct
```

### Supported A/F7 to B/F7 in dense stock

[Arrival](../full_contact_20261212/af7Dense/arrival.png) · [Release forces](../full_contact_20261212/af7Dense/release.png) · [Body and stock receipt](../full_contact_20261212/af7Dense/placement_result.json) · [Time](../full_contact_20261212/af7Dense/time)

The uncut nominal 199-vial order used 480 Hz GPU PGS, 120 Hz commands and 32/255 solver settings. The 6 N slider ceilings produced minimum airborne pad sums of 1.251 and 1.253 N. The lift measured 36.014 mm. Maximum two-end excursion was 0.1021 mm through the 60-command hold, 0.0017 mm in the hold alone and 0.0958 mm after it. The measured 0.125° pickup inclination decreased to 0.00036° at the receiving hover. The vertical projection had 143.69 µm minimum clearance. There was no optical read on this direct order.

The floor first carried load at 6,296. After the loaded dwell, at 6,372 the lowest point was 29.72 µm above the floor under 84.22 mN support. Four opening ticks at 6,397–6,400 had zero floor reaction. Each retained at least 160.07 mN from both sides. No weak opening exception was needed. Support recovered at 6,401 before full unloading and was present at 6,564 before withdrawal. After withdrawal, the same Rack_A_R06_C07 body was in B/F7 with 20/20 terminal supports, 104.855 µm minimum projected wall distance and zero terminal movement at measurement precision. The other 198 vials kept their cells, with minimum foot distance 16.382 µm and zero pair load recorded. The 7,164 steps took 1,092.49 s. The sparse and dense records remain separate.

```bash
bash "$D/host.sh" "$W/arrival.py" "${tag}dense"
bash "$D/host.sh" "$W/settling.py" "${tag}dense"
bash "$D/host.sh" "$W/read_order.py" "${tag}dense"
```

### Straight departure readiness on the nominal racks

[Source pickup programs](approach/pickup.jsonl) · [Scanner height](vertical/screen.jsonl) · [One-pitch rise](pitch/screen.jsonl) · [Changed heading](changedYaw/screen.jsonl)

The narrowest common program has 109 zero-tilt, zero-roll grips at an 8.4 mm opening and 7 mm depth. Another ten straight programs differ in depth or opening. Eight other 8.4 mm and 7 mm routes have a 3° roll. They are excluded from this straight set. This corrects the earlier grouping by opening and depth alone.

| Procedure in order | A clear / tried | B clear / tried | Additional aperture checks on clear rises |
|---|---:|---:|---:|
| Same heading to the common 1.060614 m height | 33/56 | 45/63 | 7,808 |
| Same heading to one pitch over the hold | 7/23 | 3/18 | 880 |
| New pregrasp yaw and pickup, one-pitch height | 3/16 | 4/15 | 616 |

The 41 original rise failures occurred at joint limits. The second row retests only those failures, the third only the 31 remaining failures. The 24 unresolved cells include approaches where the wrist camera or gripper base would intersect a raised lid after a turn. The CAD guard fills the whole stock, including the site that will be the destination. For each order the nominated source is the payload. The catalogue preserves prior approaches. Only the new yaw candidates require another pickup replay. The A/F7 file from the shared CAD scene matches the single-route file byte for byte. The FK checks at both openings do not measure any reaction. A one-pitch rise is for direct transfers. It still requires a complete checked crossing, entry, opening and retreat. None of the three rows measures scanner success or adds physical coverage.

```bash
O=MyResults/M2/nominal_orders_20261213
D=MyResults/M2/contact_calibration_20261212
W=MyResults/M2/full_contact_20261212
tag=screen$(date +%s)
bash "$D/host.sh" "$O/live_order.py" --vertical "${tag}vertical"
cmp "$O/${tag}vertical/AF7.json" "$W/af7Rise.json"
bash "$D/host.sh" "$O/live_order.py" --pitch "${tag}vertical" "${tag}pitch"
bash "$D/host.sh" "$O/turn_vertical.py" "${tag}pitch" "${tag}changedYaw"
```

### Vertical rises from all 200 nominal pickups

[Per-address CAD commands](rises.csv) · [Index generation](rises.py) · [Arm path](live_order.py) · [Changed grasp, where needed](turn_vertical.py)

An existing pickup that clears its own 36 mm lift can run out of arm travel on the next upward segment. For each nominal command file, preserve the complete original pickup geometry check and recheck the subsequent vertical wrist rise in the fully occupied CAD fixture at the closed and open apertures. If a different tool orientation is needed, solve the entire pickup again. Retain all rejected prior paths. The new set has 27,580 pickup configuration checks on the selected approaches versus 27,556 on the unmodified pickup-only catalog. Another 20,924 checks cover rise commands at two apertures each.

| Final geometric option | A | B | What was checked |
|---|---:|---:|---|
| Common wrist height | 84 | 91 | Vertical rise to 1.060614 m |
| Direct rise only | 16 | 9 | One pitch (12.545 mm) above the hold |
| Total, one route per nominal source | 100 | 100 | Pickup and initial rise only |

For the 24 previously [blocked quarter turns](changedYaw/screen.jsonl) a 3° roll yielded [24 clear alternatives](changedRoll/screen.jsonl). A separate group of nine existing positive-roll commands cleared [two common rises](rolled/screen.jsonl), [four lower rises](rolledPitch/screen.jsonl), [two changed headings](changedRolledYaw/screen.jsonl) and [one 6° roll at A/B2](furtherRoll/screen.jsonl). Of the other 72 approaches, [66 oblique grips](oblique/screen.jsonl) had common rises and [two](obliquePitch/screen.jsonl) had direct rises. Transferring the existing B/C1 engagement to B/D1, B/E1, B/F1 and B/G1 with a fresh inverse solution and stock check recovered [four full-height rises](columnOne/screen.jsonl).

These are geometric candidates. There is no implied force choice for a different grasp. The held body in the CAD forecast only predicts interference. Every actual motion must check both slider positions and measure grip rotation and drift through the lift and departure. The two aperture checks do not establish an optical read, a clear crossing or a successful insertion. The catalogue does not include the corrected angular exits used in the translated physical panel.

After the straight checks above use fresh output directories for the remaining CAD tests. The index reads the original named files for reproducibility.

```bash
bash "$D/host.sh" "$O/live_order.py" --vertical "${tag}rolled" --rolled
bash "$D/host.sh" "$O/live_order.py" --pitch "${tag}rolled" "${tag}rolledPitch" --rolled
bash "$D/host.sh" "$O/turn_vertical.py" changedYaw "${tag}newRoll" --rolled
bash "$D/host.sh" "$O/turn_vertical.py" "${tag}rolledPitch" "${tag}alt" --rolled
bash "$D/host.sh" "$O/turn_vertical.py" "${tag}alt" "${tag}further" --six
bash "$D/host.sh" "$O/live_order.py" --vertical "${tag}oblique" --oblique
bash "$D/host.sh" "$O/live_order.py" --pitch "${tag}oblique" "${tag}obliquePitch" --oblique
bash "$D/host.sh" "$O/turn_vertical.py" "${tag}obliquePitch" "${tag}columnOne" --edge
python3 "$O/rises.py" "${tag}rises.csv"
cmp "$O/rises.csv" "$O/${tag}rises.csv"
```

### Nominal A/B1 to B/B1 support decision

[First complete approach](../full_contact_20261212/nomB1Direct/arrival.png) · [Loaded dwell](../full_contact_20261212/nomB1Direct/edge.log) · [Opening clearance](../full_contact_20261212/nomB1Direct/gapped_release.log) · [Reproduced states](../full_contact_20261212/nomB1Recovered/prefix.json)

The first 199-body trajectory stopped after 6,636 ticks in 691.27 s. The measured foot gap was +19.947 µm, within the 47.5 µm range, but the foot center was +49.187 µm. The next increment would have descended too far. The actual upward reaction stayed above 39.097 mN throughout 60 loaded samples and the last reaction was 42.247 mN. An existing tilted-foot handoff first applies here after goal 51, preserving the limit on all subsequent downward motion. B/B2 and B/C1 use part of the 120 µm clearance reserve on the release forecast. All 50 startup samples, all 6,636 body and contact samples and all 1,659 command samples matched the initial attempt. This comparison precedes release.

```bash
W=MyResults/M2/full_contact_20261212
D=MyResults/M2/contact_calibration_20261212
tag=b1$(date +%s)
bash "$D/host.sh" "$W/edge_contact.py" nomB1Direct "${tag}edge"
FUNCTIONAL=1 bash "$W/full.sh" 1 "${tag}open" nominal A/B1 "$W/${tag}edge.json" accept-direct
bash "$D/host.sh" "$W/prefix.py" nomB1Direct "${tag}open" --through 6636
bash "$D/host.sh" "$W/roll_check.py" "${tag}open"
```

### A/F8 to B/F8

[Actual rise and hold](../full_contact_20261212/af8First/cycle/stop.json) · [Matched states](../full_contact_20261212/af8Direct/prefix.json) · [Approach](../full_contact_20261212/af8Direct/arrival.png) · [Unloading](../full_contact_20261212/af8Direct/release.png) · [Same body and terminal support](../full_contact_20261212/af8Direct/placement_result.json)

The labelled single-body 8/1 control took 47.73 s to 1,144, retaining all 60 held commands and passing 150 live rise checks. The strict pickup excursion was 0.1764 mm. At the first rise command the 6 N slider ceilings gave 1.484 and 1.320 N of measured normal load. The subsequent uncut direct transfer took 179.61 s to 7,156. Vial poses matched the short trial up to 1,144. The weaker pad remained above 978 mN from transport through loaded insertion and maximum subsequent two-end motion was 0.1124 mm. The actual return was nearly vertical at 0.003°. The final loaded inclination was 0.147°.

While opening after confirmed support at step 6,364, one sample (6,393) had a 57.01 µm gap, no floor force and one pad at 21.19 mN. The floor reacted with 11.31 mN on the next tick. There was no intervention. All 20 terminal samples showed support, minimum side margin 119.595 µm and motion 1.337 µm. This is a direct functional placement with a strict opening exception. There was no scanner visit.

```bash
W=MyResults/M2/full_contact_20261212
O=MyResults/M2/nominal_orders_20261213
D=MyResults/M2/contact_calibration_20261212
tag=f8$(date +%s)
FUNCTIONAL=1 bash "$W/full.sh" 0 "${tag}first" sparse A/F8 "$O/vertical/AF8.json" 1144
bash "$D/host.sh" "$O/hover.py" "${tag}first" ../nominal_orders_20261213/vertical/AF8.json
FUNCTIONAL=1 bash "$W/full.sh" 0 "${tag}direct" sparse A/F8 "$O/vertical/AF8.json" accept-direct
bash "$D/host.sh" "$W/prefix.py" "${tag}first" "${tag}direct" --through 1144
bash "$D/host.sh" "$W/read_order.py" "${tag}direct"
```

## Nominal cross-rack geometry

[One selected path per order](crossings.csv) · [Checked totals](crossings.log) · [First receiver screen](receiver.py) · [Alternate approaches](alternate.py) · [Corner controls](short_corner/screen.jsonl) · [Centered turn](center_corner/screen.jsonl)

The receiver screen starts with the original pickup at the 17 µm rest height. It propagates an ideal rigid transform for a host collision query only. The paired order supplies 199 named shapes at body level, including every other neighbor at the destination except the specified vacancy. The source becomes the obstacle at the target during empty wrist withdrawal. No simulator state is set from this forecast. The [A/F8 control](trial_receiver.jsonl) checked 374 configurations including the vertical path to 2 mm, nominal aperture sweep there and retreat. In flight the controller used 1,184 additional commands with three actual aperture models, for 3,926 checks at the actual grip. A 374-check screen omits the last 2 mm, real grip drift, live apertures, support and physics.

| Selected family | Rack A | Rack B | Receiver checks per order |
|---|---:|---:|---:|
| Original rise and heading | 74 | 60 | 374 |
| Alternate grasp or rise | 24 | 38 | 374 |
| Centered turn over a corner | 2 | 2 | 914 |

The first failures consisted of 33 out-of-limit IK requests, 29 discontinuities and four rail contacts. For example [A/B5](receiver/joints.log) would jump the sixth joint from −3.090 to +3.135 rad inside the loaded arc. The real stop at ±π excludes that path. The [first three alternatives](reroute/screen.jsonl) and the remaining groups keep each original label and vacancy. Each change in angle requires new pickup, rise and transfer checks. No discontinuity was skipped inside a selected path.

At each corner the ideal unturned grip hit the raised side. Reversing the pickup turn at 6.3 mm above the floor while aiming at the face midpoint hit the open lid. Lowering the bridge alone left the same collision in descent at check 263. Keeping the one-pitch rise and aiming at the nominal cell center instead of moving 0.25 mm toward each external face cleared all four predictions. Each received 914 checks, with no reserve warnings. The [measured corner grip](short_corner/state.log) differs from the ideal grip by up to 0.72 mm along flange Y. Earlier physical corner departures must use their own measured state for subsequent planning. An explicitly chosen target now survives the corner turn in the live planner. With no explicit target the prior face midpoint remains in use.

All 200 ordered pairs have an initial geometry route. In the resulting list 164 use the common departure height and 36 use the shorter rise. The selected files together have 27,632 pickup checks, 20,230 rise checks and 76,960 transfer checks. The earlier list of 175 common rises answered the narrower question of departure alone. This evidence supplies no physical acceptance or scanner coverage.

Run from the repository root after the rise screen. These CPU-only commands use the saved address groups. The new run directories are distinct. The final command audits and recreates the ledger from the retained original records.

```bash
D=MyResults/M2/contact_calibration_20261212
O=MyResults/M2/nominal_orders_20261213
tag=cross$(date +%s)
mkdir "$O/$tag"
bash "$D/host.sh" "$O/receiver.py" "$tag/control.jsonl" A/F8
for i in 0 1 2 3; do
    mapfile -t slots < "$O/receiver/group$i.txt"
    bash "$D/host.sh" "$O/receiver.py" "$tag/group$i.jsonl" "${slots[@]}"
done
bash "$D/host.sh" "$O/alternate.py" "$tag/first" A/B5 A/D1 B/B2
for i in 0 1 2 3; do
    mapfile -t slots < "$O/receiver/alternate$i.txt"
    bash "$D/host.sh" "$O/alternate.py" "$tag/alternate$i" "${slots[@]}"
done
mkdir "$O/$tag/low" "$O/$tag/center"
bash "$D/host.sh" "$O/receiver.py" "$tag/corners.jsonl" --corners
bash "$D/host.sh" "$O/receiver.py" "$tag/low/screen.jsonl" --corners --pitch
bash "$D/host.sh" "$O/receiver.py" "$tag/center/screen.jsonl" --corners --pitch --center
python3 "$O/crossings.py" "$tag/check.csv"
cmp "$O/crossings.csv" "$O/$tag/check.csv"
```

### Nominal A/B1 to B/B1 with controlled release

[All 199 bodies](../full_contact_20261212/nomB1Released/placement_result.json) · [Approach](../full_contact_20261212/nomB1Released/arrival.png) · [Weight transfer](../full_contact_20261212/nomB1Released/release.png) · [Decision and controls](../full_contact_20261212/CONTACT.md#nominal-ab1-recovered-after-unloading) · [Reproduction](../full_contact_20261212/REPRODUCE.md#observe-recovery-after-a-tilted-handoff)

A0201 rose 36.016 mm with both fingers first touching at 350. Peak two-end excursion was 0.143 mm during pickup and 0.470 mm from the first hold through the loaded seat. All 60 hold commands completed. The incoming tilt was 0.371°. Floor contact began at 6,448, with 42.25 mN on the floor at 6,636. The jaw maintained 89.50 and 93.99 mN immediately before opening. The tilted handoff and subsequent unloaded observer allowed the same physical trajectory to complete. All 38 contour discrepancies after finger clearance are reported separately. Actual support was present throughout opening. Final wall clearance was 24.485 µm and support 20/20. The other 198 bodies retained their cells. Maximum reported displacement was 16.005 µm, minimum foot gap 16.332 µm, with no direct pair reaction. This nominal direct order used 32/255 throughout. It is separate from the earlier Y +5 mm A/B1 to B/F6 trial.

### A/F9 to B/F9 at the last interior column

[Pickup preflight](../full_contact_20261212/af9First/cycle/stop.json) · [First 1,144 states](../full_contact_20261212/af9Direct/prefix.json) · [Loaded arrival](../full_contact_20261212/af9Direct/arrival.png) · [Pressure transfer](../full_contact_20261212/af9Direct/release.png) · [Original body](../full_contact_20261212/af9Direct/placement_result.json)

The 47.14 s sparse check reached 60 hold commands and 150 departure checks under the straight 6 N ceiling. The completed grip forecast supplied 3,926 receiver checks. The uninterrupted order took 188.22 s on 8/1. It retained every early pose with a maximum 0.238 µN difference in pad sums. The vial rose 36.019 mm. Maximum measured end motion was 0.124 mm in pickup and 0.091 mm after the first hold. The incoming tilt was 0.0026°. No divider reaction occurred. This is an aligned placement. The minimum immersed prism clearance was 57.86 µm.

First upward support occurred at 6,303. At 6,364 the reaction was 38.54 mN with both pad loads above 1.21 N. For three ticks at 6,377–6,379 no support was measured during opening. Both pad loads remained above 820 mN on those ticks. The floor recovered before the pads cleared. At 7,156 the original A0609 body remained at B/F9 with 20/20 positive supports and 122.96 µm minimum terminal wall clearance. Terminal end motion was below 0.01 µm at the stored precision. No scanner was visited.

```bash
D=MyResults/M2/contact_calibration_20261212
O=MyResults/M2/nominal_orders_20261213
W=MyResults/M2/full_contact_20261212
tag=f9$(date +%s)
FUNCTIONAL=1 bash "$W/full.sh" 0 "${tag}first" sparse A/F9 "$O/vertical/AF9.json" 1144
bash "$D/host.sh" "$O/hover.py" "${tag}first" ../nominal_orders_20261213/vertical/AF9.json
FUNCTIONAL=1 bash "$W/full.sh" 0 "${tag}direct" sparse A/F9 "$O/vertical/AF9.json" accept-direct
bash "$D/host.sh" "$W/prefix.py" "${tag}first" "${tag}direct" --through 1144
bash "$D/host.sh" "$W/read_order.py" "${tag}direct"
```

### A/F8 to B/F8 in the 199-vial labelled inventory

[Mechanical onset](../full_contact_20261212/af8Stock/cycle/stop.json) · [Arrival](../full_contact_20261212/af8Dense/arrival.png) · [Grip and support](../full_contact_20261212/af8Dense/release.png) · [Terminal inventory](../full_contact_20261212/af8Dense/placement_result.json)

The dense control took 52.37 s to 300. The 32/255 uncut direct placement took 1,069.58 s to step 7,160, with 50 passive observations before commanded movement. The same A0608 body rose 36.016 mm with a 6 N slider ceiling, retained a minimum 1.211 N opposing load in pickup, completed 60 hold commands, and registered peak end movement of 0.159 mm in pickup and 0.094 mm after hold. At first immersion the foot was at (−0.93, +6.09) µm. Minimum immersed prism clearance during entry was +98.55 µm. No divider reaction was observed in descent.

The first floor reaction occurred at 6,294 and the floor carried 84.06 mN just before opening at 6,368. Three opening ticks from 6,394 through 6,396 had zero upward floor reaction with at least 168 mN per finger. Support recovered before the final unloading. Unlike the separate sparse trial there was no weak unsupported tick. All 20 terminal samples had floor support and minimum wall clearance 129.072 µm. End excursion was zero at recorded precision. All remaining 198 vials retained their cells, with minimum gap 16.965 µm, maximum measured displacement 0.127 µm and zero observed pair load. No scanner visit was made.

```bash
D=MyResults/M2/contact_calibration_20261212
O=MyResults/M2/nominal_orders_20261213
W=MyResults/M2/full_contact_20261212
tag=f8dense$(date +%s)
FUNCTIONAL=1 bash "$W/full.sh" 1 "${tag}onset" nominal A/F8 "$W/af8Onset.json" 300
bash "$D/host.sh" "$O/direct_check.py" "${tag}onset" af8Direct
FUNCTIONAL=1 bash "$W/full.sh" 1 "$tag" nominal A/F8 "$O/vertical/AF8.json" accept-direct
bash "$D/host.sh" "$W/read_order.py" "$tag"
bash "$D/host.sh" "$W/settling.py" "$tag"
```

### A/F9 to B/F9 with 199 moving vials

[Dense start and receiver](../full_contact_20261212/af9Stock/receiver.log) · [Physical inventory receipt](../full_contact_20261212/af9Dense/placement_result.json) · [Arrival](../full_contact_20261212/af9Dense/arrival.png) · [Opposed load and support](../full_contact_20261212/af9Dense/release.png) · [Current development coverage](PILOTS.md)

The 49.05 s dense onset reached 300 ticks. The independent geometry screen used the prior sparse trajectory for prediction only. The uninterrupted nominal 32/255 order started with A0609 at A/F9, B/F9 vacant and all 198 other bodies present. It took 1,073.33 s to step 7,172. With the 6 N ceiling and original lift speed the actual lift was 36.011 mm. The maximum two-end motion was 0.08249 mm and there were no weak carried pads. The direct transfer aligned the gripped tube at 0.00089° before descent.

First floor support occurred at 6,303. At 6,380 support reached 93.18 mN with the pads still loaded. Every opening tick retained floor support. After vertical withdrawal the same vial had 20/20 upward support, minimum side clearance 102.912 µm and zero terminal motion at recorded precision. All other cells retained their occupants with a minimum gap of 16.007 µm and maximum observed displacement of 17.487 µm. The pair monitor measured zero load. No reader visit was included. The dense and sparse trials are separate physical orders.

```bash
D=MyResults/M2/contact_calibration_20261212
O=MyResults/M2/nominal_orders_20261213
W=MyResults/M2/full_contact_20261212
tag=f9dense$(date +%s)
FUNCTIONAL=1 bash "$W/full.sh" 1 "${tag}onset" nominal A/F9 "$W/af9Onset.json" 300
bash "$D/host.sh" "$O/direct_check.py" "${tag}onset" af9Direct
FUNCTIONAL=1 bash "$W/full.sh" 1 "$tag" nominal A/F9 "$O/vertical/AF9.json" accept-direct
bash "$D/host.sh" "$W/arrival.py" "$tag"
bash "$D/host.sh" "$W/settling.py" "$tag"
bash "$D/host.sh" "$W/read_order.py" "$tag"
```

### B/F7 to A/F7 with the strong slow lift

[Pickup and transfer forecast](../full_contact_20261212/bf7First/hover.log) · [Uncut single-body receipt](../full_contact_20261212/bf7Direct/placement_result.json) · [Opening contact curves](../full_contact_20261212/bf7Direct/release.png)

The B/F6 slow lift was applied to the same straight approach geometry at B/F7, with a new inverse-kinematic solution and order. The 6 N limit remained a per-slider ceiling. The 8/1 short check ended after the first loaded departure command at step 1,432 in 52.94 s. The 150 rise and 3,926 predicted crossing checks use the actual gripped pose. The uncut direct transfer from a new start reached 7,504 in 188.47 s. Lift was 36.003 mm, with 0.1850 mm maximum endpoint excursion. From 634 to 779 the divider supplied lateral load for 146 ticks, peaking at 10.116 mN. Minimum native shaft separation was +5.799 µm.

The same B0607 body descended into A/F7 without divider load. First support was at 6,582. During opening the floor reaction dropped to zero at 6,725–6,740 while the weaker finger still carried at least 114.86 mN. The support recovered before pad clearance. All 20 terminal samples were supported with minimum wall clearance 123.182 µm and terminal motion 0.307 µm. This direct path did not visit the scanner.

```bash
D=MyResults/M2/contact_calibration_20261212
O=MyResults/M2/nominal_orders_20261213
W=MyResults/M2/full_contact_20261212
tag=bf7$(date +%s)
FUNCTIONAL=1 bash "$W/full.sh" 1 "${tag}first" sparse B/F7 "$W/slowBF7.json" 1432
bash "$D/host.sh" "$O/hover.py" "${tag}first" slowBF7.json
FUNCTIONAL=1 bash "$W/full.sh" 1 "${tag}direct" sparse B/F7 "$W/slowBF7.json" accept-direct
bash "$D/host.sh" "$W/arrival.py" "${tag}direct"
bash "$D/host.sh" "$W/settling.py" "${tag}direct"
bash "$D/host.sh" "$W/read_order.py" "${tag}direct"
```

### B/F7 to A/F7 with 199 labelled vials

[Order receipt](../full_contact_20261212/bf7Dense/placement_result.json) · [Arrival](../full_contact_20261212/bf7Dense/arrival.png) · [Opening and support](../full_contact_20261212/bf7Dense/release.png) · [Timer and outer shell](../full_contact_20261212/bf7Dense/launcher.json)

The untrimmed 32/255 order used a 6 N drive ceiling with twice the nominal lift duration. The initial 50 passive steps and the original approach preceded a 36.011 mm rise and all 60 hold commands. The maximum pickup endpoint displacement was 0.1171 mm. The maximum after hold was 0.0986 mm. The measured aligned tilt was 0.00047° and the tilt before release was 0.07048°. The weakest pad during transfer and feed still measured 1.261 N. There was no divider reaction during insertion.

The first bottom load occurred at 6,584. At 6,660, just before opening, the load was 81.55 mN at +32.98 µm mesh height. At 6,681–6,688 the floor briefly unloaded while each finger still supplied at least 156.34 mN. The base stayed in the original seat band. The floor recovered before either pad went below 28 mN. After withdrawal, all 20 samples had support. The minimum terminal side clearance was +116.071 µm and the motion span was 0.164 µm. There was no measured pair reaction and the largest displacement of another vial was 12.484 µm. The same body Rack_B_R06_C07 occupied A/F7.

The dense onset used the 252-tick cut strictly before contact and took 49.01 s. The complete trial took 1,130.44 s and ran for 7,452 motion steps. Both outer shells ended with 143 while independent process-group timers continued. Both simulator processes exited with status 0. The complete logs and final states were checked separately. The last measured RSS was 3,424,780 KiB and device use 7,482 MiB including the shared device baseline. The loading and CAD phases raised usage and the final phase did not show sustained growth or contact buffer errors. This direct transport included no reader.

```bash
D=MyResults/M2/contact_calibration_20261212
O=MyResults/M2/nominal_orders_20261213
W=MyResults/M2/full_contact_20261212
tag=densebf7$(date +%s)
FUNCTIONAL=1 bash "$W/full.sh" 1 "${tag}stock" nominal B/F7 "$W/bf7Onset.json" 300
bash "$D/host.sh" "$O/direct_check.py" "${tag}stock" bf7Direct
FUNCTIONAL=1 bash "$W/full.sh" 1 "${tag}direct" nominal B/F7 "$W/slowBF7.json" accept-direct
bash "$D/host.sh" "$W/arrival.py" "${tag}direct"
bash "$D/host.sh" "$W/settling.py" "${tag}direct"
bash "$D/host.sh" "$W/read_order.py" "${tag}direct"
```

### B/F8 to A/F8, one-vial return

[Order and terminal points](../full_contact_20261212/bf8Direct/placement_result.json) · [Arrival](../full_contact_20261212/bf8Direct/arrival.png) · [Release interval](../full_contact_20261212/bf8Direct/release.png) · [Receiver checks in 199-vial stock](../full_contact_20261212/bf8Stock/receiver.log)

The 6 N slow lift and measured departure reached 1,432 in 37.83 s. All 150 rise and 3,926 predicted crossing configurations cleared. The uncut sparse return took 138.84 s and 7,440 motion steps. It lifted 36.002 mm with 0.184 mm maximum pickup excursion. After the half-second hold, motion relative to the fingers stayed within 0.0961 mm. Entry was clear of divider load and the minimum opposing force on the transfer and feed was 1.135 N.

The floor first loaded at 6,585. At 6,648 it carried 48.50 mN with 26.80 µm minimum outline height. During opening the reaction dropped to zero for 20 ticks. At 6,677 the measured gap was +61.04 µm with 46.05 and 13.73 mN on the fingers. The original strict test fails on that tick. At 6,678 the floor carried 7.17 mN again. The seated vial reached 20/20 support with 112.140 µm minimum side clearance and 0.244 µm excursion after withdrawal. This result uses the outcome check after a measured handoff, with the original exception retained.

The sparse filter and physical scene differ from the separate 42.90 s dense engagement. That control stopped at step 300 with no neighbor or divider reaction and the CAD check cleared 3,926 crossing and 93 opening configurations. The reduced approach cannot qualify as an uncut order.

### Reuse the straight grip for one direct order

[Single-order runner](straight.py) · [Screened vertical programs](vertical) · [Role coverage](PILOTS.md)

The runner selects a checked labelled source with a 7 mm grip depth, upright tool and the established 13 descent and 19 lift targets. It preserves the standard 6 N slider ceiling. The A program uses the original lift duration and the B program doubles it. The latter follows the B/F6 force and speed comparison. These are candidate controls on untested cells. No claim of physical coverage follows from producing the commands.

The sparse invocation stops first after the actual 60-command hold and first screened rise command. It runs the host estimate and then one fresh full transfer. The dense invocation reads the corresponding sparse receipt, checks the complete order identity and performs a 300-tick onset probe. It screens the measured sparse transfer, opening and withdrawal against all 199 bodies before the uncut dense order. Both cases keep the established simulator group timers. A failure ends the invocation and the next diagnostic needs a new tag. Each simulator starts on a fresh stage. Use distinct tags for different orders and retain the same tag for the sparse and dense controls of one order.

```bash
O=MyResults/M2/nominal_orders_20261213
tag=straight$(date +%s)
uclampset -m 1024 -- taskset -c 24-39 python3 "$O/straight.py" 1 B/F9 "$tag" sparse
# After the matching sparse receipt has passed
uclampset -m 1024 -- taskset -c 24-39 python3 "$O/straight.py" 1 B/F9 "$tag" dense
```

An offline comparison reproduced the exact uncut inputs of the five earlier A/F7, A/F8, A/F9, B/F7 and B/F8 one-vial orders. The emitted B/F9 short and full programs match the separately prepared controls. The schedule does not apply to a tilted pickup or a corner turn.

### Nominal A/K3 dispatcher check

[Initial traceback](../full_contact_20261212/nomK3RingDirect/log) · [Matched 1,700-step departure](../full_contact_20261212/nomK3RingDirect/first_pitch.json) · [Host replay](../full_contact_20261212/nomK3OrderCheck/host.log)

The first labelled A/K3 to B/K3 attempt stopped with a software error at 1,760 in 151.13 s. The order was stored only with the final report. The new crossing planner required it while the simulation was running. The runner now uses the same metadata for live operation and final reporting, and checks the active payload, source, destination and 199 occupied paths before motion. The original physical arm remained loaded through the interruption. The interrupted run cannot be counted as a complete placement.

The corrected integration probe measured all 50 passive and the first 60 commanded states in 19.80 s. They matched the interrupted attempt. The CPU replay of the missing field reproduced the error. Two inconsistent input controls were rejected. The last measured pose and full stock from the interrupted attempt cleared 2,910 crossing checks, peak flange speed 32.876 mm/s. This offline replay writes no simulator state.

```bash
D=MyResults/M2/contact_calibration_20261212
W=MyResults/M2/full_contact_20261212
tag=bound$(date +%s)
bash "$D/host.sh" "$W/nomK3RingDirect/replay_order.py"
FUNCTIONAL=1 uclampset -m 1024 -- taskset -c 8-23 bash "$W/full.sh" 0 "${tag}start" nominal A/K3 "$W/nomK3RingEased.json" 60
# After the startup check and host forecast
FUNCTIONAL=1 uclampset -m 1024 -- taskset -c 8-23 bash "$W/full.sh" 0 "${tag}order" nominal A/K3 "$W/nomK3RingEased.json" accept-direct
```

### B/F8 to A/F8 with 199 labelled vials

[Original body and occupancy check](../full_contact_20261212/bf8Dense/placement_result.json) · [Arrival](../full_contact_20261212/bf8Dense/arrival.png) · [Opening](../full_contact_20261212/bf8Dense/release.png)

The complete direct order took 1,021.53 s, with 7,456 motion steps after 50 passive states. B0608 rose 36.005 mm and completed 60 hold commands. Pickup endpoint motion was at most 0.1282 mm and after hold at most 0.0965 mm. Minimum measured opposing force during transfer and feed was 1.271 N. The minimum native gap during the order was +2.479 µm. There was no insertion divider load or direct neighbor reaction. The other 198 vials moved by at most 0.0683 µm relative to their initial rack frames.

At 6,585 support first appeared. At 6,664 the measured support was 88.18 mN at +31.28 µm and 0.0673° tilt. During 6,688–6,692 it briefly disappeared with at least 148.10 mN on both pads. All 20 withdrawal samples carried load, the minimum terminal side gap was 122.898 µm and the terminal coordinates did not change at the recorded resolution. This order did not need the opening exception used in the sparse trial. Device usage at step 7,456 was 7,482 MiB including other processes. RSS peaked at about 3.33 GiB. No simulation or contact buffer error was detected.

### B/F9 to A/F9, one labelled vial

[Source, original body and final receipt](../full_contact_20261212/bf9Direct/placement_result.json) · [Grip and descent](../full_contact_20261212/bf9Direct/arrival.png) · [Handoff forces](../full_contact_20261212/bf9Direct/release.png)

The 6 N slider ceiling and double-duration lift used for B/F8 also worked in the next column. The fresh 1,432-tick diagnostic took 37.68 s. The uncut 7,436-tick order took 136.49 s. B0609 rose 36.002 mm, completed the 60 hold commands and reached A/F9 with 0.1832 mm peak end motion in pickup and 0.1171 mm after hold. The minimum weaker pad from departure through the loaded dwell was 1.149 N. The upward load at 6,644 was 41.85 mN, with a 27.16 µm foot gap. There was no divider load during insertion.

Twenty-four opening ticks had zero floor reading. At 6,673 the pad readings fell to 29.33 and 6.48 mN while the foot was 61.30 µm above the floor. At 6,674 both pads were unloaded and the floor carried 16.64 mN. The gap had fallen to 16.45 µm. After withdrawal all 20 terminal samples were supported, with a minimum wall clearance of 126.20 µm and an end excursion of 0.522 µm. This is a functional pass with one weak opening tick. It is a direct order without a scanner visit.

### Transfer of the remaining four translated grasps

[Re-solved nominal commands](y_remaining/) · [Geometry checks](y_remaining.log)

Starting from the four Y +5 mm departure programs, the corresponding nominal pickup cleared 136 configurations per address. A/K2, A/K5 and B/K6 each cleared 278 further checks of the closing and loaded lift commands. The shorter B/C10 program cleared 247. These results do not verify force, contact, carry or placement at the nominal installation.

```bash
taskset -c 48-59 bash "$D/host.sh" "$O/edge_order.py" "${tag}rest" carryYK2 carryYK5 carryYK6 carryYC10
uclampset -m 1024 -- taskset -c 24-39 python3 "$O/straight.py" 1 B/F9 "${tag}bf9" sparse
# After inspecting the same-body sparse result, use its route and a fresh dense engagement.
uclampset -m 1024 -- taskset -c 24-39 python3 "$O/straight.py" 1 B/F9 "${tag}bf9" dense
```

### A/K3 to B/K3, first nominal loaded arrival

[Recorded stop at 6,727](../full_contact_20261212/nomK3BoundOrder/cycle/stop.json) · [Arrival](../full_contact_20261212/nomK3BoundOrder/arrival.png) · [Matched 1,760-tick departure](../full_contact_20261212/nomK3BoundOrder/first_departure.json) · [Touchdown controls](../full_contact_20261212/nomK3BoundOrder/touchdown.png)

The corrected work-order binding allowed the original labelled vial to cross to B/K3 with 198 neighbors still present. The isolated simulator finished with status 0 in 623.95 s after the outer shell returned 143. The actual stop was physical. The hand never opened. This is **not** a placement. Through the loaded crossing and the approach to support, peak two-end displacement was 0.447 mm and minimum opposing load 77.37 mN.

The cross-rack translation ended at 5,700 with 2.399° tilt. The foot entered at 5,969 with XY (−115.31, +110.25) µm. The first-ring turn combined an arm correction and an actual divider reaction. At 6,244 the angle had fallen to 0.586°. The infinite-cylinder projection in the arrival plot gave −48.64 µm. The full tapered outline at that instant had a positive projected margin of 6.50 µm. Before final feed, the ring remained at X −141.06 µm despite the commanded centering.

After upward load appeared, successive negative signed side readings began at 6,721. The loaded pause kept the same arm goal. At 6,727 the native clearance reached −4.444 µm, the submitted prism −3.983 µm and the round profile −3.531 µm. The floor carried 17.18 mN at a positive 24.90 µm gap. Both pads were loaded and the low-X wall carried 12.39 mN. The increasingly negative readings exceeded the existing compliant observation window. No release, withdrawal or terminal support test was attempted.

## Removing excess tilt on the approach

[Host prediction](project_edge.py) · [Measured reference](../full_contact_20261212/nomK3BoundOrder/cycle/stop.json) · [Arm path](../../../tasks/automatic_sorting_station/m2_guided_return.py) · [Unit checks](y_remaining/turn_tests.log)

The translated Y +5 mm grip differs from the grip on the nominal platform. In the nominal CAD model, a rigid prediction using the former carried pose hit an elevated outer wall in all five checks below. This includes A/K3 even though the actual nominal approach already cleared the elevated rail. The predictions are planning controls and do not change the separate 200-address geometry table. Each projection uses its earlier in-hand transform and reconstructs the finger midpoint from the measured flange and jaw frames. These values exist only in the host calculation. The nominal order files have no vial-pose commands.

Use the 2.399° inclination at step 5,700 of the nominal A/K3 approach as the wrist reference. If the measured axis is more inclined, apply the excess rotation over the free approach about the descending first full ring. The rest occurs as originally planned near the mouth. The path of the ring and the final attitude of the rigid prediction are preserved. This choice is a simulator observation, without any inferred physical hardware tolerance.

| Order | Forecast with prior grip and fixed wrist | With limited approach angle | Predicted entry checks | Finger reserve at feed |
|---|---|---|---:|---|
| A/K2 to B/K2 | [YLow](y_remaining/AK2_predict.log) | [Cleared](y_remaining/AK2_predict_graded.log) | 375 | Clear |
| A/K3 to B/K3 | [YLow](y_remaining/AK3_predict.log) | [Cleared](y_remaining/AK3_predict_graded.log) | 372 | Clear |
| A/K5 to B/K5 | [YLow](y_remaining/AK5_predict.log) | [Cleared](y_remaining/AK5_predict_graded.log) | 372 | Clear |
| B/K6 to A/K6 | [YLow](y_remaining/BK6_predict.log) | [Cleared](y_remaining/BK6_predict_graded.log) | 372 | Clear |
| B/C10 to A/C10 | [XHigh](y_remaining/BC10_predict.log) | [Cleared](y_remaining/BC10_predict_graded.log) | 363 | First finger at XHigh, no solid intersection |

Every revised prediction includes 420 checks for the initial rise and pitch, 2,910 for the crossing, 210 for the immersed descent, 55 feed positions and a screened vertical withdrawal. Live orders check the actual 199 bodies and measured grip after the hold and again before each leg. A rigid check of the withdrawal after a forecast grip cannot establish that opening is possible from the actual seat.

```bash
key=AK5
# The fixed-wrist forecast stops on the YLow collision.
bash "$D/host.sh" "$O/project_edge.py" "y_remaining/$key.json" "${tag}fixed.json"
# Use a new filename on the controlled approach.
bash "$D/host.sh" "$O/project_edge.py" "y_remaining/$key.json" "${tag}rotated.json" --approach nomK3BoundOrder
bash "$D/host.sh" -m unittest test_m2_guide_exit
```

For A/K3 use y_nominal/AK3.json as the source program. A real measurement of the grip relative to the gripper and box is required for physical deployment.

### B/F9 to A/F9 dense direct order

[Same-body receipt](../full_contact_20261212/bf9Dense/placement_result.json) · [Approach](../full_contact_20261212/bf9Dense/arrival.png) · [Release](../full_contact_20261212/bf9Dense/release.png) · [Launcher status](../full_contact_20261212/bf9Dense/launcher.json)

The 40.55 s dense engagement check had positive foot and native shaft margins of 16.66 and 138.25 µm. Both fingers loaded, and all 3,926 forecast transfer and 93 opening checks passed against the complete measured stock. In the uncut order B0609 rose 36.012 mm, completed a half-second hold and reached A/F9 with pickup and post-hold end motion of 0.1165 and 0.1017 mm. The observed weaker pad stayed above 1.249 N from departure through the loaded dwell. First support occurred at 6,582. Step 6,660 measured 84.50 mN and a 33.08 µm gap. The seven zero-floor steps in opening retained at least 148.62 mN per pad. All 20 terminal samples were supported with 114.32 µm clearance and no change resolved at the reported precision. All 198 other vials retained their slots with at most 14.70 µm displacement in their rack frames and no measured pair force.

The simulator and its independent timer completed 7,452 steps in 1,020.70 s with exit 0. Editing the enclosing shell script while the child ran caused the shell to resume reading at a stale file offset. This caused a [post-run parse error](bf9_dense.log) and prevented automatic receipt generation. The log was checked for solver and capacity errors, the terminal samples were inspected and all three host analyses completed separately from the original data. Both shell launchers now read their entire launch and verification block before waiting. No simulator rerun was used to replace this record.
