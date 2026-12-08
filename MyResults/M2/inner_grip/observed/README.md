# Photo-registered tube height and full-stock manipulation

The current shared [station](station.usda) seats the scanned 43.6 mm tube with its cap top 3.0 mm below the outer rim and 15.0 mm above the inner divider. The red box, yellow box and spare use the same existing box design. This derivative composes the [clean SDGS room](../../../M1_visual/README.md), real-camera extrinsics, the original metal fingers, their inward-facing pads and the shape of the scanned cap. [Measured section and original photographs](source_review/seated_height.png) · [Rendered room at SDGS view 229](source_review/sdgs_229.png) · [Rendered wrist view](source_review/wrist.png)

## Two measurements that changed the scene

- Seven registered views of red K10 place the outer rim 2.66 mm above the cap center. Leaving one view out gives 2.32–2.74 mm. These are estimates from one physical corner. The nominal 3.0 mm in all three boxes uses the existing 15 mm exposed height and the 18 mm CAD rim. The earlier 40 mm tube had been replaced with a 43.6 mm scan while the support depth stayed at 25 mm. The new depth is 28.6 mm. The floor joins the underlying base, its mass and center of mass follow the existing material density, and the tube's physical length and diameter are preserved. [Dimensions](seating.json) · [Image measurements](source_review/registration.json)
- The control software's 113 mm tool offset and the physical reach of the fingers have separate uses. The original mechanical mount puts the near-tip planning point at 125.18 mm from the flange. Across seven real insertion images, the mounted CAD contour differs from the observed finger edges by 1–6 pixels at the two inspected columns. Moving the metal fingers to the 113 mm control point gave 44–54 pixels of error. Both pads follow their respective metal fingers. The outer faces retain their original material. [Hardware and projected contours](source_review/finger_comparison.jpg)

The hardware uses a 7 mm closing command and a Piper-X torque setting of 1.5 N·m. The inward-facing material is 0.85 mm thick. The model uses physical contact with two 6 N slider limits, static/dynamic friction coefficients of 0.8/0.65 and a contact stiffness of 9,000 N/m. The insertion recordings have no calibrated finger-force measurement or transmission ratio.

## Scope of the checks

The independent geometric replay includes a full box on each side, with the target and the other 199 tubes present in each case. It solves the approach, closure and lift at each address with the corrected support and finger mount. All 200 addresses have a path that passes this check. The 200 routes selected after the contact trials also passed independent geometry replay. [Initial joint paths](pick_paths.json) · [Initial geometric replay](geometry_replay.json) · [Selected geometric replay](review/selected_geometry.json)

In Isaac Sim the correctly addressed F6 release sat on its floor for 0.6 s, with the resting cap 2.982 mm below the rim. A wrong cell failed. A deliberately penetrating trajectory also failed after the tube was recentered, with 151 µm penetration retained in its history. [Native CPU continuous-contact controls](source_review/m1_runtime.json)

Each of the five installations was rendered from 20 wrist poses at three simulated light levels. The real lamp has one fixed setting. The following counts require visibility of the central printed ArUco marker and all 200 addresses together. The two outer markers are optional.

| Installation | Passing pose and light combinations out of 60 |
| --- | ---: |
| [Nominal](overviews/station.json) | 39 |
| [X −5 mm](overviews/x_minus_5mm.json) | 36 |
| [X +5 mm](overviews/x_plus_5mm.json) | 33 |
| [Y −5 mm](overviews/y_minus_5mm.json) | 36 |
| [Y +5 mm](overviews/y_plus_5mm.json) | 45 |

Using the central-marker registration from each installation, a projection replay applied ±3 mm and ±5 mm along each rack axis to every address at both cap and empty-opening heights. For each case, one offset had to fit all accepted overview poses for that installation. The entire half-pixel support stayed inside the addressed square in 16,000/16,000 cases. The smallest remaining margin at a 5 mm request was 0.052 mm. The same check runs again at the close wrist view, where the geometry and pixel size differ. [Applied offsets by address](review/hint_offsets.csv) · [Projection counts](review/hint_summary.json)

The full-stock contact test starts fresh at each of the 200 addresses in the nominal installation. A scripted expert closes the opposed jaws and lifts the free tube. Both pads must carry load with the tube bottom above the divider throughout a 0.5 s hold. The expert then returns it to the seat it just emptied. A complete cycle also requires release, 0.6 s of settled floor support, fit inside the addressed 12.095 mm opening, and no reported penetration or unintended finger contact. The shaft diameter is 12.000 mm. Neighbor movement is sampled relative to its rack at every 3,840 Hz CPU physics step. On a missed pickup the test stops before placement. Separate GPU probes use discrete contacts and a local neighborhood.

A development return can use the carried pose measured in a prior simulated hold to plan an independent joint trajectory. Only the joint commands are used in the replay. The original full-task review used a scripted expert. Zero of its 15 fixture and lamp combinations passed all stages, including scanner access and box exchange. This derivative measures pickup and local insertion. Learned policy execution and operation on the physical robot require separate evidence. [Original working-area catalog](../../review/catalog.json)

Across 303 native CPU trials, 196 addresses had a sustained opposed-pad pickup and 143 had a pickup with no detected penetration or unintended finger contact. The baseline completed 112 local returns. After checking alternative commands, 119 addresses completed an entire return, including 56 in the red box and 63 in the yellow box. No neighboring tube left its slot in any trial. The four unresolved pickups were A1 and A10 in each box. The 81 remaining local failures comprise those four pickups, 35 cases with penetration by closure, 18 by lift, 19 by return, one after jaw opening, and four with the shaft outside the addressed opening after release. All counts refer to one selected native replay per address. [Per-slot results and closing loads](review/slots.csv) · [Counts and scene hashes](review/summary.json) · [Selected commands](review/selected_paths.json) · [Raw native evidence](review/native_evidence.zip)

All 35 cases with penetration by closure lay on the perimeter, in column 1, column 10 or row K. The shaft intersected an internal divider by 4.7–15.3 µm. In 17 of the 18 cases first detected by lift, the shaft contacted an outer box wall. The remaining case involved an internal divider. The four missed pickups and the two types of interference appear on different parts of the rack. [Map of all 200 outcomes](review/stock_map.png)

For red A1 the measured closing width was 7.225 mm. One pad carried 0.727 N and the other carried 0 N. Both loads dropped to zero as the fingers rose, and the tube stayed on its floor. Red A10 had positive loads on both pads at closure in its selected trial, then lost the pickup during the lift. At red F5, both pads still carried load at the top, 1.31 N and 1.41 N, with the tube bottom 7.32 mm above the divider. A fresh F5 scripted replay using native tensor body identities reproduced the full contact record, including 35.896 mm of lift and 0.850 s of clean seating. [Closing loads and sustained pickup for all 200 addresses](review/slots.csv) · [Native contact histories](review/native_evidence.zip)

With the local contact-screen inventory, single-GPU banks of 64 and 256 stations responded to opposite 0.01 rad arm commands on adjacent lanes. The signed joint response ranged from 0.00875 to 0.00876 rad. Resetting the first arm preserved the remaining arms' joint positions in both banks. Each lane contained two arms, the physical fixture, the target tube and eight other free tubes. [Native GPU reset and arm-response records](review/parallel.json)

The GPU contact sweep completed 232 cases, including a baseline at every address. At 26 of the 200 baseline sites the free box kept the addressed opening registered at closure, lift and release. Only yellow D3 cleared the divider with the tube still within both finger bounds at the sampled lift. Its endpoint missed the seat. Zero baseline sites passed both checks. An eight-replica stationary control showed up to 248 mm of box motion within 67 ms, before any arm motion. Disabling the hinges or removing tube contacts separately reduced the motion in diagnostic replicas. The delivered scene preserves both. [Per-address GPU records](review/gpu_prescreen.json) · [GPU summary](review/gpu_summary.json) · [Stationary controls and earlier unfiltered records](review/gpu_controls.zip)

The separate sensitivity experiment tested the arm position and damping gains together and the finger contact friction coefficients separately at 0.75× and 1.25×. Each setting used eight sites, with a fresh nominal and a fresh varied run at the same address on the same device and replica. None of the 32 paired baseline runs passed lift and endpoint together. These measurements leave the training range for both factors unresolved. The RAPP table lists the component evidence and its scope, including the overview light settings, the bounded hint bias and the unmeasured real remount and hand-eye variation. [Paired results](review/gpu_sensitivity.csv) · [RAPP settings and decisions](review/rapp.csv)

## Reproduction

From the repository root, use the station's Isaac Sim environment and fresh output directories.

```bash
tool=tasks/automatic_sorting_station
scene=MyResults/M2/inner_grip/observed
"$tool/run_m1.sh" verify --scene "$scene/station.usda" --output /tmp/sorting_seated_controls
"$tool/run_m2.sh" contacts --scene "$scene/station.usda" \
    --grip-routes "$scene/review/selected_paths.json" --contact-rack A --contact-slot F5 \
    --arm-gravity-control --hold-seconds 0.5 --stop-on-missed-pickup --output /tmp/sorting_seated_f5
.venv/bin/python "$tool/m2_stock_cycles.py" --no-adaptive-insertion --workers 4 --devices 0 1 --output /tmp/sorting_seated_200
```

## Wrist-guided insertion

The M2 simulation expert chooses an insertion from the current D435 color/depth image, encoder readings and the rack frame measured from the middle ArUco marker. It fits the held shaft, the machined top annulus of the cap and the addressed empty opening. When the tube hides the opening, the expert retains the address and checks alternative views. It can raise the tube, move sideways or pivot the wrist while translating. If a straight lift reaches a joint limit, it can tilt at a lower height. It chooses the final rotation and release height using the observed tube and opening. Every candidate is checked against the full-stock geometry and joint limits. Hardware recordings supply calibration. The independent simulator evaluator checks contact and seating. [Nominal registration image](overviews/station_center.png) · [Registered rack frame](overviews/station_registration.json)

On four live wrist frames recorded at held pickup endpoints, the shaft-based estimate had horizontal tip errors of 0.087–0.202 mm. Using the flat top annulus and the RTX pixel-center convention gave 0.018–0.022 mm horizontal errors and 0.005–0.023° axis errors. The independent reference came from the corresponding physical simulation at matching encoder positions. These measurements describe the rendered views at the pickup apex. [Shaft fit](source_review/held_fit.json) · [Cap plane and rim fit](source_review/held_cap_fit.json)

In six close observations with a requested 5 mm hint offset, the camera acquired the four occupied targets and two empty openings. In a separate test the wrist started with yellow F5 occluded, rejected a blocked approach and acquired the opening after moving laterally and up. [Six visible targets](source_review/target_fits_clear.json) · [Occluded F5 observations](source_review/target_fits_blocked.json) · [Starting view](source_review/place_F5_initial.png) · [Recovered view](source_review/place_F5_last.png)

In the loaded red K1 trial the carried tube hid the opening in the first frame. A second frame above the rim showed the same empty corner. The two frames retain the requested 5 mm marker offset. [Wrist images with the retained marker and fitted opening](source_review/red_K1_reobservation.jpg) · [Encoder positions and optical fit](source_review/red_K1_reobservation.json)

Red F5 shows the complete observation sequence. The carried tube occludes the slot, the arm moves to the side to measure the empty opening, then the arm returns above the measured slot. The yellow cross stays at the biased hint. The blue outline in the final frame records the empty pocket last seen from the side. [Four actual simulated wrist frames](source_review/red_F5_active.jpg)

At red K1, checking only the path after the starting configuration allowed the held tube to sweep into the outer shell by 0.173 mm during reobservation. The current expert checks the optically estimated payload at the starting configuration before commanding a new wrist move. An independent full-stock run held K1 through a 35.928 mm lift, then stopped at the occluded view because its estimated shaft intersected the modeled shell. The native evaluator recorded zero penetration and no neighboring tube left its slot. The expert did not place K1.

The depth camera can see either side of a 0.45 mm divider. The expert uses the direction of the incoming ray and the CAD surfaces at that particular pocket, including the thicker outer shell at the corners. In eight clear frames from loaded red F5 and K1, the fitted horizontal opening center was 0.021–0.041 mm from the nominal CAD coordinate. The rack can move slightly on its supports. This comparison uses the static design coordinate. [Individual frames and assigned wall surfaces](source_review/slot_wall_fit.json)

The middle marker and the requested offset guide the search. Only a pocket center measured by the wrist can set the descent target. After an oblique observation the expert can return to its pickup attitude and measure the carried tube again while retaining the empty pocket position. It limits commanded speed using each simulated joint's authored drive limit, including the peak of the command ramp. When it needs a turn or a lateral crossing, it completes the alignment above the slot, checks both pad loads and fits the held tube again before solving the descent. The grip monitor reads simulated pad contact at 30 Hz. The supplied hardware recordings contain no corresponding pair of measured pad forces. The descent uses the station's 16 mm/s simulated insertion feed. A narrow aperture still constrains the shaft direction when the shaft enters the box.

Across 21 live development runs at red B4, F1, F5 and K1, the controller captured 105 wrist frames. It observed a complete opening in 13 runs and selected a placement in eight. None of these 21 runs passed the full local cycle. They include earlier controllers and repeated attempts at the same address. Two early F1 runs also logged PhysX material-face warnings and failed. [Per-run decisions](agent/trials.csv) · [Wrist images, depths, commands and native contact logs](agent/evidence.zip)

The 200-address runner defaults to the wrist-guided expert on the photo-registered scene. To keep the whole box assembled during a trial it picks one tube and inserts it into the slot it just emptied. The scripted control can be replayed with `--no-adaptive-insertion`. The one-address command below runs the same expert used by the batch runner.

```bash
tool=tasks/automatic_sorting_station
scene=MyResults/M2/inner_grip/observed
"$tool/run_m2.sh" agent-contacts --scene "$scene/station.usda" \
    --grip-routes "$scene/review/selected_paths.json" --contact-rack A --contact-slot F5 \
    --arm-gravity-control --hold-seconds 0.5 --stop-on-missed-pickup --bias-xy-mm 5 0 \
    --output /tmp/sorting_active_f5
.venv/bin/python "$tool/m2_stock_cycles.py" --workers 4 --devices 0 1 \
    --bias-xy-mm 5 0 --output /tmp/sorting_active_200
```
