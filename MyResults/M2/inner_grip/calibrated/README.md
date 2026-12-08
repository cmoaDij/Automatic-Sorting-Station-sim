# Full-stock pickup and placement

The nominal manipulation scene is [station.usda](station.usda). Rack A is red and rack B is yellow. Each rack has ten rows (A–H, J, K) and ten columns. In the local test both racks start full. The expert picks one addressed tube, holds it above the divider, then returns it to the seat it emptied. Each address starts from a fresh full station. The acceptance table for sorting, scanning and box exchange is maintained separately in [the M2 report](../../README.md).

## Nominal results

The controller uses scripted trajectories. The 200 independently selected full-stock replays include 196 sustained pickups and 118 complete pick-and-return cycles (56 red, 62 yellow). All 200 selected trajectories have zero unintended finger contacts and zero displaced neighbors that cleared their own cells. The maximum upward motion of any monitored neighboring tube was 0.09632 mm. The table selects one tested path per address from 377 development trials. These counts do not estimate a repeated-trial success probability.

| Selected outcome | Addresses |
| --- | ---: |
| Passed the complete pickup and placement test | 118 |
| Lifted and released; final pose outside the nominal centered cell-fit test | 52 |
| Lifted and ended inside; transient penetration prevented acceptance | 26 |
| Missed sustained pickup (A1 and A10 in each rack) | 4 |

An endpoint outside the fit test may still be in the correct physical pocket, especially along the external wall. This review only counts a placement that actually met the specified shaft fit and support checks. The baseline had 97 complete cycles. The independent return paths accounted for the additional 21.

[Per-address results](review/slots.csv) · [Replayable joint commands](review/selected_paths.json) · [Independent geometric verification](review/selected_geometry.json) · [Native contact records and alternate routes](review/native_evidence.zip) · [Summary](review/summary.json)

The four clean GPU shards ran 232 probes, including 200 nominal addresses and 32 parameter perturbations. On the baseline routes, the GPU recorded 20 nominal lifts above its height threshold and one lift with a passing final endpoint. It uses a local neighbor arrangement, discrete GPU contact and endpoint measurements. The physical full-stock counts above come from the independent CPU runs. [GPU results](review/gpu_prescreen.json)

## Gripper and contact geometry

The hardware command is 7 mm, with the Piper-X torque setting at 1.5 N·m. Only the two inward-facing gripping surfaces carry the 0.85 mm non-slip material. Each outer surface retains its metal collision geometry and material. Both pads transmit load through contact. The tube stays a free rigid body through closure, lift, placement and release.

The two simulated finger sliders receive opposed half-width targets. The simulated slider limit is 6 N per finger. The nominal static and dynamic friction coefficients on the non-slip material are 0.8 and 0.65. The contact stiffness is 9,000 N/m. These are model parameters. The seven hardware insertion recordings give a comparator for the loaded opening (7.21–7.28 mm). They do not provide the transmission ratio or force measurements for fitting these parameters.

Both finger mounts use the station's 113 mm flange-to-tip offset. The earlier manipulation scene used 125.18 mm. The new layer preserves the original visible cap and its existing convex contact envelope. It splits that envelope into twelve sectors and authors the inward pads in local millimetres with a scale of 0.001. This prevents the physics engine from discarding the detail on these small collision surfaces. Original cap-envelope volume and summed sector volume are 1,315.23835 and 1,315.23845 cubic millimetres. The maximum missing support after native mesh cooking is under 0.008 mm for the cap and under 0.007 mm for the pads. [Native collision audit](collision_audit.json)

## What the checks measure

- [Baseline joint paths](pick_paths.json) contain the full open approach, fixed-width closure and 36 mm commanded lift for each address. A second geometric replay checks intermediate joint positions against the station, the other 199 tubes and the payload. [Per-address geometric replay](geometry_replay.json)
- Native CPU PhysX uses continuous collision detection at 3,840 Hz. The two loaded pads and the tube bottom above the divider mouth are checked at 30 Hz over the 0.5 s hold. Nearest-neighbor displacement and whether a neighboring tube leaves its own slot are checked every physics step relative to its rack.
- A local cycle also requires release, floor support, the tube inside its specified cell, 0.6 s of stable seating and no reported penetration against the environment or unintended fingertip contact. The square opening is 12.095 mm wide for a 12.000 mm shaft. The nominal centered clearance is 0.0475 mm on each side.
- A missed pickup stops before placement. A blank placement field in the CSV means the return was skipped. Negative reported separation is simulated penetration in micrometres. A zero records that no negative separation was observed.
- For selected addresses, the insertion route is planned separately from extraction. The planner registers the tube tip and orientation measured in an earlier simulated hold, solves a new joint path and checks the carried geometry again. Execution replays joint commands. Using these development measurements does not validate wrist-camera estimation or a learned policy on the real station.

## Reproduce a local cycle

Run from the repository root in the station's Isaac Sim environment. Each output path must be fresh.

```bash
tool=tasks/automatic_sorting_station
scene=MyResults/M2/inner_grip/calibrated
"$tool/run_m2.sh" contacts --scene "$scene/station.usda" \
    --grip-routes "$scene/review/selected_paths.json" \
    --contact-rack A --contact-slot F5 --arm-gravity-control \
    --hold-seconds 0.5 --stop-on-missed-pickup --output /tmp/m2_f5_new
.venv/bin/python "$tool/m2_stock_cycles.py" --scene "$scene/station.usda" \
    --routes "$scene/review/selected_paths.json" --workers 4 --devices 0 1 \
    --output /tmp/m2_200_new
```

The same contact layer composes over the four translated installation entry points in this directory. The per-address results here cover the nominal installation.
