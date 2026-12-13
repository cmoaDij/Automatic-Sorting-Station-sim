# M3 scanner sorting and single-arm box exchange

The main arm sorts one vial in the registered 11.8 mm workstation. The exchange uses Rack B, the white staging table and the opposite Piper-X while the primary arm holds its parked joints. Both use Isaac Sim 5.1 with 480 Hz PhysX Direct GPU PGS and 120 Hz arm commands. [Simulation contract](CONTRACT.md)

## Scanner sorting

The verified A/F5 to A/G5 run lifted the vial 35.98 mm, rendered a fresh EW-3200 frame and decoded `A0605` at the first checked wrist pose. The carried base shifted 0.0244 mm relative to the flange during the return. All 20 post-withdrawal samples registered floor contact, and the minimum CAD wall margin was 0.112 mm. The inventory receipt was written after the seating check. The run took 299.27 s from launch to clean exit on an RTX 5880 Ada. [Report](sort_verified/report.json) · [Rendered read](sort_verified/scanner_+00.png) · [Inventory receipt](sort_verified/inventory.json) · [120 Hz demonstration](sort_verified/demonstration.npz)

## Exchange method

The stock corner grip squeezed perpendicular walls while the dock carried the box. The derivative in the exchange runner adds a side-mounted lifting handle above the hinge sweep to the old box and spare. The handle uses the existing shell material pair and PhysX contact offsets. The dock uses the 0.10 mm contact offset from the M2 hinge trials. The geometry, mass and contact history of both boxes, the lids and the independent vials remain live throughout each run. [Stock grip control](controls/stock_corner/report.json) · [Accessory authoring](../../tasks/automatic_sorting_station/m3_box_setup.py) · [Research record](research.json)

The route checks the hand and the transported closed box against the workstation geometry. During placement the controller levels the measured box over the registered support and adjusts height to unload the hand before release. The spare opening follows the measured hinge angle in the seated dock frame and reinforces the lip normal within the hinge's swing plane. The hand withdraws past balance for the passive sweep to the open stop. The trace records finger forces, supports, body poses and retained cells at 30 Hz. [Route](rack_b_route.json) · [Controller](../../tasks/automatic_sorting_station/m3_exchange.py)

The 0.8 N opening control reached 36.96°. With the revised force direction and travel, the opposite hand pushed a freshly seated spare from closed to 96.85°, then withdrew. The cover settled at 125.00°, with 0.42 mm peak body displacement and 1.61 N peak sampled lid contact. [Opening baseline](controls/opening_force_baseline/report.json) · [Isolated opening](controls/active_opening/report.json)

## Continuous exchange

The empty Rack B exchange finished in 146.43 s of simulation and 836.52 s from launch to clean exit. The old and spare boxes lifted 34.07 mm and 27.96 mm. Before opening the jaws, the table registered 2.20 N on the old box and the dock registered 2.04 N on the spare. Both boxes stayed seated with zero finger load after withdrawal. The opposite hand then pushed the spare lid past balance and it settled at 125.00°. Peak parked-joint error was 0.000071 rad, and peak neighboring vial translation was 0.179 mm. The continuous trace confirms the phase order and the final support states. [Report](exchange_empty_03/report.json) · [Trace](exchange_empty_03/trace.jsonl) · [Timing](exchange_empty_03/timing.txt)

The highest tested load to complete the exchange was six vials per box, with a gross mass of 0.2666 kg per box. The old and spare lifted 33.33 mm and 25.80 mm. The table carried 2.21 N and the dock carried 2.28 N before their respective releases. Both boxes had zero finger load after withdrawal. The opposite hand pushed the spare lid to 97.42° and withdrew. The lid stayed at 125.00° for the final observation and both boxes retained their original cells throughout. The run finished in 141.58 s of simulation and 862.25 s from launch to clean exit. Peak parked-joint error and neighboring vial shift were 0.000071 rad and 0.179 mm. [Report](exchange_partial_6_02/report.json) · [Trace](exchange_partial_6_02/trace.jsonl) · [Timing](exchange_partial_6_02/timing.txt)

The raw dock normal-force channel in the 6-vial run read about 5.23 N after withdrawal. The steady reaction calculated from mass and vertical momentum was 2.62 N. The recorded pose, sustained contact and zero finger load confirmed seating. The reported raw channel remains available in the trace. [Support measurements](exchange_partial_6_02/report.json)

## Load and contact checks

| Vials per box | Gross mass | Observation |
| --- | ---: | --- |
| Empty | 0.246 kg | The hand lifted the box 18.44 mm in the short trial. The lowest point cleared the dock by 3.40 mm. [Lift](controls/flat_handle_empty/report.json) |
| 6, balanced | 0.267 kg | Both boxes completed the uninterrupted exchange with all six vials in their original cells. [Continuous exchange](exchange_partial_6_02/report.json) |
| 12, balanced | 0.288 kg | The old box was placed and the spare was carried above the dock. The updated run stopped on the Jacobian check during spare alignment and retained all 12 vials. [Lift](controls/lift_partial_12/report.json) · [Continuous attempt](exchange_partial_12_04/report.json) |
| 20, balanced | 0.316 kg | The box cleared the dock by 2.17 mm with all 20 vials retained. [Lift](controls/lift_partial_20/report.json) |
| 28, balanced | 0.344 kg | The box cleared the dock by 5.61 mm. The first 20 mm of the checked hand translation kept the box off the dock under opposed load. [Lift](controls/lift_partial_28/report.json) · [Initial carry](controls/carry_start_partial_28/report.json) |
| 34, balanced | 0.365 kg | The box lost finger support during the lift and took support on a dock rail. All 34 vials stayed inside their cells. [Lift](controls/lift_partial_34/report.json) |
| 50, balanced | 0.421 kg | The box did not clear the dock. The closed assembly's center of mass was 64.81 mm along the box's first axis. All 50 vials were retained. [Lift](controls/lift_partial_50/report.json) |
| 50, asymmetric | 0.421 kg | The box did not clear the dock with the center of mass shifted 13.05 mm along its first axis. All 50 vials were retained. [Lift](controls/lift_asymmetric_50/report.json) |
| 100, full grid | 0.596 kg | The dock remained loaded at the lift checkpoint with all 100 vials retained. [Lift](controls/flat_handle_full/report.json) |

The 28-vial continuous attempt lost its grip 3.27 s into the old box carry. The box shifted 22.96 mm relative to the flange by the grip-loss sample and all 28 vials stayed in their cells. Both 12 and 20 vials reached the staging table in continuous runs that stopped before release. The hand retained the boxes after the final stage pose exceeded the existing 4 mm allowance. [28-vial attempt](exchange_partial_28/report.json) · [12-vial attempt](exchange_partial_12/report.json) · [20-vial attempt](exchange_partial_20_02/report.json)

An isolated 20-vial trial with horizontal feedback reached the table with a 2.85 mm position error and retained all vials. In continuous runs, the same controller reached the table with a 5.09 mm position error at 20 vials and left the supported 12-vial box tilted 4.3°. The descent now reobserves position and orientation and pauses downward movement when it needs to correct the pose. A 12-vial pose check reached 1.23 mm horizontal error and about 0.02° tilt at 0.10 mm above the table. Separately, the spare lifted 23.14 mm with all 20 vials retained. [20-vial table contact](controls/table_feedback_touch_20/report.json) · [20-vial continuous trial](exchange_partial_20_03/report.json) · [12-vial continuous trial](exchange_partial_12_02/report.json) · [12-vial pose check](controls/table_pose_near_12/report.json) · [Loaded spare lift](controls/lift_spare_partial_20/report.json)

In the staged release control, the table carried 2.084 N before the jaws opened and 2.409 N after withdrawal. The fingers exerted zero force after withdrawal. In the first continuous empty-box run the hand overshot this support transfer and pressed into the table. The controller now uses the sign of hand load to back away from preload before opening the jaws. [Release control](controls/supported_table_release/report.json) · [First continuous run](exchange_empty_01/report.json)

The second empty-box attempt moved the spare above the original dock and stopped against a rail. Reobserving the box relative to the hand during alignment reduced the maximum footprint error to 0.006 mm in a staged trial ending above the rails. [Second continuous run](exchange_empty_02/report.json) · [Dock alignment](controls/dock_alignment/report.json)

The 6-vial and 12-vial exchanges carried the spare over the dock and stopped at the Jacobian check for leveling at carry height. The revised approach centers the loaded spare just above the rails before leveling. A CAD replay of both recorded stop poses checked the two approach legs and found peak condition numbers of 27.75 and 29.05 against the original limit of 30. In fresh contact trials, the opposite hand supported each payload throughout alignment, ending with bottom footprint errors of 0.082 mm and 0.119 mm. [6-vial carry](exchange_partial_6/report.json) · [12-vial carry](exchange_partial_12_03/report.json) · [6-vial dock alignment](controls/dock_alignment_partial_6/report.json) · [12-vial dock alignment](controls/dock_alignment_partial_12/report.json)

## Reproduce

Run from the repository root. Use fresh output directories and select one GPU per run. Omit `--lift-only` for a continuous exchange. The 50-vial partial and asymmetric cases have equal mass and different occupied cells. Use `--vial-count` for a narrower load comparison with actual vial bodies.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
export CUDA_VISIBLE_DEVICES=0
station=tasks/automatic_sorting_station
scene=MyResults/M2/inner_grip/shaft_11p8/station.usda
plan=MyResults/M3/rack_b_route.json

"$station/run_m2.sh" sort --scene "$scene" \
  --grip-routes MyResults/M2/corner_grip_20261210/registered_sort_route.json \
  --contact-rack A --contact-slot F5 --destination A/G5 --record-demo --output /tmp/m3-sort-new

"$station/run_m1.sh" m3-exchange --scene "$scene" --plan "$plan" \
  --load empty --lift-only --output /tmp/m3-lift-new

"$station/run_m1.sh" m3-exchange --scene "$scene" --plan "$plan" \
  --load empty --output /tmp/m3-exchange-new

"$station/run_m1.sh" m3-exchange --scene "$scene" --plan "$plan" \
  --load partial --vial-count 6 --output /tmp/m3-exchange-6-new
```

Use `lift_verified` in `report.json` for an isolated lift and `exchange_verified` for a complete exchange. An expected physical stop records the phase and measured reason in the report. The standalone route generator is `m3_exchange_plan.py`. It uses the registered scene, the nominal `MyResults/M2/short_checks_20261210/box_plan_B.json` hinge routes and the station's USD, EAIK and FCL dependencies.

The carry handle is a simulation accessory. The exchange uses simulator measurements of box pose, contact and hinge angle. Physical validation needs operator commissioning of the handle and the corresponding observations on the station.

The related CPU suite passed 73 tests and 8 subtests. The two successful exchange runs stayed below 1.3% of configured GPU contact-buffer capacity.
