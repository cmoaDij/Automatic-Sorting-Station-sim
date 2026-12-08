# Registered fixture with an 11.8 mm tube shaft

The M1 verification environment and M2 screen now open [this station](station.usda) by default. The operator supplied the 11.8 mm straight-body diameter. The straight section, the joining rings on the tapered foot and shoulder, and the printed label share the updated surface. The cap retains its 12.1 mm maximum diameter and the tube is 43.6 mm tall. The 12.095 mm square opening leaves 0.1475 mm per side with an upright, centered shaft.

All five installations compose the same [shaft geometry](shaft.usdc) over their respective [registered fixture](../observed/) layers. The [builder](../../../../tasks/automatic_sorting_station/m2_shaft.py) applies the dimension to the existing stock. Full-stock simulation fills missing seats by referencing the revised A1 tube. Wrist fitting and the CPU and GPU seating checks read the cylinder radius from the selected scene.

The rack registration and previously selected joint trajectories supply initial poses for this derivative. The [prior 200-address review](../observed/review/summary.json) and its RAPP table describe the 12.0 mm shaft. Full-stock success rates require fresh runs.

In the [red K7 replay](red_K7/lift.json), CPU PhysX with continuous collision detection at 3840 Hz lifted the tube 35.841 mm and maintained opposed pad contact for the 0.5 s hold. No negative target separation or neighboring tube leaving its seat was recorded through the hold. With the same joint trajectory, the 12.0 mm shaft had reached a minimum separation of −0.0077 mm against an internal divider by closure. This replay ended before placement.

To replay the red K7 pickup with the same joint commands and a half-second hold, run from the repository root and use a fresh output directory.

```bash
tasks/automatic_sorting_station/run_m2.sh contacts \
    --scene MyResults/M2/inner_grip/shaft_11p8/station.usda \
    --contact-rack A --contact-slot K7 --arm-gravity-control \
    --grip-routes MyResults/M2/inner_grip/observed/review/selected_paths.json \
    --lift-only --hold-seconds 0.5 --output /tmp/red_k7_11p8
```
