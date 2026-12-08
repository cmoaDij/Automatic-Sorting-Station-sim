# Continuous inner gripper pads

[Station](station.usda) is a derivative of the registered 11.8 mm shaft scene. Each finger has one signed-distance-field collider, built from the two continuous curved strips supported by the forked metal face. The strips retain the 0.85 mm thickness and leave the CAD cutout open. Both pads use the previous inner-pad material, and the original metal colliders carry their original material.

The red K7 experiment replays the same pickup, inspection move, alignment, descent and release commands in both scenes. It uses the original grasp, a 7 mm close command and a 6 N limit per slider. The joint command at every logged time is checked against the archived failure. PhysX runs on the CPU at 3840 Hz with all 200 tubes in the racks.

Run the following from the repository root. Use new output paths to retain the existing evidence.

```bash
trial=real2sim/sessions/m2_k7_continuous_pad
scene=MyResults/M2/inner_grip/continuous_pad/station.usda
export OMNI_KIT_ACCEPT_EULA=YES
tasks/automatic_sorting_station/run_m2.sh contacts \
    --scene "$scene" --grip-routes "$trial/k7_fixed_route.json" \
    --contact-rack A --contact-slot K7 --arm-gravity-control \
    --hold-seconds 0.5 --stop-on-missed-pickup --output /tmp/k7_continuous_pad
```

The corresponding segmented-pad control uses [the prior station](../shaft_11p8/station.usda) and a separate output directory. [The asset builder](../../../../tasks/automatic_sorting_station/m2_continuous_pads.py) composes the new collider layer over the five fixture installations.

## K7 result

The segmented-pad control lifted the tube 35.84 mm and reproduced the recorded slip. Both pads unloaded while the tube bottom was still 10.35 mm above the slot mouth. The continuous-pad variant lifted the tube 35.50 mm and held it for 0.5 seconds. It lost the tube during the subsequent upward inspection move, before the insertion feed started.

The tube ended seated in K7 with 0.85 seconds of continuous floor support in the continuous-pad run. The fingers had already lost the tube before the commanded release, so the grip retention test failed. Both runs kept neighboring tubes in their original slots. [Matched commands and measured contact](../../../../real2sim/sessions/m2_k7_continuous_pad/comparison.json) · [Displacement and pad-load traces](../../../../real2sim/sessions/m2_k7_continuous_pad/comparison.png)
