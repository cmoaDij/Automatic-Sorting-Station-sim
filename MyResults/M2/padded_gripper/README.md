# M2 pickup with the installed finger pads

Use [station.usda](station.usda) for nominal pickup. The other four entry layers in this directory carry the same gripper on the previously defined rack translations. The derivative changes the primary tube-handling gripper. The box-handling arm retains its own tooling.

## Hardware inputs and limits of the model

The operator reports a 7.00 mm width command, a 1.5 N·m torque setting and 0.85 mm of anti-slip rubber on the inside of each finger. The station can hold a tube at those settings. The seven insertion captures contain 2,941 telemetry rows. Five episodes report 7.21 mm throughout insertion and two report 7.28 mm. They do not include a simultaneous independent measurement of finger normal force or compression. The view before insertion shows the cap between the two fingers. [Real wrist image](../../../insertion_training/insertion_training/episode1/training/observations/attempt_001/precontact.png) · [Example feedback](../../../insertion_training/insertion_training/episode1/training/observations/attempt_001/contact_feedback.csv)

The planning command uses the encoder width before subtracting any pad thickness. The USD contains separate visual and contact geometry on both forks of each finger, fitted to transverse sections of the curved inner STEP faces. The assumed footprint extends from 17.5 mm to 0.15 mm behind the metal tip. The 0.85 mm dimension is measured normal to the curved face. At a 7.00 mm command, the closest undeformed opposing pad surfaces in this model are 6.15 mm apart. Contact elsewhere along the curved face can occur at a different separation. The simulation uses rigid pads with nominal static and sliding friction coefficients of 0.80 and 0.65. Their footprint, friction and compression response still need direct physical measurements. [Gripper layer](gripper.usda) · [CAD section builder](../../../tasks/automatic_sorting_station/m2_build_pads.py)

The USD retains the operator's torque setting and uses the inherited **30 N width-drive ceiling** for the reported simulations. The actual force depends on width error, motor drive and load. The torque-to-force conversion for this gripper has not been measured. The historical 0.5 N closing effort on each slider is disabled in padded runs. Supplying measured effective full-width travel in m/rad to the builder applies a new force ceiling equal to motor torque divided by that effective travel. The travel must account for transmission losses. A force-gauge reading at the same width and torque can instead establish the operating-point conversion. The SDK used for the real run matters because some interfaces expose a force command in N. [AgileX gripper API](https://github.com/agilexrobotics/pyAgxArm/blob/master/docs/effector/agx_gripper/agx_gripper_api.md)

## Nominal full-rack checks

All 200 addresses were checked with the neighboring tubes seated in both racks. Holding the archived arm paths and entry widths fixed while commanding 7 mm left three paths with two-pad engagement and sampled clearance. Of the remaining 197, 29 failed during approach and 168 during closure. Re-solving the archived poses with variations in entry opening and depth produced 154 verified local paths. The other 46 remain unresolved by that search. The geometric lift carries the payload and checks the surrounding geometry. The PhysX tests below leave the target free to move. [Archived-path replay](archived_replay.json) · [Per-address replanning](pick_paths.json)

| Full-rack CPU CCD test at 3,840 Hz | Actual slider separation at closure | Target contact at closure | Tube rise at lift apex |
| --- | ---: | --- | ---: |
| Red A1, old arm path at 7 mm | 10.99 mm | One metal finger | −0.022 mm |
| Red F5, replanned at 7 mm | 7.75 mm | Pads on both fingers | +0.0002 mm |

At the apex neither tube touched a finger. A control kept only the target tube in red F5 with the same rack, arm trajectory and gripper settings. Both pads still contacted it at closure and both lost it by the apex. Removing the surrounding tubes alone did not restore the grip. During the A1 trial the tool contacted B1, B2 and the box wall. During F5 it contacted F4 and F6. A separate control used the V4 expert's 60/s and 1.2 damping ratio for the finger coupling. This brought the F5 closing width to 7.71 mm. Neither tube followed the lift in that control. [CPU contact and motion records](native_contacts.json)

A depth control brought the F5 grip from 5.5 mm to 10.0 mm below the seated cap top. The 10.0 mm path passed the same geometry checks. It left the tube in its slot in both full-stock and isolated-target CCD runs. [Depth control path](f5_depth_control.json)

The discrete GPU prescreen executed 154 nominal paths and 32 one-factor controls in 186 replicas with a ring of immediate neighbors. Of the nominal paths, 22 produced more than 25 mm of upward displacement and zero also passed the return-to-seat endpoint. Red G4 reported a 32.1 m displacement during a commanded 36 mm lift. This numerical ejection makes the displacement count unsuitable as a count of held tubes. The full-stock CPU CCD cross-check gave -0.000 mm for red E5 (GPU +34.36 mm) and +0.001 mm for red G4. The 46 addresses without a warm-start path had no GPU grip attempt. [GPU rows](gpu_grips.json) · [Summary and hardware inputs](results.json)

## Interpreting the A1 clearance

In the earlier bare-finger run the smallest planned distance from a finger to another object was +0.330 mm, at the cap of red B1. At closure the simulated flange was displaced by approximately (+0.17, −0.31, −0.70) mm along the station axes. Substituting the simulated joint readbacks and both slider positions into the CAD query, with B1 kept at its nominal seat, gave −0.030 mm. A negative result means a geometric intersection at that reconstructed posture. The two distances refer to different configurations. The native finger contact skin is 0.40 mm and the cap skin is 0.09 mm. Their sum can trigger contact generation before the nominal surfaces touch. The CAD distance query uses the surfaces themselves. [Original signed distances](../refinement/clearance.json)

The updated A1 control uses the same archived arm waypoints and a 7 mm command. The metal finger to B1 clearance at the planned close pose is +0.331 mm. The readback-based CAD replay gives −0.339 mm. The gripper's master slider reported 7.13 mm while the difference between the two finger sliders was 10.99 mm. The native solver also reported a B1 contact. No real finger-to-neighbor clearance was measured. [New signed distances](close_clearance.json) · [Distance replay](../../../tasks/automatic_sorting_station/m2_close_clearance.py)

## Reproduce

Run these commands from the repository root with the station's Isaac 5.1 environment. Use fresh output directories. The 200-address files above used the warm-start search. Omitting that flag enables the broader search. Archived bare-finger runs can be reproduced by passing their original scene explicitly. The original optical catalogs describe the bare-finger station. The full M2 runner surveys the padded layouts and supplies their new catalogs when reproducing the complete pipeline.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
runner=tasks/automatic_sorting_station/run_m2.sh
gripper=MyResults/M2/padded_gripper
"$runner" pickup --warm-start-only --grip-routes MyResults/M2/refinement/pick_paths.json --output /tmp/padded-pick-new
"$runner" contacts --lift-only --contact-rack A --contact-slot F5 --grip-routes "$gripper/pick_paths.json" --output /tmp/padded-f5-new
"$runner" contacts --lift-only --contact-rack A --contact-slot A1 --grip-routes "$gripper/waypoint_control.json" --output /tmp/padded-a1-control-new
"$runner" gpu-sweep --envs 186 --grip-routes "$gripper/pick_paths.json" --output /tmp/padded-gpu-new
```
