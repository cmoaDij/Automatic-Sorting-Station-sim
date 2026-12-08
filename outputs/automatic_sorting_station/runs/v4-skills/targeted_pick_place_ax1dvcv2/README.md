# Targeted vial pickup and placement

The original V4 visual-servo experts completed one F1 to H2 simulation after removal of the separately trained XY controller. The complete placement check measured **0.367 mm** lateral seating error with the released vial settled on the target floor. H2 was vacated at fixture preparation. The native run used CPU PhysX and RTX rendering on GPU 3. The proposed pair of learned policies has not been trained or evaluated on hardware. [Protocol](protocol.json) · [Native run](expert_f1_h2/README.md) · [56 regression checks](station_tests.log)

## Goal input

The same post-placement survey exposure contained two neighboring occupied source cells in Rack A. Using tag PnP, the calibrated grid, the camera transform and a local color-template fit gave B1 at (114.48, 217.68) and B2 at (131.68, 217.63) in pixels. Changing the selected slot moved the target-channel peak by 17.2 px without changing the RGB input. This checks construction of the input. Following the requested target still needs closed-loop policy trials. [Separate input channels](goal_prompt.png) · [Source exposure and measurements](goal_prompt.json)

The survey showed rack tags 3 and 4. Both the recorded held-lift view and the near-placement view lacked visible rack tags. A stationary-rack estimate can be propagated through hand-eye calibration and encoder kinematics. Local visual features can confirm the prediction, and an uncertain rack or target requires a fresh view.

## Loaded tool orientation

The new expert replay returned to the survey between simulation times 19.475 s and 25.65 s while holding the vial. Maximum flange deviation from world vertical was **38.91°** in this interval and **1.14°** during insertion. The current joint-space survey transit is incompatible with strictly vertical transport. Collect demonstrations after designing and checking an upright path, or use a commissioned independent survey camera. The existing simulation planner and slip guard also use the simulated vial pose. The proposed deployed actors and planner will need sensor-based inputs for a sensor-only trial. [Trajectory](expert_f1_h2/trajectory.csv) · [Final exposure](expert_f1_h2/keyframes/obs_006_2.jpg)

## Design basis

MOO conditions a manipulation policy with an image-space target derived from observations. On a calibrated rack, a commanded slot and observed cap or divider give the target location without a language grounding model. A per-vial barcode serves a different job, verifying individual identity if vials are mixed or rearranged. Neither goal encoding adds a software dependency to the existing project. Search terms were “robot manipulation target object mask image point spatial conditioning” and “MOO mask robot manipulation.” [Stone et al., CoRL 2023](https://proceedings.mlr.press/v229/stone23a.html)

Rajeswaran et al. used demonstrations with policy gradients for simulated dexterous manipulation. For this station the proposed experiment would clone the current experts separately and update each actor with PPO on fresh simulated rollouts. A matched PPO-from-scratch control and a cloned-only control would distinguish faster learning from a favorable initialization or easier trial mix. No published success rate transfers to this setup. [Rajeswaran et al., RSS 2018](https://arxiv.org/abs/1709.10087) · [Schulman et al., 2017](https://arxiv.org/abs/1707.06347)
