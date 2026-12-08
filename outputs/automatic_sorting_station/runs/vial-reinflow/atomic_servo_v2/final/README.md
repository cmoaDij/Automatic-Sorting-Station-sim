# Full-rack visual servo and two local ReinFlow skills

| Skill | Visual-servo expert | BC development | PPO development | Frozen PPO test |
|---|---:|---:|---:|---:|
| pick | 61/62 (98.4%) | 8/10 (80.0%) | 8/10 (80.0%) | 16/20 (80.0%) |
| place | 48/48 (100.0%) | 9/10 (90.0%) | 9/10 (90.0%) | 19/20 (95.0%) |

The expert was evaluated once at each occupied source and each eligible destination. Independent placement starts with an actual F1 pickup. Each scheduled start stays in the denominator. Development compares the same cases for imitation and PPO. The frozen policy test uses separate cases and is independent for each skill. Hardware validation is pending.

| Skill | Successful imitation episodes | Local imitation decisions | PPO decisions, rounds 1 and 2 | Frozen checkpoint |
|---|---:|---:|---:|---|
| pick | 108 | 540 | 58, 52 | [policy.pt](weights/pick/ppo_02/policy.pt) |
| place | 85 | 425 | 58, 60 | [policy.pt](weights/place/ppo_02/policy.pt) |

Each imitation episode includes two fresh visual alignments and three manipulation commands. The trainer reads separate pickup and placement buffers. Survey, setup grasp and high-clearance transfer produce no training rows. Demonstrations come from the open expert cohorts listed in training_source.json. The frozen optical-clearance expert and associated setup are in source/. The documented camera interface repair was applied before the second PPO batch and sealed actor evaluation. The first-round D4 survey stopped before any policy action and was recovered once for training on the original GPU with the same seed and weights. See [sensor_compatibility.json](sensor_compatibility.json).

The [rack maps](expert_slots.png) show all occupied pickup cells and eligible openings. Per-position outcomes, failure phases and report paths are in [results.csv](results.csv). Training totals and hashes are in [results.json](results.json). The [two example trajectories](atomic_trajectories.jpg) show the five marked camera observations actually used for each skill. Individual expert resets are in [expert](expert) and frozen policy resets are in [policy_test](policy_test).

## Policy interface

Both actors consume a 160 × 120 wrist RGB image with the nominated cell marked on every frame, plus 19 camera, fixture and robot feedback values. LK vectors are drawn only when the forward/backward check accepts a measured track. If the target is occluded, calibration and joint feedback keep the same cell marked. The two policies output lateral displacement, flange height and jaw gap in millimetres. The local executor holds the upright wrist orientation. Simulated tube pose is available to the physical guards and outcome judges, outside the policy tensors.

In the open paired pickup experiment, identical seeds, lighting, start perturbations and wrist yaw produced 4/8 physical successes with the preceding clearance rule and 8/8 with the optical-uncertainty rule. The paired case measurements are in [aperture_comparison.csv](aperture_comparison.csv).

The preceding expert revision completed the same set of addresses with separate seeds. It passed 54/62 pickups and 48/48 placements.

## Expert misses by slot

- Pick: F6. 0 stopped before the first local command.
- Place: none. 0 stopped before the first local command.

The independent placement denominator includes start-grasp and transport failures. The reported percentage measures this layout with one new seed at each address; it does not estimate 95% repeatability separately for every cell.
