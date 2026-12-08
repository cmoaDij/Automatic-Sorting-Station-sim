# Fixed-wrist PPO for pickup and placement

The robot starts at a shared observation position, approximately (291.78, 25.48, 312.18) mm in the base frame. The pickup skill holds an upright heading of 180° and returns with the vial. The placement skill starts with a vial already held at the same observation position and uses a fixed heading of −158°. Separate PPO policies use marked wrist-color images to choose local corrections. A depth check confirms the target hole is empty before descent. [Observation poses](observation_pose.json)

| Skill | Open development | Sealed test, two fresh trials per address |
| --- | ---: | ---: |
| Pick the specified vial and return holding it | 60/62 | 117/124 (94.35%) |
| Place a held vial into the specified hole | 47/47 | 94/94 (100%) |

All scheduled starts count. Five pickup trials stopped at optical rim checks and two stopped at jaw contact checks. Successful pickups returned within 0.0068 mm of the observation position according to the simulator. The largest final horizontal center error among successful placements was 1.3771 mm. Placement used four setup-grasp source addresses and 47 destination holes. The continuous source-to-destination experiment is in [Continuous pickup and placement](../04_Continuous_Pick_and_Place/README.md). [Open development audit](development_results.json) · [Sealed audit](sealed_results.json)

![K10 pickup and return with external and wrist camera views](k10_pick_return.jpg)

[A2 placement keyframes](a2_held_placement.jpg) · [K10 pickup-and-return recording](k10_pick_return.mp4) · [A2 held-placement recording](a2_held_placement.mp4) · [Original report and checkpoints](../../outputs/automatic_sorting_station/runs/observation-pose-ppo/independent_skills_01/RESULTS.md)
