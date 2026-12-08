# ReinFlow pickup and placement

Separate local policies learned from a visual-servo expert and then took additional PPO updates in simulation. The policies read marked wrist images and robot feedback. They output lateral corrections, flange height, and jaw gap. The placement test begins from a setup grasp performed by the expert. [Training and outcome summary](results.json) · [Trial table](trials.csv)

| Skill | Expert coverage | Imitation development | PPO development | Frozen PPO test |
| --- | ---: | ---: | ---: | ---: |
| Pickup | 61/62 | 8/10 | 8/10 | 16/20 |
| Placement | 48/48 | 9/10 | 9/10 | 19/20 |

The expert supplied 108 successful pickup episodes and 85 successful placement episodes for imitation. In an eight-case paired expert study, a rule accounting for optical uncertainty raised pickup from 4/8 to 8/8. A separate PPO continuation with a jaw-opening penalty, followed by a version with wider exploration, scored 16/20 each against 17/20 for the original policy on the same open cases. [Expert aperture comparison](expert_aperture_control.csv) · [PPO continuation comparison](ppo_aperture_continuations.csv)

![Marked wrist observations used by the two skills](policy_observations.jpg)

[Expert rack coverage](expert_rack_coverage.png) · [Video assembled from independent E1 pickup and H2 placement keyframes](policy_observation_keyframes.mp4) · [E1 receipt](e1_pick_report.json) · [H2 receipt](h2_place_report.json) · [Original report and weights](../../outputs/automatic_sorting_station/runs/vial-reinflow/atomic_servo_v2/final/README.md)
