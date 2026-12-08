# Pickup PPO with a clearance penalty and wider aperture exploration

The original pickup actor completed 17 of 20 paired development cases. Both continuations completed 16 of 20. The original actor remains the better-scoring checkpoint on this set. Each actor saw the same target addresses, start seeds and lighting, and ran with transition exploration disabled. Physical success required a verified grasp and lift of the nominated vial with neighboring vials within the original movement tolerance. Evaluation took place in Isaac Sim 5.1 with CPU PhysX and RTX rendering. Training used CUDA. Real-robot performance is unverified.

| Pickup policy | Additional online episodes | Physical pickups | Tight-source pickups | Mean measured aperture on the 12 tight starts |
|---|---:|---:|---:|---:|
| Original checkpoint | 0 | 17/20 | 9/12 | 7.671 mm |
| Aperture penalty | 60 | 16/20 | 9/12 | 7.684 mm |
| Same penalty with wider training exploration | 80 more | 16/20 | 9/12 | 7.666 mm |

The first continuation used 282 policy decisions across three PPO rounds. The second added 376 decisions across four rounds. Every action in the 140 new training episodes was sampled by the corresponding behavior policy. The second continuation initialized the same actor tensors with an additional 0.30 mm aperture standard deviation per flow step during stochastic alignment. Collection and PPO likelihood replay used the same recorded setting. Frozen original pickup and placement checkpoints reproduced their evaluation actions and sampled paths with the updated code.

At K8 a training rollout lifted the vial at 7.40 mm. The final policy used 7.80 mm in the K8 evaluation and contacted the neighboring vial. Across the four wider K8 training trials the other three entry apertures were 7.55, 7.82 and 7.91 mm, all ending in descent contact. These trials had different start seeds. At one fixed K8 training observation the original evaluation-policy median was 7.794 mm and the final median was 7.792 mm. Exploration reached narrower apertures, while the evaluated actor kept selecting nearly the same width. [Training rollout](online_01/pick_86006/report.json) · [Evaluation rollout](candidate_dev/pick_84002/report.json) · [Fixed-observation output check](evaluation_aperture_probe.json)

The wider-exploration policy recovered B1 and lost G1 and K9 relative to the original. Its G1, K8 and F9 descent stops involved a neighboring vial, while K9 involved the nominated vial. The aperture cost and the terminal reward were checked against every saved transition. Individual results and receipt paths are available in the [three-way case comparison](comparison.csv) and [summary measurements](results.json).

The [experiment contract](contract.json), [source snapshot](source), and [training and evaluation driver](continue_ppo.py) accompany the [original actor](../atomic_servo_v2/final/weights/pick/ppo_02/policy.pt), [penalty-only continuation](../pick_width_ppo_v1/weights/ppo_03/policy.pt) and [wider-exploration continuation](weights/ppo_04/policy.pt). The two continuations have separate checkpoints and the earlier sealed test was preserved.
