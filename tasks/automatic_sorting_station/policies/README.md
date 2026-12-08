# Sorting-station policies

The current instructed pickup uses wrist RGB and learns by proximal policy optimization (PPO) from scratch. The separate ReinFlow pickup and placement policies start from visual-servo demonstrations.

## Vials

| Task and method | What the policy sees and controls | Run or train | Saved policy |
| --- | --- | --- | --- |
| Instructed pickup · [PPO from scratch](vial-pick-ppo/goal_pick_policy.py) | Two consecutive wrist RGB images with the requested tube mouth [tracked by optical flow](vial-pick-ppo/rgb_circle.py). The actor chooses lateral offset, height and jaw opening. The free-wrist variant also chooses rotation. | [Trainer and evaluator](../vial_learning/train_goal_pick.py) · [deployment interface](vial-pick-ppo/goal_pick_deploy.py) · [run guide](../docs/goal_pick_ppo.md) | [Upright package](../../../outputs/automatic_sorting_station/runs/goal-pick-ppo/rgb_lk_upright_01/instructed_pick.zip) · [free-wrist package](../../../outputs/automatic_sorting_station/runs/goal-pick-ppo/rgb_lk_free_01/instructed_pick.zip) |
| Local pickup and placement · [ReinFlow](vial-reinflow/reinflow.py) | Two independent actors learn from expert demonstrations, then each trains with PPO. Each reads marked wrist RGB, phase and measured or registered state, and commands local waypoints and jaw opening. The station supplies phase order and holds the wrist upright. | [Collect or evaluate](../vial_learning/atomic_cases.py) · [train either skill](../vial_learning/train_reinflow.py) · [run guide](../docs/vial_reinflow.md) | [Pickup weights](../../../outputs/automatic_sorting_station/runs/vial-reinflow/atomic_servo_v2/final/weights/pick/ppo_02/policy.pt) · [placement weights](../../../outputs/automatic_sorting_station/runs/vial-reinflow/atomic_servo_v2/final/weights/place/ppo_02/policy.pt) |

## Boxes

| Task and method | What the policy sees and controls | Run or train | Saved policy or experiment |
| --- | --- | --- | --- |
| Dual-arm transfer · [local ACT](box-act/train_box_act.py) | Action Chunking Transformer (ACT) learns joint-command sequences from demonstrated station states. The approach variant predicts joint targets for the lid and grasp. | [Collection and evaluation](../box_campaign.py) · [training commands](../docs/policy_learning.md#act-collection-and-evaluation) | [Joint-sequence export](../../../outputs/automatic_sorting_station/bench_v2_development/act_100_campaign/trained/policy.ts) · [approach export](../../../outputs/automatic_sorting_station/bench_v2_development/act_100_campaign/trained_approach_proposals/policy.ts) |
| Scanner-side replacement · [LeRobot ACT](box-act/lerobot_box.py) | Joint and jaw feedback, commanded box coordinates and the requested approach select a joint target. The contact controller handles lift, release and seating. | [Replacement campaign](../replacement_campaign.py) · [official trainer and export](../docs/policy_learning.md#scanner-side-replacement-with-lerobot) | [Selected export](../../../outputs/automatic_sorting_station/scanner_side_lerobot_act/policy/policy.ts) |
| Grip during slip · [force residual](box-residual/grip_residual.py) | Measured downward drift and hand load select an extra opposing clamp force in newtons. | [Load-cell experiment and runner option](../docs/box_handling.md#grip-force-residual-trials) | [Refined Q table](../../../outputs/automatic_sorting_station/vlm_skills/grip_residual_study_01/native_refined_q_01/policy.json) |
| Grip during transfer · [Q-learning residual](box-residual/vision_torque_residual.py) | Visual slip from three RGB-D views, joint torque changes and previous closure select extra jaw travel in millimetres. Conservative offline Q-learning can continue online with Double DQN. | [Offline trainer](../train_vision_torque_residual.py) · [online trainer](../train_online_dqn.py) | [Offline weights](../../../outputs/automatic_sorting_station/vlm_skills/green_box_cql_online_01/offline/policy.json) · [online weights](../../../outputs/automatic_sorting_station/vlm_skills/green_box_cql_online_01/online/round_01/update/policy.json) |
| Grip during transfer · [PPO residual](box-residual/ppo_residual.py) | The same visual and torque measurements drive a PPO actor. It selects one of five closure increments, from 0 to 0.15 mm per arm. | [PPO trainer](../train_ppo_residual.py) · [run guide](../docs/policy_learning.md#on-policy-ppo-residual) | [Staged green-box package](../../../outputs/automatic_sorting_station/vlm_skills/green_box_carry_training_03/bundles/green_box_verified_pair.zip) |

## Scripted skills

- **Vials.** The visual-servo expert collects individual pickup and placement demonstrations for ReinFlow. The guarded placement controller monitors descent and release. [Expert](scripted-skills/atomic_servo.py) · [guarded placement](scripted-skills/place_vial.py) · [full transfer runner](../run.py) · [V4 skills](../docs/v4_skills.md)
- **Boxes.** The dual-arm scripts grasp, carry and seat a box and operate its lid. ACT can supply approach targets and a residual can adjust the grip during transport. [Skills](scripted-skills/box_skills.py) · [cooperative runner](../cooperative_box.py) · [contact guide](../docs/box_handling.md)
- **Task selection.** The V4 station adapter executes the selected skill. PhyAgentOS can choose skills and retain episode records. [V4 adapter](scripted-skills/v4_skills.py) · [station agent](../station_agent/README.md)

## Earlier experiments and data

- Earlier instructed pickup used depth for the projected marker and, later, for an optical-flow tracker. [Projected-marker evaluation](../../../outputs/automatic_sorting_station/runs/goal-pick-ppo/native_v1/RESULTS.md) · [depth-assisted tracking contract](../../../outputs/automatic_sorting_station/runs/goal-pick-ppo/lk_circle_native_01/contract.json)
- The retired insertion-alignment experiment trained a teacher and an RGB student to adjust XY above a hole. [Study and checkpoints](../../../outputs/automatic_sorting_station/runs/vial-alignment/teacher_rgb_A4whWUbt/README.md)
- The seven hardware insertion groups contain recordings for replay and analysis. [Recordings](../../../insertion_training/insertion_training/) · [capture contents and labels](../docs/insertion_capture.md)

The five source directories here group the implementations by use. Station scripts and saved manifests use the original module names, which resolve to these same files. Training commands run from the repository root. For simulation scores, paired RGB recordings and box trials, open the [results guide](../docs/results.md#policy-results). Links into `outputs/` use the local experiment data.
