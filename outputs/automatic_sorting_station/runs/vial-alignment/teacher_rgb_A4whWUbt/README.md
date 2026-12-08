# V4 vial insertion teacher and RGB student

The Piper-X carried one vial from Rack A/F1 to Rack B/H2 in the white-table Isaac fixture. The policies controlled three planar corrections at clearance. The existing controller executed vertical descent and release. The camera checks, planning margins, contacts and independent seating judge remained active. All outcomes below were measured in Isaac Sim 5.1 with native CPU PhysX and RTX rendering. Real-robot validation is pending.

## Fresh-grasp development trials

Each numerator counts complete, independently verified placements. Each denominator includes failures before the learned policy was reached. The same seed applies the same commanded offset and sensor perturbation. Independently picked vials can have different measured grip poses. Seeds 101 and 303 use the original label orientation. Seeds 202 and 404 rotate the printed label by 90 degrees. All trials use the same rack and target slot.

| Policy | Bottom at release, 101/202 | Swept shaft, 101/202 | Swept shaft, fresh 303/404 |
| --- | ---: | ---: | ---: |
| Zero correction | 0/2 | 1/2 | 2/2 |
| Privileged PPO teacher | 2/2 | 2/2 | 2/2 |
| RGB demonstration-only student | 0/2 | 2/2 | 2/2 |
| RGB student after DAgger | 0/2 | 2/2 | 2/2 |

[Original matched trials](comparison/README.md) · [Revised matched and fresh trials](swept_comparison/README.md) · [Change hypothesis and controls](swept_hypothesis.json)

## Training and recorded actions

Both teachers sampled 100 bounded actions in the native simulator. Each frozen teacher labelled 30 demonstration steps and 36 steps in two interactive imitation rounds. In the second round the student executed all 18 actions while the teacher supplied the labels. Each training run used one physical grasp in simulation across its short alignment episodes. The independent comparison opened a new simulator and picked up the vial for each trial.

The initial teacher optimized projected vial-bottom error. Its optimizer and native rollouts took 211.7 s. The training session stopped before descent when the collision planner predicted a shaft-divider intersection. The revised teacher centered the swept shaft for the native and planned grips. Its optimizer and native rollouts took 213.9 s on one NVIDIA RTX 5880 Ada Generation. The last transfer in that training session was verified.

[Initial training run](train/README.md) · [Initial archived training source](training_source/) · [Revised training run](train_swept/README.md) · [Revised training source](train_swept/alignment/source/) · [Training protocol](train_swept/alignment/protocol.json)

[PPO teacher](train_swept/alignment/teacher.json) · [Demonstration-only student](train_swept/alignment/expert.npz) · [DAgger student](train_swept/alignment/dagger_student.npz) · [Synchronized action journal](train_swept/alignment/actions.jsonl)

[Initial label replay](label_audit.json) · [Revised label replay](train_swept_label_audit.json) · [Station regression tests](station_regression_final.log)

Replaying the two RGB students from their saved camera pairs reproduced all 24 actions across the eight revised student trials. [Deployment input replay](deployment_input_audit.json)

The comparison driver resumed after the first four revised sessions had written their native reports. Their placement judgments come from those reports. The later sessions also retain process exit receipts.

The panels show the wrist RGB view on the left and the fixed overview RGB view on the right. Each row comes from the first recorded state of an imitation stage.

![Wrist and overview training frames](train_swept_views.jpg)

## References

[Original demonstration](https://x.com/that_vision_guy/status/2127838159996104917) · [Author clarification about privileged trajectories](https://x.com/that_vision_guy/status/2127842751173853624) · [DAgger](https://proceedings.mlr.press/v15/ross11a.html)
