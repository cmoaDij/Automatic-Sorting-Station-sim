# Sorting-station development results

## Policy results

These records come from Isaac Sim. The [policy catalog](../policies/README.md) links each method to its source, trainer and available weights. The report and video links below use experiment data stored on the workstation.

| Task | What was evaluated | Open the result |
| --- | --- | --- |
| Instructed vial pickup with RGB-only PPO | Both policies attempted the same 124 grasps. The upright wrist lifted the requested tube in 120/124 trials and the free wrist in 111/124. Neither lifted a wrong tube. | [Matched evaluation](../../../outputs/automatic_sorting_station/runs/goal-pick-ppo/rgb_lk_pose_study_01/RESULTS.md) |
| Upright and free wrist in motion | Ten additional positions, with both policies shown side by side. Each clip includes the wrist image and an external view. | [Watch all ten](../../../outputs/automatic_sorting_station/runs/goal-pick-ppo/rgb_lk_pose_videos_01/ten_locations.mp4) · [individual clips and outcomes](../../../outputs/automatic_sorting_station/runs/goal-pick-ppo/rgb_lk_pose_videos_01/README.md) |
| Separate vial pickup and placement with ReinFlow | The frozen pickup policy passed 16/20 starts. The placement policy passed 19/20 separately scheduled starts that included a setup grasp by the expert. | [Expert, imitation and PPO results by skill](../../../outputs/automatic_sorting_station/runs/vial-reinflow/atomic_servo_v2/final/README.md) · [pickup aperture experiment](../../../outputs/automatic_sorting_station/runs/vial-reinflow/pick_width_ppo_v2/README.md) |
| Box transfer with ACT | The local ACT passed 0/12 direct transfers. Its approach model with contact control passed 5/8. LeRobot ACT passed 8/8 nominal scanner-side replacements in a separate experiment. | [Dual-arm transfer](../../../outputs/automatic_sorting_station/bench_v2_development/act_100_campaign/evaluation_summary.json) · [scanner-side replacement](../../../outputs/automatic_sorting_station/scanner_side_lerobot_act/evaluation_summary.json) · [load variants](../../../outputs/competition_materials/station_competition_writing_20261201/04_imitation_act/loads.json) |
| Box grip residuals | The force study measured clamp response. Double DQN used 113 offline and 44 online transitions, including six paused online training cases. The PPO manifest links each round and its development trials. | [Force trials](../../../outputs/automatic_sorting_station/vlm_skills/grip_residual_study_01/native_final_receipt.json) · [Double DQN](../../../outputs/automatic_sorting_station/vlm_skills/green_box_cql_online_01/verification.json) · [PPO campaign](../../../outputs/automatic_sorting_station/vlm_skills/green_box_ppo_01/campaign/campaign.json) |

Browse the local [vial policy runs](../../../outputs/automatic_sorting_station/by_topic/learning/vials/) or [box policy runs](../../../outputs/automatic_sorting_station/by_topic/learning/boxes/). Each shortcut opens the original experiment.

## Open a new run

Open `README.md` in the run directory printed by the simulation. It shows the outcome, the last recorded motion
state and any stop reason. A verified vial placement includes its measured XY error. Follow the links to the
report, video, traces and camera evidence produced by that run. Both runners exit with code 0 on completion
and a nonzero code when a simulation guard stops the workflow. Real-robot validation is pending.

| Entry point or option | Run directory under `outputs/automatic_sorting_station/` |
| --- | --- |
| Default vial transfer or `--scan` | `runs/vial-transfer/<run>/` or `runs/vial-scan/<run>/` |
| `--real-sequence` or `--v4-skills` | `runs/v4-sequence/<run>/` or `runs/v4-skills/<run>/` |
| Lid commissioning, box replacement or isolated green-box transfer | `runs/lid-commissioning/<run>/`, `runs/box-replacement/<run>/` or `runs/green-box-transfer/<run>/` |
| `--phyagentos` | `phyagentos/runs/<run>/` with agent records in the run's `phyagentos/` subdirectory |
| Either runner with `--output` | The exact directory supplied by the caller. The cooperative box runner requires this option. |

Each run reserves a fresh directory. A vial run's name includes the source, destination and timestamp.
The isolated green-box run uses `green_box_to_dock_<timestamp>`. For automated readers, `report.json` is the
machine-readable result. Vial trials write `trajectory.csv`. Cooperative box trials write `contact_trace.csv`
and update `progress.json`. A scan can also produce an inventory, and a recorded run includes a video.

## Earlier experiments

The [workstation result folders by topic](../../../outputs/automatic_sorting_station/by_topic/) point to the original runs. Each run keeps its evidence, media, logs and input references together. The links below require the local experiment data.

| Question | Where to look | What the record covers |
| --- | --- | --- |
| How did earlier instructed pickup use depth? | [Projected-marker PPO](../../../outputs/automatic_sorting_station/runs/goal-pick-ppo/native_v1/RESULTS.md) | Earlier RGB-D pickup with a projected mark and measured robot state. |
| Can the existing experts still place a vial, and how would the policy select a slot? | [Targeted pickup and placement](../../../outputs/automatic_sorting_station/runs/v4-skills/targeted_pick_place_ax1dvcv2/README.md) | Expert F1 to H2 transfer, measured tilt during transport, and two goal channels for one wrist image. |
| How did the retired insertion-alignment policy perform? | [V4 teacher and student study](../../../outputs/automatic_sorting_station/runs/vial-alignment/teacher_rgb_A4whWUbt/README.md) | Above-hole XY adjustment with a privileged teacher and a two-camera RGB student. The report compares zero correction, PPO, demonstration cloning and DAgger. |
| Which station geometry and cameras were used? | [V4 scene evidence](../../../real2sim/sessions/automatic_sorting_station/dual_piper_revision_04/v4_scene_evidence.json) and [calibration material](../../../outputs/competition_materials/station_competition_writing_20261201/01_real2sim/) | The dual Piper-X geometry, its references and camera checks. An individual run names and hashes its input scene layer in `report.json`. |
| Did a vial move from F1 to H2? | [Previous nominal control](../../../outputs/automatic_sorting_station/vlm_skills/normal_09/report.json) and [previous obstruction control](../../../outputs/automatic_sorting_station/vlm_skills/blocked_08/report.json) | Each control verified placement. The sibling `vial_placement.json` identifies the confirming observation. `skills.jsonl` includes unsuccessful attempts. |
| Was the entire loaded box replacement completed? | [Original-start cases](../../../outputs/automatic_sorting_station/vlm_skills/full_load_replacement_validation_01/validation.json) and [integrated failure](../../../outputs/automatic_sorting_station/vlm_skills/integrated_replacement_03/report.json) | The original-start validation recorded zero complete replacements with 100 independent green vials. Vial placement can pass in a run that later pauses during box handling. |
| How far did the staged green-box policy get? | [Near fixture](../../../outputs/automatic_sorting_station/vlm_skills/green_box_carry_training_03/observe_bottom_ppo_near_01/report.json) and [far fixture](../../../outputs/automatic_sorting_station/vlm_skills/green_box_carry_training_03/observe_bottom_ppo_far_01/report.json) | Both development runs report successful green-box handling from a vacant dock with the old box already parked. See `green_box_transfer_scope` and `box_moves.GreenBox`. |
| Which problems can the agent recall? | [Existing station procedures](../../../outputs/automatic_sorting_station/vlm_skills/knowledge/), [PhyAgentOS runs](../../../outputs/automatic_sorting_station/phyagentos/runs/), [model experience snapshot](../../../outputs/automatic_sorting_station/phyagentos/validation/station-agent-Muhc3W/observed_experience.json) | Each agent run keeps the controller report, per-action receipts, camera frames and native task revisions. Two independent model-driven vial runs support one candidate workflow. See the [integration and validation record](../station_agent/research.md). |
| Which packaged materials belong together? | [Writing package](../../../outputs/competition_materials/station_competition_writing_20261201/) and [package inventory](../../../outputs/competition_materials/) | The six topics have source maps and measurements. Original development runs are linked in their manifests. |

## Restoring the first competition export

The unpacked first export duplicated 9,562 files in the [retained archive](../../../outputs/competition_materials/station_competition_20261201.zip). Removing that copy reclaimed 3,607,001,967 bytes of file content. The [cleanup receipt](../../../outputs/competition_materials/station_competition_20261201.cleanup.json) records the archive hash and per-file verification. Run the following commands from the repository root to restore the files.

```bash
(cd outputs/competition_materials && sha256sum -c station_competition_20261201.zip.sha256)
unzip outputs/competition_materials/station_competition_20261201.zip -d outputs/competition_materials
```
