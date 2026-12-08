# Free-wrist PPO for indicated pickup

This pickup-only comparison tested two policies that each read the previous and current marked wrist RGB images. Both started from the same upright approach. The free-wrist policy could also turn the wrist around the fingertip on three axes. Each policy had 496 training attempts over eight batches. The frozen policies shared the same commanded starts, lighting seeds, and jitter across 124 test pairs covering 62 occupied addresses. [Matched case records](matched_trials.csv)

| Metric | Fixed upright wrist | Free wrist |
| --- | ---: | ---: |
| Exploratory lifts, last training batch | 47/62 | 18/62 |
| Open whole-rack check, update 8 | 60/62 | 54/62 |
| Frozen test, correct tube lifted | 120/124 (96.77%) | 111/124 (89.52%) |
| Wrong tubes lifted | 0 | 0 |
| Unrecovered tracking failures | 1 | 6 |

Both policies passed 110 pairs. Only the upright policy passed 10, only the free policy passed 1, and both failed 3. In the additional B10 recording, the free wrist lost its optical track while the upright wrist completed the lift. [Frozen summary](matched_results.json)

![Upright and free-wrist B10 observations from the matched recording](b10_matched_view.png)

[Learning curves](learning_curves.png) · [Native A1 observations](native_observations.jpg) · [A1 recording, both lift](a1_both_lift.mp4) · [B10 recording, free wrist loses tracking](b10_free_wrist_tracking_stop.mp4) · [Original matched study](../../outputs/automatic_sorting_station/runs/goal-pick-ppo/rgb_lk_pose_study_01/RESULTS.md)
