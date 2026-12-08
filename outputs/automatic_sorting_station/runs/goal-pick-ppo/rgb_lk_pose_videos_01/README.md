# Ten matched RGB pickup recordings

[Watch all ten positions](ten_locations.mp4) · [Download the ten individual videos](ten_clips.zip) · [Per-run measurements](outcomes.csv)

Each clip starts at the first policy observation. The left pane is the fixed-upright policy and the right is the free-wrist policy. The top row is a close third-person view. The bottom row is the wrist RGB with the measured tube-mouth outline when visible. Both are continuous recordings from the native simulator. The external view and the displayed tilt are for the viewer. Only marked wrist RGB enters the actors.

Playback follows elapsed simulation time at 1×. A finished pane holds its last image while the other continues. Each clip ends with a 1.5-second hold. Tilt is measured against the station's commissioned upright axis.

| Position | Chapter start | Upright wrist | Free wrist |
|---|---:|---|---|
| [A1](clips/A1.mp4) | 0:00 | Lifted 51.4 mm | Lifted 51.1 mm |
| [B10](clips/B10.mp4) | 0:10 | Lifted 52.1 mm | Tracking lost |
| [C4](clips/C4.mp4) | 0:20 | Lifted 52.1 mm | Lifted 52.0 mm |
| [D8](clips/D8.mp4) | 0:31 | Lifted 52.0 mm | Lifted 52.0 mm |
| [E2](clips/E2.mp4) | 0:41 | Lifted 52.1 mm | Lifted 52.0 mm |
| [F5](clips/F5.mp4) | 0:52 | Lifted 52.0 mm | Lifted 52.0 mm |
| [G10](clips/G10.mp4) | 1:02 | Lifted 52.0 mm | Lifted 52.0 mm |
| [H1](clips/H1.mp4) | 1:12 | Lifted 52.0 mm | Lifted 51.8 mm |
| [J3](clips/J3.mp4) | 1:23 | Lifted 52.0 mm | Lifted 52.0 mm |
| [K8](clips/K8.mp4) | 1:33 | Lifted 52.0 mm | Lifted 52.0 mm |

The upright policy completed 10/10 lifts and the free-wrist policy completed 9/10. All attempts used matched fresh seeds and frozen policies. The commanded jitter and heading matched for each pair. The largest difference in actual starting flange position was 0.297 mm. The recording plan chose one occupied slot in each rack row before execution. These clips are additional simulation demonstrations. The independent 124-trial evaluation is recorded in the [original study](../rgb_lk_pose_study_01/RESULTS.md).

[Preselected cases and frozen actor hashes](recording_plan.json).
