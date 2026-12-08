# Hardware obstruction replay and visual insertion correction

Seven archived hardware cases provided wrist images, blocked-versus-clear offsets, and partial current traces. Isaac replayed the recorded relative XY offsets after an actual simulated grasp. The hardware clear labels have no post-seating images or current traces. Measured motor current on hardware and simulated joint effort use different units and timing references. [Hardware and simulator comparison](hardware_simulation_comparison.json)

| Replay result | Episodes |
| --- | --- |
| Vial contacted the divider in Isaac | 3, 4, 6, 7 |
| Guarded retreat with the vial held, then centered retry seated | 3, 7 |
| Grip slip exceeded 1.7 mm after the biased attempt | 4, 6 |
| Fresh-grasp centered controls seated | 4 and 6, with lateral errors of 1.32 and 0.84 mm |
| Offset path stopped due to predicted contact | 1, 2, 5 |

In a separate F1-to-H2 development study, a teacher with access to simulator state learned planar corrections before the existing guarded descent. Two vision-only students used wrist and fixed-overview images. In the revised swept-shaft construction, the teacher and both students passed 2/2 initial cases each while zero correction passed 1/2. All four methods passed both fresh cases. The small study establishes outcomes for these starts. [Original policy comparison](../../outputs/automatic_sorting_station/runs/vial-alignment/teacher_rgb_A4whWUbt/README.md) · [Student input replay audit](visual_student_action_audit.json)

![Wrist views from hardware records and their simulator replays](hardware_simulation_wrist_views.png)

[Episode 3 joint feedback](episode_3_joint_feedback.png) · [Episode 3 blocked receipt](episode_3_blocked.json) · [Centered release receipt](episode_3_centered.json) · [Visual student camera views](visual_student_views.jpg) · [Video assembled from Episode 3 simulator frames and separate correction-study views](obstruction_and_correction_keyframes.mp4)
