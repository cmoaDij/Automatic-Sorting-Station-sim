# Hardware and simulator insertion comparison

Each row uses a valid pair from the hardware export. The blocked image was captured before descent. The retry image was captured after retreat. The hardware clear reference image is also precontact. All seven hardware clear references lack current traces and images after seating. A hardware `clear` outcome is a dataset label. See `summary.json` for physical and operator label fields.

The simulator physically grasps and stages the vial at clearance. The blocked replay adds the hardware blocked-minus-clear XY offset at the registered simulated target. The aligned replay returns to the center registered from the measured grasp before the biased attempt. That re-centering provides a physical seating control. The hardware correction labels and learned policy performance require their own evaluation.

[Wrist RGB image pairs](wrist_comparison.png) · [Measurements and source files](summary.json)

| Episode | Slots | Real correction XY (mm) | Sim clear | Sim blocked | Feedback |
| --- | --- | ---: | --- | --- | --- |
| episode1 | D2 → B8 | (+3.19, +2.52) | planner_rejected | planner_rejected | [Six joints and grip](episode1_feedback.png) |
| episode2 | D4 → E9 | (+1.88, -2.81) | seated | planner_rejected | [Six joints and grip](episode2_feedback.png) |
| episode3 | K2 → J5 | (-2.35, -2.66) | seated | obstructed | [Six joints and grip](episode3_feedback.png) |
| episode4 | E10 → D4 | (-2.64, -0.99) | error | error | [Six joints and grip](episode4_feedback.png) |
| episode5 | F5 → C10 | (-1.55, -3.87) | planner_rejected | planner_rejected | [Six joints and grip](episode5_feedback.png) |
| episode6 | F10 → F6 | (+2.41, -3.38) | error | error | [Six joints and grip](episode6_feedback.png) |
| episode7 | K4 → J2 | (+1.84, +2.72) | seated | obstructed | [Six joints and grip](episode7_feedback.png) |

## Wrist image measurements

The median image shifts below are computed separately within each camera using tracked background features outside the central foreground. Positive u points right and positive v points down. The shifts depend on the viewpoint and scene content. Target surroundings, exposure and gripped-vial appearance can differ. Near-white pixels have every RGB channel above 250 on the 8-bit scale.

| Episode | Real blocked → clear (px) | Sim blocked → clear (px) | Real retreat → clear (px) | Sim retreat → clear (px) | Near-white real/sim clear (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| episode1 | (+6.0, +9.5) | (+12.2, +12.6) | (+8.0, +11.9) | — | 21.8 / 0.0 |
| episode2 | (-14.1, +8.1) | (-13.2, +11.6) | (-12.8, +9.4) | — | 25.8 / 0.0 |
| episode3 | (-10.3, -7.2) | (-12.7, -7.0) | (-10.0, -7.5) | (-12.4, -9.9) | 2.9 / 0.0 |
| episode4 | (-7.3, -9.3) | — | (-5.6, -11.2) | — | 0.1 / — |
| episode5 | (-13.6, -4.5) | — | (-13.3, -5.0) | — | 16.4 / 0.0 |
| episode6 | (-12.4, +11.4) | — | (-12.5, +10.6) | — | 3.4 / — |
| episode7 | (+11.0, +7.6) | (+12.4, +10.1) | (+10.5, +6.5) | (+11.7, +8.7) | 0.0 / 0.0 |

## Joint and grip measurements

The hardware columns show signed measured motor current in amperes. Isaac Sim columns show projected articulation effort in newton metres. Each curve subtracts that signal's median over its first 0.5 seconds of retained data. The hardware export starts about two seconds into descent. Chart zero is the first saved sample on each side. The simulator records from its descent start. The hardware alert and the first positive simulated divider contact use distinct event definitions. Grip plots use each system's reported force convention. An amplitude or timing match would require a common motor, gripper and event calibration.

| Episode | Hardware alert after first sample (s) | Sim first positive contact (s) | Hardware blocked J2 peak Δ (A) | Sim blocked J2 peak Δ (N m) | Sim clear J2 peak Δ (N m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| episode1 | 3.81 | — | 0.57 | -0.05 | — |
| episode2 | 4.45 | — | 0.64 | — | -0.04 |
| episode3 | 4.61 | 2.31 | 0.48 | 0.23 | -0.04 |
| episode4 | 3.97 | 2.50 | 0.50 | 0.20 | — |
| episode5 | 4.13 | — | 0.83 | — | — |
| episode6 | 4.46 | 2.27 | 0.56 | 0.29 | — |
| episode7 | 4.13 | 2.35 | 0.42 | 0.26 | -0.04 |

## J2 signed baseline torque

For a comparison in N m, multiply each hardware current sample by the median ratio of its logged torque and current. This reproduces the logged conversion convention. The simulator values are raw projected articulation efforts. Absolute agreement requires verified joint-sign, sensing and motion alignment. The signed first-0.5-s medians below use different descent segments because the hardware trace starts late. The JSON includes the ratios, baselines and deltas for all six joints.

| Episode | Hardware blocked (N m) | Sim blocked (N m) | Sim clear (N m) |
| --- | ---: | ---: | ---: |
| episode1 | -10.50 | 0.00 | — |
| episode2 | -9.39 | — | 0.00 |
| episode3 | -6.81 | 0.01 | 0.01 |
| episode4 | -9.79 | 0.00 | — |
| episode5 | -11.86 | — | — |
| episode6 | -8.96 | 0.00 | — |
| episode7 | -7.45 | -0.00 | 0.00 |

Simulation is development evidence. Field values from each simulator replay and names of the original hardware traces are retained in [the machine-readable summary](summary.json).

## Contact reproduction and fresh-grasp controls

Vial-to-divider contact was measured in episodes 3, 4, 6 and 7. The first-contact flange height was about 209–210 mm in robot-base coordinates. Episodes 3 and 7 stopped under the V4 guard and retreated with the vial still held. Their centered retry subsequently passed the native release, floor support, and settling check. Episodes 4 and 6 ended with more than 1.7 mm of vial slip relative to the grip. The fresh-grasp controls below isolate centered insertion from that grip disturbance.

| Episode | Independent centered outcome | Final lateral error (mm) | Evidence |
| --- | --- | ---: | --- |
| episode4 | seated | 1.32 | [Seating record](../../insertion_control_enzNH9AH/episode4/clear.json) · [Six-axis trace](../../insertion_control_enzNH9AH/episode4/clear.csv) · [Released wrist image](../../insertion_control_enzNH9AH/episode4/clear_released.png) |
| episode6 | seated | 0.84 | [Seating record](../../insertion_control_enzNH9AH/episode6/clear.json) · [Six-axis trace](../../insertion_control_enzNH9AH/episode6/clear.csv) · [Released wrist image](../../insertion_control_enzNH9AH/episode6/clear_released.png) |

At the biased start, episode 1 was limited by predicted wrist-to-lid contact. Episodes 2 and 5 were limited by predicted neighboring-vial contact. At the centered start the lid also limited episodes 1 and 5. The run-local fixtures omit J4 in episode 3, C4 in episode 4 and J3 in episode 7, which were visually checked in the hardware wrist views.

In the hardware traces J2 peak absolute changes were 0.42–0.83 A and occurred before each alert. In the four simulator traces with divider contact, J2 changed by up to 0.20–0.29 N m relative to its initial median. The real J2 current-derived baseline spans about −11.86 to −6.81 N m, while the simulated baseline is near zero. The V4 arm links have gravity disabled in the simulation asset, and the simulator effort has no motor electrical model. The hardware source lacks the initial descent window and a physical first-contact marker.

[Archived-occupancy replay before the local fixture adjustments](../../insertion_replay_70tD7q9B/comparison/README.md)
