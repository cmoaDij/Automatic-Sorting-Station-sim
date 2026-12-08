# Hardware and simulator insertion comparison

Each row uses a valid pair from the hardware export. The blocked image was captured before descent. The retry image was captured after retreat. The hardware clear reference image is also precontact. All seven hardware clear references lack current traces and images after seating. A hardware `clear` outcome is a dataset label. See `summary.json` for physical and operator label fields.

The simulator physically grasps and stages the vial at clearance. The blocked replay adds the hardware blocked-minus-clear XY offset at the registered simulated target. The aligned replay resets to the center measured from simulator pose after the biased attempt. That re-centering provides a physical seating control. The hardware correction labels and learned policy performance require their own evaluation.

[Wrist RGB image pairs](wrist_comparison.png) · [Measurements and source files](summary.json)

| Episode | Slots | Real correction XY (mm) | Sim clear | Sim blocked | Feedback |
| --- | --- | ---: | --- | --- | --- |
| episode1 | D2 → B8 | (+3.19, +2.52) | planner_rejected | planner_rejected | [Six joints and grip](episode1_feedback.png) |
| episode2 | D4 → E9 | (+1.88, -2.81) | seated | planner_rejected | [Six joints and grip](episode2_feedback.png) |
| episode3 | K2 → J5 | (-2.35, -2.66) | seated | planner_rejected | [Six joints and grip](episode3_feedback.png) |
| episode4 | E10 → D4 | (-2.64, -0.99) | seated | planner_rejected | [Six joints and grip](episode4_feedback.png) |
| episode5 | F5 → C10 | (-1.55, -3.87) | planner_rejected | planner_rejected | [Six joints and grip](episode5_feedback.png) |
| episode6 | F10 → F6 | (+2.41, -3.38) | error | error | [Six joints and grip](episode6_feedback.png) |
| episode7 | K4 → J2 | (+1.84, +2.72) | seated | planner_rejected | [Six joints and grip](episode7_feedback.png) |

## Wrist image measurements

The median image shifts below are computed separately within each camera using tracked background features outside the central foreground. Positive u points right and positive v points down. The shifts depend on the viewpoint and scene content. Target surroundings, exposure and gripped-vial appearance can differ. Near-white pixels have every RGB channel above 250 on the 8-bit scale.

| Episode | Real blocked → clear (px) | Sim blocked → clear (px) | Real retreat → clear (px) | Sim retreat → clear (px) | Near-white real/sim clear (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| episode1 | (+6.0, +9.5) | (+12.4, +12.7) | (+8.0, +11.9) | — | 21.8 / 0.0 |
| episode2 | (-14.1, +8.1) | (-12.7, +11.3) | (-12.8, +9.4) | — | 25.8 / 0.0 |
| episode3 | (-10.3, -7.2) | (-12.5, -7.1) | (-10.0, -7.5) | — | 2.9 / 0.0 |
| episode4 | (-7.3, -9.3) | — | (-5.6, -11.2) | — | 0.1 / 0.0 |
| episode5 | (-13.6, -4.5) | — | (-13.3, -5.0) | — | 16.4 / 0.0 |
| episode6 | (-12.4, +11.4) | — | (-12.5, +10.6) | — | 3.4 / — |
| episode7 | (+11.0, +7.6) | — | (+10.5, +6.5) | — | 0.0 / 0.0 |

## Joint and grip measurements

The hardware columns show signed measured motor current in amperes. Isaac Sim columns show projected articulation effort in newton metres. Each curve subtracts that signal's median over its first 0.5 seconds of retained data. The hardware export starts about two seconds into descent. Chart zero is the first saved sample on each side. The simulator records from its descent start. The hardware alert and the first positive simulated divider contact use distinct event definitions. Grip plots use each system's reported force convention. An amplitude or timing match would require a common motor, gripper and event calibration.

| Episode | Hardware alert after first sample (s) | Sim first positive contact (s) | Hardware blocked J2 peak Δ (A) | Sim blocked J2 peak Δ (N m) | Sim clear J2 peak Δ (N m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| episode1 | 3.81 | — | 0.57 | — | — |
| episode2 | 4.45 | — | 0.64 | — | -0.04 |
| episode3 | 4.61 | — | 0.48 | — | 0.05 |
| episode4 | 3.97 | — | 0.50 | — | -0.05 |
| episode5 | 4.13 | — | 0.83 | — | — |
| episode6 | 4.46 | 2.32 | 0.56 | 0.19 | — |
| episode7 | 4.13 | — | 0.42 | — | -0.04 |

## J2 signed baseline torque

For a comparison in N m, multiply each hardware current sample by the median ratio of its logged torque and current. This reproduces the logged conversion convention. The simulator values are raw projected articulation efforts. Absolute agreement requires verified joint-sign, sensing and motion alignment. The signed first-0.5-s medians below use different descent segments because the hardware trace starts late. The JSON includes the ratios, baselines and deltas for all six joints.

| Episode | Hardware blocked (N m) | Sim blocked (N m) | Sim clear (N m) |
| --- | ---: | ---: | ---: |
| episode1 | -10.50 | — | — |
| episode2 | -9.39 | — | 0.00 |
| episode3 | -6.81 | — | -0.00 |
| episode4 | -9.79 | — | 0.00 |
| episode5 | -11.86 | — | — |
| episode6 | -8.96 | 0.01 | — |
| episode7 | -7.45 | — | 0.00 |

Simulation is development evidence. Field values from each simulator replay and names of the original hardware traces are retained in [the machine-readable summary](summary.json).
