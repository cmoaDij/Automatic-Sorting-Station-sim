# Dual-arm box transport and residual reinforcement learning

Two arms grasped opposite walls of the yellow box and transferred its weight to the target plate. In one verified Isaac run the arms applied 10.28 and 10.19 N of normal force, lifted the box 42.62 mm, and moved it 192.20 mm in the main transport direction. After release the plate supported 3.51 N, the original dock supported 0 N, and all 53 vials remained in the box. [Transfer receipt](yellow_box_transfer.json) · [Force measurements over time](yellow_box_contact_trace.csv) · [Continuous yellow-box recording](yellow_box_transfer.mp4)

The vector plot shows both arms' normal forces and the original dock and target plate support forces over the full recording and in a transfer detail. The full view uses all 4,713 samples at 60 Hz without smoothing or resampling. [English SVG](yellow_box_force_curves.svg) · [Chinese SVG](yellow_box_force_curves_zh.svg)

| Green-box experiment | Result |
| --- | --- |
| Original-start full replacement with a 0.522 kg green box and 100 independent tubes | 0/2 complete replacements. Both runs placed the vial at H2, closed the yellow box, and moved it to the white table. |
| Grip residual, offline CQL then online Double DQN | 113 offline and 44 online training transitions. Zero-residual, offline, and online development cases all stopped during trial lift. Measured slips were 2.48, 2.58, and 2.51 mm. |
| Earlier PPO grip residual check | The zero-residual, deterministic PPO, and sampled PPO runs all stopped during trial lift. |
| Later staged green-box transfer with the yellow box parked and the dock vacant | One near and one far start both passed with the same frozen PPO actor. Maximum corner-to-floor error after press was 0.088 mm near and 0.109 mm far. Both opened to about 125° and retained all 100 vials. |

The later trial combined contact control, visibility checks, and bounded PPO corrections. The two staged successes establish the transfer from those fixture starts. [Original-start validation](full_cycle_original_start.json) · [CQL and Double DQN receipts](residual_cql_dqn.json) · [Early PPO comparison](early_ppo_comparison.json) · [All staged development cases](green_box_development.csv)

![Near and far staged green-box transfer sequences](green_box_transfer_sequence.jpg)

[Yellow-box contact forces](yellow_box_forces.jpg) · [Green-box corner-height plot](green_box_seating.png) · [Corner values](green_box_corner_heights.csv) · [Near run](green_box_near_report.json) · [Far run](green_box_far_report.json) · [Staged green-box video assembled from saved keyframes](staged_green_box_keyframes.mp4) · [Original staged study](../../outputs/competition_materials/station_competition_writing_20261201/06_loaded_green_box_transfer/README.md)
