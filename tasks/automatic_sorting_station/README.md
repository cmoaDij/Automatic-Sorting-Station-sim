# Automatic sorting station

The station converts measured geometry and camera observations into simulated vial transfers, box handling, and development data for learned policies. Use this directory for the dual Piper-X application in Isaac Sim 5.1.

| Work | Implementation | Operating guide |
| --- | --- | --- |
| Start a station run | [Vial and V4 entry point](run.py), [cooperative box entry point](cooperative_box.py) | [Vial transfer, scanner, motion and wrist cameras](docs/vial_workflows.md) |
| Screen the 200 rack addresses before training | [M2 native runner](run_m2.sh) | [Current 11.8 mm shaft](../../MyResults/M2/inner_grip/shaft_11p8/README.md) · [12.0 mm full-stock results](../../MyResults/M2/inner_grip/observed/README.md) · [Earlier gripper study](../../MyResults/M2/inner_grip/calibrated/README.md) · [Original RAPP table](../../MyResults/M2/README.md) |
| Plan an insertion from the current wrist image | [M2 native runner, agent-contacts mode](run_m2.sh) | [Wrist-guided insertion and replay command](../../MyResults/M2/inner_grip/observed/README.md#wrist-guided-insertion) |
| Collect and evaluate targeted vial skills | [Full-rack atomic cases](vial_learning/atomic_cases.py) | [Local demonstrations, ReinFlow training and testing](docs/vial_reinflow.md) |
| Change the simulation | [Scene setup](simulation/scene.py), [RTX cameras](simulation/cameras.py), [PhysX contacts](simulation/contacts.py) | [Session setup and workflow selection](simulation/session.py) |
| Follow a motion | [Vial workflow](simulation/vial_transfer.py), [arm and gripper drive](simulation/vial_drive.py), [cooperative box trial](simulation/cooperative/) | [Motion and verification](docs/vial_workflows.md#motion) |
| Observe and measure the scene | [Perception and geometry](perception/) | [V4 skill inputs and measurements](docs/v4_skills.md) |
| Select and verify a skill | [Station controller](station_skills.py), [Isaac adapter](v4_skills.py), [Responses selector](responses_selector.py) | [Independent V4 skills](docs/v4_skills.md) |
| Record problems and reuse experience with PhyAgentOS | [Station agent](station_agent/) | [Install, run and inspect an episode](station_agent/README.md) |
| Move boxes and operate lids | [Box skills](box_skills.py), [native drive](isaac_box_drive.py), [fixture plans](plans/) | [Loaded-box handling](docs/box_handling.md) |
| Find a policy, trainer or checkpoint | [Policies by task and method](policies/README.md) | [Policy results and recordings](docs/results.md#policy-results) |
| Train or replay a box policy | [ACT](policies/README.md#boxes), [grip residuals](policies/box-residual/) | [Data, training and evaluation](docs/policy_learning.md#act-collection-and-evaluation) |
| Train an instructed tube pickup from wrist RGB | [Native PPO training](vial_learning/train_goal_pick.py) | [Tracked mouth, fixed/free wrist and matched evaluation](docs/goal_pick_ppo.md) |
| Inspect experiment results | [Run reports and evidence index](simulation/results.py) | [Result locations and earlier experiments](docs/results.md) |
| Prepare the operator handover | [Station handover](station_handover.py) | [Station controller](station_skills.py) |

Policy implementations live in five directories under [policies](policies/README.md). The original station and `vial_learning` module paths point to the same source files. Run the documented commands from the repository root. Perception modules and the five JSON plans also resolve at their original paths.

## Select the station environment

Use `--station-version v2` for the December open-dock workstation with the scanned vial (12.0 mm shaft, 12.1 mm maximum cap diameter). The open station includes the white side table, EW-3200 scanner and the adjustable bench lamp. Each red cap has an eight-lobe socket, 7.0 mm across the tips and 5.6 mm across the valleys. [Real and simulated cap detail](../../MyResults/v2_socket_comparison.jpg) · [Station overview](../../MyResults/v2_scene.png) · [Mounted wrist camera](../../MyResults/v2_wrist.png) · [Episode-2 hardware and simulation](../../MyResults/v2_wrist_comparison.png). Set `--side-light-scale` to `0`, `0.5`, `1` or `2` for the lamp alone. Use `--light-scale` for the entire lighting rig. Use `--station-version v1` for the original dual-arm scene. The [scene version guide](docs/scene_versions.md) compares the layouts and gives the isolated training and test commands.

## Start a vial transfer

[Install the simulator and project dependencies on a new workstation](../../LOCAL_SETUP.md#install-on-a-new-workstation).

The default transfer is red **J6** to yellow **F6** in the
[dual Piper-X scene](../../real2sim/sessions/automatic_sorting_station/dual_piper_revision_04/automatic_sorting_station.usda).
The USD layer references the packaged V4 scene and adds a separate Piper-X articulation
across the racks. Its mounting axis is 400 mm horizontally beyond the outer edge of the
open rack lids. A 220 × 120 × 12 mm mounting plate seats it on the existing perforated
platform. The second arm uses the stock AgileX gripper fingers and colliders from the
packaged Piper-X asset. It holds its standby pose with a 40 mm opening, and its
shapes are included in the first arm's collision planning. Select
`/World/Cameras/OppositeGripperCloseUp` in the viewport to inspect both jaws.
J6 has room between its neighbors along the forward-facing jaw axis. The original
F4 transfer hit adjacent vials in physical checks with that jaw direction.

The optical plate uses a 25 mm square pitch with nominal 6 mm openings for the M6 hole pattern.
It retains 24 columns, 36 rows and the existing edge margins, giving a 602 × 902 × 13 mm plate.
It sits directly on the wooden worktop. Board-mounted fixtures move up by 3 mm, along with both
robot mounting frames to maintain the calibrated relationship between the primary arm and the racks.

Run from the repository root using the installed Isaac environment.

```bash
OMNI_KIT_ACCEPT_EULA=YES real2sim/envs/isaac51/bin/python \
  tasks/automatic_sorting_station/run.py
```

Pass `--gui` to see the live viewport on a machine with a desktop display. Use
`--source` and `--destination` to request another occupied red slot and empty yellow
slot. Each requested route must pass the planner and camera checks.

For the default transfer, open `outputs/automatic_sorting_station/runs/vial-transfer/<run>/README.md`.
It gives the simulation outcome, placement measurement and links to the trajectory and camera images.
The runner prints the exact directory at startup. Use `--output` to choose a new directory for a run.
The other workflows and historical results are listed in the [results guide](docs/results.md).

## Operating guide by topic

<a id="complete-sorting-cycle"></a> [Complete sorting cycle](docs/vial_workflows.md#complete-sorting-cycle)

<a id="motion"></a> [Motion](docs/vial_workflows.md#motion)

<a id="verification"></a> [Verification](docs/vial_workflows.md#verification)

<a id="original-transfer-to-the-perforated-plate"></a> [Original transfer to the perforated plate](docs/vial_workflows.md#original-transfer-to-the-perforated-plate)

<a id="white-table-transfer-and-wrist-views"></a> [White-table transfer and wrist views](docs/vial_workflows.md#white-table-transfer-and-wrist-views)

<a id="v4-vial-sequence"></a> [V4 vial sequence](docs/vial_workflows.md#v4-vial-sequence)

<a id="independent-v4-skills"></a> [Independent V4 skills](docs/v4_skills.md#independent-v4-skills)

<a id="grip-force-residual-trials"></a> [Grip-force residual trials](docs/box_handling.md#grip-force-residual-trials)

<a id="act-collection-and-evaluation"></a> [ACT collection and evaluation](docs/policy_learning.md#act-collection-and-evaluation)

<a id="scanner-side-replacement-with-lerobot"></a> [Scanner-side replacement with LeRobot](docs/policy_learning.md#scanner-side-replacement-with-lerobot)

<a id="side-d455-and-vision-and-torque-residual"></a> [Side D455 and vision-and-torque residual](docs/policy_learning.md#side-d455-and-vision-and-torque-residual)

<a id="offline-cql-to-online-double-dqn"></a> [Offline CQL to online Double DQN](docs/policy_learning.md#offline-cql-to-online-double-dqn)

<a id="on-policy-ppo-residual"></a> [On-policy PPO residual](docs/policy_learning.md#on-policy-ppo-residual)
