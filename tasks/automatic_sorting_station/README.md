# Automatic sorting station

The station converts measured geometry and camera observations into simulated vial transfers, box handling, and development data for learned policies. Use this directory for the dual Piper-X application in Isaac Sim 5.1.

| Work | Implementation | Operating guide |
| --- | --- | --- |
| Start a station run | [Vial and V4 entry point](run.py), [cooperative box entry point](cooperative_box.py) | [Vial transfer, scanner, motion and wrist cameras](docs/vial_workflows.md) |
| Verify a nominal M2 sort or loaded box carry on CUDA | [M2 GPU entries](#m2-gpu-pgs-workstation) | [Registered 11.8 mm fixture](../../MyResults/M2/inner_grip/shaft_11p8/README.md) |
| Verify M3 scanner sorting and single-arm box exchange | [Exchange controller](m3_exchange.py) | [M3 runs and reproduction commands](../../MyResults/M3/README.md) |
| Reproduce M2.2 pickup and M2.3 supported release | [Motion and effort schedule](m2_contact_motion.py), [GPU shaft clearance](m2_shaft_clearance.py) | [Local contact trials, failures and coverage](../../MyResults/M2/grip_insertion_20261212/README.md) |
| Extract a K-row vial under load | [K-row arm motion](m2_guide_exit.py) | [Guide exit, hold, transport and return experiments](../../MyResults/M2/guide_exit_20261212/README.md) |
| Check pickup with all 199 vials or transfer one live vial to a different opening | [Contact motion](m2_contact_motion.py) and [measured alignment](m2_guided_return.py) | [Uninterrupted stock, grip, support and release evidence](../../MyResults/M2/full_contact_20261212/README.md) |
| Verify labelled nominal orders and force controls | [Order-specific stock](m2_startup.py) and [retention](m2_retention.py) | [Labelled inventory, B/F6 controls and scanner pilot](../../MyResults/M2/nominal_orders_20261213/README.md) |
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
| Train and evaluate the M4 wrist policy | [Asymmetric PPO](m4_train.py), [continuous training](m4_chain_train.py), [paired runs](m4_chain_campaign.py) | [Development evidence](../../MyResults/M4/README.md) and [reproduction of the monitored six-vial trial](../../MyResults/M4/development/inset_dock_20261212/REPRODUCE.md) |
| Prepare the operator handover | [Station handover](station_handover.py) | [Station controller](station_skills.py) |

Policy implementations live in five directories under [policies](policies/README.md). The original station and `vial_learning` module paths point to the same source files. Run the documented commands from the repository root. Perception modules and the five JSON plans also resolve at their original paths.

## Select the station environment

Use `--station-version v2` for the December open-dock workstation with the scanned vial (12.0 mm shaft, 12.1 mm maximum cap diameter). The open station includes the white side table, EW-3200 scanner and the adjustable bench lamp. Each red cap has an eight-lobe socket, 7.0 mm across the tips and 5.6 mm across the valleys. [Real and simulated cap detail](../../MyResults/v2_socket_comparison.jpg) · [Station overview](../../MyResults/v2_scene.png) · [Mounted wrist camera](../../MyResults/v2_wrist.png) · [Episode-2 hardware and simulation](../../MyResults/v2_wrist_comparison.png). Set `--side-light-scale` to `0`, `0.5`, `1` or `2` for the lamp alone. Use `--light-scale` for the entire lighting rig. Use `--station-version v1` for the original dual-arm scene. The [scene version guide](docs/scene_versions.md) compares the layouts and gives the isolated training and test commands.

[Install the simulator and project dependencies on a new workstation](../../LOCAL_SETUP.md#install-on-a-new-workstation).

## Start a vial transfer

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

## M2 GPU PGS workstation

The nominal M2 runs use the registered 11.8 mm fixture, 480 Hz PhysX GPU PGS,
and 120 Hz joint commands. The session layer converts the vial shafts into
GPU convex prisms and splits the broad, thin box hulls for GPU cooking.
The collision checks use the registered CAD slot faces.

### Check floor support before motion

Use `startup` for one uncommanded reset. The [M2.1 contact study](../../MyResults/M2/contact_calibration_20261212/README.md)
includes a separate 480 Hz PGS scene with 32 GPU partitions and a minimum of
255 position iterations. The registered scene retains its existing settings.

```bash
run=$(mktemp -d)
study=MyResults/M2/contact_calibration_20261212
OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0 timeout --kill-after=2s 58s \
  tasks/automatic_sorting_station/run_m2.sh startup --envs 1 --stock dense \
  --scene "$study/station.usda" --output "$run/passive"
```

Choose `sparse` for one vial in A/F5, `mixed` for the authored 115 vials, or
`dense` for 199 vials with B/F6 vacant. To reproduce the original step-2
crossing use `mixed` and `MyResults/M2/inner_grip/shaft_11p8/station.usda`.
The dense filler copies are for mechanical checks only. Their labels cannot
identify inventory in a scanner test.

Read `report.json` for the address order, first crossing, last tick and support
count. A clean process exit means the observation was saved. The probe stops
at the first negative foot clearance or after 50 ticks. Each row in
`trace.jsonl` stores post-step vial and rack poses in metres and XYZW order,
world vertical velocity, minimum signed foot clearance and upward load. Compare
the contact separation with the **preceding** pose. The first contact reading
is unavailable during warmup. Use the entire trace to check support.

### Run the registered station

The default M2 scene includes the fixed `/World/Cameras/TopCamera` perspective
view. Open the [station USD](../../MyResults/M2/inner_grip/shaft_11p8/station_top_camera.usda)
and select **TopCamera** from the Isaac Sim viewport cameras. Use an RGB render
product at 640 × 480 to match the physical reference. [Camera calibration and evidence](../../MyResults/M2/top_camera_20261210/README.md)

Extract the archived F5 route into a fresh run directory and select one CUDA device.

```bash
station=tasks/automatic_sorting_station
fixture=MyResults/M2/inner_grip/shaft_11p8/station.usda
archive=MyResults/M2/inner_grip/shaft_11p8/review_20261209/red_F5_native_scanner_return_failure.zip
run=outputs/automatic_sorting_station/m2_pgs_example
mkdir -p "$run"
unzip "$archive" grip.json -d "$run"
export OMNI_KIT_ACCEPT_EULA=YES
export CUDA_VISIBLE_DEVICES=0
"$station/run_m2.sh" sort --scene "$fixture" --grip-routes "$run/grip.json" \
  --contact-rack A --contact-slot F5 --destination A/G5 --record-demo --output "$run/sort"
"$station/run_m2.sh" box-carry --scene "$fixture" \
  --carry-plan MyResults/M2/gpu_pgs_20261210/box_plan.json --record-demo --output "$run/carry"
"$station/run_m2.sh" throughput --scene "$fixture" --envs 8 --output "$run/throughput"
```

The sorting run begins with F5 seated and the gripper at the checked pregrasp.
It reads the live EW-3200 image at stationary poses and confirms supported
seating before writing the inventory move. Route checks batch the arm and vial
bounds and keep the ordered FCL queries. The GPU sort evaluates the pad geometry
and normal loads on CUDA at each carrying physics step. The optional demonstration
contains 120 Hz encoder feedback and commanded joint positions and jaw width.
Scanner frames have physics-step timestamps.

Use `sort-batch` to measure complete transactions on one or two physical GPUs.
Each worker runs the normal `sort` entry with its own scene, scanner and output
directory. Pass `--case` multiple times for routes in the supplied grip file.

```bash
"$station/run_m2.sh" sort-batch --scene "$fixture" --grip-routes "$run/grip.json" \
  --case A/F5:A/G5 --repeat 5 --gpus 0 1 --record-demo --output "$run/sort_batch"
```

Use one GPU for repeated single-transaction latency measurements. The batch
report gives the median and nearest-rank P95 launch-to-exit time, per-run
real-time factors and the total verified sorts per hour. `throughput` measures
replicated physics and reset without the scanner transaction.

### M2 physics and throughput comparisons

Use the existing B/A10 fitted return to compare a velocity iteration cap at a
near-wall address. The thin-tip derivative starts with a seated target and
occupied neighboring cells. Compare `cycle_pass`, the command hash, the
minimum return wall margin, and all 20 post-withdrawal support samples.

```bash
corner=MyResults/M2/corner_grip_20261210
for cap in 255 4; do
  timeout --signal=TERM --kill-after=2s 58s "$station/run_m2.sh" gpu-sweep --gpu-pgs --envs 1 --arm-gravity-control \
    --jaw-diagnostic --scene "$corner/tip_concept/station.usda" \
    --grip-routes "$corner/nominal_fitted_routes.json" --contact-rack B --contact-slot A10 \
    --max-velocity-iterations "$cap" --output "$run/b_a10_velocity_$cap"
done
```

For the continuous A/F5 comparison, `--scan-offset` selects a single checked
wrist pose with live QR decoding. Use the same offset, GPU and scene for both
solver settings. Compare the reported physics step counts along with
launch-to-exit times because the alignment planner uses the measured carried
pose.

```bash
for cap in 255 4; do
  "$station/run_m2.sh" sort --scene "$fixture" --grip-routes "$run/grip.json" \
    --contact-rack A --contact-slot F5 --destination A/G5 --scan-offset -12 \
    --max-velocity-iterations "$cap" --record-demo --output "$run/single_velocity_$cap"
done
```

Pass two `--case` routes to `sort` to run cloned full-stock stations in one
PhysX scene. Append `@DEGREES` to select a scanner pose for that case. With no
suffix the station uses its normal search. During transport each station checks
its own contact after each shared physics step and writes its own QR frames,
report, and inventory result. Phase samples use the registered station's world
coordinates. The report's `station_origin_m` gives the translation in the shared
scene. The `replicas.json` time starts after Kit startup.
Use the batch command for launch-to-exit throughput across GPUs.

```bash
"$station/run_m2.sh" sort --scene "$fixture" --grip-routes "$run/grip.json" \
  --case A/F5:A/G5@-12 --case A/F5:A/G5 --record-demo --output "$run/two_stations"
"$station/run_m2.sh" sort-batch --scene "$fixture" --grip-routes "$run/grip.json" \
  --case A/F5:A/G5 --repeat 4 --gpus 0 1 \
  --stations-per-gpu 2 --output "$run/four_stations"
```

The `box-carry` entry supports the empty-dock, loaded-dock, and destination
settling checks, a lift-only checkpoint and a continuous loaded carry.
It reports normal and friction forces by rigid body, the original dock's
reaction, the hand loads, and vial retention in the moving box.
[Nominal verification records](../../MyResults/M2/gpu_pgs_20261210/README.md)

### M2 short simulation checks

The GPU slot sweep tests the 200 addresses in batches. The jaw cycle starts
with a seated test vial and occupied adjacent cells, drives the pickup and
return, and records finger forces and floor support. A separate centered
release isolates the slot geometry and floor contacts. The scanner check
renders each authored identity, with an existing test vial for initially
empty addresses. The staged presentation can use calibrated cylindrical
rectification of the live RGB image.

```bash
short=MyResults/M2/short_checks_20261210
routes=real2sim/sessions/m2_shaft_11p8/repaired_picks/station.json
"$station/run_m2.sh" gpu-sweep --scene "$fixture" --gpu-pgs --envs 16 \
  --grip-routes "$routes" --arm-gravity-control --output "$run/slot_grips"
"$station/run_m2.sh" gpu-sweep --scene "$fixture" --gpu-pgs --envs 16 \
  --output "$run/slot_floor"
"$station/run_m2.sh" scanner-smoke --scene "$fixture" \
  --presentation MyResults/M2/gpu_pgs_20261210/sort/report.json --output "$run/slot_scanner"
for operation in close open exchange; do
  "$station/run_m2.sh" box-smoke --scene "$fixture" --plan "$short/box_plan_B.json" \
    --operation "$operation" --output "$run/yellow_${operation}"
done
```

The box checks measure the hinge angle, finger forces, support reactions and
the vial count. Closing starts with the loaded box open in its dock. Opening
starts with the closed spare already seated. Exchange starts with the loaded
box closed and the spare on its authored table. The per-slot outcomes and
the box traces are linked in the short-check report.
[Short-check evidence](../../MyResults/M2/short_checks_20261210/README.md)

### Edge-slot extraction checks

For pickup diagnostics, pass a file of rack/slot addresses with
`--slot-list` and enable `--jaw-diagnostic` on the GPU sweep. Each
record includes the shaft pose in the slot, both finger loads, the
floor reaction and the lateral slot-wall load through closure and lift.
A route may specify `pickup_effort_limit_n` within the calibrated
slider limit while retaining its 7 mm closure command. The sweep and
the continuous jaw cycle both consume this setting. Alternative
routes for an address can be compared with `--grip-candidates`.

[Edge-slot evidence and reproduction commands](../../MyResults/M2/edge_pickup_20261210/README.md)

The registered GPU grip test checks each finger against the calibrated force floor, tracks the vial in the measured two-finger frame and verifies local stock and sustained floor support after withdrawal. The hinge-corner report includes the separate thin-tip USD, command-identical single and 50-station checks, and the complete 200-address ledger. [Corner contact and return experiments](../../MyResults/M2/corner_grip_20261210/README.md)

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
