# Imitation and residual policy training

Run the commands from the repository root. [Station guide](../README.md)

## Hardware insertion replay

Replay the first blocked trial and its clear reference from each schema-version 5 insertion
group. This diagnostic stages the specified dynamic vial in the physical gripper above the
destination and checks both jaws after gravity is restored to the vial. It measures that
grasp and the simulator slot to register the clear path. The blocked trial adds the recorded
relative base-frame XY displacement and starts at the recorded flange height. The planned
vial-to-divider contact is permitted in the blocked trial so PhysX can generate contact.
If another predicted collision occurs deeper in the path, the biased trial executes only
the verified prefix. The second trial returns to the centered path and checks seating
after release. Use `--vacant-neighbor SLOT` when a hardware image supports changing
that occupancy. This stages the change in the run's USD session and records the removed
fixture vial. See the [hardware capture checklist](insertion_capture.md) for missing real streams.
Use `--clear-only` in a fresh study directory to check centered insertion with a new grasp
when a biased trial has disturbed the vial in the jaws.

```bash
station=tasks/automatic_sorting_station
isaac=real2sim/envs/isaac51/bin/python
fixture=outputs/automatic_sorting_station/bench_v2_development
export PYTHONPATH="$PWD/$fixture/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
study=$(mktemp -d "$PWD/outputs/automatic_sorting_station/insertion_replay_XXXXXXXX")
for episode in 1 2 3 4 5 6 7; do
  "$isaac" "$station/vial_learning/insertion_replay.py" \
    --data insertion_training --episode "$episode" --run "$study" --gpu 2
done
.venv/bin/python "$station/vial_learning/insertion_comparison.py" \
  --data insertion_training --run "$study"
```

Each episode retains the wrist PNGs, six-axis PhysX effort at 240 Hz during the descent,
flange and vial motion, divider contact and the outcome of each trial. An episode exits
with a nonzero status when the expected paired outcome fails, with its result retained
for comparison. The comparison report includes the real current traces and source hashes.

## Target-conditioned vial pickup and placement

The proposal below predates the implemented [RGB-only pickup PPO](goal_pick_ppo.md) and [separate ReinFlow pickup and placement policies](vial_reinflow.md).

**Proposed training design.** The V4 station already provides two visual-servo experts. `pick_vial(source_slot)`
uses the camera to approach the requested vial, close the jaws and lift. `place_vial(target_slot)` measures
the empty opening and held vial, descends under contact monitoring, releases and verifies seating.
The archived [F1 to H2 study](../../../outputs/automatic_sorting_station/runs/vial-alignment/teacher_rgb_A4whWUbt/README.md)
trained a two-axis policy above the hole. Its weights cover lateral actions only.

| Skill | Input goal and start | Proposed policy actions | Confirmation |
| --- | --- | --- | --- |
| Pick | Occupied source slot in a verified rack, open jaws at the source approach | Bounded base-frame XYZ increments and close/hold, then lift | Gripper feedback, visible shaft after lift and the selected source becoming empty |
| Place | Held vial at the destination approach, verified vacant target slot | Bounded base-frame XYZ increments, with release requested at the commissioned insertion endpoint | Empty gripper after retreat and the vial stably seated in the requested slot |

The station handles transport between approaches. For the proposed skills, define vertical by gravity
in the workcell frame and keep the taught yaw. Use orientation-constrained Cartesian waypoints for the
whole loaded motion. The current expert's return to the survey pose reached 38.9 degrees from world
vertical while holding the tube in the [F1 to H2 regression](../../../outputs/automatic_sorting_station/runs/v4-skills/targeted_pick_place_ax1dvcv2/expert_f1_h2/trajectory.csv).
Retain its visual measurements, replace that transit, and check the measured orientation throughout
each demonstration before cloning it. Model the held tube axis as parallel to the gripper's long axis. The vial may
still be off-center or slide along the jaws. Use the calibrated protrusion and a measured lateral offset,
and reobserve or stop if grip or visual evidence is lost. Current V4 simulation planning and slip checks
read the simulated vial pose. A sensor-only deployment trial must replace those control inputs with the
grip model and sensor checks while preserving independent collision and seating verification.

**Represent the instruction in every observation.** Keep both rack/slot IDs in the job through completion.
In the pick skill, select the visible cap or rim in the specified source cell. In the place skill, select the
specified destination opening. Use the rack's ArUco tags, calibrated grid and camera pose to project the
active slot into each exposure, then refine the point from visible features. Supply a separate target heatmap
alongside the unmodified wrist RGB image, visibility, flange pose, jaw width and measured grip feedback.
Generate this input the same way for demonstrations, PPO and hardware. After a confirmed lift, retain the
source identity as the held item. At an occlusion keep the ID and flag a projected location as predicted.
When the projection is stale or off-screen, use an empty map and mark the target unavailable.
Reacquire an uncertain target before closing or releasing. A job that identifies an individual vial after
rearrangement also needs its physical identifier, such as a scanned barcode. The [two-goal example](../../../outputs/automatic_sorting_station/runs/v4-skills/targeted_pick_place_ax1dvcv2/goal_prompt.png)
uses one wrist exposure and the visible caps in adjacent source slots B1 and B2.

**Collect, train and compare.**

1. Record each expert's sensor observation, active goal, visibility, executed Cartesian and gripper command,
   timestamp and outcome. Vary source and destination slots independently across valid transfers, with neighboring,
   edge and interior cells. Keep entire transfers together when splitting training and evaluation. The hardware
   retry pairs above supply placement-recovery examples. A detector-clear record alone does not verify seating.
2. Use behavior cloning to fit one actor per skill to its expert actions. In separate on-policy PPO runs,
   initialize each actor with its cloned weights. Retain the existing stop, force and release checks. Reward the
   correct requested pick or verified placement. Log wrong-slot actions, drops, obstruction stops and recoveries.
   For the place skill, include grasps produced by the learned picker to cover its real starting errors.
3. Compare the visual servo, cloned actor and cloned actor after PPO on the same development conditions.
   A PPO-from-scratch control with the same interaction budget shows whether demonstrations speed learning.
   Switch only the requested slot on an otherwise identical view to test goal following. Evaluate pickup,
   placement given a valid grip, and complete ordered transfers with fresh grasps. Report wrong slots,
   drops and obstructions separately. Keep simulation and hardware results distinct.

The goal-map approach has precedent in [MOO](https://proceedings.mlr.press/v229/stone23a.html).
[Demonstration-augmented manipulation](https://arxiv.org/abs/1709.10087) motivates imitation initialization.
The proposed refinement uses [PPO](https://arxiv.org/abs/1707.06347).

## ACT collection and evaluation

The collection runner samples green box starts and yellow box goals independently inside the table footprint.
The default campaign collects 50 successful cases in each transfer direction. It keeps a receipt for
every attempt. `--resume` uses the saved geometry manifest, and `--resume-plan` can select a revised
manifest while preserving the completed receipts.
ACT data contain simulated robot feedback, active load pose, goal, contact state and both commanded
joint vectors at 20 Hz. Failed attempts are retained as evidence and excluded from imitation training.
Wrist images are recorded in video. The small ACT baseline takes state inputs.

```bash
.venv/bin/python tasks/automatic_sorting_station/box_campaign.py \
  --output outputs/automatic_sorting_station/white_table_demos --count 100 --gpus 2 3 4
python tasks/automatic_sorting_station/train_box_act.py \
  --data outputs/automatic_sorting_station/white_table_demos \
  --output outputs/automatic_sorting_station/white_table_act
.venv/bin/python tasks/automatic_sorting_station/box_campaign.py \
  --output outputs/automatic_sorting_station/white_table_act_test \
  --policy outputs/automatic_sorting_station/white_table_act/policy.ts --gpus 2 3 4
```

Run the trainer with a Python environment containing PyTorch. The trainer uses a conditional VAE,
transformer action queries, and masked 20-step reconstruction of the absolute joint commands. The split
keeps complete demonstrations together. Closed-loop evaluation supplies measured station state and
elapsed time. During cover contact the controller projects the learned commands onto the measured hinge
path and regulates force through seating. The held-out native tests use separate placement bands and
record both wrist feeds and the physical placement check.

Pass `--contact-executor` to the evaluation campaign to run ACT approach proposals with the station's
contact skills. The policy must propose the correct lid approach and both opposed grasp poses before
the corresponding skills run. The episode receipt records the accepted proposals and the physical
force, lift and seating checks.

Train with `--approach-proposals` to supervise those approach goals directly from the verified
demonstration phases. This checkpoint predicts the next approach from the observed station state.
Its predicted grip joints seed the collision-checked inverse kinematics, and the contact controller
executes the closure, synchronized lift and release. Evaluate this checkpoint with `--contact-executor`.

## Scanner-side replacement with LeRobot

`cooperative_box.py --transfer replacement` runs both moves in one PhysX state. The arms close the loaded
yellow box, place it on the scanner-side table, withdraw, then seat the green box in the vacated dock.
The report records the support checks for both loads. `replacement_campaign.py` collects complete successes
at 20 Hz and keeps a receipt for every attempted placement. A carry route gives the lift above the start and
any intermediate XY waypoints. `via_xy_and_lift_m` waypoints set a different lift during the carry, with the
lift measured from the starting support height.

`lerobot_box.py prepare --full` exports consecutive expert joint states and commands as a LeRobotDataset.
It also derives three approach segments per replacement for training and splits them by their source
replacement. The LeRobot ACT policy uses measured joint positions and gripper openings, commanded box
coordinates and the requested approach. Its targets seed the checked inverse kinematics. The force and
support controllers execute the contact motion and verify the release and seating.

Train with the official `lerobot-train --policy.type=act` entry point. `lerobot_box.py select` selects a
checkpoint by validation error and packages the official action pipeline for Isaac Sim. Run
`replacement_campaign.py --policy <policy.ts>` on separate cases to test the complete policy-controlled
replacement and record physical results from the simulator.

## Side D455 and vision-and-torque residual

Pass `--side-d455` to either station runner. The modeled RGB-D sensor appears at
`/World/Cameras/StationSideD455`. Its image and calibration are saved with the run.
With `--video` it supplies the overview.

The full-load scene builder now produces unlabelled boxes. For existing scenes,
`markerless_scene.py --scene <source.usda> --output <new-directory/scene.usda>` creates
a derivative. It removes the box and dock decals and stores the CAD surface and
hinge calibration with the fixed D455. V4 box runs automatically use the three
calibrated views on these scenes. The estimator registers visible RGB-D surfaces
to the known shell and hinge geometry, confirms an empty dock using its measured
floor, and reads tube tops in an open box. The calibrated support poses define the
search window and the initial orientation of the square boxes.

The V4 green-box drive writes synchronized sensor features to `vision_torque/samples.jsonl`,
commands that reach the actuators to `executed_actions.jsonl`, and the verified or failed
installation to `outcome.json`. `--record-vision-torque` also archives periodic RGB-D frames.
Collect independent runs with `--vision-torque-explore-seed` to try the bounded infeed actions.
Keep runs that stop. A failed run can supply a terminal transition after its final executed
command even if the terminal camera observation is missing.

The trainer uses offline Double DQN with conservative Q regularization. Its reward uses RGB-D
box-to-hand motion, executed infeed and the recorded transfer outcome. Its inputs are visual
slip features, the twelve joint torque changes and the previous infeed. PhysX normal force
and object transforms are audit data. A legacy episode interrupted by a force-only gate is
usable as a prefix with a truncated outcome.

```bash
real2sim/envs/isaac51/bin/python tasks/automatic_sorting_station/train_vision_torque_residual.py \
  --train <exploration-run> <exploration-run> --validation <independent-run> \
  --device cuda:0 --output <new-directory>
```

Pass the resulting `policy.json` with `--vision-torque-residual` on the V4 box replacement
or the guarded LeRobot ACT replacement. The network observes downward motion from each camera,
the change in each measured joint torque since grasp stabilization, and the previous correction.
It requests an additional opposed infeed of up to 0.15 mm per arm. During a native green-box
attempt the residual acts during lift, carry and guided insertion. After the physical grip change
on the rail it takes a new camera and torque reference. Each fresh finite state can select any of
the five infeed commands, including when the cameras measure a large slip.

The residual runs on CPU with its NumPy checkpoint and sensor preprocessing. The real
hardware adapter must supply time-aligned wrist and side RGB-D, compensated joint torque, and
an interface for bounded opposed infeed. Match the checkpoint to the active visual estimator
before collecting closed-loop deployment evidence.

### Offline CQL to online Double DQN

First run the offline trainer above on whole training episodes, including stopped transfers.
Pass its output directory to the online trainer. It reads the frozen Q weights and input
normalization from `policy.json` and reconstructs the offline replay pool from the hashed
training runs in `training.json`. Keep those runs on disk. Reserve a different stage for
development comparisons.

```bash
station=tasks/automatic_sorting_station
isaac=real2sim/envs/isaac51/bin/python
OMNI_KIT_ACCEPT_EULA=YES "$isaac" "$station/train_online_dqn.py" campaign \
  --offline <offline-CQL-directory> --train-scene <first-start.usda> <second-start.usda> \
  --validation-scene <reserved-start.usda> --gpus 2 3 4 --device cuda:1 \
  --rounds 3 --updates 128 --epsilon 0.2 --offline-fraction 0.5 --output <new-online-directory>
```

Use the V4 EAIK environment for native rollouts. For a task-local installation, include the
directory containing `eaik/` in `PYTHONPATH`, for example
`outputs/automatic_sorting_station/bench_v2_development/deps` from the repository root.
The render GPUs collect one native transfer
per worker per round. The learner starts with identical offline and target Q weights and a
fresh optimizer. Each round explores with a frozen epsilon-greedy policy.
Both replay pools use the same observable reward. Each default
minibatch contains 32 historical and 32 cumulative online transitions. Online updates use
Double DQN with a target copy every 80 gradient steps. The next round runs the updated policy.

Resume an interrupted campaign with `"$isaac" "$station/train_online_dqn.py" resume --output <online-directory>`.
Completed rounds retain their policy, target network, optimizer, sampler state and replay receipts.
Worker failures and zero-transition outcomes remain in the collection. `campaign.json` links
the final deployable `policy.json` and the paired zero-residual, offline and online development runs.
To add cohorts to a completed campaign, run
`"$isaac" "$station/train_online_dqn.py" extend --from <online-directory> --rounds 2 --output <new-directory>`.
The derivative restores the previous optimizer, target, sampler and both replay pools.

### On-policy PPO residual

For offline RL followed by online PPO, train the conservative Q learner on recorded transitions,
then extract the PPO actor and value baseline from its five action values. `from-cql` verifies
the dataset and reward receipts and uses only training observations. The CQL trainer enables all
five actions when the dataset contains a record-and-continue run. With older logs, pass
`--all-actions` to use the current simulator's action space. The actor learns the distribution
`softmax(Q)` and the critic learns its expected value. `from-cql --initial-exploration .20`
mixes in 20 percent uniform sampling during extraction. Older frozen experiments retain their
historical action masks when replayed. Online updates use fresh executed commands with a
verified log probability from the current actor.

```bash
"$isaac" "$station/train_ppo_residual.py" from-cql --offline local_offline --device cuda:0 --output cql_actor
"$isaac" "$station/train_ppo_residual.py" campaign --policy cql_actor/policy.json \
  --train-scene "$near" "$far" --green-placement staged --open-after-green-transfer \
  --gpus 0 1 --device cuda:0 --rounds 1 --output online_ppo
```

Use the markerless native green-box fixture with a vacant dock and the yellow box already parked.
`train_ppo_residual.py campaign` launches one Isaac run per GPU in each cohort. It samples five
bounded infeed choices using one frozen actor, checks the executed action log probabilities against
that checkpoint, then fits the actor and critic with clipped PPO and generalized advantage
estimation. Each subsequent cohort samples the updated policy. Slip and motor effort remain
available in the input after an excursion. The simulator applies the chosen infeed directly.

```bash
real2sim/envs/isaac51/bin/python tasks/automatic_sorting_station/train_ppo_residual.py campaign \
  --train-scene <original-stage.usda> <second-start.usda> \
  --validation-scene <reserved-start.usda> --gpus 1 2 3 --rounds 3 --record-rgbd \
  --device cuda:0 \
  --output outputs/automatic_sorting_station/ppo_run
```

The residual trainers default to CUDA device 0. `--device` selects the PyTorch optimizer GPU.
`--gpus` selects the Isaac Sim render devices for PPO and online Double DQN rollout workers. An unavailable CUDA device
causes a startup error. Use `--device cpu` for an explicit CPU run. The reports record the device
and CUDA allocation. Exported NumPy checkpoints use the existing inference interface.

`training.json` records each reward setting, rollout checksum, outcome and PPO update. Use the
final `policy.json` with `run.py --vision-torque-residual` for maximum-probability actions.
`--vision-torque-ppo-seed` enables seeded sampling and records the behavior log probabilities.
The development validation records zero residual, maximum-probability PPO and sampled PPO on
the reserved fixture. Only the executed transitions from the training cohorts update the policy.

At each transition of duration `dt` in seconds, the reward subtracts
`0.20 * (down_mm / 2)^2 * dt / 0.1`, `0.80 * increase_mm`, and
`0.16 * (applied_infeed_mm / 0.15)^2 * dt / 0.1`. The first two terms use nonnegative
RGB-D downward drift and increases in that drift. The final executed transition receives `+1`
for verified installation or `-3` for failure. Each reward is clipped to `[-8, 1]`.
Raw PhysX clamp readings and box poses stay in the simulator audit logs.
