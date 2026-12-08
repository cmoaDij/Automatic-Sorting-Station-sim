# Instructed vial pickup with PPO

The operator supplies an occupied Rack A address. A wrist RGB camera follows the designated tube during the local pickup. PPO controls the pickup until a verified lift, a station stop or the eight-decision limit.

## Pickup from observation and held placement

The fixed-wrist continuation trains pickup through the return to a common observation point and trains placement from that point with a tube in hand. The frozen Isaac Sim test achieved 117/124 (94.35%) for pickup and return and 94/94 (100%) for placement into the designated LK-tracked hole. Pickup used an upright heading of 180 degrees and placement used −158 degrees. [Checkpoints, videos, evaluation and direct-connection results](../../../outputs/automatic_sorting_station/runs/observation-pose-ppo/independent_skills_01/RESULTS.md).

## RGB-only tracked tube mouth

Both pose variants trained from random weights for eight PPO updates with 496 attempted pickups each. On the independent native Isaac test, the upright policy lifted the instructed tube in **120/124 trials (96.77%)** and the free-orientation policy in **111/124 (89.52%)**. Each policy attempted the same 62 occupied addresses twice. The wrong-tube count was zero for both policies. Both packages passed an isolated CPU replay and processed separate K8 and K9 tube-mouth prompts on the same stationary real wrist photograph. Physical robot motion remains untested. [Matched results, learning curves and policy packages](../../../outputs/automatic_sorting_station/runs/goal-pick-ppo/rgb_lk_pose_study_01/RESULTS.md).

In the first view, the operator or detector supplies the tube-mouth circle in raw pixels, or the surveyed address seeds the rim search. Forward-backward Lucas–Kanade optical flow follows the same patch in consecutive unmarked RGB frames. A local fit to the bright lip and its inner edge measures the new circumference. The observer draws a green outline only where that frame supports it. The known rack height, intrinsics and hand–eye calibration convert the measured pixel to a lateral offset for the controller. The simulator attaches only the wrist color annotator.

The controller feeds wrist frames at 30 Hz during arm and jaw motion. Once the rim aligns with the fingertips, its observed contact view supplies a scale reference. If the fingers cover the rim, the observer clears the outline and the controller holds lateral fingertip position. Loss before alignment stops the move. One checked return to the last visible camera pose may recover the patch. After a loaded lift the observer checks for two shaft edges in the color image between the fingertips. Actual gripper feedback detects a dropped tube. Each episode saves decision images, circle vertices, tracking history and physical outcome.

Both actors take one uint8 image tensor shaped `[batch, 60, 160, 3]`. Its left and right halves hold the previous and current marked wrist RGB decision images. The previous image is black at reset. The actor chooses a lateral offset relative to the optical target and a height/aperture combination. The controller translates the measured target offset and the sampled offset into a waypoint. Encoders and gripper feedback support motion execution and stopping. The training critic and reward read the simulated tube state. Isaac also uses the scene geometry to enforce its independent collision and slip checks.

Both pose variants start upright at the same reachable approach. The upright actor keeps that orientation. The free actor also chooses three local rotation increments about the fingertip, with an initial exploration standard deviation of 3 degrees per axis. Both actors use the same visual inputs, success criterion and motion guards.

At each decision the height can be 0, 14 or 52 mm above engagement. The aperture can be 5.9, 7.2, 7.8 or 13 mm. All combinations are available on every decision. Eight is the maximum number of decisions for one pickup.

For deployment, call `InstructedPickup.update_frame` with the unmarked color keyframe, synchronized flange transform, measured jaw gap and bilateral force at camera cadence. Set the keyframe depth field to `None`. Call `next_command` after a checked waypoint finishes. It returns XYZ and aperture for upright, or XYZ, a rotation matrix and aperture for free. The robot integration must execute the free path about its calibrated fingertip. The exported package includes a CPU action replay.

## Reproduce a matched RGB study

Initialize two new runs from the same random seed. Each round executes fresh native rollouts with the current actor before the PPO update. The training-only critic estimates the expected physical return. For the recorded RGB study, both arms use the grip milestones and local PPO settings saved with the study. The local updates use sampled advantages to train the existing height and aperture coefficients on visible approach and near-tip images. Development uses deterministic actor actions. After checking both candidates across the full open rack, select a common round and freeze both actors before the single paired test.

From batch five, alternate shuffled pairs use one fifth of the ordinary Gaussian exploration noise on every continuous action. This samples precise motions near the policy's own mean as well as broader motions, while every episode still samples height and aperture. Both arms use identical pair assignments. PPO replays the log probability at the recorded noise scale. The free actor can choose any mean rotation in both regimes. The example starts a new study with the current observer. The recorded study preserves its worker source and behavior weights separately in each open batch.

```bash
runner=real2sim/envs/isaac51/bin/python
src=tasks/automatic_sorting_station/vial_learning
base=outputs/automatic_sorting_station/runs/goal-pick-ppo
u=$base/new_rgb_upright
f=$base/new_rgb_free
study=$base/new_rgb_study
for pose in upright free; do
    run=$u
    if [ "$pose" = free ]; then run=$f; fi
    "$runner" "$src/train_goal_pick.py" init --run "$run" --observation lk-circle-rgb --actor-inputs image --attitude "$pose" --init-seed 704217
done
"$runner" "$src/compare_goal_pick.py" register --study "$study" --upright "$u" --free "$f"
cp "$base/rgb_lk_pose_study_01/"{grip_reward,contact_update,optical_contact_update,optical_approach_update,exploration}.json "$study/"
for round in 1 2 3 4 5 6 7 8; do
    for run in "$u" "$f"; do
        "$runner" "$src/train_goal_pick.py" sample --run "$run" --round "$round" --count 31 --gpus 0
        "$runner" "$src/train_goal_pick.py" fit --run "$run" --round "$round" --device cuda:0
    done
done
# Example candidate rounds. Compare the two open panels before selecting the same update for both actors.
for candidate in 5 6 8; do
    for run in "$u" "$f"; do
        "$runner" "$src/train_goal_pick.py" dev --run "$run" --round "$candidate" --full-rack --gpus 0
    done
done
candidate=${selected_round:?Set selected_round from the open results}
"$runner" "$src/compare_goal_pick.py" freeze --study "$study" --round "$candidate"
for run in "$u" "$f"; do
    "$runner" "$src/train_goal_pick.py" eval --run "$run" --gpus 0
    "$runner" "$src/package_goal_pick.py" --run "$run"
done
"$runner" "$src/compare_goal_pick.py" report --study "$study"
```

The archived `lk-circle` contract uses aligned depth for rim measurements and shaft verification. Its actor consumes measured robot state. Select `lk-circle-rgb` for the single-color-camera study.

## Earlier projected-marker deployment inputs and actions

Two wrist views register the rack using measured flange poses, camera calibration and the rack's printed fiducials. The supplied address selects a cell in that registration. Aligned D435 color and depth refine the center of its visible cap. The wrist image shows a cyan mark for a measured cap and an orange mark for the registered cell during occlusion. The stored horizontal center belongs to the addressed cell after the tube moves. The policy also receives the marked point relative to the calibrated fingertips, flange height relative to the cap, measured jaw gap, bilateral jaw force, last commanded gap, mark source and marked pixel. The force must include contacts with any body.

Every decision selects a horizontal displacement and one height/aperture combination. The sampled horizontal displacement is expressed in the level work frame and bounded to two rack pitches per axis. Its distribution is centered on the observed target. The vertical waypoints are the calibrated engagement height and offsets of 14 and 52 mm. Available apertures are 5.9, 7.2, 7.8 and 13 mm. The gripper applies the requested aperture before the collision-checked waypoint. A closing command uses the commissioned force limit. The actor receives the next measured frame after motion. Target marking and command decoding are in `goal_pick_observation.py` and `goal_pick_policy.py`.

Real validation requires the workstation's camera intrinsics, hand-eye and fingertip registration, grid dimensions, aligned depth and calibrated jaw feedback. The exported TorchScript actor takes uint8 RGB in BHWC order at 80 by 60 pixels and the nine normalized public inputs. `InstructedPickup.next_command` in `goal_pick_deploy.py` returns a bounded waypoint and aperture. It returns a hold after encoder height, gripper feedback and a wrist shaft measurement confirm the lift. The simulator independently scores the identity and physical displacement at this sensor-based stop. The policy package is for human-operated validation.

## Earlier projected-marker training and evaluation

Training starts from randomly initialized weights. Each PPO batch executes the current actor on fresh native Isaac episodes and saves its sampled action, behavior log probability, mark, sensor observation and physical outcome. The training-only critic also sees error to the physical target, lift, contact and displacement of other tubes. The fitting command checks the behavior checkpoint and replays its action likelihood before computing per-episode advantages. Failed grasps contribute to PPO. A failure during initialization counts in the reported denominator.

Each pair of instructions shares the same commanded initial wrist pose, survey procedure, initial jaw setting, lighting seed and horizontal start perturbation. The source scene has 62 occupied cells. Open training can mix pairs on which the current run has already recorded a successful lift with whole-rack starts. The development split is used for checkpoint selection. The final evaluation freezes the actor and code before two fresh paired sweeps over those 62 cells. Success requires confirmed bilateral grip, at least 47 mm of lift of the nominated tube, at most 0.6 mm displacement of every other tube, the native visual check and the station's motion/contact guards.

```bash
runner=real2sim/envs/isaac51/bin/python
trainer=tasks/automatic_sorting_station/vial_learning/train_goal_pick.py
run=outputs/automatic_sorting_station/runs/goal-pick-ppo/new_run
"$runner" "$trainer" init --run "$run" --observation projected
for i in 1 2 3; do
    pairs=15
    if [ "$i" -eq 1 ]; then pairs=10; fi
    "$runner" "$trainer" sample --run "$run" --round "$i" --count "$pairs" --curriculum --gpus 0 1
    "$runner" "$trainer" fit --run "$run" --round "$i" --device cuda:0
    "$runner" "$trainer" dev --run "$run" --round "$i" --count 10 --gpus 0 1
done
# The recorded campaign selected round three. Use the open results to select
# the candidate for a new run before evaluating it across the whole rack.
candidate=3
"$runner" "$trainer" dev --run "$run" --round "$candidate" --full-rack --gpus 0 1
"$runner" "$trainer" freeze --run "$run" --round "$candidate"
"$runner" "$trainer" eval --run "$run" --gpus 0 1
```

The run directory contains its contract, case schedules, per-batch summaries, behavior buffers, native motion traces and checkpoint lineage. `weights/actor.ts` is the sensor-only artifact created at freeze. `sealed/summary.json` reports all final physical outcomes.

The frozen round-three actor lifted the instructed vial in 123 of 124 native trials (99.19%). No trial lifted a different vial. At H8 the collision check stopped one lift because the vial could intersect a divider. The other H8 trial passed. Physical robot grasping remains untested. [Run report](../../../outputs/automatic_sorting_station/runs/goal-pick-ppo/native_v1/RESULTS.md).

Fang et al. supplied an image and a target mask to identify which object to grasp. This station supplies a calibrated mark and its measured offset. Pinto et al. trained a visual policy with a separate critic that reads simulator state, the distinction used here for PPO. [Instance grasping](https://arxiv.org/abs/1710.06422) and [asymmetric actor-critic](https://arxiv.org/abs/1710.06542).
