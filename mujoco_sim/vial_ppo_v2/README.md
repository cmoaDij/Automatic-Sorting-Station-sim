# Direct local Pick PPO v2

Use this module from the station checkout. It imports the existing v1 recurrent rollout loop, contact judge, camera tracker and physical approach. All runs use the original dense dynamics, slim fingers, 199 independent vials, 720 Hz simulation, 120 Hz drive targets and a 30 Hz policy. The extra Z headroom is an executor test. The judge still starts the loaded hold at a 36 mm command and requires 360 physics ticks. All jobs are open development trials.

## Environment

On leaf use the existing station under revision `84078933fd1ee2c562c0445c3b5765dc74c397b7` including the untracked M2 modules. The prior delivery contains the runtime archive and the v1 sources. This module and its v1 sibling belong under `mujoco_sim`. The experiment starts from `outputs/m2_pick_ppo_v1/resume/step_018.pt`. The initial v2 checkout and all run directories are independent of v1. No installation was performed. The launch script uses the station Python 3.11 virtual environment, the existing .m2_deps folder and process-local Conda site packages. Tested with MuJoCo 3.17.0, PyTorch 2.7.1+cu126, NumPy 2.2.6, SciPy 1.17.1, OpenCV 4.14.0, Pillow 11.0.0, pynvml, FFmpeg, CUDA and EGL. A C11 compiler with OpenMP builds the batch wrapper in the private temporary directory. See the experiment report in outputs/m2_pick_ppo_v2/RESULTS.md.

```bash
cd /mnt/cfs/users/leaf/Automatic-Sorting-Station-sim/mujoco_sim
source vial_ppo_v2/env.sh
run=$(mktemp -d "$OUT/reproduction.XXXXXXXX")
timeout -k 2s 56s python -m vial_ppo_v2.starts --tips slim --src BG7 --historic --height 2 --out "$run/start"
python -m vial_ppo_v2.audit --tips slim --v1 "$OUT/../m2_pick_ppo_v1" --out "$run/audit.json"
```

## Reproduce one branch

Use a fresh output path for each call. The trainer writes independent torch checkpoints plus actor-only TorchScript, a run specification, rollout arrays and deterministic trajectories. The v1 starting policy already learned to close and lift. No action labels, demonstration rollouts or scripted actions enter the optimizer.

```bash
python -m vial_ppo_v2.train --tips slim --out "$run/axis" --bank axis --updates 6 --before
python -m vial_ppo_v2.train --tips slim --out "$run/brake" --bank risk --objective bounded --updates 5 --before --base "$run/axis/step_006.pt" --anticipate --lr .00002 --std .10 --head-lr .001
python -m vial_ppo_v2.train --tips slim --out "$run/lead" --bank early --objective bounded --updates 3 --before --resume "$run/brake/step_005.pt" --lr .000015 --head-lr .0008
python -m vial_ppo_v2.train --tips slim --out "$run/align" --bank risk --objective stationary --anticipate --align --updates 6 --base "$run/lead/step_008.pt" --lr .000025 --std .10 --head-lr .002 --seed 42 --before
```

To reproduce one matched control use the last command with the same `--base`, a fresh directory and `--objective control` or `--objective hybrid`. The second seed is 43. The early unsuccessful pilot used `--bank early --updates 4 --resume "$run/axis/step_006.pt" --before` followed by `--bank risk --updates 4 --resume "$run/early/step_010.pt" --before` with the default agent objective. It is a separate branch. All exact arguments are in each config.json. The historical first implementation is archived under source_a. The consolidated code also reads those checkpoints. Their three command channels are the first three of the expanded observation.

## Resume, evaluate and replay

```bash
ckpt="$OUT/align/step_006.pt"
python -m vial_ppo_v2.train --tips slim --out "$run/resumed" --resume "$ckpt" --objective stationary --bank risk --updates 1
timeout -k 2s 56s python -m vial_ppo_v2.evaluate --tips slim --checkpoint "$ckpt" --bank unseen --out "$run/generalization"
timeout -k 2s 56s python -m vial_ppo_v2.evaluate --tips slim --checkpoint "$ckpt" --bank risk --no-xy --out "$run/ablation"
timeout -k 2s 56s python -m vial_ppo_v2.common --tips slim "$ckpt" --out "$run/common"
timeout -k 2s 56s python -m vial_ppo_v2.common --tips slim --movie "$run/common" --out "$run/common_video"
timeout -k 2s 56s python -m vial_ppo_v2.replay --tips slim "$OUT/align/after" --lane 4 --out "$run/bg7"
python -m vial_ppo_v2.offline --tips slim "$OUT" --out "$run/cpu.json"
python -m vial_ppo_v2.report "$OUT" --out "$run/summary"
```

A resume restores model, optimizer, RNG and update count, then starts new physical episodes. Use the saved objective and bank unless intentionally changing curriculum. A warm start copies the learned CNN, GRU, means and critic, reinitializes exploration and optimizer, and creates the selected command features. Architecture changes start new update numbering. The total pilot budget is split across branches. Deterministic eval includes only the first episode per lane. Use `--survey-only` in common.py for the negative control. For visual stress and crop history probes use the commands in VISION.md.

## Actor interface

The deployment graph takes uint8 global RGB and a local RGB crop, each B × 96 × 96 × 3, an integer B × 6 source/destination order, a float command vector and a B × 128 float GRU state. Use zeros for new memory. Global RGB is downsampled from the actual wrist camera. The crop is sampled at the addressed lattice estimate then optical flow. The optional history receiver in disturb.py substitutes the last valid crop for up to six missing images and explicitly records invalid UV during that time. The actor file contains only the network. Tracking, calibration and command integration remain host responsibilities.

The alignment variant uses eight scalars in order.

1. Signed cumulative commanded Z travel since handover in mm.
2. Previous filtered normalized Z request.
3. Previous jaw command centered at 7.7 mm and divided by 0.7 mm.
4. Previous commanded flange height relative to the nominal grasp command in mm. The reference is the FK of the upper approach waypoint minus 24 mm.
5. Two XY coordinates in mm from the **first received wrist RGB** at handover, intrinsic calibration, static hand-eye transform and the nominal seated cap plane. This estimate is held through the episode. It can be wrong under height or calibration error.
6. Two cumulative commanded XY displacements in the yawed tool frame in mm.

There is one tanh Gaussian policy over six direct actions. The action scales are 12 micrometers on each horizontal axis, 1.65 mm in Z, 0.2 mrad for roll and pitch, and an absolute total jaw width of 7.0 to 8.4 mm. The Z and width first-order filters use 0.15 and 0.10. Yaw is planned. All gains of the command feature projection are trainable. Its anticipatory basis includes the geometric tail of the filtered Z response. The alignment projection is initialized with diagonal gains 1.2 for normalized XY and 0.62 for opening versus offset magnitude. All six logits come from the same actor. No external controller adds policy actions. These priors have measurable effects even before updates.

Critic input, reward, collision accounting and the strict judge use simulator state. The actor has no access to these features or their normalization. The nominal scripted curriculum uses a known station plan to prepare each physical start. The distinct common-view program replaces that approach using survey RGB and optionally calibrated near RGB and arm kinematics. No hardware program is provided.
