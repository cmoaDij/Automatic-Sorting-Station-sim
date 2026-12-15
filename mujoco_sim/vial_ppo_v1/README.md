# Direct RGB Pick PPO v1

Leaf development module for one dense A/F5 pick with B/F6 vacant. The local policy starts after open-jaw descent. The separate common-pose experiment uses a scripted RGB approach. No hardware operations, sealed tests, Place learner, imitation loss or residual action path are included.

## Run on leaf

Run in Bash. Use a new output directory for every job. The launch environment selects an existing MuJoCo virtual environment and adds the existing OpenCV and Conda packages only to this process. No installation or environment relinking is necessary on leaf.

```bash
cd /mnt/cfs/users/leaf/Automatic-Sorting-Station-sim/mujoco_sim
source vial_ppo_v1/env.sh
run=$(mktemp -d "$OUT/reproduction.XXXXXXXX")
for c in normal wrong touch collision early; do
  timeout -k 2s 56s python -m vial_ppo_v1.reference --tips slim "$c" "$run/reference" || exit 1
done
for c in normal wrong touch collision; do
  timeout -k 2s 56s python -m vial_ppo_v1.parity --tips slim "$c" "$run/reference" "$run/parity" || exit 1
done
timeout -k 2s 56s python -m vial_ppo_v1.verify --tips slim --envs 1 --out "$run/single"
timeout -k 2s 56s python -m vial_ppo_v1.verify --tips slim --envs 8 --out "$run/parallel"
python -u -m vial_ppo_v1.train --tips slim --out "$run/pilot" --updates 10
python -u -m vial_ppo_v1.train --tips slim --out "$run/filtered" --updates 10 --profile filtered --std 0.25
python -u -m vial_ppo_v1.train --tips slim --out "$run/resume" --updates 8 --resume "$run/filtered/step_010.pt"
python -m vial_ppo_v1.plot "$run/pilot" "$run/filtered" "$run/resume" --out "$run/curves.png"
```

Use the following commands to inspect the delivered checkpoint without retraining. The resume command illustrates continuing from update 18 with a fresh episode in each lane, restored networks, log standard deviation, Adam state and CPU/CUDA random generators. Rollouts in progress and the old GRU memory are discarded at this boundary. In particular, bitwise continuity with an uninterrupted rollout is not expected.

```bash
ckpt="$OUT/resume/step_018.pt"
timeout -k 2s 56s python -m vial_ppo_v1.evaluate --tips slim --out "$run/center" "$ckpt"
timeout -k 2s 56s python -m vial_ppo_v1.evaluate --tips slim --out "$run/xm" --offset -0.1 0 "$ckpt"
timeout -k 2s 56s python -m vial_ppo_v1.evaluate --tips slim --out "$run/blank" --blank "$ckpt"
timeout -k 2s 56s python -m vial_ppo_v1.common --tips slim --out "$run/coarse" "$ckpt"
timeout -k 2s 56s python -m vial_ppo_v1.common --tips slim --near --out "$run/near" "$ckpt"
timeout -k 2s 56s python -m vial_ppo_v1.movie --tips slim "$run/near" --out "$run/near.mp4"
timeout -k 2s 56s python -m vial_ppo_v1.scalar_audit --tips slim "$run/near/policy" "$run/audit.json"
CUDA_VISIBLE_DEVICES= python -B -m vial_ppo_v1.offline --tips slim --actor "$OUT/resume/actor.pt" --out "$run/offline.json" "$OUT/resume_eval/step_018" "$OUT"/offsets/{xp,xm,yp,ym}/step_018
python -u -m vial_ppo_v1.train --tips slim --out "$run/continued" --updates 1 --resume "$ckpt"
```

The movie combines recorded poses with a fresh unmarked visual model. An external camera and the displayed metrics are for review only. The scalar audit replays full command groups for the recorded loaded holds, including the incomplete hold at minus X. Use the reference and parity scripts for first-fault cases. To reproduce a saved exploration failure, use `evaluate --tips slim --out "$run/failure" --replay "$OUT/training_collision.npz" "$OUT/pilot/step_000.pt"` with the same module prefix. Replay reads the rollout actions directly. Its checkpoint directory selects the executor profile.

## Environment and files

- Leaf used CPython 3.11.13, MuJoCo 3.17.0, NumPy 2.2.6, SciPy 1.17.1, PyOpenGL 3.1.10, OpenCV 4.14.0, Pillow 11.0.0, PyTorch 2.7.1+cu126, CUDA 12.6, nvidia-ml-py 13.595.45, GCC 11.4 with OpenMP and FFmpeg with libx264. These are the actual process versions. The base renderer lock alone does not describe the combined process.
- For a Linux copy, extract the delivered `m2_runtime.tar.gz` in an empty project directory and copy the delivered `vial_ppo_v1` directory inside its `mujoco_sim/`. The archive contains the registered XML, meshes, textures, selected routes, dependency sources and notices. Install the above packages, MuJoCo wheel dependencies and NVIDIA EGL in a private environment. Point `env.sh` at the local paths or export the two Python source paths (`mujoco_sim` and `tasks/automatic_sorting_station`), `MUJOCO_GL=egl`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, a private writable `TMPDIR` and the chosen `OUT`. The Linux sampler compiles against the installed MuJoCo wheel. The CPU-only offline tool needs just NumPy and PyTorch.
- `config.json` records hyperparameters, model digests, the executor and ordered columns of the solve traces. Training writes one `metrics.jsonl` row per update and one `episodes.jsonl` row per completed or timed-out episode. A row belongs to the update where its episode ended. It can span earlier updates.
- `rollout_NNN.npz` stores the normalized actions, commanded IK targets, last actually applied eight actuator references, encoders, signed XYZ errors, solve records, rewards, episode IDs, lane-zero actor frames and NVML samples. Index by time then lane. Only the first `ticks[t,lane]` solve rows are valid. Contact mask bits 1, 2, 4, 8 and 16 denote dividers, other vials, rigid fingers, other box geometry and other contacts. The scalar trace records the detailed collision pair. The first fault ends command execution immediately.
- `states.npz` from policy evaluation pairs the input RGB, crop, address, timestamp and action with the subsequent solves and post-action qpos. The judge vector is ordered as consecutive pad ticks, retention latch, hold ticks, max drift in metres, elapsed physics ticks, fault, strict success, first retained index and first hold index. The prelude is excluded from the training budget.

## Model and executor

The actor takes two uint8 NHWC tensors of size 96 by 96, six integer address fields and 128 GRU values per lane. The context downsamples the full 640 by 480 wrist frame. A grid fit at 24 mm above nominal engagement seeds registration at the next view. Optical flow tracks the selected cap in later unmarked RGB images. The crop preserves the native pixel scale. Lost tracks return a black crop and invalid coordinates for logging. Hardware reacquisition remains open. Source and destination codes each use rack A/B, row ABCDEFGHJK and column 1 to 10, all indexed from zero. A/F5 to B/F6 is [0,5,4,1,5,5]. Zero the memory on a new episode.

The shared image CNN is used only inside the actor. It scales bytes to [-1,1], uses three convolutional stages, combines context and detail with embedded addresses and feeds a GRU. The critic has an independent state MLP with fixed physical scaling. It sees joint positions, cap-to-pinch offset, axis, lift, jaw width, pad and support loads, command history and retention measures. No encoder, batch statistics, simulator features, scripted phases or command limits derived from live target state enter the actor. The detector has a fixed commanded heading for this one approach. The training reset uses nominal geometry for the scripted prelude only. The common-pose derivative replaces the actual approach path with a measured cap position.

Actor outputs are tanh bounded. In the upright jaw frame one decision requests at most 12 micrometres on each horizontal axis, 1.65 mm vertically and 0.2 mrad per roll/pitch axis. At 180 degrees, tool X and Y point along negative world X and Y, positive Z is up. The 1.65 mm increment corresponds to 49.5 mm/s, within the prior 36 mm cubic lift over 0.90 s. Horizontal increments allow multiple corrections across the previously observed 0.10 mm tolerance. These are pilot choices. Cumulative limits relative to the handover are ±0.30 mm XY, -0.60 to +36 mm Z and ±5 mrad tilt. Yaw stays with the approach. Width equals 7.7 + 0.7 times the final output in millimetres, filtered towards that target by 10% per decision. It is the total slide gap. The two drives get opposite half-widths. The filtered profile also updates the normalized vertical velocity with 15% new and 85% previous value. The executor solves flange IK about the pinch point, checks joint speeds and interpolates four commands. Each has six physical ticks.

The critic estimates GAE with a terminal mask and a separate pre-reset bootstrap for truncation. PPO uses a squashed Gaussian, stored latent samples with the tanh Jacobian, 32-step contiguous sequences and the saved initial GRU state. Entropy is estimated after squashing and may be negative. Gradients are clipped at 0.5 after logging the original norm. Only the actor is exported to TorchScript. The offline script passes in processed images, address and memory. Deployment also needs the image preprocessing, calibration and executor.

## Method references

The implementation follows [PPO](https://arxiv.org/abs/1707.06347), [asymmetric actor and critic inputs](https://arxiv.org/abs/1710.06542), [CleanRL's recurrent batching example](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_lstm.py), [Gymnasium's truncation guidance](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) and the [MuJoCo simulation loop](https://mujoco.readthedocs.io/en/stable/programming/simulation.html). The project lacked an installed recurrent PPO stack matching this interface. The local implementation uses PyTorch directly and the existing native contact reader.
