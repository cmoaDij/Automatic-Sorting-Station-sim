# M2 vial transport and supported placement

The primary Piper-X moves a free vial from A/F5 to B/F6. The opposite arm
remains parked with its collisions active. The default reset fills 199 of 200
cells, leaving just the destination vacant. The target keeps the same free joint
from pickup through release. The example controller uses simulated geometry
and measured in-hand state. This is an open development task.

Run all commands from `mujoco_sim/` on leaf. The virtual environment and M2
model are installed there. See the [slot-floor correction and current runs](FLOOR_CONTACT.md)
for reset behavior, remaining pickup failures and sampler measurements. The
[earlier measurements](RESULTS.md) describe the previous floor response.

For outer rows and corners, use the [slim finger insert](SLIM.md). This
is a mechanical design variant with matching wrist paths. The stock tool
and original entry points remain the defaults.

## Run an order

```bash
./vial.sh
./vial.sh --tips slim --source A/A1 --destination B/A1 --record
./vial.sh --source B/F6 --destination A/F5 --until carry
./vial.sh --stock sparse --until pickup
./vial.sh --orders A/F5,B/F6 B/F6,A/F5 A/F6,B/F5 B/F5,A/F6 --workers 4 --record
```

Use racks A or B, rows ABCDEFGHJK, columns 1 through 10. Dense and sparse
are different inventories. Sparse has just the free payload. `--orders` runs
independent complete episodes with fresh resets. Each process reuses its model.
A run prints its directory under `runs/`. The `floor_contact` report gives the
initial gap in metres and the effective floor solver settings. An unsuccessful requested stage exits
nonzero. Additional addresses are proposals and can fail reach or contact checks.

| Stop after | Evidence |
| --- | --- |
| `--until pickup` | Original pregrasp and closure, lift above dividers and a 0.5 s loaded hold |
| `--until carry` | Same vial above the destination after lateral motion and braking |
| `--until seat` | Shaft in the cell, actual target floor reaction under the still-closed grasp |
| `--until release` | Released fingers, support rechecked with sleeping disabled |
| `--until place` (default) | Withdrawal, stable support at all 20 final samples, empty source, final inventory |

Each stage continues the same live motion. A skipped stage stays null in
`report.json`. See `trace.json` for 30 Hz measured poses and contacts. Use
`--record` to also save `states.npz` with the 120 Hz seven-column command
sequence (`actions`) and 30 Hz full poses (`qpos`). The MP4 replay highlights
the cap blue on a separate rendering model. Dynamics run on CPU. Replays use
EGL on the GPU by default. A single order with `--video` records and renders.

```bash
source env.sh
run=runs/order_$(date +%Y%m%d_%H%M%S)
./vial.sh --output "$run" --record
python -m vial_task.rollout "$run" --envs 56 --workers 14
python -m vial_task.replay "$run"
```

## Call the training sampler

Use [VialBatch](vector.py) for policy steps and indexed resets. It calls
[native.c](native.c) once per command batch. The first use builds a local
OpenMP library with `cc` against the installed MuJoCo wheel. A process owns
one shared model and one persistent MuJoCo data object per lane. The caller
serializes operations on that batch. Different lanes can have different orders,
actions and reset times. For the measured leaf CPU quota, start with 56 lanes
and 14 threads. The GPU is available to a future learner.

```bash
source env.sh
python - <<'PY'
import numpy as np
from vial_task.vector import VialBatch

env = VialBatch(56, workers=14)
orders = [("A/F5", "B/F6"), ("B/F6", "A/F5")] * 28
obs, sim = env.reset(orders)
# Hold one control interval. A policy supplies this array at each step.
actions = np.column_stack((obs["q_rad"], obs["width_m"]))
obs, sim = env.step(actions)
# Reset just lanes 1 and 7. Returned rows follow the requested index order.
new_obs, new_sim = env.reset([orders[1], orders[7]], ids=[1, 7])
print(obs["q_rad"].shape, sim["failure"], new_sim["time_s"])
PY
```

* Send an `(N, 7)` array of six absolute joint targets in radians and the full
  jaw opening in metres. Each action spans 1/120 s. At the default 720 Hz, six
  solver ticks linearly interpolate the actuator targets. Keep action validation
  on. Every world reads every contact tick.
* Observations contain `q_rad`, `velocity_rad_s`, `width_m` and `sim_pad_n`.
  Pad forces are simulation-only. Encoder state is post-integration. Contacts
  and derived pose fields correspond to the last force solve, one physics tick
  earlier after a step. Reset and `solve_awake()` report the current pose.
* Keep the second output separate from policy observations. It includes
  `min_pad_n` per command, `finger_touch`, bottom and axis in world coordinates,
  `source_m` and `destination_m` relative to each moving mouth, and
  `destination_axis`. `floor_id` uses 0 for none, 1 for A and 2 for B.
  `floor_n` holds the last reaction while `sleeping`. Call `env.solve_awake(ids)`
  to measure fresh contact forces without advancing time.
* A nonzero `failure` stops just that lane until reset. Codes index
  `vial_task.vector.FAILURES`. This is a low-level physics interface. Zero
  indicates no detected physical fault and gives no task credit. The controller
  and stricter task checks are in [transfer.py](transfer.py) and [checks.py](checks.py).
  The sampler leaves reward, policy architecture and horizon to the training job.
* The [rollout command](rollout.py) drives the recorded actions through the
  batched interface. It compares every recorded bottom, axis and both pad loads
  against the single-world reference and refreshes all terminal supports. Its
  timing excludes neural network training, image capture and rendering.

## Build on another Linux host

Use the parent checkout at 84078933fd1ee2c562c0445c3b5765dc74c397b7 with
LFS assets, Python 3.11, a C11 compiler with OpenMP and the pinned Linux wheel.
Use an empty output path for the original conversion. If the exported
`models/m2_registered/station.xml`, meshes, textures and `station.json` are
already present, skip the conversion.

```bash
python3.11 -m venv .venv
source env.sh
python -m pip install -r requirements.lock
python -m mj_station.build models/m2_registered
python -m unittest -v vial_task.test_task
./vial.sh --until pickup
```

The builder uses the original registered `shaft_11p8/station.usda` layer.
The newer optional top-camera layer is missing in this checkout. The builder
regenerated the existing XML and metadata byte for byte. The runtime caches
a headless model per inventory under `.cache/vial/`. The full model remains
available for offline replay. Keep the original project and third-party
license files with the assets.

## Reproduce the mixed run on leaf

Use the updated recordings below. Earlier recordings have different reset
conditions and must be recorded again for exact physics replay. Their videos
and saved poses remain available for viewing. The checked recordings include
every 120 Hz command. Use this directory as
input for the four-order mix or append `/001_AF5_BF6` to use the primary case
in every lane. A shorter order resets independently while longer ones finish.

```bash
cd /mnt/cfs/users/leaf/Automatic-Sorting-Station-sim/mujoco_sim
source env.sh
demo=runs/m2_floor_20261213_orders
python -m vial_task.rollout "$demo" --envs 56 --workers 14
```

For new recordings use `./vial.sh --orders ... --record` and pass the printed
directory. The recorded controller step and the policy step have the same
seven inputs. The example uses `float64` to check the exact trajectory.
