# Stock-center I3 in Isaac Sim 5.1.0

This directory runs independent, cross-rack vial transfers with the original stock gripper. It uses the registered V4 station and the collision conversion validated in I2. The privileged baseline sees solved poses, rack transforms, finger encoders and contacts. It does not implement a deployable policy. There is no training, hardware interface or sealed evaluation in these commands.

Use the project root on branch `codex/isaac-stock-center-v1` or the extracted v2 source archive. The application and offline checks run in separate existing Python environments. The commands below use this machine's installed runtime read-only. The launcher puts those modules on the child process path, disables proxy variables and the extension registry, and selects a single visible CUDA device per process. It uses a native CPython binary when the prior environment's interpreter link does not resolve. No installation is required here.

```bash
export STATION_RUNTIME_ROOT=/data/HHQ/Real2Sim2Real/Automatic-Sorting-Station-sim
export PYTHONDONTWRITEBYTECODE=1
v=isaac_stock_center/v2
out=outputs/isaac_stock_center_v2
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv
```

The selected launch uses Linux util-linux `uclampset -m 1024` on the simulator process. The installed schedutil governor receives this utilization hint while a task is runnable. It applies to the new process and its own threads only. No system setting or physics parameter is changed.

The examples use GPU 5 on the second NUMA node and GPU 0 on the first. Launch only on available devices, at most two across the project. `STATION_CPUS` overrides the launcher's node-local physical CPU list. Use a fresh name for each trial and keep the outer shell launcher unchanged until it exits. `trial.sh` copies the executable files to the trial directory, runs that snapshot with `--tips stock`, records resource use and retains the command, hashes, logs and output even on a rejection. `STATION_VERSION` selects an existing snapshot. The application creates a fresh physics scene at each launch.

## Inputs

The source archive supplies the CSV inputs and USD compositions used in the experiments. To create them **only in a new tree without those files**, use the commands below. The scene builder writes a binary composition and a text layer with the same optional visual field excluded as in I2. It derives the actual inventory from the registered base and uses the recovered top-camera layer. No additional camera calibration is implied.

```bash
"$v/offline.sh" orders "$out/orders"
"$v/offline.sh" scaling "$out/orders" 1 16 32 64 128 160 192 224
"$v/scene.sh" B/F6 A/F5
"$v/scene.sh" B/G7 A/G7
"$v/scene.sh" B/J5 A/J5
"$v/scene.sh" A/B2 B/J9
"$v/scene.sh" B/J9 A/B2
```

The [registered CSV](../reference/transfers.csv) fixes the 140 development orders. `orders.py` validates every endpoint with `station.order`, checks the complete 128 matching cases, and pairs up the six mixed paths and their reverses. The two 70-order lists alternate direction within each group. The command-line input is either one source and destination or a CSV with the two columns `source,destination`. Each row is a distinct directed transfer. The **first row sets the template vacancy**. Use an input scene with that destination empty. Additional vacancies are authored in USD before physics initialization. A vial's permanent actor path can name a different cell from its initial slot. Use its per-lane slot relationship and the recorded positions. The timing controls in `scaling.py` form nested sets of additional interior orders, disjoint from the 140.

## Short checks, then a complete run

Debug one station with the 58 s timeout and two-second termination allowance. The following short check begins with an unloaded approach to the squeeze, then completes closure and the first 32 lift ticks. The short start cannot be used for a scored full transfer. `audit` summarizes this small trace. A planned cutoff gives no full-transfer credit.

```bash
STATION_GPU=5 "$v/trial.sh" short replay_lift \
  --scene "$out/scenes/BG7_AG7.usda" --seed 0 --source B/G7 --destination A/G7 \
  --start grasp --until liftoff
"$v/offline.sh" audit "$out/replay_lift"
```

Check the complete reverse and a diagonal with native 30 Hz RTX RGB separately from headless performance. A diagnostic control with the same reverse order and `--control no-close` must reject at closure. Its nonzero exit and initial floor reaction are part of the evidence. Use a separate fresh output name.

```bash
STATION_GPU=0 "$v/trial.sh" acceptance replay_reverse --seed 0 --video \
  --scene "$out/scenes/BF6_AF5.usda" --source B/F6 --destination A/F5 --until place
STATION_GPU=0 "$v/trial.sh" acceptance replay_corner --seed 0 --video \
  --scene "$out/scenes/AB2_BJ9.usda" --source A/B2 --destination B/J9 --until place
mkdir -p "$out/media"
python3 "$v/film.py" "$out/replay_corner" "$out/media/replay_corner.mp4"
```

`film.py` combines the original three streams and matches their physics step and simulation time to the logged force and clearance measurements. The labeled 2.5-second still at the end displays the actual result, which can follow the last live frame by less than one frame period. Raw RGB MP4 streams, image hashes, camera matrices, phase stills and time stamps remain in each recording's `data` directory. `review` checks video duration, wrist placement and movement of the racks, bases, lids and parked arm.

After the short and heterogeneous controls pass, use full headless trials for scaling. The order count selects the number of stations. Increase the count after checking stability and GPU capacity. The template for the timing series is the v1 station with empty B/F6.

```bash
"$v/offline.sh" preflight "$out/orders/rate16.csv"
STATION_GPU=5 "$v/trial.sh" acceptance replay_16 --seed 0 \
  --scene isaac_stock_center/v1/visual.usda --orders "$out/orders/rate16.csv" --until place
```

For a completed full trial, run the following checks using its fresh folder. The first two produce the independent transfer audit and whole-process throughput. `stand` uses FK on every encoder sample and HPP-FCL collision geometry, including when axis-aligned boxes overlap. Keep the estimates and the recorded contacts together.

```bash
f="$out/replay_16"
"$v/offline.sh" verify "$f" > "$f/verification.json"
"$v/offline.sh" timing "$f" > "$f/rate.json"
"$v/offline.sh" review "$f" > "$f/readback.json"
"$v/offline.sh" stand "$f" > "$f/stand_cad.json"
```

## Execution and evidence

- Each station retains two arms, two articulated lids, both complete 10 by 10 racks, 199 independent dynamic vials including all 72 outer occupants, the original finger CAD and every in-station collision. Environment IDs separate co-located physics replicas. Their origins remain at zero for float32 precision. Every lane has its own actor assignments, sensors, drive targets and IK trajectory. Shared phase timing takes the longest required path. The same physical holding and support checks apply to faster and slower lanes.
- The survey-to-dwell run maintains continuous GPU PGS at 480 Hz, control at 120 Hz, observations at 30 Hz, 32 partitions and at least 192 position iterations. The controller uses an 8 mm grasp, the I2 centered force feedback, a programmed 36 mm extraction and a 240-step airborne hold. There is no mid-episode reset, attachment or pose write. Failure stops the batch with a trace. Keep unfinished peers in the attempt ledger.
- `rig.py` resolves all bodies and contact filters by full path. It records all 50 startup solves, checks the 199 initial slots and the 49 available floor-load observations, and compares the double-precision GPU projection with the scalar CPU implementation. `feet.py` evaluates all 576 authored foot vertices against the corresponding moving rack. It only reads the live transforms.
- `guides.py` intersects the round target profile and its 32-sided GPU collision prism with the local rack opening. It preserves each lane’s actual bounds, clipped rims and edge crossings, including negative signed margins.
- `evidence.py` applies the I2 judge to every physical tick, including occupied cells, non-finger contacts, force on the actual pad hulls, shaft and guide margins, grip motion, support before release and post-release withdrawal. Zero-force proximity points and nonzero divider loads are counted separately. Each of the 20 final samples validates every vial and upward reaction as well as source vacancy and target identity. `verify.py` rereads the logs as a stream, reconstructs opposed loads and drift, checks the clock, and independently recovers source and destination from measured world coordinates. `compare.py` identifies contact point reordering, order-dependent reductions and any floor crossing disagreement.
- The 140 runs are development evidence for this simulator, starting inventory and controller. They do not cover every interior pair, visual recognition, perception error, repeated randomized seeds or a physical robot.

## Two-device development check

First preflight the two lists, then freeze a candidate under a new name. The freeze records the shared dependencies, both sets of inputs, the copied source and creation time. Use the system Python with its installed psutil for the process launcher. This keeps the offline USD library paths out of the Kit workers. The launch stops the partner simulation on a failure. Save both attempts. Do not rerun a successful candidate to choose a more favorable sample.

```bash
"$v/offline.sh" preflight "$out/orders/worker0.csv"
"$v/offline.sh" preflight "$out/orders/worker1.csv"
"$v/offline.sh" freeze replay_candidate
candidate="$out/candidates/replay_candidate"
python3 "$v/dual.py" "$candidate" replay_worker0 replay_worker1 --gpus 0 5
for name in replay_worker0 replay_worker1; do
    f="$out/$name"
    "$v/offline.sh" verify "$f" > "$f/verification.json"
    "$v/offline.sh" timing "$f" > "$f/rate.json"
    "$v/offline.sh" review "$f" > "$f/readback.json"
    "$v/offline.sh" stand "$f" > "$f/stand_cad.json"
done
"$v/offline.sh" results "$candidate" "$out/replay_worker0" "$out/replay_worker1" \
  --output "$out/replay_summary"
```

The join checks both source snapshots, pre-launch timestamps, dependencies, actual GPU IDs, concurrency, 140 unique assignments and the motion/stand record counts. Only the two chosen workers contribute to `transfers.csv`. Its MuJoCo columns use the original matched CSV, with deltas computed as Isaac minus MuJoCo. An attempt ledger covers all numbered trial folders. Include failed launches and intentionally incomplete probes separately. Use `offline.sh timing --concurrent` for the two-worker elapsed time. Do not add the rates of overlapping jobs with unequal horizons.

## Fixed-work comparison

Use `rate128.csv` on one device. Then use `rate64.csv` and `rate128_part2.csv` concurrently on separate devices with the same executable snapshot. All three use `isaac_stock_center/v1/visual.usda` and start from the survey. After successful full verification of all three runs, compare the measured endpoints and wall time as follows. Substitute the actual trial folders. The timing includes process startup, launch skew and shutdown. Each row of the controls is outside the 140 development orders.

```bash
"$v/offline.sh" timing --concurrent --baseline "$out/one_128" \
  "$out/two_first64" "$out/two_second64"
```

With all numbered trials available in the same tree, use `"$v/offline.sh" ledger "$out" "$out/new_tables"` to rebuild the attempt, address, phase and throughput tables in a fresh directory. For an archival replay, the supplied frozen code and order inputs belong at their original project-relative paths.

To package executable code, materialized assets, generated scenes and order lists in a new archive, use `"$v/offline.sh" bundle "$out/replay-source.tar.gz"`. Extract into a new directory and check `sha256sum --check FILES.sha256` from the extracted root. Runtime binaries, the large recorded traces and launch-specific source copies are separate.
