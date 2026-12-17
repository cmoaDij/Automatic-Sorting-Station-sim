# Replaying the I3 workstation

## Package layout

Use a fresh directory. The full source archive ends in **-source.tar.gz**. It includes the original frozen release, the v2_1 material generator, the [v2_2 worker placement scripts](../../isaac_stock_center/v2_2/README.md), the [v2_3 collision stack patch](../../isaac_stock_center/v2_3/README.md), the analysis and input generators, all launch snapshots, the commands and the original scene dependencies. The smaller historical archive without that suffix is the pre-evaluation release used in 027–029. Keep it unchanged. SHA256SUMS covers both plus the review and evidence files. With a subset of the downloads, use the corresponding lines of SHA256SUMS.

For offline evaluation of the recorded traces, also extract the evidence archive **inside** the unpacked project root. It places the results under outputs/isaac_stock_center_v2. Shared files are byte-identical. The compact review ZIP contains the interactive HTML, CSVs, figures, video edits, reports and selected readbacks. Unpack that ZIP in a separate folder, start at README.md or open outputs/isaac_stock_center_v2/I3_REVIEW.html directly.

```bash
sha256sum --check SHA256SUMS
mkdir replay
tar -xzf isaac-stock-center-v2-source.tar.gz -C replay
cd replay/isaac-stock-center-v2
sha256sum --check --quiet FILES.sha256
tar --zstd -xf ../../isaac-stock-center-v2-evidence.tar.zst
v=isaac_stock_center/v2
out=outputs/isaac_stock_center_v2
sha256sum --check --quiet "$out/EVIDENCE.sha256"
sha256sum --check --quiet "$out/intake/inputs.sha256"
sha256sum --check --quiet "$out/intake/v1.sha256"
python3 "$out/intake/check_sources.py"
sha256sum --check --quiet "$out/intake/material_v1/inputs.sha256"
sha256sum --check --quiet "$out/intake/stack_v1/inputs.sha256"
```

The source comes from the named branch at the revision in BASE_REVISION, including the untracked prior v1 handoff and the local I3 implementation. The [v2 instructions](../../isaac_stock_center/v2/README.md) describe the installed interpreter layout, CLI options, the chosen scene, and the boundaries of the privileged controller. The code never downloads an environment. On the original host the external runtime root is set as follows.

```bash
export STATION_RUNTIME_ROOT=/data/HHQ/Real2Sim2Real/Automatic-Sorting-Station-sim
export PYTHONDONTWRITEBYTECODE=1
```

## What the launch files mean

Each numbered directory has its original command, source and asset digests, versions, mode, process timing, run log and physics output. Use the command's arguments with a fresh folder name and the version snapshot in that launch's code directory. Keep the original files in place. For trials 001 through 014, the historical code manifests refer to the original paths at launch. The reader above verifies those hashes against the copies under each launch. A recorded absolute path to the short-lived release unpack directory is historical. Use the new project root when replaying.

GPU indices refer to physical cards on this host. Check availability before starting. The simulator sees one CUDA device mapped to zero and Kit is restricted to a single rendering GPU. The chosen CPU lists are physical cores 0–47 for GPU 0 and 48–95 for GPU 5. Use the local NUMA topology if the machine differs. Stay within the repository limit of two GPUs across concurrent jobs.

### Short and visual controls

The published release was first checked from the extracted source. To reproduce, run the short lift before the two single-station RTX examples. The second complete command intentionally exits with status 1 after closure. Its traces must show no lift and zero pad loads. Video is independent of the performance and development denominators.

```bash
STATION_GPU=5 "$v/trial.sh" short repeat_lift --seed 0 \
  --scene "$out/scenes/BG7_AG7.usda" --source B/G7 --destination A/G7 \
  --start grasp --until liftoff
"$v/offline.sh" audit "$out/repeat_lift"
STATION_GPU=5 "$v/trial.sh" acceptance repeat_corner --seed 0 \
  --scene "$out/scenes/BJ9_AB2.usda" --source B/J9 --destination A/B2 --until place --video
STATION_GPU=5 "$v/trial.sh" acceptance repeat_open --seed 0 \
  --scene "$out/scenes/BJ9_AB2.usda" --source B/J9 --destination A/B2 --until place --video --control no-close
```

The recorded trial folders are [027](027_bundle_lift), [028](028_bundle_BJ9_AB2) and [029](029_bundle_open). With the evidence unpacked, use `python3 "$v/film.py" "$out/028_bundle_BJ9_AB2" "$out/new_edit.mp4"` for a new synchronized edit. Rendered MP4s have a labeled 75-frame result card. Raw camera streams end at the last recorded camera sample.

### Performance controls

The selected throughput snapshot is under intake/cpu_source. For a fresh timing trial supply that folder through STATION_VERSION. Keep the complete physics horizon and the first vacancy fixed. For example, after validating smaller sizes, run the following single-device experiment. Its order list is disjoint from the official assignment.

```bash
STATION_GPU=0 STATION_VERSION="$out/intake/cpu_source" \
  "$v/trial.sh" acceptance repeat128 --scene isaac_stock_center/v1/visual.usda \
  --orders "$out/orders/rate128.csv" --seed 0 --until place
f="$out/repeat128"
"$v/offline.sh" verify "$f" > "$f/verification.json"
"$v/offline.sh" timing "$f"
```

To repeat the timing split use the engineering manifest in [paired128](intake/paired128) with fresh output names. It launches two disjoint 64-lane workers, each with an exact copy of 026's executable. The command below needs two available devices. Run only after the full single-device control, as a separate measurement.

```bash
python3 "$v/dual.py" "$out/intake/paired128" repeat_half0 repeat_half1 --gpus 0 5
for f in "$out/repeat_half0" "$out/repeat_half1"; do
    "$v/offline.sh" verify "$f" > "$f/verification.json"
done
"$v/offline.sh" timing --concurrent --baseline "$out/repeat128" "$out/repeat_half0" "$out/repeat_half1"
```

## Inspect the frozen assignment without running the simulator

The 140 member list comes from the directed pairs in [the original reference](../../isaac_stock_center/reference/transfers.csv). The [frozen manifest](candidates/stock_i3_01/manifest.sha256) includes the delivered code, order files and scene dependencies. With the evidence unpacked, use these checks from the extracted root. The two expensive checks read all motion rows and do not require GPU access. Write any regenerated records to new paths.

```bash
candidate="$out/candidates/stock_i3_01"
sha256sum --check --quiet "$candidate/manifest.sha256"
mkdir "$out/replay"
for name in 033_I3_worker0 034_I3_worker1; do
    f="$out/$name"
    "$v/offline.sh" verify "$f" > "$out/replay/$name.verification.json"
    cmp "$out/replay/$name.verification.json" "$f/verification.json"
    "$v/offline.sh" stand "$f" > "$out/replay/$name.geometry.json"
    cmp "$out/replay/$name.geometry.json" "$f/stand_cad.json"
done
python3 "$out/analysis/monitor/clocks.py" > "$out/replay/process_clock.json"
cmp "$out/process_clock.json" "$out/replay/process_clock.json"
python3 "$out/analysis/monitor/report.py" timing > "$out/replay/i3_timing.json"
cmp "$out/i3_timing.json" "$out/replay/i3_timing.json"
python3 "$out/analysis/monitor/report.py" results --output "$out/replay"
for name in transfers.csv breakdown.csv i3.json; do
    cmp "$out/$name" "$out/replay/$name"
done
python3 "$out/analysis/monitor/report.py" ledger --output "$out/replay"
python3 "$out/analysis/speedups.py" --output "$out/replay"
for name in attempts attempted_orders performance phases speedups timing_orders timing_unique; do
    cmp "$out/$name.csv" "$out/replay/$name.csv"
done
python3 "$out/analysis/preopen.py" > "$out/replay/preopen.json"
cmp "$out/analysis/preopen.json" "$out/replay/preopen.json"
python3 "$out/analysis/physics_check.py" > "$out/replay/physics_check.json"
cmp "$out/analysis/physics_check.json" "$out/replay/physics_check.json"
```

The [monitor note](analysis/monitor/README.md) explains why this particular recording needs the separate clock reader. It forwards the measured UTC intervals, actual guard wait statuses and unfilled GPU streams to the original v2 offline commands in a temporary directory. The original timing files stay empty. The results command checks the audits against the frozen shards. Keep the archived runs unmodified. The release README describes making fresh derivatives on another host. Match the installed packages for a byte-for-byte replay of offline computations. Across live batches the PhysX contact ordering can vary.

## Larger stations and sharing one GPU

The standard material layout hit the PhysX material count limit in 035. Its unmodified scene and aborted start are included for provenance. Use the [verified composition](intake/material_v1/visual.usda) with the same throughput executable for a new 160-lane test. The [v2_1 instructions](../../isaac_stock_center/v2_1/README.md) cover offline generation and the single-station and matched 16-station checks. Neither the capacity study nor the following scheduling experiment changes the official two-worker deployment.

For a single process with 192 stations, follow the [v2_3 procedure](../../isaac_stock_center/v2_3/README.md) after the 160-station check. It derives the larger collision workspace from the original measured source. Trial 047 was stopped because contacts were lost at the default size. The paired 96-station workers use the original executable on the original scene.

```bash
STATION_GPU=0 STATION_VERSION="$out/intake/cpu_source" \
  "$v/trial.sh" acceptance repeat160 --scene "$out/intake/material_v1/visual.usda" \
  --orders "$out/orders/rate160.csv" --seed 0 --until place
```

The two-context comparison uses the same two sets of 64 orders as the two-GPU experiment. Start with the two independent short checks. After inspecting the results, use the same CPU allocation for the full control. A fresh pair of output names is required for each launch. Outer console logs can go to regular files. The v2 trial shell creates the original clock and telemetry records.

```bash
setsid --fork --wait python3 "$out/intake/placement/launch.py" short 5 repeat_G7 repeat_J5
"$v/offline.sh" audit "$out/repeat_G7"
"$v/offline.sh" audit "$out/repeat_J5"
setsid --fork --wait python3 "$out/intake/placement/launch.py" acceptance 5 repeat_part0 repeat_part1
for f in "$out/repeat_part0" "$out/repeat_part1"; do
    "$v/offline.sh" verify "$f" > "$f/verification.json"
done
"$v/offline.sh" timing --concurrent "$out/repeat_part0" "$out/repeat_part1"
```

The [larger scheduling trials](intake/placement_v2/README.md) each use one pair of processes per physical GPU. Every worker has its own order file, simulated inventory and CAD readback. The allocator includes a machine-readable receipt next to each set of inputs. Each pair on a device shares the device memory readings. The [two control comparisons](intake/placement/README.md) hold the 64-lane partitions fixed across hardware layouts. To check the original transfers offline, run the following on the extracted source and evidence.

```bash
"$v/offline.sh" compare "$out/031_control128_0" "$out/042_shared_128_0" > "$out/replay/m0.json"
"$v/offline.sh" compare "$out/032_control128_1" "$out/043_shared_128_1" > "$out/replay/m1.json"
cmp "$out/replay/m0.json" "$out/intake/placement/match_0.json"
cmp "$out/replay/m1.json" "$out/intake/placement/match_1.json"
"$v/offline.sh" timing --concurrent "$out"/04[23]_* > "$out/replay/shared_card.json"
cmp "$out/replay/shared_card.json" "$out/shared_card.json"
```

## Rechecking the four-worker measurement

The [v2_2 examples](../../isaac_stock_center/v2_2/README.md) cover the small probes and a new large run. For an entirely offline check of the archived 416 assignments, use the following commands in the same extracted tree. They read four complete streams of 520,000 motion records each and check the measured physical endpoints and arm-to-stand distances. The timing reader checks the native logs, device UUIDs and process exit records. The speed comparison above also intersects all four motion clocks.

```bash
sha256sum --check --quiet "$out/intake/placement_v2/2gpu_104/inputs.sha256"
for f in "$out"/06[1-4]_*; do
    name=$(basename "$f")
    "$v/offline.sh" verify "$f" > "$out/replay/$name.verification.json"
    cmp "$out/replay/$name.verification.json" "$f/verification.json"
    "$v/offline.sh" stand "$f" > "$out/replay/$name.geometry.json"
    cmp "$out/replay/$name.geometry.json" "$f/stand_cad.json"
done
"$v/offline.sh" timing --concurrent "$out"/06[1-4]_* > "$out/replay/peak_dual.json"
cmp "$out/replay/peak_dual.json" "$out/peak_dual.json"
```

### Inspecting parallel commands

The following spot check reads a common physics step in transit. It takes the first six arm coordinates and excludes the gripper. It also counts distinct XYZ positions without using orientations, order names or lane IDs. The full endpoint and support checks above remain the basis of the results.

```bash
python3 - "$out" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
for group in ("03[34]_*", "06[1-4]_*"):
    rows = []
    for run in sorted(root.glob(group)):
        with (run / "data/ticks.jsonl").open("rb") as stream:
            for line in stream:
                if line.startswith(b'{"step":2581,'):
                    break
                if line.startswith(b'{"step":2580,'):
                    rows.append(json.loads(line))
    print(group, len(rows), {r["phase"] for r in rows})
    for field, size in (("command", 6), ("q", 6), ("xyz_xyzw", 3)):
        print(field, len({tuple(r[field][:size]) for r in rows}))
    print("Minimum pad N", min(min(r["pad_N"]) for r in rows))
    print("Supported on floor", sum(any(r["foot_N"]) for r in rows))
    print("Peak divider N", max(r["divider_N"] for r in rows))
PY
```

Both sets were in travel. There were 140 distinct commands, 140 measured joint vectors and 140 vial positions in the I3 traces. The four-worker run gave 416 of each. At that step the two minimum pad loads were 0.152321 and 0.150726 N. No target carried a floor reaction or a divider force. Equal physics steps synchronize the path comparison. The measured intersection of motion intervals establishes wall-clock concurrency.

## Rebuilding the review figures

The performance figures read the regenerated tables and use the installed offline Matplotlib. The static address map reads only the I3 table. Use a new output folder for every regeneration. See [the visual review instructions](analysis/README.md) for the motion display and video.

```bash
binaries=("$STATION_RUNTIME_ROOT"/real2sim/.tools/python/cpython-3.12.*/bin/python3.12)
PYTHONPATH="$STATION_RUNTIME_ROOT/.venv/lib/python3.12/site-packages:$v" \
    "${binaries[0]}" "$out/analysis/figures.py" "$out/replay"
PYTHONPATH="$STATION_RUNTIME_ROOT/.venv/lib/python3.12/site-packages:$v" \
    "${binaries[0]}" -c 'from pathlib import Path
import sys
from charts import addresses
addresses(Path(sys.argv[1]))' "$out/replay"
```
