# I3 independent workers on shared GPUs

This release promotes the scheduling scripts used for the large throughput runs. The allocator, launcher and console recorder match the [launch snapshots](../../outputs/isaac_stock_center_v2/intake/placement_v2) byte for byte. The source archive also carries the fixed timing executable in `outputs/isaac_stock_center_v2/intake/cpu_source`, its digest and all measured input partitions. The simulator, controller and strict evaluator are unchanged. This version changes only the process layout. Use [v2](../v2/README.md) to run a custom address list or to inspect the frozen I3 result. [v2_1](../v2_1/README.md) is the separate material registration experiment for very large single processes.

Run from the root of the extracted source, with the existing Isaac Sim 5.1.0 runtime as described in [REPRODUCE.md](../../outputs/isaac_stock_center_v2/REPRODUCE.md). On the measured host physical GPUs 0 and 5 are on separate NUMA nodes. Each worker gets a single visible device, 24 node-local physical cores and an independent scene with the original materials. A worker uses a separate task for every lane and a separate body for every vial. The processes have no cross-worker simulation state. Allow for all other work on the selected GPUs and stay within two physical devices in total.

## One device

Reproduce the short co-residency probes before a full run. Check the actual GPU index, actor counts, support and phase cutoff. The 96 + 96 example below follows the successful 64 + 64 comparison. Only run a larger size after the smaller full control. The command consumes the supplied inputs and will refuse to overwrite an existing numbered trial directory.

```bash
v=isaac_stock_center/v2
shared=isaac_stock_center/v2_2
out=outputs/isaac_stock_center_v2
p="$out/intake/placement_v2"
for f in allocate.py launch.py record.sh; do cmp "$shared/$f" "$p/$f"; done
python3 "$out/intake/placement/launch.py" short 5 check_G7 check_J5
"$v/offline.sh" audit "$out/check_G7"
"$v/offline.sh" audit "$out/check_J5"
sha256sum -c --quiet "$p/1gpu_96/inputs.sha256"
python3 "$shared/launch.py" 96 801 5
for run in "$out"/80[12]_shared_192_*; do
    "$v/offline.sh" verify "$run" > "$run/verification.json"
    "$v/offline.sh" review "$run" > "$run/readback.json"
    "$v/offline.sh" stand "$run" > "$run/stand_cad.json"
done
"$v/offline.sh" timing --concurrent "$out"/80[12]_shared_192_*
```

The arguments are stations per process, first unused trial number and the physical device indices. Use three-digit numbers for the recorded trial format. The optional `record.sh` starts one manual command in a separate session with a fresh console log. Its sibling `.exit` appears after the supervisor finishes. Original GNU time records and the device streams are in each trial folder.

## Both devices

After the one-device trial, the [four-worker probe](probe4.sh) checks the same four CPU groups and the four different starting addresses. Each invocation has a 58 s diagnostic budget and stops after 50 startup steps and 60 survey steps. The following commands assume both GPUs are available.

```bash
"$shared/probe4.sh" 811
for run in "$out"/81[1-4]_probe4_*; do
    "$v/offline.sh" audit "$run"
    "$v/offline.sh" review "$run"
done
```

The largest measured input has 416 distinct directed transfers. It uses the following four workers after the short checks. At launch, each selected card had less than 20 MiB in use on this host. With 104 stations per worker, temporary allocations from other workloads can consume much of the remaining memory.

```bash
sha256sum --check --quiet "$p/2gpu_104/inputs.sha256"
for input in "$p"/2gpu_104/rate104_*.csv; do "$v/offline.sh" preflight "$input"; done
python3 "$shared/launch.py" 104 821 0 5
for run in "$out"/82[1-4]_shared_416_*; do
    "$v/offline.sh" verify "$run" > "$run/verification.json"
    "$v/offline.sh" review "$run" > "$run/readback.json"
    "$v/offline.sh" stand "$run" > "$run/stand_cad.json"
done
"$v/offline.sh" timing --concurrent "$out"/82[1-4]_shared_416_*
```

## Inputs and comparison

The [allocation note](../../outputs/isaac_stock_center_v2/intake/placement_v2/README.md) describes the fixed order pool, template anchor and width choices. Allocation creates an input directory once. Use the included CSVs and receipts directly for an existing layout. Measure parallel wall time from the earliest worker start through the latest worker end. Use the maximum sampled device memory across workers on the same physical GPU. The [summary reader](../../outputs/isaac_stock_center_v2/analysis/speedups.py) also verifies an overlap of the actual motion intervals and checks the observed endpoints. These are development timing controls outside the 140-order list.
