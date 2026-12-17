# I3 throughput on RTX 5880 Ada

The frozen two-card assignment completed 140 transfers in **1,410.20 seconds**, or **357.40 transfers/hour**, using 70 distinct orders per card. The 140-order timing includes long corner routes and is reported separately from the fixed 5,000-step engineering workloads. The assignment was frozen before the higher-capacity experiments. No performance optimization was applied retroactively to the official result.

[Process measurements](performance.csv) · [Speed comparisons](speedups.csv) · [Phase costs](phases.csv) · [Per-order timing checks](timing_orders.csv) · [Unique timing orders](timing_unique.csv) · [All starts](attempts.csv)

## Which layout to use

- For the 5,000-step workload, the fastest two-card run placed **two 104-station processes on each GPU**. It completed **416 distinct transfers in 1,862.00 s**, or **804.30 transfers/h**. The motion intervals of all four processes overlapped for 1,743.57 s. The fastest measured one-card launch used the same per-card layout and reached 403.80 transfers/h.
- For a card that may receive other work, prefer **two 100-station processes** if there is adequate free memory. The one-card test delivered 400.66 transfers/h and peaked at 45,239 MiB. In the largest two-card test the driver reported as little as 1,497 MiB free on GPU 0 and 1,614 MiB on GPU 5. A busy host can consume that space.
- For exactly 128 orders, splitting them into two 64-station processes on GPU 0 raised throughput **30.79%** over the single process on that same card. Putting one of those processes on each card raised throughput **66.6%** over the original single process. These measurements control for the transfer list and motion horizon.

![Measured throughput and peak whole-device memory by deployment](media/placement.png)

## Timing basis

All rows use the full station, GPU PGS at 480 Hz and stock fingers in Isaac Sim 5.1.0. The clock covers loading, physics initialization, 50 startup solves, the entire motion, every live check and trace write, 20 terminal inventories and final shutdown. The offline verifier and CAD replay are outside this interval. Each throughput control uses a fresh common survey, 1,250 commands at 120 Hz, 5,000 continuous motion steps and a 30 Hz state observation clock. Filmed runs are kept separate. The v1 reference used a repeated A/F5 → B/F6 order at width 16. The v2 timing controls use distinct orders, with the same first vacancy and comparable distances, outside the 140.

Rate is verified transfers times 3,600 divided by elapsed seconds. Seconds per transfer is the elapsed time divided by the number completed. All tenants of a batch wait for the full run. Single-process timings use GNU time. A multi-process interval starts with the earliest start.utc and ends with the last worker's finish. Rates from simultaneous workers are never added. The fixed-work comparison uses these same outer UTC timestamps for both layouts. Each number describes an actual launch on this host. Driver cache state, scheduling and unrelated workloads can affect it.

The [comparison table](speedups.csv) separates ratios against the historical v1 and new v2 single-station rates from `same_orders_one_process_speedup`. Only the latter column requires an identical set of measured endpoints and the same motion length. An empty cell means there was no such one-process control. In [performance.csv](performance.csv), times and rates describe individual processes, including workers sharing one GPU.

### Device identity

Kit enumerated ten physical adapters and printed CUDA visibility and skipped-device warnings. Its active-device tables identify one selected device per process. The [log check](analysis/physics_check.json) matched all 64 selections to the launch environment, 26 on GPU 0 and 38 on GPU 5, including incomplete launches. The timing reader also matches driver samples to each simulator's runtime GPU UUID. A [live process sample](intake/placement_v2/2gpu_104/process_map.csv) at 12:09:13 UTC during transit shows the two processes on each UUID. Their PIDs agree with the CPU observations for [061](061_shared_416_0/cpu.json), [062](062_shared_416_1/cpu.json), [063](063_shared_416_2/cpu.json) and [064](064_shared_416_3/cpu.json). The same two cards handled the official 140 orders.

## Single GPU, one simulator

The engineering runs through width 160 use the same [executable snapshot](intake/cpu_source.sha256). The 192-station single-process run needs the [additional collision workspace](intake/stack_v1/README.md). The GPU busy percentage is the average of whole-device utilization samples within motion. Process MiB is the largest per-process memory reading at the recorded phase boundaries. Device MiB is the largest two-second driver sample over the whole run. Both are sampled peaks. The rightmost column is the largest fraction used among the five monitored GPU contact buffers. That fraction excludes the collision stack.

| Trial | GPU | Distinct tasks | Wall s | s/task | Tasks/h | GPU busy | Process MiB | Device MiB | Buffer peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [036](036_rate1_hint/rate.json) | 5 | 1 | 440.00 | 440.00 | 8.18 | 94.8% | 1,290 | 1,346 | 8.09% |
| [030](030_rate16_hint/rate.json) | 5 | 16 | 609.17 | 38.07 | 94.55 | 83.4% | 4,008 | 4,064 | 53.42% |
| [023](023_rate32_hint/rate.json) | 5 | 32 | 779.45 | 24.36 | 147.80 | 71.1% | 7,092 | 7,142 | 52.73% |
| [025](025_rate64_hint/rate.json) | 5 | 64 | 1,096.94 | 17.14 | 210.04 | 60.2% | 13,120 | 13,178 | 53.15% |
| [026](026_rate128_hint/rate.json) | 0 | 128 | 1,884.55 | 14.72 | 244.51 | 50.0% | 27,193 | 27,281 | 53.48% |
| [044](044_rate160_material/rate.json) | 0 | 160 | 2,425.39 | 15.16 | 237.49 | 43.7% | 34,591 | 35,084 | 53.58% |
| [050](050_rate192_stack/rate.json) | 0 | 192 | 2,809.79 | 14.63 | 246.00 | 44.8% | 41,821 | 41,937 | 53.59% |

![Single-process rates, memory and time spent in the simulator](media/scaling.png)

The 128-station configuration reached 363.33 aggregate station-steps per second in motion. Its 640,000 movement records and 2,560 complete inventories verified. GPU utilization reports time when kernels were active. The 94.8% single-station result coexisted with a low number of stations per hour. Kernel size, launch count, CPU waiting and simultaneous work all matter.

## What changed and what matched

| Control | Earlier wall s | Later wall s | Independent readback |
|---|---:|---:|---|
| [One station, 014 → 036](intake/optimized1_comparison.json) | 487.97 | 440.00 | 5,000 steps, 20 identical inventories |
| [16 stations, 017 → 016](intake/serial_comparison.json) | 900.58 | 852.83 | 80,000 steps, 320 identical inventories |
| [16 stations, 016 → 030](intake/optimized16_comparison.json) | 852.83 | 609.17 | 80,000 steps, 320 identical inventories |
| [32 stations, 019 → 023](intake/schedule32_comparison.json) | 1,030.92 | 779.45 | 160,000 steps, 640 identical inventories |
| [64 stations, 024 → 025](intake/schedule64_comparison.json) | 1,310.79 | 1,096.94 | 320,000 steps, 1,280 identical inventories |

The [v1 single](../isaac_stock_center_v1/GPU_PERFORMANCE.md) took 502.44 s and v1 repeated 16 took 884.04 s. The first I3 single matched the [v1 motion](intake/v1_rate1.json). The later one-station control was 12.4% shorter than v1. At 16 stations the measured v2 rate was 1.45× that of the v1 repeated-order batch. The v2 controls used full precision in the recorded JSON. The GPU projection evaluates all 576 vertices of each vial foot in double precision. The [batched guide calculation](intake/guide_study.md) preserves both the circular and polygonal collision checks. None of the comparisons changed a crossing decision. For reductions sensitive to point ordering, the reader reconstructed each returned order and required the same compensated sum and grip decision. A 64-lane pair differed by 1.39 × 10⁻¹⁷ N in one sum.

The [CPU and GPU profile](intake/scheduler.md) found 179,944 driver launches across eight instrumented solver calls. Runnable CPU threads also spent time at low frequency under schedutil. The selected process-local utilization hint raised the sampled median main-thread frequency from 1.10 to 2.60 GHz on the same 32-station GPU. The time in world.step fell from 808.63 to 664.36 s. The 64-station comparison used different physical cards. No system governor, GPU clock, solver iteration count or contact model was changed. At 128 stations the solver still occupied 1,534.15 of 1,761.48 motion seconds. Changing batch width can change contact ordering and resulting trajectories. [Clamp inspection](intake/scaling.md) found the first differing target pose at step 703 across widths 64 and 128. Every size was independently verified.

## Same 128 orders across GPUs

The [one-card baseline](026_rate128_hint/rate.json) and [two-card pair](strong_scaling.json) contained the same 128 observed source and destination pairs. Code, seed, base scene, phase lengths and solved horizon matched. On GPUs 0 and 5, the two independent 64-station processes finished in 1,131.35 and 1,112.78 s with 0.0032 s launch skew. Combined time was 1,131.36 s, equal to 407.30 transfers/h or **1.666×** the one-card rate for that exact workload. Whole-device peak memory was 13,221 and 13,178 MiB. [Matched-work protocol](intake/strong_scaling.md).

With [both 64-station processes on GPU 5](shared_card.json) the same 128 orders took 1,437.835 s, or **320.48 transfers/h**. This raised throughput by **31.07%** and saved 446.72 s versus the one-process baseline on GPU 0. Whole-device usage reached 26,670 MiB and motion utilization averaged 95.43%. Separate CUDA contexts made progress while the other simulator did host work. Both contexts also competed for the same GPU. Each 64-order worker took longer than it did with its own device. The [matched trajectory analysis](intake/placement/README.md) compares all 640,000 motion rows and 2,560 inventories across the two arrangements of the 64-lane partitions. All trials retained the same strict judge.

The [same-card control](shared128_gpu0.json) then put both 64-lane workers on GPU 0. With the **same card, executable, input scene, 128 endpoint pairs and 5,000-step schedule** as 026, the split took **1,440.94 s** and achieved **319.79 transfers/h**. The elapsed saving was 443.62 s or 23.54%, and throughput rose **30.79%**. The two CPU sets together cover the original 48 physical cores. Memory peaked at 26,400 MiB. These results describe this machine and the ambient load during these launches.

## Material registration and larger batches

The first 160-station trial 035 hit the PhysX 64K material limit before warmup. It supplied 66,720 material definitions. All 160 attempted orders are retained with zero completions. The [separate v2_1 layer](intake/material_v1/README.md) reuses duplicate physical definitions inside each station. All 29,770 collider paths retained their effective material values. The two short probes matched. The full [16-station paired comparison](intake/material_v1/batch16_check.json) preserved all poses and forces after ordering contact points, and all 320 terminal inventories matched. This layer addresses capacity. Its 16-station trial took 630.06 s. The process sampled 4,017 MiB and the whole device reached 5,071 MiB while another workload transiently created GPU contexts.

With the derivative composition, [044](044_rate160_material/verification.json) finished all 160 original assignments. A single simulator spent 2,012.76 of its 2,290.71 motion seconds stepping the world. Aggregate motion throughput fell from 363.33 station-steps/s at 128 to 349.24 at 160. Whole-process throughput fell by 2.87% on the same physical GPU. The motion utilization mean was 43.65% across 1,144 samples. More available VRAM alone could not remove the idle intervals between CUDA work. The two process placements retain the original layer when the per-context material count permits it.

At 192 stations the [first warmup](047_rate192_material/run.log) dropped contacts because the narrow-phase stack exceeded 67,108,864 bytes. The process was stopped during initialization. All 192 orders are recorded as uncompleted. The [v2_3 patch](../../isaac_stock_center/v2_3/stack.patch) allocates 134,217,728 bytes before reset. It changes only temporary memory and records its readback. A single lift and a 16-station survey preserved all 1,168 motion states and force sets. At width 192 the original and revised trials used byte-identical order, scene manifest and IK files. The 96 + 96 layout uses the original per-context stack and material declarations, with the same set of 192 orders.

[050](050_rate192_stack/verification.json) completed the 192-order list after the capacity change. A single 192-station simulation consumed 14,656 MiB more device memory than 128 stations and delivered only 0.61% more transfers per hour. The 192-station motion interval was 87.37% world.step. The [two 96-station workers](shared192.json) took 1,756.99 s in total, a **1.599×** throughput factor for those same 192 orders. Both setups used a single physical card. These runs also differ in device index, material registration and per-context scratch allocation. The 128-order layout comparison controls for those differences.

## Sharing each GPU

Two processes on the same card can overlap device work with host activity. Each process has its own active station inventory and contact buffers. The [allocation and memory notes](intake/placement_v2/README.md) give the order sets, CPU groups and short checks. The table gives actual full elapsed times. The two motion utilization figures for a shared device are observations of the same GPU during slightly different intervals.

| GPU | Workers × stations per card | Completed | Combined s | Transfers/h | Device peak MiB | Busy over motion |
|---|---:|---:|---:|---:|---:|---:|
| 0 | [2 × 64](shared128_gpu0.json) | 128 | 1,440.94 | 319.79 | 26,400 | 94.77%, 94.84% |
| 5 | [2 × 64](shared_card.json) | 128 | 1,437.83 | 320.48 | 26,670 | 95.43%, 95.43% |
| 5 | [2 × 96](shared192.json) | 192 | 1,756.99 | 393.40 | 43,759 | 90.40%, 90.25% |
| 5 | [2 × 100](shared200.json) | 200 | 1,797.03 | 400.66 | 45,239 | 90.36%, 90.32% |
| 5 | [2 × 104](shared208.json) | 208 | 1,854.37 | 403.80 | 46,561 | 90.11%, 90.30% |

**104 stations per worker** gave the highest observed one-card throughput, using 94.75% of the card's 49,140 MiB total. Reserve that layout for an idle card. **100 per worker** was within 0.8% in one measurement and used 1,322 MiB less at the sampled peak. A single measurement cannot establish a repeatable ranking across hosts. No buffer was reduced to fit additional environments.

Use the driver's free memory field when selecting a card. The [two-device clamp sample](intake/placement_v2/2gpu_104/driver_memory.csv) reported 632 MiB reserved per card. At 46,630 MiB used on GPU 0 and 46,561 MiB on GPU 5, the driver reported **1,880 and 1,949 MiB free**. Subtracting usage alone from the device total overstates free memory by about 630 MiB. The [supplementary stream](intake/placement_v2/2gpu_104/free_memory.csv) starts during closure. Earlier trials measured total and used memory. A local projection at 108 per worker gives 47,883 MiB used and only about 625 MiB free after the reserve, below the transient size of unrelated processes seen during this study.

## Four simultaneous workers

The [combined interval](peak_dual.json) began at 11:57:16.779 UTC and ended at 12:28:18.782 UTC. All four launches began within 3.413 ms. The interval averaged **4.476 seconds of wall time per transfer** over the batch. Each simulation still ran a full 5,000-step transfer in each lane. All 416 assignments were different. There were 208 transfers in each direction. All 128 interior rack addresses appeared as both sources and destinations.

| Card | Trials | Motion records per process | Wall s per process | Motion GPU busy | Peak device MiB | Min observed free MiB |
|---|---|---:|---:|---:|---:|---:|
| 0 | [061](061_shared_416_0/rate.json), [062](062_shared_416_1/rate.json) | 520,000 | 1,861.79 / 1,853.98 | 89.03% / 89.21% | 47,013 | 1,497 |
| 5 | [063](063_shared_416_2/rate.json), [064](064_shared_416_3/rate.json) | 520,000 | 1,861.99 / 1,851.63 | 90.63% / 90.58% | 46,896 | 1,614 |

The two 104-station workers on each card used 18,815 MiB per process on GPU 0 and 18,806 MiB on GPU 5 at startup. Their phase samples reached 23,241 and 23,232 MiB per process respectively. Whole-device peaks occurred late in the final dwell, rising 383 and 335 MiB above the earlier clamp observations. Both regular telemetry and the additional driver query show these peaks. The driver samples measure the whole device and do not identify the owner of each transient allocation.

The four workers spent 81.10–82.33% of their motion times inside world.step. The highest of the five monitored buffer fractions was 53.87%. All 2,080,000 motion rows and 8,320 terminal inventories passed the independent trace checks. The maximum final XY error was 13.874 µm. Minimum immersed margin was 72.806 µm. All 990,518 non-floor rack proximity steps had zero divider force. See [the allocation and physical checks](intake/placement_v2/README.md).

The rate was **1.992×** the measured 208-order one-card rate while doubling the number of stations. This is a capacity comparison. The sets differ, with 240 additional directed pairs in the larger run. Use the 128-order comparison for speedup on fixed work.

Relative to the distinct 16-station control at 94.55 transfers/h, one card with 208 stations delivered **4.27×** the throughput. The two-card 416-station layout delivered **8.51×**. Against the previous v1 batch of 16 copies of the same order, these rate ratios were 6.20× and 12.34×. The [per-pair index](timing_unique.csv) groups 2,170 timing transfers into 448 unique adjacent directed pairs. Those 448 cover the horizontal and vertical one-cell changes in address across the two racks. None belongs to the frozen development set.

## Official 140 orders

Both processes ran 1,426 command intervals and 5,704 motion steps per station including the longer diagonals. Worker 0 used 14,111 MiB at its highest application reading and the whole card reached 14,203 MiB. The corresponding figures for worker 1 were 14,102 and 14,160 MiB. The motion sample averages were 57.47% and 54.59% busy. Both reported a 53.87% peak contact buffer fraction. [Measured intervals](i3_timing.json) include the slower worker's teardown. This longer workload averaged 10.073 seconds per completed transfer.

The [separate exit and polling records](analysis/monitor/README.md) document an outer launcher TERM. The original GNU timeout commands exited 0. No observations were interpolated across the 28.57 s device-poll intervals on both GPUs or the later 16.44 s gap on GPU 0. Host peak values are observed VmHWM samples for these workers. The application logs and all physics checks remained continuous.

All GPU results are for simulation on [this host](intake/machine.txt), using the existing Python 3.11.13, PyTorch 2.7.0+cu128 and driver 580.196.07 with 49,140 MiB per card. Maximum simultaneous physical cards for this project was two. CPU-only work covered USD composition, IK preflight, log checks, CAD clearance replay, postprocessing and archive verification. No real hardware test or PPO run was performed.
