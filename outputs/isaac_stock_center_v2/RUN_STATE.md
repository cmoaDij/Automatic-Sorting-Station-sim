# I3 stock-center development result

**140 of 140 distinct directed transfers passed in Isaac Sim 5.1.0.** The two frozen partitions completed on the first submission. Full motion, contact, inventory and CAD checks finished on 15 December 2026. Each of the 140 trials moved one vial between racks from the common survey through release and withdrawal. The result is for the privileged mechanical controller with seed 0. It establishes development coverage for the prescribed list. Other interior pairs, perception, deployment and the physical robot remain separate questions.

[Interactive review](I3_REVIEW.html) · [Per-order results](transfers.csv) · [Pass counts](breakdown.csv) · [Frozen run summary](i3.json) · [Measured motion](media/i3_motion.mp4) · [GPU performance](GPU_PERFORMANCE.md) · [Reproduction](REPRODUCE.md)

| Orders | A to B | B to A | Failures at any phase |
|---|---:|---:|---:|
| Matching addresses, rows B C D E F G H J and columns 2–9 | 64 / 64 | 64 / 64 | 0 |
| Six different-address routes and their reverses | 6 / 6 | 6 / 6 | 0 |
| Total | 70 / 70 | 70 / 70 | 0 |

The frozen two-worker run took **1,410.20 s** for 140 transfers, including the long diagonals. The [separate four-worker timing run](peak_dual.json) completed **416 different transfers in 1,862.00 s**, or **804.30 transfers/h** on two RTX 5880 Ada cards. Its adjacent-address routes used a shorter schedule. Both results include startup and shutdown.

![Final position errors at the prescribed addresses](media/addresses.png)

## What was run

- The worktree is on codex/isaac-stock-center-v1 at 7ef41146b4aec58ce078ede592e5658209ee2d4d with its prior v1 handoff. I3 lives in [v2](../../isaac_stock_center/v2). [The contract](intake/contract.md) and [the input manifest](intake/inputs.sha256) predate the experiments.
- [Reverse, edge and corner checks](intake/first_checks.md) preceded the heterogeneous pilot. These included B/F6 → A/F5, B/G7 → A/G7, B/J5 → A/J5 and the inner diagonals A/B2 ⇄ B/J9. A two-lane isolation test closed one pair of fingers and left the other pair open. A [four-station pilot](012_pilot4/verification.json) then completed all four distinct transfers. None contributes to the official denominator.
- The short B/G7 lift from the extracted source took 34.68 s. [Four simultaneous survey probes](intake/placement_v2/README.md) later took 22.84–25.78 s per process. Each short check used an independent initial inventory and a 58 s guard with two seconds for termination. The development assignment and engineering measurements used complete survey-to-withdrawal motions and the final dwell.
- [stock_i3_01](candidates/stock_i3_01/candidate.json) was frozen at 08:57:05 UTC before the two starts at 09:15:07 UTC. Its [manifest](candidates/stock_i3_01/manifest.sha256) covers 913 files. The [assignment](intake/assignment.md) contains 70 orders per card with disjoint membership, both directions and equal numbers of long paths. Both copies of the executable matched the freeze. The offline join checked all 140 ordered pairs against the [reference](../../isaac_stock_center/reference/transfers.csv).
- The recorded motion intervals on the two GPUs overlapped by **1,298.525 s**. The [timing reader](analysis/speedups.py) checks actual motion timestamps in addition to the process intervals. Each lane's source was identified from its settled pose and its destination from its placed pose. All 140 measured pairs matched the requested pairs.
- A [step 2580 spot check](REPRODUCE.md) during travel found 140 distinct six-axis arm commands, 140 measured joint vectors and 140 target XYZ positions. Excluding both the finger commands and trial identifiers still distinguishes every arm trajectory at this step.
- Each station retained the registered hardware, both 10 × 10 racks, both articulated lids, the working and parked arms, the original stock fingers and 199 separate dynamic vials including all 72 outer occupants. The v1 GPU collider conversion, contacts and judging rules were retained. Each lane had its own pre-solve vacancy, actor identity map, IK, measurements and efforts. Environment IDs isolated co-located stations. The initial contact warnings were traced to the [inactive template vacancies](intake/vacancy_lookup.json). All active bodies were observed.
- GPU PGS ran at 480 Hz with 32 partitions and minimum 192 position iterations. Each lane had 50 startup solves, 1,426 commands at 120 Hz and 5,704 continuous motion steps. The 30 Hz observation clock is independent of the terminal inventory clock. The longest transit determined the shared schedule. No intervening reset, pose write, attachment, reward, training or action playback was used.
- [Recorded physics settings](analysis/physics_check.json) match the [v1 16-station profile](../isaac_stock_center_v1/030_parallel16/data/runtime.json), including shaft conversion and handling hull tiling. The [native log](033_I3_worker0/run.log) records that CCD is disabled in this GPU pipeline, as in v1. Collision evidence is sampled at all 480 Hz solves. Continuous-time clearance between solves was not measured.

## Physical evidence

[GPU 0 audit](033_I3_worker0/verification.json) · [GPU 5 audit](034_I3_worker1/verification.json) · [Stand distances on GPU 0 trajectories](033_I3_worker0/stand_cad.json) · [Stand distances on GPU 5 trajectories](034_I3_worker1/stand_cad.json)

All 27,860 live vials had positive support at every available startup load read from solve 2 through 50. The independent verifier reread 798,560 motion records. Each transfer sustained bilateral pad load over 4,144 monitored steps, including 240 steps of airborne hold. The target had upward support throughout the 60 pre-open steps. There were no off-pad loads during loaded motion and no post-withdrawal touches. All 2,800 terminal inventories confirmed the intended target in its destination, an empty source and 199 positive reactions. This covers 557,200 final vial checks.

| Quantity over 140 transfers | Observed value | Order at the limiting value |
|---|---:|---|
| Lift at extraction | 36.00049–36.00305 mm | Minimum A/E4 → B/E4 |
| Lowest monitored pad normal | 0.145214 N | B/H4 → A/H4 |
| Lowest floor reaction in the [60-step support phase](analysis/preopen.json) | 0.037531 N | A/J5 → B/J5 |
| Lowest floor reaction at the final closed step | 0.048523 N | A/E8 → B/E8 |
| Maximum grip drift | 0.089856 mm | A/E4 → B/E4 |
| Maximum neighbor displacement | 0.013191 mm | B/C2 → A/C2 |
| Minimum target foot clearance | 11.916 µm | A/E4 → B/E4 |
| Minimum neighbor foot clearance | 6.600 µm | B/J9 → A/J9 |
| Minimum immersed wall margin | 73.445 µm | A/E4 → B/E4 |
| Maximum final XY error | 0.014773 mm | A/B2 → B/B2 |
| Minimum D415 stand separation | 74.541 mm | A/J2 → B/B9 |

PhysX returned non-floor rack proximity points in 333,350 lane steps. **Zero steps had a nonzero divider load.** The minimum signed pad contact separation was −21.085 µm during grasp. The minimum reported non-finger separation was positive at 12.012 µm. Keep these observations separate from the [matched MuJoCo measurements](MUJOCO_COMPARISON.md).

Offline FK and HPP-FCL replay used every encoder sample, 29 arm shapes and 11 stand shapes. The closest pair was link 2 and the D415 housing at approach step 183 on lane 4 of worker 0. Some axis-aligned boxes overlapped, so their distances alone would be inconclusive. Recorded lid angles ranged from 144.999970° to 145.000008°. The parked arm's final joint errors were below 0.000001 rad. See [worker 0 registration](033_I3_worker0/readback.json) and [worker 1 registration](034_I3_worker1/readback.json).

## Visual review

The [four-panel replay](media/i3_motion.mp4) synchronizes the 140 official target trajectories by physics step from the two headless logs. The [plotting note](analysis/README.md) describes the positions, common clock and overlapping dots. Independent RTX recordings show actual camera frames from representative single-station runs.

- [B/F6 → A/F5](media/reverse_success.mp4) and [A/B2 → B/J9](media/corner_success.mp4) show reverse and corner motion.
- [B/J5 → A/J5](media/matching_success.mp4) shows a matching-address transfer in three synchronized views. Each stream decoded to 307 frames spaced 16 physics steps apart. The 4,904 motion steps ended with 10.667 µm XY error. The [separate wrapper issue](analysis/monitor/README.md) happened outside the timed simulator command.
- [B/J9 → A/B2](media/reverse_corner_success.mp4) and the [same order with the fingers held open](media/reverse_corner_failure.mp4) were recorded from the extracted release. The deliberate negative failed at step 842 with zero force on both pads while the floor still supported the vial. [Matched controls](intake/reverse_controls.md) identify the first differing command. The [other deliberate control](media/open_control_failure.mp4) was also rejected. Neither is an I3 failure.

Each RTX edit aligns three original streams with the physical clock and ends with 75 labeled still frames. Raw MP4 files, camera transforms, per-frame timestamps and phase images are in the trial data folders. No new camera calibration or image-based control is claimed.

## Timing and provenance

The two original simulator commands completed after 1,410.20 s and 1,372.11 s on GPUs 0 and 5. Their combined interval was 1,410.20 s, or 357.40 transfers/h for the longer 5,704-step schedule. The outer launcher received TERM during transit. Its two GNU timeout guards and both simulations continued with the same process IDs. Independent pidfd observers captured exit status 0 for both original guarded commands. The two GPU streams have a 28.57 s sampling interval at this event. GPU 0 has another 16.44 s interval during teardown. The raw polling data contain no replacements for missing samples. No physics rows were lost and no transfer was rerun. See the [timing investigation](analysis/monitor/README.md), [clock records](process_clock.json) and [interval measurements](i3_timing.json).

The [attempt ledger](attempts.csv), [per-lane starts](attempted_orders.csv) and [stage durations](phases.csv) include exploratory starts, cutoffs, deliberate failures and resource tests separately. Wrapper errors on 012 and 014 occurred after simulator completion and are [documented](intake/controls_and_schedule.md). Two single-process capacity tests failed during startup outside the 140 orders. The [material registry limit](intake/material_v1/README.md) in 035 and [narrow-phase stack overflow](intake/stack_v1/README.md) in 047 affected 160 and 192 assignments respectively. Both logs and every uncompleted assignment are preserved. No motion result from either start received credit.

## Additional address coverage and scheduling

The throughput series verified [2,170 full transfers](timing_orders.csv) over 10,850,000 motion records. After grouping repeated measurements, these covered **448 distinct directed cross-rack transfers** outside the official list. The two endpoints differ by one row or one column on the permitted 8 × 8 grid. The [per-pair index](timing_unique.csv) identifies each run and lane. The final 416-station launch contributed 240 pairs that had no previous verified timing result. Together with the 140, this gives evidence for 588 distinct directed pairs. The address space is larger. These measurements use a fixed inventory convention, a single seed and a privileged controller.

The [schedule comparison](speedups.csv) shows why increasing the size of a single process was insufficient. With the same 128 tasks on GPU 0, splitting one simulator into two increased throughput by 30.79%. For the shorter 5,000-step transfers on an idle card, two 104-station workers achieved 403.80 transfers/h. Two 100-station workers achieved 400.66 transfers/h with more free memory. The two-card run at 104 per worker reached 47,013 and 46,896 MiB at the sampled device peaks. See [the measured layouts](media/placement.png) and [launch instructions](../../isaac_stock_center/v2_2/README.md).

Across all 64 launches the ledger contains 2,711 station starts. The 2,318 verified full transfers include the 140 development cases, 2,170 timing measurements, four pilot transfers and four independent RTX demonstrations. The rest comprise 39 partial diagnostics, two deliberate rejections and 352 assignments from the two interrupted startups. The [source check](source_check.csv) covers 2,112 launch-specific source and input hashes. It retains the initial manifests and checks the exact files used for each run.

## Handoff

For a quick review, extract **isaac-stock-center-v2-review.zip** and open the [interactive review](I3_REVIEW.html). The direction button reverses the selected order. For example, choose the mixed B/J9 → A/B2 order, inspect the two pad forces during lift, then check floor support as the jaws open. The per-order CSV has separate assigned and observed addresses. The `run` and zero-based `lane` columns identify each trace. The display samples the motion at the observation rate while the checks use the full physics rate.

Use **isaac-stock-center-v2-source.tar.gz** for source, scenes, assignments and command snapshots. To replay the recorded evidence, also extract **isaac-stock-center-v2-evidence.tar.zst** inside that source tree. Follow [REPRODUCE.md](REPRODUCE.md) for SHA256SUMS, file-level checks and offline reconstruction. The earlier **isaac-stock-center-v2.tar.gz** is the pre-evaluation source used by 027–029. The two files ending in `_CHECKPOINTS.md` retain notes written while trials were still in progress. The present report and [performance report](GPU_PERFORMANCE.md) give the completed measurements.

No PPO, sealed evaluation, hardware camera acquisition or real robot operation took place. Real validation is pending. The frozen result can be independently checked using the archived traces without repeating the simulator run.
