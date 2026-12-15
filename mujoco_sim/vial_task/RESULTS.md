# M2 MuJoCo development record before the floor correction

See [current slot-floor results](FLOOR_CONTACT.md) and use the new recordings
for exact physics replay. This page preserves the earlier evidence.

Measured on leaf, 2026-12-13. Parent revision 84078933fd1ee2c562c0445c3b5765dc74c397b7,
Linux x86-64, Intel Xeon Platinum 8350C, 15 CPU-equivalents of quota,
MuJoCo 3.17.0, Python 3.11.13. One A100 rendered the offline MP4. All four transport orders
ran on CPU. No training, unseen or sealed evaluation, physical robot trial or
cross-source validation was performed.

## Four development orders

[Batch reports, trajectories and commands](../runs/vial_20261213_130500_596856/)
use 720 Hz dynamics and 120 Hz commands. All 199 vials began supported and
ended supported in their expected cells. All four sources were empty at the
end. Each target had 20 supported samples after withdrawal. No simulator
warnings occurred. The release checks use forces measured in simulation.

| Order | Lift mm | Max in-grasp endpoint shift mm | Min final wall clearance mm | Final XY error mm | Episode s |
| --- | ---: | ---: | ---: | ---: | ---: |
| A/F5 to B/F6 | 35.902 | 0.593 | 0.1424 | 0.0051 | 5.853 |
| B/F6 to A/F5 | 35.900 | 0.581 | 0.1428 | 0.0051 | 5.871 |
| A/F6 to B/F5 | 35.901 | 0.582 | 0.1425 | 0.0050 | 5.681 |
| B/F5 to A/F6 | 35.900 | 0.574 | 0.1422 | 0.0056 | 5.673 |

Four independent controller processes ran 39.17 combined simulated seconds in
6.12 s including pool creation and recording, 9.10 s from launch through exit.
For a standalone [A/F5 order](../runs/vial_20261213_125003_276570/report.json),
10.008 simulated seconds took 5.951 s in the episode and 8.838 s from launch
through exit. The [sparse control](../runs/vial_20261213_125401_403131/report.json)
used a single free vial and took 2.642 s in the episode. The [offline video](../runs/vial_20261213_125922_091613/001_AF5_BF6/transfer.mp4)
used the same measured trajectory as the four-process A/F5 case. The reviewed
frames show pickup in red, airborne transit, insertion into yellow and a clear
gripper after withdrawal. The camera tracks the blue-highlighted payload only
for visualization. No renderer or camera observations enter the sampling times.

## Native parallel sampling

One batch step advances every active world by one 120 Hz command. A per-world
control step contains six physics ticks. Aggregate real-time factor is the sum
of all simulated durations divided by sampling time. Each row used dense stock.
Single-order rows replay one fixed A/F5 trajectory, including closed fingers
and both racks. The mixed row interleaves four orders and 28 lane resets.
The timing includes Python and native stepping, comparison with stored samples
and terminal contact refreshes. Model startup, initial reset and learner
computation are separate. Single-order rows are from the initial equivalent
single-order sampler before the mixed recording reader was added.

| Workload | Worlds | CPU threads | Control steps/s | Physics ticks/s | Aggregate real-time factor | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A/F5 | 1 | 1 | 236 | 1,414 | 1.96 | [log](../runs/vial_dev_1213/check.Hi846T/log) |
| A/F5 | 4 | 4 | 892 | 5,351 | 7.43 | [log](../runs/vial_dev_1213/check.fLSiE7/log) |
| A/F5 | 12 | 12 | 2,563 | 15,379 | 21.36 | [log](../runs/vial_dev_1213/check.2W6YuS/log) |
| A/F5 | 24 | 12 | 2,696 | 16,178 | 22.47 | [log](../runs/vial_dev_1213/check.Ce32hm/log) |
| A/F5 | 56 | 14 | 3,231 | 19,387 | 26.93 | [log](../runs/vial_dev_1213/check.oz4Z7m/log) |
| Mixed | 56 | 14 | 2,975 | 17,849 | 24.79 | [log](../runs/vial_dev_1213/check.bFsCfW/log) |

The mixed check advanced 67,256 control steps in 22.609 s (24.579 s start
to exit). All 16,800 sampled positions, axes and pairs of pad loads matched
the single-world traces. Every lane had at least 20 terminal checks. Sampled
resident memory peaked at about 596 MiB in this run. These are repeatability
and throughput observations, not independent estimates of task success.
[Single-world parity](../runs/vial_dev_1213/check.U7ERYm/log) included all
joint and free-body positions and both pad forces after each of 285 commands
through the hold. The [short controls](../runs/vial_dev_1213/check.SPmX8H/log)
exercise reset isolation, malformed controls, wrong destinations and a miss
with the jaws left open. Each invocation had a 55 s timeout and 2 s exit grace.

## Physical and numerical limits

* The 11.8 mm shaft has 0.1475 mm nominal clearance per side. An M2 command
  at 480 Hz with discontinuous targets produced a 13.61 micrometre wall
  crossing during sparse lift ([log](../runs/vial_dev_1213/check.yURWPb/log)).
  Interpolating only actuator references removed that failure on the same
  pickup. In dense transport the 480 Hz run still exceeded the original
  0.85 mm pad-thickness drift limit at step 3043 ([report](../runs/vial_dev_1213/check.GGtn3p/report.json)).
  It receives no placement credit.
* At 960 Hz the original limit of 32 Newton iterations gave a dense lift
  wall crossing. Allowing 128 iterations with the same tolerance reduced
  neighbor movement and reached supported release. A higher friction
  impedance with 32 iterations failed even before the approach. The selected
  model keeps the original friction coefficients, impedance ratio 100,
  geometry, arm gains, effort limits, load criterion of 28 mN per pad and
  endpoint drift criterion. See [960 Hz control](../runs/vial_dev_1213/check.mymYIX/report.json)
  and [rejected impedance change](../runs/vial_dev_1213/check.IOi40D/report.json).
* Six ticks per command (720 Hz) balance cost and stability on these cases.
  The [1,920 Hz comparison](../runs/vial_20261213_125416_974638/report.json)
  took 14.38 s per episode and placed the same vial. Grip drift changed from
  0.593 to 0.236 mm and minimum pad force from 0.490 to 0.699 N. The observed
  transfer outcome agrees, but contact loads have timestep sensitivity.
* The exporter retains a segmented cap for the payload, hulls for neighboring
  caps and approximations to concave finger geometry. The scene is a MuJoCo
  derivative. The PhysX profiles and sealed gates are untouched. Cameras,
  code reading, box exchange, M4 policy training and hardware are outside
  these checks. Only four central orders were tested end to end. New orders
  require new runs. The motion starts at pregrasp and uses simulator state.
* The original V1 J6 to F6 entry retained its own 1 ms step and proof-lift
  gate. A [fresh run](../runs/vial_dev_1213/check.evoZfs/v1/report.json) took
  8.55 s launch to exit, compared with the archived 39.46 s under
  `runs/timing_20261212_144237/timing.jsonl`. The [open jaw control](../runs/vial_dev_1213/check.Z4mNtY/log)
  measured zero lift. These V1 timings do not describe M2.

## Implementation sources checked on 2026-12-13

* Query `MuJoCo sleep islands contact awake body`. [Computation, sleeping islands](https://mujoco.readthedocs.io/en/3.17.0/computation/index.html#sleeping-islands)
  describes omitted contacts within resting assemblies. On leaf a sleeping
  rack had zero active contacts, so support scoring explicitly refreshes
  contacts on the actual state with sleep off. Vials keep their free joints.
* Query `MuJoCo preventing slip impratio`. [Modeling](https://mujoco.readthedocs.io/en/3.17.0/modeling.html#preventing-slip)
  and the [XML option reference](https://mujoco.readthedocs.io/en/3.17.0/XMLreference.html#option)
  distinguish numerical friction impedance and material friction. The
  numerical comparison above rejected an impedance-only shortcut.
* Query `MuJoCo simulation multi-threading shared mjModel`. [Simulation, multi-threading](https://mujoco.readthedocs.io/en/3.17.0/programming/simulation.html#multi-threading)
  describes sharing a read-only model across independent mutable data.
  The shipped 3.17.0 Python batch field list lacked individual contact pairs.
  A small C11/OpenMP loop keeps the per-tick checks. It uses the installed
  MuJoCo wheel and system compiler, with no copied engine code or new
  solver dependency.

## Earlier GPU probe, 2026-12-12

The [original log](../runs/m2_device01.log) and [measurements](../runs/m2_device01.json)
cover a full, stationary rack setup under gravity for 128 physics ticks per
world. MuJoCo Warp ran one and eight worlds on an A100. The warning flag 512
is `OverflowType.ITERATIONS` in MuJoCo Warp 3.17.0. The solver reached its
32-iteration limit. The log shows no contact buffer overflow.

This probe used different solver settings and did not exercise grasping,
transport, release or a learner. Its physics ticks per second cannot be
compared directly with the 56-world mixed control steps per second above.
A hardware comparison for training would need the same orders, physical
checks, observations and policy on both paths, including data transfers.
