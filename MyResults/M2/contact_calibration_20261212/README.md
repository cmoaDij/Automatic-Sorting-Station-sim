# M2.1 pre-motion contact calibration

The [480 Hz PGS derivative](station.usda) kept every measured foot above its moving floor from the first fetched state through tick 50. It changes two scene settings, the maximum number of GPU solver partitions from 8 to 32 and the minimum position iterations from 1 to 255. The bodies request 32 position and 8 velocity iterations. All contact surfaces, rest offsets, gravity and materials remain original. This resolves the tested uncommanded startup. Under jaw load the same settings still allowed [two early crossings](MOTION.md#twelve-translated-dense-paths). The registered [11.8 mm station](../inner_grip/shaft_11p8/station.usda) and the registered M3 and M4 profiles remain unchanged.

[Plan and interventions](PLAN.md) · [Machine-readable review](evidence.json) · [CPU replay](review.py) · [Startup probe](../../../tasks/automatic_sorting_station/m2_startup.py) · [Motion checks](MOTION.md)

## Reproduce a passive start

Use a fresh output path per run. The following command runs one headless Isaac Sim replica from the repository root. Substitute `sparse` or `mixed` for `dense` to select the other inventories. Use `--scene MyResults/M2/inner_grip/shaft_11p8/station.usda` with `--stock mixed` to reproduce the original fault.

```bash
study=MyResults/M2/contact_calibration_20261212
trial=$(mktemp -d)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMNI_KIT_ACCEPT_EULA=YES PXR_WORK_THREAD_LIMIT=2 \
  /usr/bin/time -f 'wall_s=%e exit=%x' -o "$trial/time" timeout -k 2s 58s \
  tasks/automatic_sorting_station/run_m2.sh startup --envs 1 --stock dense \
  --scene "$study/station.usda" --output "$trial/run"
cat "$trial/run/report.json"
```

No arm or finger command is sent. The probe suspends the nominal sort setup before the first reset and reads the first warmup pose through the native callback. At every fetched tick it projects all 576 authored foot points onto the live box normal and compares the minimum with the top of SlotFloor. A negative value ends the trial. All views are joined by prim path. Each contact point uses the previous box pose, the sum of the two contact offsets and its signed upward reaction. Step 1 has no readable contact and is recorded as null. Position and velocity are post-integration. For example, at tick 2 on A/A1 the native separation was +45.790 µm, the previous foot was +45.790 µm and the new foot was −8.534 µm. A force reading alone would miss that crossing.

## What changed the result

The [original diagnosis](../contact_origin_20261212.SPJN9G/README.md) reports a peak overlap of 296.8 µm on A/A1. The native hull has three support vertices. All 115 vials have the same foot. Reordering USD children changed the view order while leaving the PhysX creation callbacks in their original order. The [alias control](alias.py) changed which body was created first by giving the same A3 a lexically earlier internal reference. It compares the subtree, slot, pose, shape, materials and authored physics before stepping. The observed 115 native body records match after exchanging only A1 and A3 on each rack. The first crossing moved with the first body.

| Tick 2 | A1 created first, gap / load | A3 created first, gap / load |
|---|---:|---:|
| A/A1 | −8.534 µm / 28.247 mN | +17.886 µm / 46.299 mN |
| A/A3 | +18.033 µm / 46.054 mN | −7.621 µm / 28.723 mN |
| B/A1 | −6.531 µm / 29.702 mN | +17.974 µm / 46.190 mN |
| B/A3 | +17.813 µm / 45.911 mN | −5.859 µm / 30.051 mN |

[Order control](a1first/report.json) ran in 22.16 s and [A3 first](a3first/report.json) in 21.61 s. The callback measures native creation. The internal order of CUDA constraint execution was unavailable. Sensitivity to the partition count and to position iterations supports a numerical explanation. The [reversed order at 32/255](reordered255/report.json) kept the 11 monitored sites nonnegative for all 50 ticks.

### One-factor comparisons

The [earlier 480 Hz solver controls](../startup_solver_20261212/README.md) found nine of eleven monitored vials crossed with TGS. The minimum-16 velocity test had a −294.5 µm A/A1 minimum. With eight partitions and 255 position iterations A/A1 still crossed at ticks 20, 31 and 41. Those are archived full-window measurements. New tests below stopped at the first negative sample across the 11 monitored sites. All rates cover at most 50/480 s with the command clock fixed at 120 Hz.

| Physics Hz | Partitions | Position minimum | First crossing | Lowest observed gap, µm | Wall s |
|---:|---:|---:|---|---:|---:|
| 480 | 8 | 1 | [2](a1first/report.json) | −8.534 | 22.16 |
| 960 | 8 | 1 | [6](hz960/report.json) | −5.608 | 20.51 |
| 1920 | 8 | 1 | [24](hz1920/report.json) | −0.192 | 22.46 |
| 3840 | 8 | 1 | [None in 400 ticks](hz3840/report.json) | +6.319 | 34.20 |
| 480 | 32 | 1 | [3](partition32/report.json) | −3.979 | 22.51 |
| 480 | 8 | 128 | [3](more8/report.json) | −1.888 | 22.13 |
| 480 | 32 | 64 | [5](p32i64/report.json) | −0.183 | 21.51 |
| 480 | 32 | 128 | [None in 50 ticks](more32/report.json) | +7.314 | 24.22 |

The 3840 Hz PGS measurement had 33 zero-load samples among the last 440 vial observations. This frequency comparison preserves GPU PGS and disabled CCD. The [M1 reference](../../M1/REPORT.md) used CPU TGS and CCD. A shorter timestep alone does not reproduce that reference.

For the material controls, the foot and floor use rigid contact with 5 and 12 µm rest offsets and 90 µm contact offsets on each side. Separate derivatives reduced the [floor contact distance](distance_inputs.json), [vial body friction](vialMu_inputs.json), [divider stiffness](wallK_inputs.json) and [divider damping](wallD_inputs.json) by 25% each. Every two-tick trace matched the [original 115-vial trace](referenceMixed/trace.jsonl) byte for byte. Retain the physical priors, including 44,309.49 N/m and 29.77 N s/m on the divider. These perturbations test the onset of the fault. Hardware material identification would require measurements.

### All-vial controls

The sparse fixture contains just A/F5. Mixed uses the 115 authored bodies. Dense fills all cells except B/F6 using the same prepared body reference and seated transform. Filler identities are for mechanical use only. The numerical comparisons keep the corresponding inventory fixed. The [earlier full-density 32/128 run](dense128/report.json) crossed at A/A1 through A/A5 on tick 12 with positive support on all 199.

| Inventory | Registered minimum, µm | 32/128 minimum, µm | 32/255 minimum, µm | Positive reactions / readable samples at 32/255 | CLI wall s |
|---|---:|---:|---:|---:|---:|
| Sparse | +16.961 | +16.971 | [+17.040](calibratedSparse/report.json) | 49/49 | 30.32 |
| Mixed | −8.534 | +6.409 | [+16.952](calibratedMixed/report.json) | 5,635/5,635 | 27.46 |
| Dense | −16.340 | −5.303 | [+16.958](calibratedDense/report.json) | 9,751/9,751 | 29.70 |

The independent CLI repetitions agree with the discovery runs at each recorded gap and load. Final support was approximately 34.335 mN per vial. Dense peaks were 1,677 of 262,144 patches and 4,571 of 1,048,576 rigid contacts. The work covers the 50-tick uncommanded startup window. Longer dynamic motion requires separate testing.

### Axial controls

Each [B/A1 carriage](axial.sh) used the current shaft, free rack, a 24 mm start, gravity, constrained lateral position and attitude, 50 mm/s drive, 0.25 N force bound and release at 1.1 s. These short 480 Hz CPU TGS/CCD geometry checks use the M1 fixture. The hardware export contains obstruction indications and no physical success labels.

| Bias | Observation | Final floor gap | Minimum immersed shaft clearance | Wall s |
|---|---|---:|---:|---:|
| [Centered](c480/report.json) | Floor support | +17.063 µm | +146.124 µm | 48.94 |
| [40 µm](i480/report.json) | Floor support | +17.004 µm | +107.368 µm | 48.31 |
| [Half pitch, 6.2725 mm](b480/report.json) | Divider blocked descent | +28.607 mm | Shaft stayed outside | 47.04 |

Running the same center control without USD pose publication produced the same trace and took about 50 s. A full 3840 Hz carriage replay was outside the 60 s diagnostic budget. The carriage cannot test passive rotation or robot retention. The [live return trials](MOTION.md) use the unmodified gripper.

### Provenance

Run the CPU checks from the repository root. The review matches the captured CLI results to the discovery data, verifies the native ordering intervention, checks the original twelve routes, compares repeat samples and recomputes endpoint drift. The input manifest pins the station code, source scene, control routes, actor and study scripts. The [unit tests](units.log) cover the observer, retention, grip commands and insertion.

```bash
study=MyResults/M2/contact_calibration_20261212
sha256sum --quiet -c "$study/inputs.sha256"
bash "$study/host.sh" -m unittest test_m2_startup test_m2_retention test_m2_grip_command test_m2_insertion
bash "$study/host.sh" "$study/review.py" | cmp - "$study/evidence.json"
```

The two early CLI attempts could not import eaik. The startup runner now includes the same local dependency path as the station. All four CLI reports above were produced after that fix. The per-case commands, logs, wall times and raw samples are retained alongside the reports. Nonzero exits, incomplete preflights and cutoffs are separate from completed observations. The GPU experiments use one fresh replica per process, PCI bus devices 0 and 1 at most. No policy training, sealed evaluation, full acceptance, external publication or physical robot operation ran.
