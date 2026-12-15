# M2 slim tolerance experiments

This is an independent overlay for the existing leaf MuJoCo installation. The
original `vial.sh`, `vial_task`, V1 and V2 remain unchanged. The station and the
slim asset must come from the measured checkout. The Windows overlay alone
does not contain the station, routes, Python environment or asset bundle.

## Run on leaf

Start in `/mnt/cfs/users/leaf/Automatic-Sorting-Station-sim/mujoco_sim`.
The example below uses a new directory every time. The helper explicitly passes
`--tips slim`, enforces a 55 s timeout with a two-second kill grace and records
process duration and status. Exit 1 with a failed report denotes a strict stop.
A timeout or traceback is inconclusive.

```bash
source env.sh
work=$(mktemp -d -p runs check_v1.XXXXXXXX)
# The original slim approach, with a known fixed placement bias.
bash vial_robust/one.sh "$work/reference" --source A/F5 --destination B/F6 --place-mm 0 0.10 --record
# The tolerance v1 motion, with the same bias.
bash vial_robust/one.sh "$work/v1" --source A/F5 --destination B/F6 --place-mm 0 0.10 --insert-samples 8 --release-mm 8.2 --record
# A repositioned destination rack with estimated cap centers.
bash vial_robust/one.sh "$work/grid" --source A/F5 --destination B/A1 --rack B --rack-pose 0 0 0.2 --fit-mm 0.2 --seed 0 --record
# Offline EGL replay. Use a single GPU and a small group of clips per invocation.
MUJOCO_EGL_DEVICE_ID=0 timeout -k 2 55 python -m vial_robust.clips "$work/reference" "$work/v1"
```

Run the first, deliberately adverse control separately if your shell uses
`set -e`. For a direct invocation use
`timeout -k 2 55 python -m vial_robust.trial --tips slim --output "$work/custom/result" --source AA1 --destination BA1 --insert-samples 8 --release-mm 8.2 --record`.
Use the same fresh-output convention for every case. One process runs one
fresh world. Use `--until pickup`, `--until seat` or `--until release` for short
probes. Partial checks never count as completed placements. Use `--record` for
visual diagnoses. Re-run an unrecorded failure from reset and match the failed
sample before associating its video.

## What changes

- Positions use **world X and Y** in mm. At A1, negative X and positive Y point
  outwards. The rack-local basis in the raw seating reports is rotated. The
  row and column identifiers in the files omit the slash.
- `--pick-mm X Y` changes the commanded grasp, pregrasp and lift through the
  original inverse kinematics. `--inset-mm` adds a fixed inward component on
  each exposed side. That control showed a reverse-direction failure.
- `--place-mm X Y` biases the destination estimate in travel, entry, insertion
  and seating. `--axis-deg` rotates the commanded insertion normal about world
  Y at alignment. All judgements use the unmodified live frame.
- `--tilt-deg` rotates the free source about world Y at reset. The lowest point
  of the compiled foot keeps the normal reset gap. Compare `at_reset` and
  `events.settle` before attributing an outcome to tilt at grasp time.
- `--rack A|B --rack-pose X Y YAW` changes one rack at reset, in mm and
  degrees around the lattice center. Its hinged lid and occupied vials move
  coherently. No body pose is assigned during stepping. The default controller
  assumes that rack's nominal XY. `--register` is the known-pose control.
- `--fit-mm SIGMA` uses synthetic, independently perturbed XY cap detections of
  the other 99 occupied cells on the selected rack. The planar rigid fit receives
  only corresponding nominal points, detections and a nominal query. The target
  and vacancy are excluded. The simulation supplies perfect correspondences,
  centered stock, height, rack normal and in-hand measurements. No images are
  processed. The logged fit error uses truth only for diagnosis. Added pick or
  place biases remain after fitting. A common calibration offset survives.
- The **v1 motion** uses 8 commands per insertion segment instead of 4 and
  opens to 8.2 mm after support. It retains 8.4 mm at pickup, 7.0 mm closure,
  11 mm engagement, 120 Hz commands, 720 Hz default dynamics and all geometry.
  These are explicit experimental settings. There is no change to the
  production defaults. The name v1 here describes this experiment only.
- Reports include single-contact peak normal force, signed minimum separation,
  distinct ticks with contact, tilt and rim-side rib clearance up to the last
  successful contact read. For an actual strike use the contact sample, not the
  earlier positive clearance. Representative MP4s use offline color highlights
  and end on the stop pose with a held frame. Video time is slowed. Use the
  displayed simulation time. A failed contact read may have incomplete pad
  or floor readings, so use the explicit contact diagnostics for that step.

## Separate divider diagnosis

Only a previously saved full-horizon tube-divider failure can be investigated
this way. Preserve the case under the same root and use a new child of
`follow/`. The script repeats from reset and checks the first stop and prior
trace. It continues to read all physical reactions and other stop conditions
after the divider event. Its output is a diagnostic with strict credit fixed
to false. A later completed release never replaces a strict stop.

```bash
timeout -k 2 55 python -m vial_robust.divider --tips slim "$work/reference" "$work/follow/reference"
MUJOCO_EGL_DEVICE_ID=0 timeout -k 2 55 python -m vial_robust.clips "$work/follow/reference"
timeout -k 2 55 python -m unittest -v vial_robust.test_trial
```

The native sampler can replay **nominal** starts from this overlay. Use
`timeout -k 2 55 python -m vial_task.rollout "$work/v1/result" --envs 1 --workers 1`
when only the motion or placement command changed. The standard batch reset
does not apply rack changes, vial tilt or a shifted pickup pregrasp.

## Inspect the Windows CAD

Use the Python 3.12 environment in the original M2 bundle. The audit reuses
the existing STEP assembly reader and checks the asset hashes before readback.
Pass an unused output filename.

```powershell
$bundle = 'outputs/mujoco_vials_20261213/M2-narrow-tips'
& "$bundle/cad_work/env/Scripts/python.exe" -B mujoco_sim/vial_robust/audit_step.py $bundle "$env:TEMP/m2-$(New-Guid).json"
```

The identical-mass, uniform-density calculation is a shape sensitivity
check, with no implied material choice. See [the experiment report](RESULTS.md)
for the machining questions, measured limits, and evidence location.
