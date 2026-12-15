# M2 insertion tolerance v2

Run from `mujoco_sim/` on leaf. Keep existing runs immutable. The exact
manifests are in `runs/insert_v2/*.json` and the delivered evidence archive.
Each launch uses `--tips slim`, one fresh 199-vial reset per transfer, 720 Hz
CPU physics and 120 Hz arm commands. Each child has a 55 s wall limit with
2 s termination grace. No transfer starts from a mid-contact state.
The A100 is used only by the inspection-video renderer. Blue cap and green
finger highlights exist solely in these offline videos.

## Reproduction

Run the nominal control and inspect its full trace and arrays, then inspect
the four pilots before expanding. The control uses B/F6 as destination.
Compare each of the three arrays in `states.npz` with the corresponding array
under `runs/m2_v1_200.U82ZEUfH/candidate/BF6_n/result`. Later sets use the
exact manifests because they follow specific observations.

```bash
source env.sh
out=$(mktemp -d -p runs insert_check.XXXXXXXX)
manifest=runs/insert_v2
python -m vial_insert_v2.batch "$out/control" control
python -m vial_insert_v2.batch "$out/pilot" pilot
# Inspect the pilot results before starting the signed sweeps.
for s in coarse fine micro vertical fit lower bracket slow
do
    python -m vial_insert_v2.batch "$out/$s" "$manifest/$s.json" --workers 4
done
python -m vial_insert_v2.batch "$out/relief" "$manifest/relief.json" --entry variant
python -m vial_insert_v2.batch "$out/seattest" "$manifest/seattest.json" --entry seat
# Inspect the paired center check before the remaining seating trials.
python -m vial_insert_v2.batch "$out/seat" "$manifest/seat.json" --entry seat
series="control pilot coarse fine micro vertical fit lower bracket slow seattest seat"
python -m vial_insert_v2.evidence "$out" $series
python -m vial_insert_v2.evidence "$out" relief --straight
python -m vial_insert_v2.evidence "$out" $series relief --out "$out/export"
python -m vial_insert_v2.chart "$out/export"
```

## Inputs and outputs

- The fixed source for A destinations is B/F6. For B it is A/F5. The robot
  starts at the planned pregrasp. All tests use the privileged teacher.
  No order selection is evaluated here. Body pose assignments occur at
  reset only. `trial.py` adds a bias to the shared travel and alignment
  estimate and splits source from destination events. `seat.py` lowers
  only the final segment. `variant.py` selects the existing straight slim
  relief in an isolated process for both physics and rendering.
- The shared estimator uses world XYZ in mm. In `cases.csv`, x/y/z are
  direct errors. Camera errors are residual rigid transformations on the
  destination plane about the rack center, followed by XY translation.
  Net camera columns include the lever-arm effect. A moved rack changes
  the actual world. It starts unregistered in the base series. A matched
  planar fit uses 99 simulated cap observations and known correspondences.
  Its Gaussian noise has 0.20 mm standard deviation per coordinate, seed
  zero shared across sites. These are controlled sensitivities, separate
  from camera-image measurement. The rack-normal tilt is a persistent
  command rotation about world Y. Off-center grasp uses actual pickup bias.
- The case suffix encodes single-axis errors in micrometres, e.g.
  `BA1_yp250` is +0.250 mm world Y. For `seat`, signed micrometres
  denote the external Z error before the 0.050 mm allowance. The
  manifest and CSV give all calibration and compound components.
- Each recorded video is linked from the CSV. Failure clips include up
  to 32 samples and hold the last sample for 14 extra frames. Contact
  data are sampled every physics tick. `divider_ticks` counts only active
  destination ticks. `peak_point_n` is the maximum single-contact normal
  force. Clearance omits a triggering strike if the stock reader stopped
  before the distance query. Use the strike record for such cases.
  The raw reports separate `pick_contacts` from `destination_contacts`.
  The stock contact and completion judges are unchanged.
- `evidence.zip` includes per-case JSON reports, 30 Hz traces, logs,
  timings, manifests and code. Full 120 Hz action arrays, 30 Hz states
  and the last solved pose stay on leaf at
  `runs/insert_v2/<series>/<case>/result/states.npz`. A first export
  attempt rejected the 12-sample comparison because the legacy reader
  expects eight commands. The final reader checks 12 only for that group
  and eight elsewhere. The original failed export log is retained.
