# M2 two-center placement map

This overlay runs on the existing leaf checkout from `mujoco_sim/`. It uses
`vial_robust` for v1 and does not edit the registered launcher, model or
controller. All three paths use the slim tool explicitly. The map is a
development experiment. No sealed partitions or real robots are involved.

## Order and measurement

- Rack A receives a vial from B/F6. Rack B receives a vial from A/F5.
  Rows are A B C D E F G H J K, columns 1–10. For example, `BC5_xm`
  denotes A/F5 to B/C5 with a −0.10 mm bias on the world X placement estimate.
- Each case starts from a new dense, 199-vial world. The five offsets are
  `n` (zero), `xp`, `xm`, `yp`, `ym`. Only one world axis is biased at a time.
  The same bias is present during travel, entry, insertion and final alignment.
  The live rack drives the judge. No random pose, pickup or tilt error is added.
- `vial_map.sweep` calls the v1 launcher with eight 120 Hz commands per insertion
  segment and a supported opening to 8.2 mm. Native MuJoCo runs at 720 Hz.
  Each trial has a 55 s timeout with a 2 s kill grace and independent outputs.
  A timeout or incomplete run does not count as a verdict.
- `collect.py` checks the requested order, inputs, process exit, simulator
  warnings, full stages, inventory, dwell and recorded state file.
  `strict_pass` is the unmodified simulator verdict.
  A robot, outer wall, neighbor or rigid finger strike is labeled collision.
  Other stopped placements are failed. A passed insertion with an observed
  divider contact is light contact. The other passed placements are normal.
  Maps take the worst label over the five offsets per slot. Counts in the
  legend refer to trials. Use the strict column to count all unsuccessful runs.
- The contact logger observes every physics step. For this series first and
  last contact ticks separate the lift from insertion, and the named divider
  was checked against the appropriate rack. No trial touched both. Generic
  contact summaries apply to the whole trial. Filter on `place_touch` for
  placement forces and durations. `peak_point_n` is the highest single-point
  normal load. `divider_ticks` counts distinct contact ticks, including gaps
  only when contact actually exists at the sampled tick.
- `rib_gap_mm` is the minimum rib to exposed outer wall distance for a
  perimeter destination through insertion, support, release and withdrawal.
  The conservative `shaft_um` estimate uses 30 Hz replay, the station's
  centered square opening and the cylindrical portion of the vial. An exterior
  wall can be farther away than that bound. Use physics contacts to identify
  strikes. `final_margin_mm` is the terminal containment value.

## Reproduce on leaf

Use a fresh output path. Limit parallelism to the current host allocation.
The tested run used 18 independent launch slots with single-threaded math.
The examples below guard individual trials. Run the pilot and inspect the
report before extending a series. A complete v1 case already present under
the same root is validated and reused by the sweep.

```bash
source env.sh
work=$(mktemp -d -p runs map.XXXXXXXX)
mkdir "$work/v1"
bash vial_robust/one.sh "$work/v1/BC5_xm" --source AF5 --destination BC5 \
  --place-mm -0.10 0 --insert-samples 8 --release-mm 8.2 --record
python -m vial_map.sweep "$work/v1" --workers 18
timeout -k 2 55 python -m vial_map.collect "$work/v1" "$work/v1.csv"
python -m vial_map.maps "$work"
```

The independent motion derivative is restricted to these two center sources.
A quarter-turn pickup from B uses five lift commands per segment. A
quarter-turn pickup from A repeats the alignment at +3 mm, then applies a
smooth −0.020 mm world Y correction through the main insertion. Facing
approaches to rows H, J and K use a −0.030 mm midstroke correction returning
to zero at the end. The last seating target uses the same estimated mouth
as v1. No branch reads the error direction. In-hand measurements still
come from the simulator.

```bash
bash vial_map/one.sh "$work/motion-test" BC5_xm --until place
timeout -k 2 55 python -m vial_map.taper --build "$work/straight.xml" --straight
bash vial_map/one.sh "$work/rib-test" BA1_yp --asset "$work/straight.xml" --until place
```

The second command generates the straight transverse relief on all four
prongs. Omit `--straight` to build the distal taper control into another
file. The asset path selects the model in that process only. Rendering a
modified asset also requires the same model input, including its file name
and SHA-256 hash. The supplied paired videos use the stock slim asset.

The delivered `changed.txt` and `edge.txt` are the exact retest manifests.
With `delivery` set to the delivered directory, run the following in bash
after the pilot. Use separate, new roots for each repetition.

```bash
mkdir "$work/candidate" "$work/straight"
export work
xargs -n1 -P18 bash -c 'bash vial_map/one.sh "$work/candidate/$1" "$1" --until place' _ < "$delivery/changed.txt"
xargs -n1 -P18 bash -c 'bash vial_map/one.sh "$work/straight/$1" "$1" --asset "$work/straight.xml" --until place' _ < "$delivery/edge.txt"
cp "$delivery/changed.txt" "$delivery/edge.txt" "$work/"
timeout -k 2 55 python -m vial_map.collect "$work/candidate" "$work/candidate.csv" --subset "$work/changed.txt"
timeout -k 2 55 python -m vial_map.collect "$work/straight" "$work/straight.csv" --subset "$work/edge.txt"
for series in v1 candidate
do
  MUJOCO_EGL_DEVICE_ID=0 timeout -k 2 55 python -m vial_robust.clips "$work/$series"/{BC5_xm,BE1_yp,BK5_yp,AK9_yp}
  for id in BC5_xm BE1_yp BK5_yp AK9_yp
  do
    cp "$work/$series/$id/motion.mp4" "$work/${series}_$id.mp4"
  done
done
cp "$delivery/RESULTS.md" "$work/"
python -m vial_map.report "$work"
```

The report is specific to this experiment and expects the supplied subsets.
Open `index.html` beside the PNGs, CSVs, videos and methods. For the original
run see `runs/m2_v1_200.U82ZEUfH`. The full traces and states stay there.
The independent XMLs are simulation prototypes. Structural design and
manufacturing release are pending.
