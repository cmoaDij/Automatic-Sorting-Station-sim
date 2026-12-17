# Relocated stock station

This profile advances the active arm and its adapter 75 mm toward the racks (+Y) and moves the scanner assembly and reading camera 50 mm away from the racks along the reader's backward axis (+X). The original scene and controls stay in the v1 distribution. The v2 builder changes a private copy of the world geometry before compilation. It updates the rack-to-base transform and reference flange pose, keeping all hand-eye and joint parameters intact. The opposite arm remains parked.

## Use the source checkout on leaf

Run from the project root. Sourcing the profile selects the isolated v2 simulator directory and prepares it from the pinned stock v1 archive if missing. Use a new output path for each run.

```bash
cd mujoco_sim
source vial_stock_center_v2/env.sh
run="$OUT/demo_$(date +%s)"
timeout -k 2s 56s python -m vial_stock_center_v2 --tips stock --source A/F5 --destination B/F6 --record --out "$run"
timeout -k 2s 56s python -m vial_stock_center_v1.movie --tips stock "$run"
timeout -k 2s 56s python -m vial_stock_center_v2.batch --tips stock --recording "$run" --out "${run}_batch"
```

The v1 movie tool uses the currently selected XML and checks its hash. Use v2 for all motion and sampling. The v1 precomputed joint paths do not apply at this location. The new plans solve a vertical 8 mm grasp at each source using a common seed. The measured world-frame wrist survey is recovered by solving the inverse kinematics again. The two 145 degree stops are set by the stock loader on the live and replay models.

## Reproduce the comparisons

```bash
timeout -k 2s 56s python -m vial_stock_center_v2.review --tips stock \
  --reference "$OUT/../m2_stock_center_v1/stock_runtime.tar.gz" --out "${run}_views"
set -e
for span in 0:16 16:40 40:64 64:88 88:112 112:128; do
  timeout -k 2s 56s python -m vial_stock_center_v2.sweep --tips stock --workers 12 \
    --start "${span%:*}" --stop "${span#*:}" --out "${run}_${span%:*}"
done
timeout -k 2s 56s python -m vial_stock_center_v2.sweep --tips stock --workers 12 \
  --mixed --start 0 --stop 12 --out "${run}_mixed"
```

## Standalone Linux archive

The v2 archive already contains the shifted scene. Extract into a fresh directory and use the included simulator environment script directly. The old archive is only needed for the original-vs-new comparison or rebuilding from scratch. Rendering also needs EGL and FFmpeg.

```bash
mkdir shifted
tar xzf stock_runtime_v2.tar.gz -C shifted
cd shifted/mujoco_sim
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
source ./env.sh
timeout -k 2s 56s python -m vial_stock_center_v2 --tips stock --source A/B9 --destination B/B9 --record --out ../sample
```
