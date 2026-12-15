# Stock gripper with the seam at the scanner stand midpoint

Use this profile for the corrected workcell. All shifts start from v1. The active arm moves toward the racks by 75 mm (+Y) and up 13 mm (+Z) together with its adapter. The scanner moves toward the active arm by 50 mm (-Y), keeping its v1 X and Z. The v2 scanner displacement is superseded. Both the simulated parts and the scanner optical center follow the same rigid shift.

The new plate extends the existing one toward the active arm. Its assumed footprint is 602 by 302 mm. The 13 mm thickness is specified. The mesh uses the existing 25 mm square pitch, rim and bore profile. The support check in review.py compares the compiled plate faces with the mounting pads. The original visual screw heads are preserved, and individual threaded fastenings are outside the model. The original v1 package remains unchanged.

The new seam is derived from the final scanner mounting pad centers. In v4 the nominal joint at Y = -171 mm leaves 23 mm from each pad edge. Both plates moved +16 mm from v3. The unchanged 902 mm rear plate extends 14 mm past the modeled worktop edge. Actual rear overhang and screw alignment have not been measured.

## Use the source checkout on leaf

Run from the project root. Sourcing the profile selects the isolated v4 simulator directory and prepares it from the pinned stock v1 archive if missing. Use a new output path for each run.

```bash
cd mujoco_sim
source vial_stock_center_v4/env.sh
run="$OUT/demo_$(date +%s)"
timeout -k 2s 56s python -m vial_stock_center_v4 --tips stock --source A/F5 --destination B/F6 --record --out "$run"
timeout -k 2s 56s python -m vial_stock_center_v1.movie --tips stock "$run"
timeout -k 2s 56s python -m vial_stock_center_v4.batch --tips stock --recording "$run" --out "${run}_batch"
```

The v1 movie tool uses the currently selected XML and checks its hash. Use v4 for all motion and sampling. The v1 and v2 precomputed joint paths do not apply at this location. The new plans solve a vertical 8 mm grasp at each source using a common seed. The measured world-frame wrist survey is recovered by solving the inverse kinematics again. The two 145 degree stops are set by the stock loader on the live and replay models.

## Reproduce the comparisons

```bash
timeout -k 2s 56s python -m vial_stock_center_v4.review --tips stock \
  --reference "$OUT/../m2_stock_center_v1/stock_runtime.tar.gz" --out "${run}_views"
set -e
for span in 0:16 16:40 40:64 64:88 88:112 112:128; do
  timeout -k 2s 56s python -m vial_stock_center_v4.sweep --tips stock --workers 12 \
    --start "${span%:*}" --stop "${span#*:}" --out "${run}_${span%:*}"
done
timeout -k 2s 56s python -m vial_stock_center_v4.sweep --tips stock --workers 12 \
  --mixed --start 0 --stop 12 --out "${run}_mixed"
```

## Standalone Linux archive

The v4 archive already contains the shifted scene. Extract into a fresh directory and use the included simulator environment script directly. The old archive is only needed for the original-vs-new comparison or rebuilding from scratch. Rendering also needs EGL and FFmpeg.

```bash
mkdir shifted
tar xzf stock_runtime_v4.tar.gz -C shifted
cd shifted/mujoco_sim
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
source ./env.sh
timeout -k 2s 56s python -m vial_stock_center_v4 --tips stock --source A/B9 --destination B/B9 --record --out ../sample
```
