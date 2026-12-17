# Source in Bash from the leaf checkout, then run from the new output directory.
source mujoco_sim/vial_scan_wt_v2/env.sh
export PYTHONPATH="$OUT/freeze03:$PYTHONPATH"
export FAST="$(dirname "$OUT")/m2_v4_fast_rgb_v1"
mkdir -p "$FAST/logs"
cd "$FAST"
