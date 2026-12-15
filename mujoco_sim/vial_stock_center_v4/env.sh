# Source from the parent mujoco_sim directory on leaf.
source ./env.sh
export OUT="$PWD/../outputs/m2_stock_center_v4"
export TMPDIR="$OUT/tmp" OMP_WAIT_POLICY=PASSIVE
mkdir -p "$TMPDIR"
if [[ ! -f "$OUT/runtime/layout.json" ]]; then
    python -m vial_stock_center_v4.build ../outputs/m2_stock_center_v1/stock_runtime.tar.gz "$OUT/runtime" || return 1
fi
cd "$OUT/runtime/mujoco_sim" || return 1
export PYTHONPATH="$PWD:$PWD/../tasks/automatic_sorting_station:$PYTHONPATH"
