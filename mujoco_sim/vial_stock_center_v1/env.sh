# Source in mujoco_sim on leaf.
source ./env.sh
export OUT="$PWD/../outputs/m2_stock_center_v1"
export TMPDIR="$OUT/tmp" OMP_WAIT_POLICY=PASSIVE
mkdir -p "$TMPDIR"
