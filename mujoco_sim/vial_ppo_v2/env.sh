# Source from mujoco_sim. Use the existing read-only Python installations.
source ./env.sh
export PYTHONPATH="$PYTHONPATH:$PWD/.m2_deps:/opt/conda/lib/python3.11/site-packages"
export MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export OUT="$PWD/../outputs/m2_pick_ppo_v2"
export TMPDIR="$OUT/tmp"
mkdir -p "$TMPDIR"
