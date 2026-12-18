set -eu
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
run=$root
project=$root
isim=$root
export STATION_RUNTIME_ROOT=${STATION_RUNTIME_ROOT:-/data/HHQ/Real2Sim2Real/Automatic-Sorting-Station-sim}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=$project/mujoco_sim:$project/tasks/automatic_sorting_station:$STATION_RUNTIME_ROOT/real2sim/envs/recon/lib/python3.11/site-packages
export PATH=${STATION_PYTHON_BIN:-/data/HHQ/Real2Sim2Real/handoff_20261217/mjenv/bin}:$PATH
gpu=${STATION_GPU:-1}
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$gpu CUDA_VISIBLE_DEVICES=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID
export FAST=$run/cache TMPDIR=$run/tmp XDG_CACHE_HOME=$run/cache
mkdir -p "$FAST" "$TMPDIR"
cd "$project"
