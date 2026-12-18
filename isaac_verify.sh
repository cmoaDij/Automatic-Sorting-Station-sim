#!/usr/bin/env bash
# $1 is an existing trial folder, passed from run.sh in the Isaac repository.
set -euo pipefail
trial=$1
[[ -s $trial/data/result.json && ! -e $trial/verification.json ]] || exit 2
export STATION_RUNTIME_ROOT=${STATION_RUNTIME_ROOT:-/data/HHQ/Real2Sim2Real/Automatic-Sorting-Station-sim} PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=6
home=$STATION_RUNTIME_ROOT
site=$home/real2sim/envs/isaac51/lib/python3.11/site-packages
binaries=("$home"/real2sim/.tools/python/cpython-3.11.*/bin/python3.11)
python=${binaries[0]}
usd=("$site"/isaacsim/extscache/omni.usd.libs-*)
export PYTHONPATH="$site:$site/cmeel.prefix/lib/python3.11/site-packages:${usd[0]}:$home/outputs/automatic_sorting_station/bench_v2_development/deps:$home/real2sim/envs/recon/lib/python3.11/site-packages/orjson:$PWD/isaac_stock_center:$PWD/tasks/automatic_sorting_station:$PWD/mujoco_sim"
export LD_LIBRARY_PATH="$(dirname "$python")/../lib:${usd[0]}/bin:${usd[0]}/lib:$site/isaacsim/kit:$site/cmeel.prefix/lib:${LD_LIBRARY_PATH:-}"

"$python" "$trial/code/verify.py" "$trial" > "$trial/verification.json"
head -10 "$trial/verification.json"
