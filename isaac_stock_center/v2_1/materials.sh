#!/usr/bin/env bash
# Offline OpenUSD and PhysX schemas from the installed Isaac 5.1 environment.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
home=${STATION_RUNTIME_ROOT:-$PWD}
site=$home/real2sim/envs/isaac51/lib/python3.11/site-packages
python=("$home"/real2sim/.tools/python/cpython-3.11.*/bin/python3.11)
usd=("$site"/isaacsim/extscache/omni.usd.libs-*)
phys=("$site"/isaacsim/extscache/omni.usd.schema.physx-*)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=6
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${phys[0]}:$site:${usd[0]}:$PWD/tasks/automatic_sorting_station"
export PXR_PLUGINPATH_NAME="${phys[0]}/plugins/*/resources/"
export LD_LIBRARY_PATH="$(dirname "${python[0]}")/../lib:${phys[0]}/bin:${usd[0]}/bin:${usd[0]}/lib:$site/isaacsim/kit:${LD_LIBRARY_PATH:-}"
exec "${python[0]}" "$here/materials.py" "$@"
