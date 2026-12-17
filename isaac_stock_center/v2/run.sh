#!/usr/bin/env bash
# Launch Isaac Sim in its own interpreter. The offline USD installation stays out of Kit.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${STATION_PROJECT_ROOT:-$(cd "$here/../.." && pwd)}
cd "$root"
home=${STATION_RUNTIME_ROOT:-$root}
sim=$home/real2sim
site=$sim/envs/isaac51/lib/python3.11/site-packages
python=$sim/envs/isaac51/bin/python
if [[ ! -x $python ]]; then
    binaries=("$sim"/.tools/python/cpython-3.11.*/bin/python3.11)
    python=${binaries[0]}
fi
unset http_proxy https_proxy all_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY FTP_PROXY GIT_PROXY_COMMAND PIP_PROXY
export NO_PROXY='*' no_proxy='*' OMNI_KIT_ACCEPT_EULA=YES
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$site:$site/cmeel.prefix/lib/python3.11/site-packages:$home/outputs/automatic_sorting_station/bench_v2_development/deps:$root/isaac_stock_center:$root/tasks/automatic_sorting_station:$sim/envs/recon/lib/python3.11/site-packages/orjson"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${STATION_GPU:-0}
if [[ -n ${STATION_CPUS:-} ]]; then taskset -pc "$STATION_CPUS" $$; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=6
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
experience=isaaclab.python.headless
for arg in "$@"; do
    if [[ $arg == --video ]]; then experience+=.rendering; break; fi
done
exec uclampset -m 1024 "$python" -u "${STATION_CODE:-$here}/main.py" --experience "$sim/.tools/IsaacLab-2.3.0/apps/$experience.kit" "$@"
