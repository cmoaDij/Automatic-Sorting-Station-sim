#!/usr/bin/env bash
# Use the installed offline OpenUSD environment. The CAD distance check
# needs the separate Python 3.11 hppfcl and USD libraries, without Kit startup.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
home=${STATION_RUNTIME_ROOT:-$PWD}
tools=$home/real2sim/.tools
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=6
export PYTHONPATH="$PWD/isaac_stock_center:$PWD/tasks/automatic_sorting_station"
case "$1" in
    stand|preflight|verify|compare|timing|results|ledger)
        site=$home/real2sim/envs/isaac51/lib/python3.11/site-packages
        binaries=("$tools"/python/cpython-3.11.*/bin/python3.11)
        python=${binaries[0]}
        usd=("$site"/isaacsim/extscache/omni.usd.libs-*)
        export PYTHONPATH="$site:$site/cmeel.prefix/lib/python3.11/site-packages:${usd[0]}:$home/outputs/automatic_sorting_station/bench_v2_development/deps:$home/real2sim/envs/recon/lib/python3.11/site-packages/orjson:$PYTHONPATH"
        export LD_LIBRARY_PATH="$(dirname "$python")/../lib:${usd[0]}/bin:${usd[0]}/lib:$site/isaacsim/kit:$site/cmeel.prefix/lib:${LD_LIBRARY_PATH:-}"
        script=$here/$1.py
        ;;
    station|orders|scaling|review|audit|bundle|freeze|charts)
        binaries=("$tools"/python/cpython-3.12.*/bin/python3.12)
        python=${binaries[0]}
        export PYTHONPATH="$home/.venv/lib/python3.12/site-packages:$PYTHONPATH"
        script=$here/$1.py
        if [[ $1 == station ]]; then script=$here/../station.py; fi
        ;;
    *) echo 'Usage: offline.sh station|orders|scaling|review|audit|stand|preflight|verify|compare|timing|bundle|freeze|results|ledger|charts [arguments]' >&2; exit 2 ;;
esac
shift
exec "$python" "$script" "$@"
