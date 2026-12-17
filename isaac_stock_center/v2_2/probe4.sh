#!/usr/bin/env bash
# Exercise both CPU sets on each of physical GPUs 0 and 5 on the measured host.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=outputs/isaac_stock_center_v2
export STATION_VERSION="$out/intake/cpu_source"
(cd "$STATION_VERSION" && sha256sum --quiet --check ../cpu_source.sha256)
sources=(A/F5 A/F7 A/E6 A/G6)
first=$1
pids=()
for i in 0 1 2 3; do
    printf -v name '%03d_probe4_%d' "$((first + i))" "$i"
    STATION_GPU=$((i / 2 * 5)) STATION_CPUS="$((24*i))-$((24*i+23))" \
        isaac_stock_center/v2/trial.sh short "$name" \
        --scene isaac_stock_center/v1/visual.usda --seed 0 \
        --source "${sources[i]}" --destination B/F6 --until survey &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=$?
done
exit "$status"
