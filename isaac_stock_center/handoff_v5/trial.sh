#!/usr/bin/env bash
# Capture the full process lifetime, with a hard diagnostic timeout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
export STATION_GPU=${STATION_GPU:-0}
if [[ -z ${STATION_CPUS:-} ]]; then
    if ((STATION_GPU < 5)); then export STATION_CPUS=0-47; else export STATION_CPUS=48-95; fi
fi
src=${STATION_VERSION:-$here}
if ! [[ $STATION_GPU =~ ^[0-9]+$ ]]; then echo "Choose one GPU index" >&2; exit 2; fi
mode=$1
folder=outputs/isaac_stock_center_v2/$2
shift 2
case "$mode" in
    short) limit=58s ;;
    acceptance) limit=5h ;;
    *) echo 'Usage: trial.sh short|acceptance NEW_NAME [arguments]' >&2; exit 2 ;;
esac
mkdir -p outputs/isaac_stock_center_v2
mkdir "$folder"
if [[ -e .git ]]; then
    git rev-parse HEAD > "$folder/revision.txt"
elif [[ -f BASE_REVISION ]]; then
    cp BASE_REVISION "$folder/revision.txt"
fi
printf 'mode=%s timeout=%s\n' "$mode" "$limit" > "$folder/budget.txt"
printf "STATION_RUNTIME_ROOT=%q STATION_CPUS=%q STATION_GPU=%q STATION_VERSION=%q\n" "${STATION_RUNTIME_ROOT:-}" "${STATION_CPUS:-}" "${STATION_GPU:-0}" "$src" > "$folder/runtime.env"
mkdir "$folder/code"
cp "$src"/*.py "$src"/*.sh "$folder/code/"
export STATION_CODE="$PWD/$folder/code" STATION_PROJECT_ROOT="$PWD"
printf "STATION_PROJECT_ROOT=%q STATION_CODE=%q\n" "$STATION_PROJECT_ROOT" "$STATION_CODE" >> "$folder/runtime.env"
(cd "$STATION_CODE" && sha256sum *.py *.sh) > "$folder/code.sha256"
printf '%q ' "$STATION_CODE/run.sh" --tips stock --output "$folder/data" "$@" > "$folder/command.txt"
printf '\n' >> "$folder/command.txt"
inputs=(isaac_stock_center/station.py isaac_stock_center/station.usdc isaac_stock_center/v1/{stock_top.usdc,visual.usda,top/*})
previous=
for value in "$@"; do
    case "$previous" in --scene|--orders) inputs+=("$value") ;; esac
    previous=$value
done
sha256sum "${inputs[@]}" > "$folder/scenes.sha256"
echo "$folder"
nvidia-smi -i "$STATION_GPU" --query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,clocks.sm,temperature.gpu --format=csv,nounits -l 2 > "$folder/device.csv" &
monitor=$!
finish_trial() {
    date -u +%FT%T.%NZ > "$folder/end.utc"
    kill "$monitor"
}
trap finish_trial EXIT
date -u +%FT%T.%NZ > "$folder/start.utc"
/usr/bin/time -f 'wall_s=%e exit=%x max_rss_kib=%M' -o "$folder/timing.txt" \
    timeout --signal=TERM --kill-after=2s "$limit" "$STATION_CODE/run.sh" --tips stock --output "$folder/data" "$@" \
    > "$folder/run.log" 2>&1 || { code=$?; tail -25 "$folder/run.log"; cat "$folder/timing.txt"; exit "$code"; }
tail -8 "$folder/run.log"
cat "$folder/timing.txt"
