#!/usr/bin/env bash
# Capture the full process lifetime, with a hard diagnostic timeout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
mode=$1
folder=outputs/isaac_stock_center_v1/$2
shift 2
case "$mode" in
    short) limit=58s ;;
    acceptance) limit=45m ;;
    *) echo 'Usage: trial.sh short|acceptance NEW_NAME [arguments]' >&2; exit 2 ;;
esac
mkdir -p outputs/isaac_stock_center_v1
mkdir "$folder"
if [[ -e .git ]]; then
    git rev-parse HEAD > "$folder/revision.txt"
elif [[ -f BASE_REVISION ]]; then
    cp BASE_REVISION "$folder/revision.txt"
fi
printf 'mode=%s timeout=%s\n' "$mode" "$limit" > "$folder/budget.txt"
printf "STATION_RUNTIME_ROOT=%q STATION_CPUS=%q\n" "${STATION_RUNTIME_ROOT:-}" "${STATION_CPUS:-}" > "$folder/runtime.env"
printf '%q ' "$here/run.sh" --tips stock --output "$folder/data" "$@" > "$folder/command.txt"
printf '\n' >> "$folder/command.txt"
sha256sum "$here"/*.py "$here"/*.sh > "$folder/code.sha256"
mkdir "$folder/code"
cp "$here"/*.py "$here"/*.sh "$folder/code/"
export STATION_CODE="$PWD/$folder/code"
sha256sum isaac_stock_center/station.usdc "$here"/stock_top.usdc "$here"/visual.usda "$here"/top/* > "$folder/scenes.sha256"
echo "$folder"
/usr/bin/time -f 'wall_s=%e exit=%x max_rss_kib=%M' -o "$folder/timing.txt" \
    timeout --signal=TERM --kill-after=2s "$limit" "$here/run.sh" --tips stock --output "$folder/data" "$@" \
    > "$folder/run.log" 2>&1 || { code=$?; tail -25 "$folder/run.log"; cat "$folder/timing.txt"; exit "$code"; }
tail -8 "$folder/run.log"
cat "$folder/timing.txt"
