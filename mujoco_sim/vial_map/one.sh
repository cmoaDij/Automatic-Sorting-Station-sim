#!/usr/bin/env bash
# Run one independent motion or finger derivative in a fresh directory.
set -euo pipefail
source env.sh
folder=$1
trial=$2
shift 2
entry=vial_map.refined
if [[ "${1-}" == --asset ]]; then
    entry=vial_map.taper
fi
mkdir -- "$folder"
TIMEFORMAT='wall_s=%R'
status=0
{ time timeout -k 2 55 python -m "$entry" --tips slim --case "$trial" --output "$folder" --record "$@" \
    >"$folder/log" 2>&1; } 2>"$folder/time.txt" || status=$?
echo "exit=$status" >>"$folder/time.txt"
cat "$folder/log"
exit "$status"
