#!/usr/bin/env bash
# Run from mujoco_sim with a new case directory, including for negative controls.
set -euo pipefail
source env.sh
folder=$1
shift
mkdir -- "$folder"
TIMEFORMAT='wall_s=%R'
status=0
{ time timeout --kill-after=2s 55s python -m vial_robust.trial --tips slim --output "$folder/result" "$@" \
    >"$folder/log" 2>&1; } 2>"$folder/time.txt" || status=$?
echo "exit=$status" >>"$folder/time.txt"
echo "$folder $(cat "$folder/time.txt") $(cat "$folder/log")"
exit "$status"
