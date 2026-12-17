#!/usr/bin/env bash
# Usage: bash measure.sh TAG command ...
set -eo pipefail
tag="$1"
shift
dir="logs/$tag"
mkdir "$dir"
printf '%q ' "$@" > "$dir/command.txt"
printf '\n' >> "$dir/command.txt"
(
    while true; do
        printf "%s " "$(date +%s.%N)"
        awk '$1=="usage_usec" || $1=="nr_periods" || $1=="nr_throttled" {printf "%.0f ", $2}' /sys/fs/cgroup/cpu.stat
        awk '$1=="anon" || $1=="kernel_stack" || $1=="pagetables" || $1=="slab_unreclaimable" || $1=="shmem" {s+=$2} END {printf "%.0f ",s}' /sys/fs/cgroup/memory.stat
        nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ','
        sleep 1
    done
) > "$dir/usage.dat" &
monitor=$!
trap 'kill $monitor 2>/dev/null || true' EXIT
cat /sys/fs/cgroup/memory.events > "$dir/memory_events_start"
start=$(date +%s%N)
status=0
"$@" > "$dir/log.txt" 2>&1 || status=$?
printf 'exit=%d wall_ms=%d\n' "$status" "$((($(date +%s%N)-start)/1000000))" | tee "$dir/time.txt"
cat /sys/fs/cgroup/memory.events > "$dir/memory_events_end"
tail -c 800 "$dir/log.txt"
exit "$status"
