#!/usr/bin/env bash
# Run one native screening stage, or reproduce the complete development review on one GPU.
set -euo pipefail
station_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$station_dir/../.." && pwd)
native="$station_dir/run_m1.sh"
if [[ "${1:-}" != full ]]; then
    case "${1:-}" in
        gpu-batches)
            shift
            exec "$repo_root/.venv/bin/python" "$station_dir/m2_gpu_batches.py" "$@"
            ;;
        agent-contacts)
            shift
            exec "$native" m2-agent-contacts --adaptive-insertion "$@"
            ;;
        parallel|pickup|reobserve|overview|survey|tiled|routes|gpu-sweep|contacts|scanner|sensitivity)
            mode="$1"
            shift
            exec "$native" "m2-$mode" "$@"
            ;;
        *) echo 'Usage: run_m2.sh full NEW_RUNS NEW_REPORT | {parallel,overview,reobserve,survey,tiled,routes,pickup,gpu-sweep,gpu-batches,contacts,agent-contacts,scanner,sensitivity} --output NEW_DIR [options]' >&2; exit 2 ;;
    esac
fi
if [[ $# != 3 ]]; then echo 'Usage: run_m2.sh full NEW_RUNS NEW_REPORT' >&2; exit 2; fi
runs=$(realpath -m "$2")
review=$(realpath -m "$3")
if [[ -e "$review" ]]; then echo "Report directory exists: $review" >&2; exit 2; fi
mkdir "$runs"
cd "$repo_root"
scene_dir=MyResults/M2/inner_grip/shaft_11p8
nominal="$scene_dir/station.usda"
"$native" m2-parallel --scene "$nominal" --local-stock --output "$runs/parallel_measured"
"$native" m2-parallel --scene "$nominal" --local-stock --envs 256 --output "$runs/parallel_256"
for name in observed x_minus_5mm x_plus_5mm y_minus_5mm y_plus_5mm; do
    scene="$scene_dir/$name.usda"
    if [[ "$name" == observed ]]; then scene="$nominal"; fi
    "$native" m2-survey --scene "$scene" --output "$runs/optical_$name"
    "$native" m2-survey --scene "$scene" --recovery-only --output "$runs/wide_$name"
    "$native" m2-overview --scene "$scene" --output "$runs/overview_$name"
    "$native" m2-tiled --scene "$scene" --overview-catalog "$runs/overview_$name/overview.json" --output "$runs/vision_$name"
    "$native" m2-routes --scene "$scene" --output "$runs/exit_$name"
    "$native" m2-pickup --scene "$scene" --output "$runs/local_$name"
    "$native" m2-contacts --scene "$scene" --output "$runs/support_$name"
    "$station_dir/run_m2.sh" gpu-batches --arm-gravity-control --scene "$scene" --grip-routes "$runs/local_$name/pick_paths.json" --output "$runs/grasp_$name"
done
"$native" m2-reobserve --scene "$nominal" --bias-xy-mm 5 0 --overview-catalog "$runs/overview_observed/overview.json" --output "$runs/close_fits"
"$native" m2-reobserve --scene "$nominal" --bias-xy-mm 5 0 --occluded-start --overview-catalog "$runs/overview_observed/overview.json" --output "$runs/reobservation"
for slot in D8 F5 A1 K10; do
    "$native" m2-contacts --scene "$nominal" --contact-slot "$slot" --output "$runs/impulse_$slot"
done
for dx in -80 -40 40 80; do
    "$native" m2-contacts --scene "$nominal" --contact-slot D8 --release-x-um "$dx" --output "$runs/displaced_D8_$dx"
done
for rack in A B; do
    for slot in D8 F5; do
        "$native" m2-contacts --scene "$nominal" --contact-rack "$rack" --contact-slot "$slot" --arm-gravity-control --grip-routes "$runs/local_observed/pick_paths.json" --output "$runs/cycle_${rack}_$slot"
        "$native" m2-agent-contacts --adaptive-insertion --stop-on-missed-pickup --scene "$nominal" --contact-rack "$rack" --contact-slot "$slot" --arm-gravity-control --grip-routes "$runs/local_observed/pick_paths.json" --overview-catalog "$runs/overview_observed/overview.json" --output "$runs/adaptive_${rack}_$slot"
    done
done
"$station_dir/run_m2.sh" gpu-batches --scene "$nominal" --output "$runs/release_all"
for phase in baseline varied; do
    "$station_dir/run_m2.sh" gpu-batches --scene "$nominal" --paired-factor "$phase" --output "$runs/pair_release_$phase"
    "$station_dir/run_m2.sh" gpu-batches --arm-gravity-control --scene "$nominal" --paired-factor "$phase" --grip-routes "$runs/local_observed/pick_paths.json" --output "$runs/pair_grip_$phase"
done
"$repo_root/.venv/bin/python" "$station_dir/m2_confirm.py" "$runs" --scene-dir "$scene_dir"
"$native" m2-scanner --scene "$nominal" --output "$runs/scanner"
"$native" m2-sensitivity --scene "$nominal" --development "$runs" --output "$runs/imaging_review"
exec "$repo_root/.venv/bin/python" "$station_dir/m2_report.py" "$runs" "$review"
