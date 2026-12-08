#!/usr/bin/env bash
# Run the M1 reviewer or numerical calibration in the station's Isaac 5.1 installation.
set -eo pipefail
station_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$station_dir/../.." && pwd)
source "$repo_root/env.sh"
set -u
sim="$repo_root/real2sim"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_HOME="${CUDA_HOME:-$sim/envs/cuda128}"
export PXR_WORK_THREAD_LIMIT="${PXR_WORK_THREAD_LIMIT:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$sim/.tools/m1-gsplat:$PYTHONPATH"
export PATH="$sim/envs/recon/bin:$CUDA_HOME/bin:$PATH"
if ! nvidia-smi -L >/dev/null 2>&1 && [[ -r /sys/module/nvidia/version ]]; then
    # The shared workstation can update driver packages before rebooting its loaded kernel.
    driver_root="$sim/.tools/m1-nvidia-$(cat /sys/module/nvidia/version)"
    driver_lib="$driver_root/usr/lib/x86_64-linux-gnu"
    if [[ -f "$driver_lib/libcuda.so.1" ]]; then
        export LD_LIBRARY_PATH="$driver_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export LD_PRELOAD="$driver_lib/libcuda.so.1:$driver_lib/libnvidia-ml.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
        export VK_ICD_FILENAMES="$driver_root/usr/share/vulkan/icd.d/nvidia_icd.json"
    fi
fi
case "${1:-}" in
    m2-parallel|m2-pickup|m2-reobserve|m2-overview|m2-survey|m2-contacts|m2-agent-contacts|m2-routes|m2-gpu-sweep|m2-tiled|m2-sensitivity|m2-scanner)
        mode="$1"
        shift
        kit=isaaclab.python.headless
        case "$mode" in
            m2-sensitivity) module=m2_sensitivity ;;
            m2-tiled) module=m2_tiled; kit=isaaclab.python.headless.rendering ;;
            m2-reobserve) module=m2_reobserve; kit=isaaclab.python.headless.rendering ;;
            m2-overview) module=m2_overview; kit=isaaclab.python.headless.rendering ;;
            m2-survey) module=m2_survey; kit=isaaclab.python.headless.rendering ;;
            m2-parallel) module=m2_native ;;
            m2-gpu-sweep) module=m2_gpu_sweep ;;
            m2-contacts) module=m2_contacts ;;
            m2-agent-contacts)
                module=m2_contacts
                kit=isaaclab.python.headless.rendering
                export PYTHONPATH="$repo_root/outputs/automatic_sorting_station/bench_v2_development/deps:$PYTHONPATH"
                ;;
            m2-routes|m2-scanner|m2-pickup) module=m2_routes
                if [[ "$mode" == m2-pickup ]]; then module=m2_pick; fi
                if [[ "$mode" == m2-scanner ]]; then module=m2_scanner; fi
                export PYTHONPATH="$repo_root/outputs/automatic_sorting_station/bench_v2_development/deps:$PYTHONPATH" ;;
        esac
        # Kit can finish a job after PhysX has explicitly reported dropped interactions.
        # Propagate native solver errors even if the Python process returned success.
        native_log=$(mktemp)
        trap 'rm -f "$native_log"' EXIT
        "$sim/envs/isaac51/bin/python" -u "$station_dir/$module.py" \
            --experience "$sim/.tools/IsaacLab-2.3.0/apps/$kit.kit" "$@" 2>&1 \
            | awk '{ print; fflush(); if (/Reached maximum number of allocated blocks/) exit 86 }' \
            | tee "$native_log"
        if grep -qE 'PhysX error:|CUDA error:|Patch buffer overflow|Contact buffer overflow' "$native_log"; then
            echo "Native solver error. Discard this run: $mode" >&2
            exit 1
        fi
        ;;
    verify)
        shift
        exec "$sim/envs/isaac51/bin/python" -u "$station_dir/m1_env.py" \
            --experience "$sim/.tools/IsaacLab-2.3.0/apps/isaaclab.python.headless.rendering.kit" "$@"
        ;;
    attempts|controls|drive|mechanisms)
        exec "$sim/envs/isaac51/bin/python" -u "$station_dir/m1_calibration.py" "$@" \
            --experience "$sim/.tools/IsaacLab-2.3.0/apps/isaaclab.python.headless.kit"
        ;;
    *)
        echo 'Usage: run_m1.sh verify --output DIR [--scene USD] [--visual-frames N] | {controls,attempts,drive,mechanisms} SCENE DIR [options]' >&2
        exit 2
        ;;
esac
