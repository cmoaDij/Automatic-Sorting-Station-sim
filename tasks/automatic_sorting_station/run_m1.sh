#!/usr/bin/env bash
# Run the M1 reviewer or numerical calibration in the station's Isaac 5.1 installation.
set -eo pipefail
station_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$station_dir/../.." && pwd)
source "$repo_root/env.sh"
set -u
sim="$repo_root/real2sim"
isaac_python="${STATION_ISAAC_PYTHON:-$sim/envs/isaac51/bin/python}"
if [[ ! -x "$isaac_python" && -z "${STATION_ISAAC_PYTHON:-}" ]]; then
    # A copied workspace can retain the old interpreter symlink. Reuse the
    # local installation without editing its environment or editable packages.
    isaac_binaries=("$sim"/.tools/python/cpython-3.11.*/bin/python3.11)
    isaac_python="${isaac_binaries[0]}"
    isaac_site="$sim/envs/isaac51/lib/python3.11/site-packages"
    export PYTHONPATH="$isaac_site:$isaac_site/cmeel.prefix/lib/python3.11/site-packages:$PYTHONPATH"
fi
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
    m4-campaign|m4-deployment)
        module="${1//-/_}"
        shift
        isaac_site="$sim/envs/isaac51/lib/python3.11/site-packages"
        export PYTHONPATH="$isaac_site:$sim/envs/recon/lib/python3.11/site-packages:$PYTHONPATH"
        exec "$isaac_python" -u "$station_dir/$module.py" "$@"
        ;;
    m2-parallel|m2-pickup|m2-reobserve|m2-overview|m2-survey|m2-contacts|m2-agent-contacts|m2-routes|m2-gpu-sweep|m2-tiled|m2-sensitivity|m2-scanner|m2-scanner-smoke|m2-sort|m2-box-carry|m2-box-smoke|m2-throughput|m2-startup|m3-exchange|m4-train|m4-switch)
        mode="$1"
        shift
        kit=isaaclab.python.headless
        case "$mode" in
            m2-sensitivity) module=m2_sensitivity ;;
            m2-tiled) module=m2_tiled; kit=isaaclab.python.headless.rendering ;;
            m4-train) module=m4_train; kit=isaaclab.python.headless.rendering ;;
            m4-switch)
                module=m4_switch_run
                kit=isaaclab.python.headless.rendering
                export PYTHONPATH="$repo_root/outputs/automatic_sorting_station/bench_v2_development/deps:$PYTHONPATH"
                ;;
            m2-reobserve) module=m2_reobserve; kit=isaaclab.python.headless.rendering ;;
            m2-overview) module=m2_overview; kit=isaaclab.python.headless.rendering ;;
            m2-survey) module=m2_survey; kit=isaaclab.python.headless.rendering ;;
            m2-parallel) module=m2_native ;;
            m2-gpu-sweep) module=m2_gpu_sweep ;;
            m2-scanner-smoke) module=m2_scanner_smoke; kit=isaaclab.python.headless.rendering ;;
            m2-box-smoke|m3-exchange)
                module=m2_box_smoke
                if [[ "$mode" == m3-exchange ]]; then module=m3_exchange; fi
                export PYTHONPATH="$repo_root/outputs/automatic_sorting_station/bench_v2_development/deps:$PYTHONPATH"
                ;;
            m2-sort|m2-box-carry)
                module=m2_box_carry
                if [[ "$mode" == m2-sort ]]; then
                    module=m2_sort
                    kit=isaaclab.python.headless.rendering
                    overlay=false
                    lift_only=false
                    for argument in "$@"; do
                        case "$argument" in
                            --m4-zero-residual|--m4-pick-actor*|--m4-place-actor*) overlay=true ;;
                            --lift-only) lift_only=true ;;
                        esac
                    done
                    if "$lift_only" && ! "$overlay"; then
                        kit=isaaclab.python.headless
                    fi
                fi
                export PYTHONPATH="$repo_root/outputs/automatic_sorting_station/bench_v2_development/deps:$PYTHONPATH"
                ;;
            m2-startup)
                module=m2_startup
                export PYTHONPATH="$repo_root/outputs/automatic_sorting_station/bench_v2_development/deps:$PYTHONPATH"
                ;;
            m2-throughput) module=m2_throughput ;;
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
        "$isaac_python" -u "$station_dir/$module.py" \
            --experience "$sim/.tools/IsaacLab-2.3.0/apps/$kit.kit" "$@" 2>&1 \
            | while IFS= read -r line || [[ -n "$line" ]]; do
                printf '%s\n' "$line"
                if [[ "$line" == *'Reached maximum number of allocated blocks'* ]]; then
                    exit 86
                fi
            done \
            | tee "$native_log"
        if rg -q 'PhysX error:|CUDA error:|Patch buffer overflow|Contact buffer overflow' "$native_log"; then
            echo "Native solver error. Discard this run: $mode" >&2
            exit 1
        fi
        ;;
    verify)
        shift
        exec "$isaac_python" -u "$station_dir/m1_env.py" \
            --experience "$sim/.tools/IsaacLab-2.3.0/apps/isaaclab.python.headless.rendering.kit" "$@"
        ;;
    attempts|controls|drive|mechanisms)
        exec "$isaac_python" -u "$station_dir/m1_calibration.py" "$@" \
            --experience "$sim/.tools/IsaacLab-2.3.0/apps/isaaclab.python.headless.kit"
        ;;
    *)
        echo 'Usage: run_m1.sh verify --output DIR [--scene USD] [--visual-frames N] | {controls,attempts,drive,mechanisms} SCENE DIR [options]' >&2
        echo '       run_m1.sh m2-startup --envs 1 --stock {sparse,mixed,dense} --scene USD --output DIR' >&2
        exit 2
        ;;
esac
