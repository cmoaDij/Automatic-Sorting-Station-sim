# Source in bash from the project checkout. Use a private unpacked V4/D415 runtime.
set -eo pipefail
src=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export BASE="$(dirname "$src")/outputs/m2_stock_rgb_ppo_v1"
export OUT="$(dirname "$src")/outputs/m2_scan_wrist_top_v2"
export RUNTIME="$BASE/runtime/mujoco_sim"
export HOME="$OUT/private/home" TMPDIR="$OUT/private/tmp" XDG_CACHE_HOME="$OUT/private/cache"
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE PYTHONUNBUFFERED=1
export __GL_SHADER_DISK_CACHE_PATH="$XDG_CACHE_HOME" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PATH="$src/.venv/bin:$PATH:/root/workspace/automatic-sorting-station-env/bin"
export PYTHONPATH="$RUNTIME:$RUNTIME/../tasks/automatic_sorting_station:$src:$src/.m2_deps:/opt/conda/lib/python3.11/site-packages"
mkdir -p "$OUT/logs" "$TMPDIR" "$HOME" "$XDG_CACHE_HOME"
cd "$OUT"

probe() {
    local tag=$1
    shift
    local start=$(date +%s%N) code=0
    mkdir "$OUT/logs/$tag"
    timeout -k 2s 56s "$@" >"$OUT/logs/$tag/log.txt" 2>&1 || code=$?
    printf 'exit=%s wall_ms=%s\n' "$code" "$((($(date +%s%N)-start)/1000000))" | tee "$OUT/logs/$tag/time.txt"
    tail -c 1900 "$OUT/logs/$tag/log.txt"
    return "$code"
}
