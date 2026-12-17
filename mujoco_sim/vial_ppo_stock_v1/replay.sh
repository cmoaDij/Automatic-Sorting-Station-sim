#!/usr/bin/env bash
# Extract the portable archive before using this entry point.
set -euo pipefail
if [[ ( "$#" != 4 || "$1" != direct ) && ( "$#" != 5 || "$1" != scan ) ]]; then
    echo 'Usage: bash replay.sh direct AB2 BJ9 new_output_dir' >&2
    echo '       bash replay.sh scan AB2 BB2 new_output_dir 152.75' >&2
    exit 2
fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cache="$here/cache"
mkdir -p "$cache/tmp" "$cache/home"
export TMPDIR="$cache/tmp" XDG_CACHE_HOME="$cache/home" HOME="$cache/home"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl __GL_SHADER_DISK_CACHE_PATH="$cache/home" CUDA_CACHE_PATH="$cache/cuda"
(cd "$here" && sha256sum --quiet -c SHA256SUMS)
if [[ ! -d "$cache/runtime" ]]; then
    staging=$(mktemp -d "$cache/unpack.XXXXXXXX")
    tar -xzf "$here/D415_runtime.tar.gz" -C "$staging"
    mv -T "$staging" "$cache/runtime"
fi
runtime="$cache/runtime"
export PYTHONPATH="$runtime/mujoco_sim:$runtime/tasks/automatic_sorting_station:$here/src${PYTHONPATH:+:$PYTHONPATH}"
args=(--tips stock --source "$2" --destination "$3" --pick "$here/actors/pick_actor.pt" --out "$4" --record)
if [[ "$1" == direct ]]; then
    exec python -P -m vial_ppo_stock_v1.evaluate "${args[@]}" --place "$here/actors/direct_place_actor.pt"
fi
exec python -P -m vial_ppo_stock_v1.scan_evaluate "${args[@]}" --place "$here/actors/scan_place_actor.pt" \
    --scanner "$here/actors/scanner_actor.pt" --angle "$5"
