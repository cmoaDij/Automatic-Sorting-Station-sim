#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
sim=$(dirname "$here")
(cd "$here" && sha256sum --quiet -c SHA256SUMS)
export PYTHONPATH="$sim:$sim/../tasks/automatic_sorting_station"
export FAST="$sim/.cache/v4"
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -P -m vial_fast_rgb_v1.run --tips stock "$@"
