#!/usr/bin/env bash
# Run only in the two simulators. Refuse slots outside the calibrated layout.
set -euo pipefail
if (( $# != 3 )); then
    echo "Usage: bash run.sh mark|survey|isaac AG4 BE4" >&2
    exit 2
fi
kind=$1
here=$(cd "$(dirname "$0")" && pwd)
original_path=$PATH
cache_before=${XDG_CACHE_HOME:-}
tmp_before=${TMPDIR:-}
source "$here/env.sh"
rel=$run/release
catalog=$rel/side_map.json
pair=$(python "$here/order_args.py" "$catalog" "$2" "$3")
read -r src dst pu pv du dv <<< "$pair"
stamp=$(date -u +%Y%m%dT%H%M%S%N)
name=handoff_${kind}_${src}_${dst}_${stamp}
args=(--clicks "$pu" "$pv" "$du" "$dv")
printf 'D415 %s (%s, %s) -> %s (%s, %s)\n' "$src" "$pu" "$pv" "$dst" "$du" "$dv"
mkdir -p "$run/runs"
logdir=$run/runs/$name
if [[ $kind == mark ]]; then
    python -m handoff_v5.rgb "$rel/side_360.png" "$logdir" "${args[@]}"
    echo "$logdir/side.png"
    exit
fi
( cd "$rel" && sha256sum --check --quiet actors.sha256 release.sha256 )
pick=$rel/pick_actor.pt
place=$rel/place_actor.pt
export STATION_GPU=$gpu
case "$kind" in
    survey|isaac)
        export STATION_VERSION=$isim/isaac_stock_center/handoff_v5
        export PATH=$original_path
        unset MUJOCO_GL MUJOCO_EGL_DEVICE_ID XDG_CACHE_HOME TMPDIR
        if [[ -n $cache_before ]]; then export XDG_CACHE_HOME=$cache_before; fi
        if [[ -n $tmp_before ]]; then export TMPDIR=$tmp_before; fi
        scene=outputs/handoff_20261217/usd06/take_A.usda
        mode=acceptance
        until=place
        if [[ $kind == survey ]]; then mode=short; until=survey; fi
        bias=$(cat "$rel/seat_bias_mm.txt")
        trial=outputs/isaac_stock_center_v2/$name
        echo "Isaac Sim GPU $gpu"
        echo "$PWD/$trial"
        bash "$STATION_VERSION/trial.sh" "$mode" "$name" --scene "$scene" --seed 0 \
             --source "${src:0:1}/${src:1}" --destination "${dst:0:1}/${dst:1}" \
             --until "$until" --video --pick-actor "$pick" --place-actor "$place" \
             --seat-bias-mm "$bias" "${args[@]}"
        if [[ $kind == isaac ]]; then bash "$here/isaac_verify.sh" "$trial"; fi
        ;;
    *) exit 2 ;;
esac
