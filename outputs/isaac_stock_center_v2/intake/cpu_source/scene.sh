#!/usr/bin/env bash
# Generate a fresh standalone composition using the same registered hardware.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
src=$1 dst=$2
name=outputs/isaac_stock_center_v2/scenes/${src/\//}_${dst/\//}
mkdir -p "$(dirname "$name")"
set -C
"$here/offline.sh" station --tips stock --source "$src" --destination "$dst" \
    --base isaac_stock_center/v1/top/station_top_camera.usda --out "$name.usdc" > "$name.json"
sed "s/stock_top.usdc/$(basename "$name").usdc/" isaac_stock_center/v1/visual.usda > "$name.usda"
sha256sum "$name".{usda,usdc} > "$name.sha256"
cat "$name.json"
