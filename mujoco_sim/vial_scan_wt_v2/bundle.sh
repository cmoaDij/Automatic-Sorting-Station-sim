#!/usr/bin/env bash
# Launch from the experiment output root after sourcing env.sh.
set -euo pipefail
src=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
archive=wrist_top_ppo.tar.gz
dest="$OUT/wrist_top"
test ! -e "$archive"
mkdir "$dest"
mkdir -p "$dest/actors" "$dest/src"/{vial_ppo_v1,vial_ppo_v2,vial_ppo_stock_v1,vial_scan_wt_v2}
cp ../m2_d415_side_v1/D415_runtime.tar.gz "$dest"
cp "$src"/vial_ppo_v1/{__init__,vision}.py "$dest/src/vial_ppo_v1"
cp "$src"/vial_ppo_v2/{__init__,learn}.py "$dest/src/vial_ppo_v2"
cp freeze03/vial_ppo_stock_v1/{__init__,network,motion,sensor,episode,evaluate,reader,scan_pixels,scan_route,scan_setup}.py "$dest/src/vial_ppo_stock_v1"
cp freeze03/vial_scan_wt_v2/{__init__,bearing,registered,vision,simulation,top_route,orient_evaluate}.py "$dest/src/vial_scan_wt_v2"
cp freeze03/vial_ppo_stock_v1/versions.txt "$dest"
cp "$src/vial_scan_wt_v2/replay.sh" "$dest"
cp "$src/vial_scan_wt_v2/portable.md" "$dest/README.md"
cp "$BASE/pick_stroke01/actor.pt" "$dest/actors/pick_actor.pt"
cp "$BASE/place_align01/actor.pt" "$dest/actors/direct_place_actor.pt"
cp register01/actor.pt "$dest/actors/scanner_actor.pt"
cp rackfit01/actor.pt "$dest/actors/scan_place_actor.pt"
cp "$BASE/grid01/orders.csv" "$dest/direct.csv"
cp grid03/orders.csv "$dest/scan.csv"
cp verify_top.json "$dest"
(
    cd "$dest"
    find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum --quiet -c SHA256SUMS
)
tar -czf "$archive" wrist_top
sha256sum "$archive"
