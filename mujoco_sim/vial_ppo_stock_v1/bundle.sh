#!/usr/bin/env bash
# Run from the original leaf experiment directory with env.sh sourced.
set -euo pipefail
dest="$OUT/portable"
mkdir "$dest"
mkdir -p "$dest/actors" "$dest/src/vial_ppo_v1" "$dest/src/vial_ppo_v2"
cp ../m2_d415_side_v1/D415_runtime.tar.gz "$dest"
cp "$src"/vial_ppo_v1/{__init__,vision}.py "$dest/src/vial_ppo_v1"
cp "$src"/vial_ppo_v2/{__init__,learn}.py "$dest/src/vial_ppo_v2"
cp -r "$src/vial_ppo_stock_v1" "$dest/src"
cp "$src/vial_ppo_stock_v1"/{replay.sh,versions.txt} "$dest"
cp "$src/vial_ppo_stock_v1/portable.md" "$dest/README.md"
cp pick_stroke01/actor.pt "$dest/actors/pick_actor.pt"
cp place_align01/actor.pt "$dest/actors/direct_place_actor.pt"
cp scanner_ppo01/actor.pt "$dest/actors/scanner_actor.pt"
cp post_place02/actor.pt "$dest/actors/scan_place_actor.pt"
cp grid01/orders.csv "$dest/direct.csv"
cp scan_grid01/orders.csv "$dest/scan.csv"
cp verify.json "$dest/"
(
    cd "$dest"
    find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum --quiet -c SHA256SUMS
)
tar -czf stock_v4_ppo.tar.gz portable
sha256sum stock_v4_ppo.tar.gz
