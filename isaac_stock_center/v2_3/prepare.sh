#!/usr/bin/env bash
# Derive a new executable from the measured timing snapshot. Preserve every previous trial.
set -euC
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
intake=outputs/isaac_stock_center_v2/intake
src=$intake/cpu_source
dest=$1
(cd "$src" && sha256sum --quiet --check ../cpu_source.sha256)
mkdir "$dest"
cp -p "$src"/*.py "$src"/*.sh "$dest/"
patch --batch --forward --fuzz=0 -d "$dest" -p1 < "$here/stack.patch"
(cd "$dest" && sha256sum *.py *.sh) > "$dest.sha256"
