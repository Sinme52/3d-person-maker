#!/bin/bash
# model/figure/make_gown.sh human_base_meshes_bundle.blend bust.glb reference/pianist [out folder]     a figure in a dress, with bare arms, shoulders and legs; python as in make.sh
# the reference folder holds char.json (all measures of the character) and the pictures design.jpg, side.jpg, hand.jpg
set -e
here=$(cd "$(dirname "$0")" && pwd); blend=$(realpath "$1"); bust=$(realpath "$2"); ref=$(realpath "$3"); out=${4:-$here/../../out/$(basename "$ref")}; PY=${PY:-python3}
mkdir -p "$out/img"; cp "$ref"/*.jpg "$out/img/"; cp "$ref/char.json" "$out/"; cp "$bust" "$out/bust.glb"; cd "$out"
run() { local log=log_$1.txt; echo "== $*"; "$PY" "$here/$1.py" "${@:2}" > "$log" 2>&1 || { tail -20 "$log"; exit 1; }; }
run body "$blend"; run pose; run gown; run skin
run guide          # guide1.png: the figure to paint the design on
run barehand; run handguide; run parts_gown; run unwrap; run joints; run eyes
run paint_gown & a=$!; run rig_gown & b=$!; wait $a; wait $b
run export
"$PY" "$here/dents.py" || echo "a dent in a sleeve: look at the arms from behind (README)"
ls -l ./*_full.glb ./*_web.glb
