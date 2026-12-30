#!/bin/bash
# model/figure/make_suit.sh human_base_meshes_bundle.blend bust.glb reference/pilot [out folder]     a figure in jacket and trousers; python as in make.sh
# the reference folder holds char.json (all measures of the character) and the pictures design.jpg, side.jpg, hand.jpg
set -e
here=$(cd "$(dirname "$0")" && pwd); blend=$(realpath "$1"); bust=$(realpath "$2"); ref=$(realpath "$3"); out=${4:-$here/../../out/$(basename "$ref")}; PY=${PY:-python3}
mkdir -p "$out/img"; cp "$ref"/*.jpg "$out/img/"; cp "$ref/char.json" "$out/"; cp "$bust" "$out/bust.glb"; cd "$out"
run() { local log=log_$1_$(basename "${2:-all}").txt; echo "== $*"; "$PY" "$here/$1.py" "${@:2}" > "$log" 2>&1 || { tail -20 "$log"; exit 1; }; }
run body "$blend"; run guide; run bare
run masks far & a=$!; run hand & b=$!; wait $a; wait $b
normals() { local now; now=$(cat "$1" "$here/normals.py" | sha256sum); [ -f "$2" ] && [ "$now" = "$(cat "$2.sum" 2>/dev/null)" ] && return 0; run normals "$1" "$2" fine; echo "$now" > "$2.sum"; }      # the slowest step (4 minutes): again only for another picture
normals img/design.jpg nrm.npz & a=$!; normals img/bare.jpg nrmb.npz & b=$!; wait $a; wait $b
run handguide; run suit; run boot2; run parts_suit; run unwrap; run fit_suit
run paint_suit top & a=$!; run paint_suit low & b=$!; run paint_suit hand & c=$!; wait $a; wait $b; wait $c
run tone; run joints; run eyes; run rig_suit; run export
"$PY" "$here/dents.py" || echo "a dent in a sleeve: look at the arms from behind (README)"
ls -l ./*_full.glb ./*_web.glb
