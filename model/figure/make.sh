#!/bin/bash
# model/figure/make.sh human_base_meshes_bundle.blend bust.glb [out folder]     (python: PY=..., needs bpy numpy scipy scikit-image pillow onnxruntime)
set -e
here=$(cd "$(dirname "$0")" && pwd); blend=$(realpath "$1"); bust=$(realpath "$2"); out=${3:-$here/../../out/captain}; PY=${PY:-python3}
mkdir -p "$out/img"; cp "$here"/../../reference/captain/*.jpg "$out/img/"; cp "$bust" "$out/bust.glb"; cd "$out"
run() { local log=log_$1_$(basename "${2:-all}").txt; echo "== $*"; "$PY" "$here/$1.py" "${@:2}" > "$log" 2>&1 || { tail -20 "$log"; exit 1; }; }
run body "$blend"; run guide
run masks & a=$!; run normals img/design.jpg nrm.npz & b=$!; run compose & c=$!; run hand & d=$!; wait $a; wait $b; wait $c; wait $d
run handguide; run layer1; run layer1b; run skirt; run boot; run parts; run unwrap; run fit
run paint top & a=$!; run paint low & b=$!; run paint hand & c=$!; wait $a; wait $b; wait $c
run tone; run joints; run eyes; run rig; run export
"$PY" "$here/dents.py" || echo "a dent in a sleeve: look at the arms from behind (README)"
ls -l captain_full.glb captain_web.glb
