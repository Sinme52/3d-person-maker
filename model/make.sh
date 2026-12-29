#!/bin/sh
# Rebuild the knight: ./make.sh [python with bpy, numpy, scipy, scikit-image, pillow, matplotlib]
# The light model and the viewer's copy need @gltf-transform/cli (npx fetches it).
set -e
cd "$(dirname "$0")"
PY=${1:-python3}; OUT=../out/knight; mkdir -p $OUT/viewer; TMP=$(mktemp -d)
$PY export.py model
rm -f $OUT/knight.blend1
mv $OUT/knight.glb "$TMP/full.glb"
G="npx --yes @gltf-transform/cli@4"
$G weld "$TMP/full.glb" "$TMP/a.glb"
$G simplify "$TMP/a.glb" "$TMP/b.glb" --ratio 0.3 --error 0.0004
$G prune "$TMP/b.glb" $OUT/knight.glb
$G meshopt $OUT/knight.glb $OUT/viewer/knight.glb --level medium
rm -r "$TMP"
