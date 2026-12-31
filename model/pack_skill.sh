#!/bin/bash
# Put the editor into a copy of the 3d-person-maker skill, ready to be packaged: ./pack_skill.sh OUTDIR  ->  OUTDIR/3d-person-maker
set -euo pipefail
cd "$(dirname "$0")/.."; out="$1/3d-person-maker"; [ ! -e "$out" ] || { echo "$out exists already"; exit 1; }
mkdir -p "$out/assets/editor"; cp -R .claude/skills/3d-person-maker/. "$out/"; rm -rf "$out/scripts/__pycache__"
cp editor/{index.html,speech.js,toon.js,face.glb,eyes_a.png,eyes_b.png,front.jpg,side.jpg} "$out/assets/editor/"; cp LICENSE NOTICE.md "$out/"; echo "$out"
