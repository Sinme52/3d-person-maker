#!/bin/bash
# Pack everything into a plugin for Claude: ./pack_plugin.sh OUTDIR [version]  ->  OUTDIR/3d-person-maker-plugin.zip
# Only files that are committed go in. The whole skill lies in one folder, so nothing has to be fetched later.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p "$1"; dest=$(realpath "$1"); zip="$dest/3d-person-maker-plugin.zip"; version=${2:-1.3.0}
[ ! -e "$zip" ] || { echo "$zip exists already"; exit 1; }
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT; mkdir "$tmp/src"; git archive HEAD | tar x -C "$tmp/src"; src="$tmp/src"
root="$tmp/plugin"; skill="$root/skills/3d-person-maker"; mkdir -p "$root/.claude-plugin" "$root/skills" "$skill/assets/editor"
cp -R "$src/.claude/skills/3d-person-maker/." "$skill/"; rm -rf "$skill/evals"
cp "$src"/editor/{index.html,speech.js,toon.js,face.glb,eyes_a.png,eyes_b.png,front.jpg,side.jpg} "$skill/assets/editor/"
cp -R "$src/model" "$src/reference" "$skill/"; rm -f "$skill"/model/pack_*.sh "$skill"/reference/knight_*
cp "$src/LICENSE" "$src/NOTICE.md" "$root/"; cp "$src/LICENSE" "$src/NOTICE.md" "$skill/"
cat > "$root/.claude-plugin/plugin.json" <<J
{
  "name": "3d-person-maker",
  "displayName": "3D人物メーカー",
  "version": "$version",
  "description": "画像や文章から3Dの人物モデルを作る。胸像と表情、写実寄りの全身（骨・動き入りGLB）、アニメ調の全身（VRM）。全身はVRChat用にも書き出せる。Turn a picture or a description of a person into a 3D character.",
  "author": {"name": "Sinme52"},
  "homepage": "https://github.com/Sinme52/3d-person-maker",
  "repository": "https://github.com/Sinme52/3d-person-maker",
  "license": "MIT",
  "keywords": ["3d", "character", "avatar", "glb", "vrm"]
}
J
cat > "$root/README.md" <<'J'
# 3D人物メーカー

画像や文章から、3Dの人物モデルを作るプラグインです。「この画像を3Dの人物にして」のように頼みます。

- **胸像**：表情と口の形つき。スライダーで直せます（GLB）
- **写実寄りの全身**：骨、立つ・歩く・手を振る動き、喜怒哀楽の表情つき（GLB）
- **アニメ調の全身**：VRM 1.0
- **VRChat用**：上の全身を、Unityに入れる `.unitypackage` へ書き出し（PC向け。表情は手の形とメニューで変えられます）

三面図などを描くときは、画像生成のスキル（`gpt-image` や `nano-image`）を使い、その API 料金がかかります。どちらもなければ、三面図をいただくか、画像生成なしの簡単な服で作ります。深度の推定モデル（1.4GB）などは、初めて使うときに配布元から取得します。

コードは MIT License です。対象外の素材と、残していただく出典の表示は [NOTICE.md](NOTICE.md) にあります。最新版：https://github.com/Sinme52/3d-person-maker
J
(cd "$root" && python3 - "$zip" <<'P'
import os, sys, zipfile
with zipfile.ZipFile(sys.argv[1], 'w', zipfile.ZIP_DEFLATED) as z:
    for d, ds, fs in os.walk('.'):
        ds.sort()
        for f in sorted(fs):
            p = os.path.normpath(os.path.join(d, f)); i = zipfile.ZipInfo(p, (2026, 1, 1, 0, 0, 0)); i.compress_type = zipfile.ZIP_DEFLATED; i.external_attr = (0o755 if p.endswith('.sh') else 0o644) << 16
            z.writestr(i, open(p, 'rb').read())
P
)
echo "$zip"
