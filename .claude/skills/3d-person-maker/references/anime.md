# アニメ調の全身を作る

絵から顔を自動で読み、髪・体型・服は用意済みの部品から選んで絵に合わせる。できるのは VRM 1.0（骨、表情、口の形、視線、揺れる髪とスカート入り）。写実寄りの全身と違い、絵を貼るのではないので、似るのは顔・色・輪郭まで。画像生成は使わない（正面の絵がないときだけ1枚）。

`A` は `<取得したリポジトリ>/model/anime`。Python に `pip install numpy scipy pillow numba onnx onnxruntime` が要る。

- **読めるもの**：顔の22項目と、肌・瞳・眉・髪の色
- **選ぶもの**：髪型 `bob` `long` `ponytail` `short` `sidetail` `twintails`、体型、服（トップス・スカート・ズボンの長さ、ゆとり、ひだ、線、色）。靴は決まったブーツだけ
- **作れない**：子ども向けの体型、鎧、帽子、羽や尾、髪型一覧から遠い髪、上着の前あき
- 既存作品のキャラクターそのものは作らない。題材だけ借りた別人にする

## 1. 正面の絵を用意する
正面を向き、目が開き、口が閉じ、眉が見える絵。斜めの絵や眉が隠れた絵しかなければ、`python3 <このスキル>/scripts/draw.py edit` で「同じ人物の正面の立ち姿、無地の薄い灰色の背景、腕を少し開く、靴まで入れる」と描き直す。描けるスキルがあるかは、SKILL.md の「画像生成の確認」で先に見る。使えなければ三面図（正面の1枚だけでもよい）をもらえないか聞き、それもなければ、手元の絵で読める項目だけ読み、残りは絵を見て `face.json` に手で書く。推測した項目を最後に伝える。

## 2. 顔を読む
```bash
python3 A/reader.py 絵.png --box 左,上,幅,高さ --check read.jpg face.json     # 頭と首が入る四角。約1分
```
`read.jpg`（絵・できた顔・重ね）を見る。`doubts` に理由が出た項目は推測。初回は学習済みモデルを取りに行く。`429 Too Many Requests` で止まったら1分おいてやり直す。

## 3. 設定ファイルを書く
`A/characters/` から髪と服が近い1人を写し、`face.json` の `face` `brow` `hair_colours` を入れる。項目の意味は `A/character.py` と `A/sewing.py` の先頭。`clothes` は内側から順に書く。スカートに入れたブラウスは、スカートを先に、ブラウスの裾をスカートの上端より少し上（約25mm）にすると、腰の線がきれいに出る。

## 4. 並べて直す
```bash
python3 A/compare.py character.json 絵.png compare.jpg               # 約15秒（軽い版）
python3 A/compare.py character.json 絵.png compare.jpg --level standard --vrm 名前.vrm      # 仕上げ
```
絵と、前・横・後ろのモデルが、100mmごとの目盛りつきで並ぶ。見る順：

1. あごの高さ（合わなければ `body` の `legs`、`trunk`）
2. 腰と裾の高さ。目盛りの差のぶんだけ `length` などを動かす。`waist` と `hem` は配達員の体での高さなので、目盛りの値をそのまま書かない
3. 肩・腰の幅（`shoulders` `waist` `hips`）、スカートの広がり（`flare`）、袖のふくらみ（`sleeve_ease` を大きく、`cuff` を小さく）
4. 髪型と色

3〜4回で切り上げる。

## 5. 渡す
`.vrm` と `compare.jpg`。回して見るページは `node A/pack_viewer.mjs 名前.vrm page.html`（`npm i --no-save three @pixiv/three-vrm esbuild` のあと）。伝えること：髪型・体型・服は近いものを選んで合わせたこと、手本と違う所（髪の房の硬さ、靴、襟の形など）。

VRChatで使いたいと言われたら、続けて `vrchat.md`。
