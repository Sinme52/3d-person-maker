# 写実寄りの全身を作る

胸像（SKILL.md の手順1〜10）→ 灰色の人形 → 衣装の設計図 → 寸法の読み取り → 骨入りの全身、の順に進む。体の形は Human Base Meshes（CC0、初回に自動で取得）の成人の体を、設計図の輪郭と面の向きに合わせて変形したもの。

- **作れる**：成人の男女。上着（または前の閉じたシャツ）＋ズボン＋くるぶしまでの靴。身長は男性 約161〜198cm、女性 約150〜185cm（範囲を外れると `new` が止まって言う）
- **作れない**：子ども、極端な体型、帽子や手に持つ物、膝より長いブーツ
- **例を写して手で直す**：ロングコートは `reference/captain`（`model/figure/make.sh`）、肩の出たドレスは `reference/pianist`（`make_gown.sh`、`person.py new --kind gown`）。寸法の自動読み取りは効かないので、時間がかかると先に伝える

`P` は `python3 <取得したリポジトリ>/model/figure/person.py`、`WORK` は作業フォルダ。Python に `pip install bpy numpy scipy scikit-image pillow onnxruntime numba` が要る（bpy は Python の版が決まっている。入らなければ https://pypi.org/project/bpy/ で合う版を見る）。画像生成は全身で3枚使う（胸像の分とは別）。

## 1. 胸像
SKILL.md の手順1〜10を通す。全身にするときに大事なこと：

- 元の絵が全身なら、頭と肩を切り出して胸像の元の絵にする
- 服は必ず手順10（`wear`）で絵から作る。**襟は胸像のものがそのまま全身に使われる**。`face view face.json --at bust` を 0 / 40 / 90 / 180 で見て、襟が破れていたり首の肌が突き出ていたら、首を細くして（`face set face.json neck_w=-4 m_scm=0`）`wear` をやり直す。首は襟より細くないといけない
- 最後に `face glb face.json --speech`（口の形と、喜び・怒り・悲しみ・楽しみ・驚きの表情入り。この5つは全身にも引き継がれる）。`face.json` は真顔にしておく。表情の値が入っていると、その上に重なる

## 2. 灰色の人形
```bash
P new WORK --bust bust.glb --sex male --height 1780 --name engineer      # 身長は靴を除いたmm。約20秒
```
絵に身長の手がかりがなければ、頭の大きさと全身の比から決め、推測だと伝える。

## 3. 設計図を描く
`references/figure-design-prompt.txt` の `< >` を元の絵に合わせて埋める。元の絵に写っていない所（背中、靴など）はここで決まるので、決めたことを後で伝える。
```bash
python3 <gpt-image>/scripts/gpt_image.py edit --image 元の絵.png --image WORK/guide1.png --size 3840x2160 --prompt "…" --name design
# できた絵を WORK/ref/design.jpg に JPEG（品質95）で置く
P hand WORK
```
画像生成に断られたとき：灰色の人形が裸に見える、傷や血のある顔が暴力に見える、の2つが多い。指示文の先頭に「服屋のマネキンに衣装を着せる資料」と書き、傷は絵に入れずに進める。人形そのものが断られるなら、`ref/char.json` に `dress` を書いて無地の服を着せる（書き方は `reference/zombie/char.json`）。同じ文のまま何度も送り直さない。

絵を使う前に見る：3つの姿の位置と大きさが人形と同じか、裾・袖口・靴の高さが3つでそろっているか、左右のポケットが逆でないか、腕と胴のあいだに背景が見えるか。`hand` は次を自動で直すので、絵を手で塗り替えない（描いたままの絵は `ref/design_as_drawn.jpg` に残る）。

- 頭の位置と大きさ。ずれを画素で出す。5を超えたら描き直す（2回まで）
- 靴底の高さ。3つの姿で違っても、首から下の縦の長さを合わせて床にそろえる
- 白い靴や白いファスナーのように、背景に近い色の所があれば、背景を色のついたものに置きかえる（「the background is now …」と出る）。`ref/design.jpg` を見て、背景が人物に食い込んでいたら、設計図を濃いめの色の背景で描き直す
- 横の絵で、手前の靴の上や前に見える奥の靴。寸法を読むときに除く

## 4. 手と、腕のない横の絵
`hand` が作った2枚を下敷きに、2枚同時に描いてよい。
```bash
… edit --image WORK/hand_guide.png --image 元の絵.png --size 2048x2048 --prompt "figure-hand-prompt.txt を埋めた文"   # → WORK/ref/hand.jpg
… edit --image WORK/side_in.png --size 1200x2160 --prompt "figure-side-prompt.txt を埋めた文"                      # → WORK/ref/side.jpg
```
横の絵は、腕が消えていて、背中・胸・裾の線が元のままなら良い。

## 5. 寸法を読む
```bash
P read WORK      # 数秒。marks.json と check.jpg、check_close.jpg
```
2枚を Read で見る。赤い線が、上着の裾、ズボンの裾、袖口、襟の付け根にあるか。緑の線が手前の靴の輪郭に沿うか（奥の靴ではなく）。違うものだけ `marks.json` の `"fixed"` に正しい高さ（mm）を書いて `read` をもう一度。例：`"fixed": {"jacket_hem_front": 917}`、襟は `"collar": [[0,1519,72], …, [180,1541,62]]`（首のまわりの角度、高さ、首の中心からの距離）。上下の服が似た色だと読めないので、その注意が出たら自分で読む。「their upper outline could not be read」と出たら、靴の形だけは例のもの（大きさは絵に合わせる）になる。

## 6. 組み立てて見る
```bash
P make WORK      # 4コアで約10分。時間切れを避けるため、裏で動かして log を見る
P show WORK      # 約1分。compare.jpg（設計図と並べる）、poses.jpg（立つ・歩く・手を振る）、head.jpg、faces.jpg（5つの表情）
```
`WORK/out/<名前>_web.glb`（約30MB、渡す用）と `<名前>_full.glb` ができる。直すのは次の順。面の向きの計算は絵が変わらなければ飛ばすので、2回目からは速い。

1. 裾や袖の下に別の色の帯：`marks.json` の高さ
2. 襟が輪のように浮く、裾が垂れ布のように見える：`collar` の高さ。胸像の襟が外へ折れる所（自動で読む値）が基準で、下げすぎると垂れ布になる。襟の縁そのものが破れていれば手順1へ
3. 腕を上げたときの脇：`poses.jpg` の手を振る姿で、袖の下側と胴の横が**1本のなだらかな曲線**でつながるか見る（上着で手を振る人の写真と並べると分かる）。袖の下に布が垂れる・裂けるなら、まず `ref/char.json` の `arm`（腕と胴の境目。高さと、中心からの距離）を直す。境目が合っていれば `underarm`（脇から何mmまでをなだらかにつなぐか、標準160）を変える。`make` の最後に出る袖の凹みの測定で `DENT` が付いたら、その動きを後ろと斜め後ろからも見る（正面の `poses.jpg` では分からない）。肩先の段や二の腕の深いしわが残っていれば、`folds`（残してよいしわの深さ、標準1.5mm）を下げる。袖の内側の黒いしみは `inner_sleeve`（内側の明るさの下限、標準 .86）で薄くなる
4. 布に肌色や別の色のしみ：`char.json` の `not`（その部品にない色の範囲）。朱色やオレンジのように肌の範囲に入る上着は、`read` が上着と肌の色を `tell` に書いて見分ける。「coat and skin have nearly the same colour」と出たら見分けられていないので、上着の胸とおなかをよく見る
5. 頬がこけた顔で歯ぐきが頬から出る：胸像の `fat` を下げすぎている（-25 で出て、-8 で消えた例がある）。手順1で直す
6. 額の生え際が切り絵のように見える：`char.json` の `hairfade`（髪を肌へ薄く消す幅、mm。ゾンビで使った値しか確かめていない）

7. `faces.jpg` で、まぶたから眼球が出る、生え際で肌が髪を突き抜ける、口の端が裂けるものがないか。強すぎる・弱すぎる表情は、リポジトリの `editor/speech.js` の `FEELINGS` を変えて、手順1の最後の書き出しからやり直す。「no expressions in this bust」と出たら、胸像が古い書き出しなので `face glb --speech` をやり直す

3回直しても残るものは、残る弱点として伝える。

## 7. 渡す
`compare.jpg`・`poses.jpg`・`faces.jpg` を見せ、`_web.glb` を渡す。動きは立つ・歩く・手を振る・見回す・表情を順に見せる（`feel`）、骨は指まで入っている。表情はモーフ `happy`・`angry`・`sad`・`relaxed`・`surprised` で、その名前を持つ面を全部同じ値にする（口の形やまばたきに重ねてよい）。ブラウザで回して見るページは `model/figure/viewer/`（リポジトリの README「回して見るページ」）。伝えること：体つきと胸から下の服は画像生成AIの推測であること、決めた身長、残った弱点。

VRChatで使いたいと言われたら、続けて `vrchat.md`。
