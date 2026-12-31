# 3d-person-maker

画像や文章から、3Dの人物モデルを作る Claude 用のスキルと、そのためのツール一式です。作れるものは3つあります。

| 作るもの | 形式 | 手順 |
|---|---|---|
| 顔・胸像（スライダーで直せる、表情と口の形つき） | 顔エディタ、GLB | [`SKILL.md`](.claude/skills/3d-person-maker/SKILL.md) |
| 写実寄りの全身（骨、立つ・歩く・手を振る動き、喜怒哀楽の表情、視線つき） | GLB | [`fullbody.md`](.claude/skills/3d-person-maker/references/fullbody.md) |
| アニメ調の全身 | VRM 1.0 | [`anime.md`](.claude/skills/3d-person-maker/references/anime.md) |

全身の2つは、VRChatのアバターとして使える形（FBX入りの `.unitypackage`）にも書き出せます（[`vrchat.md`](.claude/skills/3d-person-maker/references/vrchat.md)）。

![絵1枚から作った写実寄りの全身](docs/engineer.jpg)

## スキルとして使う

- **Claude Code**：このリポジトリを開くと、`.claude/skills/3d-person-maker/` がスキルとして読み込まれます。「この画像を3Dの人物にして」のように頼みます。
- **claude.ai と Claude のデスクトップアプリ**：`model/pack_plugin.sh 出力フォルダ` でできる zip を、「カスタマイズ」→「プラグイン」の「追加」からアップロードします。全身のコードまで入っています。
- **費用**：三面図などを描くのに画像生成のスキル（`gpt-image` や `nano-image`）を使い、その API 料金が別にかかります。どちらもこのリポジトリには入っていません。開始時に使えるほうを確かめ、`gpt-image`、`nano-image` の順に選びます。どちらも使えなければ三面図をいただけないか尋ね、それもなければ、画像生成なしで進めます（写実寄りの全身の服は、無地の上着・ズボン・靴になります）。
- **できないこと**：子ども、長いコートの自動化、動物、ロボットには対応していません。写実寄りの全身で自動化できているのは、成人の「上着とズボンと短い靴」です。

見本の絵の人物は、画像生成で作った架空の人です。

## ライセンス

コードと手順書は [MIT License](LICENSE) です。頭蓋骨と骨のデータ（BodyParts3D、CC BY 4.0）や見本の絵などは対象が異なります。範囲と、配るときに残す出典の表示は [`NOTICE.md`](NOTICE.md) にあります。

# 顔エディタ

骨格を土台にしてキャラクターの顔を編集する、ブラウザ用の画面です。1つの頭を全キャラクターで共有し、骨格・肉付き・髪・服・色でキャラクターを作り分けます。
髪型は13種類、服は9種類あります（[`docs/styles.png`](docs/styles.png) に新しいものの一覧）。
[`docs/heavy_knight_tuned.jpg`](docs/heavy_knight_tuned.jpg) は、重装の騎士の絵に時間をかけて合わせた例です（上段が参考・前回・今回）。
[`docs/starters.png`](docs/starters.png) は、最初から入っている6つのひな形（騎士、女性、男性、子ども、年配の女性、年配の男性）です。

- **仕組み**：顔の内側に頭蓋骨を収め、皮膚の各点を近くの骨に結び付けています。「骨」のスライダーは骨を動かし、皮膚がそれに付いて動きます。「肉」のスライダーは皮膚だけを動かし、骨にめり込む手前で止まります。
- **筋肉**：骨と皮膚のあいだに14種類の筋肉があります。「筋肉」の画面で発達の度合い（−60〜100%）を変えると、その上の皮膚が持ち上がります。
- **表情**：「表情」の画面で筋肉を縮めると（0〜100%）、皮膚が筋肉の付け根のほうへ引かれ、しわもできます。笑顔や驚きなどの型は、縮める筋肉の組み合わせです。
- **見本**：[`docs/muscles.jpg`](docs/muscles.jpg) は、筋肉の画面と表情の例です。
- **口**：「口を開ける」を上げると、下あごの骨と一緒に下の歯・舌・下唇が下がります。歯は実際の寸法をもとに、切歯・犬歯・小臼歯・大臼歯を上下14本ずつ形づくり、歯ぐきと上あごの内側も付けています。上の歯は唇、下の歯は下あごの骨と一緒に動きます。
- **話す**：「話す」の画面に、ひらがな・カタカナ・英語を入れると、それに合わせて口と舌が動きます（音は出ません）。日本語の「あいうえお」と「ん」、英語のフォニックス42音は、1音ずつ見ることもできます。口の形は22種類あり、見た目が同じ音（m・b・p など）は1つの形を共有します（[`docs/speech.jpg`](docs/speech.jpg)）。表情の上に重なるので、笑顔のまま話せます。
- **AIで使う**：`.claude/skills/3d-person-maker/` のスキルを使うと、参考画像からAIが値を決め、この画面で続きを直せる形で保存します。[`docs/skill_example.jpg`](docs/skill_example.jpg) は、重装の騎士の絵に合わせた例です（左から参考・モデル・重ね合わせ、下段は6方向）。
- **三面図と深度図**：スキルは、もらった絵に三面図がなければ画像生成で作り、髪が顔を隠しているときは髪を外した絵も画像生成で作り（[`docs/no_hair_example.jpg`](docs/no_hair_example.jpg)）、そこから正面・横・背面の深度図（mm単位）を作ります（`scripts/views.py`）。深度図の面とあごの輪郭に合うように、スライダーの値を自動で決めます（`face.mjs fit`、比較は [`docs/depth_fit_example.jpg`](docs/depth_fit_example.jpg)、あごの線は [`docs/jaw_example.jpg`](docs/jaw_example.jpg)）。[`docs/depth_example.jpg`](docs/depth_example.jpg) は重装の騎士の例です。
- **骨格の型**：「男性らしさ」「幼さ」「年齢」は、骨と肉のスライダーをまとめて動かします（`facekit.py` の `MACROS`）。各部位の調整はその上に重なります。
- **アニメ調**：「アニメ調」のボタンで、同じ顔の見せ方だけをアニメの絵のように切り替えます（[`docs/toon.jpg`](docs/toon.jpg)、左がオフ、右がオン）。影を段に分けて専用の色で塗り、輪郭線を付け、貼った絵の細かい陰影やしわを消します。形・値・保存・GLB書き出しは変わりません。「皮膚」の画面だけで使えます。
- **参考画像**：手持ちの画像を顔の横に並べられます。画像は開いているブラウザの中だけに保存され、送信されません。

## フォルダ

| 場所 | 内容 |
|---|---|
| `editor/` | ブラウザの画面。`index.html`、話す言葉の `speech.js`、アニメ調の描き方の `toon.js` と、読み込むデータ（`face.glb`、目の画像、騎士の三面図） |
| `model/` | 頭・骨・筋肉・髪・服・スライダーを作る Python スクリプト |
| `.claude/skills/3d-person-maker/` | AI が参考画像から人物モデルを作るスキル |
| `model/figure/` | 写実寄りの全身を作る Python スクリプト |
| `model/vrchat/` | 全身のモデルをVRChat用に書き出す Python と、Unityの中で組み立てる C# |
| `model/anime/` | アニメ調の全身キャラクターを作る Python スクリプト（顔エディタとは別の仕組み） |
| `reference/` | 騎士の三面図と装備図、アニメ調キャラクター（配達員）の三面図 |
| `docs/` | 見本の画像 |

## 動かす

```bash
node .claude/skills/3d-person-maker/scripts/face.mjs open   # http://localhost:8137 で画面を開く。保存先は faces.json
```

この方法なら、必要なものはすべて手元から読むので、インターネット接続は要りません（`editor/index.html` を別の場所に置く場合は three.js を CDN から読みます）。
Python 側は、Python 3.13 と `bpy`（5.3）、`numpy`、`scipy`、`scikit-image`、`pillow`、`matplotlib` を使います。
スキルを配る形にするには `model/pack_skill.sh 出力フォルダ` を実行します。

## 値の形

```json
{"values": {"male": 100, "bridge": 1.5},
 "look": {"hair": "short", "outfit": "shirt", "circlet": false, "colors": {"hair": "#3a2a22", "iris": "#6b4226", "cloth": "#3f5573"}}}
```

書かなかった項目は騎士の標準です。`colors` は `hair`、`brow`、`skin`、`iris`、`lip`（唇）、`lid`（まぶた）、`cloth`（服）、`trim`（服の差し色）、`lash`（まつ毛）、`liner`（アイライン）、`shadow`（アイシャドウ）で、書かなければ髪型や服ごとの標準色になります。`{スライダー名: 値}` だけの古い形も読めて、騎士の髪と服になります。

`look.lash` はまつ毛の種類です（`hair` 毛、`both` 線と毛、`none` なし。書かなければアニメ調の線）。目の縁の線、二重、瞳と、毛・アイライン・アイシャドウのスライダーは `model/lids.py` にあります。毛と化粧は、皮膚の点が持つ「まぶたの縁からの位置」（`face.glb` の `lid` と `root`）をもとに画面側で描くので、形や表情に付いて動きます。`model/character.py` が作るモデルには入りません（`face.mjs glb` には入ります）。

`look.skin` は肌と目に貼る絵の名前（`skins/….jpg`、`editor/skins/` に置く）です。絵は皮膚の展開図の上に描いてあり、形や表情を変えると皮膚と一緒に動きます。`look.bare` を true にすると貼りません。絵は 3d-person-maker スキルの `face.mjs paint` が三面図から作ります（例：[`docs/paint_example.jpg`](docs/paint_example.jpg)）。展開図は `model/skinmap.py` が作り、`face.glb` の `map` に入っています。

`look.wig` は参考画像から作った髪の名前（`hairs/….glb`、`editor/hairs/` に置く）です。3d-person-maker スキルの `face.mjs hair` が、髪のある三面図と髪を外した三面図、髪つきの深度図から作ります（例：[`docs/hair_example.jpg`](docs/hair_example.jpg)、写実寄りの絵から顔・髪・服を作った例：[`docs/captain_example.jpg`](docs/captain_example.jpg)、白髪と金髪：[`docs/hair_grey.jpg`](docs/hair_grey.jpg)、絵のつなぎ目の前後：[`docs/hair_seam.jpg`](docs/hair_seam.jpg)）。髪の点ごとに近くの皮膚の点8つと重みを持ち、形や表情を変えると付いて動きます。`look.plain` を true にすると `look.hair` の髪型に戻り、`look.wigc` は作ったときの髪色の設定で、`colors.hair` がこれと違うときだけ染めます。中身はこのエディタ専用の形式なので、ほかのソフトで使うときは `face.mjs glb` で書き出してください。

`look.wear` は参考画像から作った服の名前（`wears/….glb`、`editor/wears/` に置く）です。3d-person-maker スキルの `face.mjs dummy` が出す4方向の型紙に服を描かせ、`face.mjs wear` が立体にします（例：[`docs/wear_example.jpg`](docs/wear_example.jpg)）。無地のシャツの点に付いて動くので、首の太さや肩幅を変えると一緒に動きます。`look.stock` を true にすると一覧の服に戻ります。

## 3Dモデルにする

```bash
python model/character.py キャラ.json 出力フォルダ   # 頭と胸像の .blend / .glb / 4方向の画像
```

口が動くモデルは `face.mjs glb` で書き出します。

```bash
face.mjs glb キャラ.json --speech                 # 22種類の口の形と5つの表情をモーフターゲット（シェイプキー）として入れる
face.mjs glb キャラ.json --say "こんにちは"        # さらに、この言葉を話すアニメーションを入れる
```

騎士だけは全身を作れます。値を `model/face.json` に置き（なければ三面図に合わせた騎士の顔）、`model/make.sh python3` を実行すると、`out/knight/` に `.blend` と `.glb` ができます。`python model/export.py check` は、三面図（`reference/`）との輪郭の重なりを測ります。[`docs/knight_compare.jpg`](docs/knight_compare.jpg) は、三面図と並べた比較です（左から参考・色だけ・絵を貼ったもの）。

騎士には `reference/` の三面図と装備図をテクスチャとして貼ります（`model/picture.py`）。絵をモデルの形に合わせて少しずつ引き寄せてから貼り、絵に写っていない所は近くの同じ素材の色で埋めます。目・眉・まつ毛は絵より細かいので貼りません。結果は `out/knight/drawing/` に残り、形も絵も変わらなければ次から使い回します。`python model/export.py model plain` とすると、貼らずに書き出します。

## アニメ調のキャラクター

```bash
python model/anime/build.py out/courier.vrm      # 全身のモデル（VRM 1.0）。30秒ほどで終わり、bpy は要らない
npm i --no-save three @pixiv/three-vrm esbuild
node model/anime/pack_viewer.mjs out/courier.vrm out/courier.html   # 回して見られる1枚のページ
```

顔エディタの頭は骨格をもとにした写実的な形なので、スライダーだけではアニメの顔になりません。そこで、絵の輪郭から面を起こす別の作り方にしています。手本は、画像生成で作ったオリジナルの配達員（`reference/courier_head.png`、`reference/courier_body.png`）です。[`docs/anime_compare.jpg`](docs/anime_compare.jpg) は手本・顔エディタで作った場合・この作り方の比較、[`docs/anime_faces.jpg`](docs/anime_faces.jpg) は表情と口の形、[`docs/anime_poses.jpg`](docs/anime_poses.jpg) はポーズの例、[`docs/anime_round2.jpg`](docs/anime_round2.jpg) は最初の版と直した版の比較です。

- **入っているもの**：影が2段階の塗りと輪郭線（MToon）、人型の骨組み、表情13種（あいうえおとまばたきを含む）、視線（まぶたも動く）、髪・スカート・スカーフの揺れ。約7万ポリゴンです。
- **形の場所**：顔は `face.py`、髪は `hair.py`、体と服は `body.py`、色と模様は `paint.py`、骨は `skeleton.py`、書き出しは `vrm.py`。髪の影と線、上着のしわは、`drawing.py` が手本の絵から読み取って貼ります。髪の房や目の形は、手本の絵のピクセル座標で書いてあります。
- **手本との近さ**：全身の輪郭の重なりは、正面92%・横92%・背面93%です（重なった面積 ÷ 合わせた面積）。横は、肩と首を骨格に合わせたぶん、手本と少し違います。

### 首と骨格

```bash
python model/anime/bones.py out/bones.vrm                             # 骨が皮膚の中に収まっているかを確かめ、骨格だけのモデルを書き出す
python model/anime/bones.py model/anime/characters/walker.json        # 別のキャラで確かめる
node model/anime/pack_viewer.mjs out/courier.vrm out/courier.html out/bones.vrm     # ページに「骨」「骨と首の筋肉」の表示が付く
```

首は、人体の全身骨格をキャラクターの体に合わせ、その骨と首の筋肉に沿わせた形です。頭、首、肩は1枚の皮膚でつながっています。[`docs/anime_neck.jpg`](docs/anime_neck.jpg) は手本・以前の首・今の首、[`docs/anime_neck_bones.jpg`](docs/anime_neck_bones.jpg) は骨格と筋肉、[`docs/anime_neck_moves.jpg`](docs/anime_neck_moves.jpg) は首を動かした比較です。

- **骨格**：`bones.npz` に、頭蓋骨から足先までの骨、肋軟骨、首の筋肉7種が入っています。胴と頭は目印の点を合わせて曲げ、手足は関節から関節へ置いています。左右は対称です。作り直すときは `python model/anime/bonefit.py <BodyParts3Dのフォルダ>` です（bpy が要ります）。
- **曲がる位置**：首はいちばん下の首の骨（第7頸椎）の下、頭はいちばん上の骨（環椎）の上で曲がります。どちらも骨格から読み取った位置です。
- **確かめ方**：`bones.py` は、まっすぐ、うなずく（35度）、見上げる（32度）、振り向く（60度）、かしげる（30度）の5つで、頭から肩までの骨が皮膚の何mm下にあるかを測ります。鼻の骨だけは、どのキャラでも0.4〜1.9 mm 外に出ます（骨格が顔の設定に付いてこないため）。ほかの骨は皮膚の中にあります。
- **立ち方**：手本の絵は、首が胸の前寄りから生え、肩の関節が後ろすぎました。そこで、体の輪郭と骨を一緒に描いた解剖学の横向きの図（[女性](https://wellcomecollection.org/works/mtg8kmu5)、[男性](https://wellcomecollection.org/works/m2qghb4k)。J. Marshall, *A Rule of Proportion*、パブリックドメイン）から耳、首、肩、背中の前後の位置を測り、肩を17 mm 前へ、首の後ろの付け根を20 mm 後ろへ動かし、背中の上に丸みを付けました（`sewing.py` の `stand`）。どのキャラにも同じように効きます。[`docs/anime_stance_bones.jpg`](docs/anime_stance_bones.jpg) は図との比較、[`docs/anime_stance.jpg`](docs/anime_stance.jpg) は前後の比較です。
- **肩幅と脚の開き**：手本の絵のままだと、肩甲骨の幅が骨盤より狭く、膝と足が股関節より外に開いていました。実際の骨（BodyParts3D）と、骸骨の正面の図（[1836年の石版画](https://wellcomecollection.org/works/ry58kfpm)、Wellcome Collection）に合わせ、肩を片側22 mm 広げ、鎖骨と肩甲骨を16 mm 高くし、膝を20 mm、足首を32 mm 内側へ寄せました（`sewing.py` の `WIDER`・`HIGHER`・`close`）。頭の大きさと、やや長い脚は、アニメ調の体型として手本のまま残しています。前後の比較は [`docs/anime_balance.jpg`](docs/anime_balance.jpg) です。
- **男性と女性**：同じ基準で描かれた男女の正面の図（J. Marshall の[女性](https://wellcomecollection.org/works/qe9xr2w9)、[男性](https://wellcomecollection.org/works/kra78np3)）で測ると、骨盤の幅に対する肩幅は男性1.28倍、女性1.17倍でした。米国の成人の計測（NHANES III、[表54](https://webarchive.library.unt.edu/eot2008/20081024180411/http://www.cdc.gov/nchs/data/nhanes/t54.pdf)・[55](https://webarchive.library.unt.edu/eot2008/20081024180411/http://www.cdc.gov/nchs/data/nhanes/t55.pdf)・[57](https://webarchive.library.unt.edu/eot2008/20081024180411/http://www.cdc.gov/nchs/data/nhanes/t57.pdf)・[58](https://webarchive.library.unt.edu/eot2008/20081024180411/http://www.cdc.gov/nchs/data/nhanes/t58.pdf)）の平均でも、男性1.39倍、女性1.26倍です。`"body"` の `"sex"` を `"male"` にすると、肩が広く、腰が狭くなります（`sewing.py` の `SEX`）。元の骨は男性のものなので、女性では肋骨を狭くし、骨盤を低く、輪と恥骨の下の角度を広くしています（`bones.py` の `womanly`）。今の5人は、女性が1.13〜1.19倍、`walker` が1.32倍、`smith` が1.39倍です。比較は [`docs/anime_sexes.jpg`](docs/anime_sexes.jpg) です。
- **骨格と違うところ**：アニメの首は本物より細いので、首の横の筋肉は最大で約11 mm、皮膚の外に出ます。形は手本の絵を優先しました。骨格は体型の設定には付いてきますが、顔の設定には付いてきません。そのため、顔を大きく変えたキャラでは、鼻の骨などが数mm外に出ることがあります。

### 体格を変える（ごつい男性など）

```bash
python model/anime/character.py model/anime/characters/smith.json out/smith.vrm standard
python model/anime/bones.py model/anime/characters/smith.json out/smith_bones.vrm
node model/anime/pack_viewer.mjs out/courier.vrm out/page.html out/bones.vrm 配達員= ごつい男性=out/smith.vrm,out/smith_bones.vrm   # 1ページで切り替える
```

`characters/*.json` の `"body"` に、配達員の体との違いを倍率で書きます（`sewing.py` の `BUILD` が範囲）。服、手、骨格、揺れの当たり判定も一緒に変わります。例は [`docs/anime_burly.jpg`](docs/anime_burly.jpg)（ごつい男性の前後）、[`docs/anime_physique.jpg`](docs/anime_physique.jpg)（細い・ふつう・ごつい）です。

| 設定 | 変わるところ |
|---|---|
| `sex` | 骨格の男女。`"female"`（標準）か `"male"` |
| `legs`・`trunk` | 脚と胴の長さ |
| `shoulders`・`chest`・`waist`・`hips` | 肩幅、胸、腰まわり、尻の幅 |
| `deep`・`pecs` | 胴の厚み、胸の筋肉の盛り上がり（mm） |
| `arms`・`thighs`・`hands` | 腕、脚、手の太さ |
| `"face"` の `head.neck`・`head.sinew` | 首の太さ（0.92〜2.3倍）、首筋の線の濃さ（0〜1） |

- 首を太くすると、肩へ広がる筋肉、うなじ、のども一緒に太くなります。
- 首の太いキャラに丸首の服を着せるときは、服の `collar_ease`（首まわりのゆとり、標準3 mm）を増やすと、振り向いても肌が襟から出ません。`smith` は8 mm です。
- **まだできないこと**：座ると、ズボンがシャツの裾の前に出ます。とても細い腕を `light` で作ると、袖がひどく折れます。体格は絵から読み取れません（読めるのは首の太さだけです）。

### 髪と服をシミュレーションで作る（試作）

```bash
pip install numba
python model/anime/character.py model/anime/characters/florist.json out/florist.vrm standard   # light（軽い）| standard（標準）| fine（高精細）
python model/anime/motion.py model/anime/characters/florist.json out/florist                   # 歩く動きを、揺れ骨・固定アニメ・全点の3通りで書き出す
python model/anime/fit.py model/anime/styles/bob.json out/bob.json                             # 髪型の数値を、手本の輪郭に合うように自動で調整する
```

髪と服を手で書いた形ではなく、設定から布と毛束を作り、体の上に垂らして形を決めます（`sim.py`、髪は `strands.py`、服は `sewing.py`）。髪型は `styles/*.json`、体型と服と色は `characters/*.json` です。[`docs/anime_sim.jpg`](docs/anime_sim.jpg) は手本・手書きの版との比較、[`docs/anime_sim_others.jpg`](docs/anime_sim_others.jpg) は設定だけで作った別の2人です。

- **手本との近さ**：頭の輪郭の重なりは、正面90%・横89%・背面90%（手書きは93%・89%・91%）。スカートは96%・92%・95%（手書きは97%・93%・96%）です。
- **襟足の生え際**：実際の人の後ろ姿の写真（[男性](https://www.pakutaso.com/en/20180115022post-14914.html)、[男性の別の1枚](https://www.pakutaso.com/en/20180109022post-14905.html)、[女性](https://www.pakutaso.com/en/20120702195post-1724.html)）で測りました。髪は耳のすぐ後ろを下り、耳たぶより耳の長さの3〜6割ほど下がいちばん低く、中央は少し高くなっています。どの髪型にもこの線まで短い髪を貼り（`strands.py` の `NAPE`、`nape`）、首を曲げると皮膚と一緒に動きます。髪型ごとに変えるなら `"nape"` に書きます。前後の比較は [`docs/anime_nape.jpg`](docs/anime_nape.jpg) です。
- **細かさ**：同じ設定から3段階を選べます（[`docs/anime_sim_levels.jpg`](docs/anime_sim_levels.jpg)）。

  | 段階 | 髪と服のポリゴン | 全身のポリゴン | ファイル | 髪と服の計算 |
  |---|---|---|---|---|
  | `light` | 6千〜8千 | 3万1千〜4万5千 | 3.2〜3.8 MB | 6〜12秒 |
  | `standard` | 2万5千〜3万8千 | 5万3千〜6万6千 | 4.3〜4.9 MB | 9〜22秒 |
  | `fine` | 7万3千〜11万6千 | 11万1千〜14万5千 | 6.7〜8.2 MB | 16〜53秒 |

- **固定のアニメーション**：動きの計算結果は、GLB には入れられます。布と毛束を少数の骨の動きに置き換えると、1秒の歩きで約0.1 MB の増加で済みます。全部の点をそのまま入れると4〜5 MB 増えます。VRM は、ファイルの中のアニメーションを使わない決まりなので、止まった形だけが入り、揺れは揺れ骨になります。
- **まだできないこと**：セーラー服の上着は手書きのままです。動きを計算できる服はスカートだけで、動きは歩きだけです。布どうしのぶつかりは計算していないので、ひだを増やしすぎると絡まります。VRM の揺れ骨では、歩くと裾がゆがみ、長いスカートでは脚が少し突き抜けます。

### 新しいキャラクターの例：天文台の女性

[`characters/astronomer.json`](model/anime/characters/astronomer.json) と [`styles/twintails.json`](model/anime/styles/twintails.json) は、手本の絵（[全身](reference/astronomer_body.png)、[顔](reference/astronomer_head.png)。どちらも画像生成で作ったオリジナル）から始めて作った5人目です。[`docs/anime_astronomer.jpg`](docs/anime_astronomer.jpg) に手本との比較があります。

```bash
python model/anime/character.py model/anime/characters/astronomer.json out/astronomer.vrm standard
```

- **進め方**：顔の数値と色は `reader.py` で絵から読み、唇と首の太さだけ手で直しました。髪型、体型、服は、手本と見比べながら手で決めました。
- **このために足した設定**：左右の結び髪（`grow: "hairline"` と `both`）、結び目の輪（`band`）、リブ編みの裾と袖口（`ribs`・`sleeve_ribs`）、袖のゆとり（`sleeve_ease`・`sleeve_slack`）。
- **手本との違い**：額が手本より広く見えます。頬にかかる髪は短く、毛先のカールはなく、袖のふくらみも控えめです。靴は配達員のブーツの色違いです。座ると長いスカートが筒のように開き、うなずくと結び髪の先が少し肩に入ります。

### 新しいキャラクターの例：鐘の歌い手

[`characters/bellsinger.json`](model/anime/characters/bellsinger.json) と [`styles/sidetail.json`](model/anime/styles/sidetail.json) は、鐘をテーマにしたオリジナルの歌い手「鐘ヶ江オト」です。手本の絵（[全身](reference/bellsinger_body.png)、[顔](reference/bellsinger_head.png)）は画像生成で作りました。[`docs/anime_bellsinger.jpg`](docs/anime_bellsinger.jpg) に手本との比較があります。

```bash
python model/anime/character.py model/anime/characters/bellsinger.json out/bellsinger.vrm standard
```

- **このために足した設定**：丸い鈴（`bells`。耳たぶ、または頭の好きな位置に下げる）、タイツの色（`tights`）、髪の輪郭線の色（`hair_colours` の `outline`）。書かなければ、ほかのキャラは変わりません。
- **手本との違い**：前髪の先がとがって分かれ、毛先のうねりはありません。襟は立ち襟ではなく丸首、靴は配達員のブーツです。座ると長いスカートの前が開きます。

### 顔を設定で変える

`characters/*.json` の `"face"` に、配達員の顔との違いだけを書きます（`looks.py`）。1 または 0 が元の顔で、書かなければ何も変わりません。

```json
"face": {"head": {"jaw": 1.1, "chin": 1.7, "length": 7}, "eyes": {"height": 0.7, "tilt": 4}, "brows": {"thick": 1.9},
         "colours": {"skin": "#ecc7a8", "iris": "#b07a35"}, "rosy": 0.12, "marks": [[22, 66, 0.6, "#c98f74"]]}
```

| 部分 | 変えられるもの（範囲は `looks.py` の `LIMITS`） |
|---|---|
| `head` | `width` 頭の幅、`cheek` 頬、`jaw` あごの幅、`corner` エラ（耳の下の角）のはっきりさ、`chin` あごの丸み、`length` あごの長さ、`neck` 首の太さ、`recede` 下唇とあごを後ろへ引く量（横顔） |
| `eyes` | `width` 幅、`height` 開き、`tilt` 目尻の上がり、`apart` 間隔、`up` 高さ、`iris` 瞳の大きさ、`lash` まつげ、`crease` 二重の線 |
| `brows` | `up` 高さ、`tilt` 傾き、`thick` 太さ、`width` 長さ、`arch` 曲がり |
| `nose`・`mouth`・`ears` | 鼻 `out` 高さ `up` 位置 `wide` 幅 `bridge` 鼻筋（反った形〜まっすぐ）、口 `width` 幅 `up` 位置 `lips` 厚み `muzzle` 鼻の下の張り出し、耳 `size` 大きさ `point` とがり |
| `colours`・`rosy`・`marks` | 肌 `skin`、影 `shadow`、頬 `blush`、瞳 `iris`（影とまわりの色は自動で合わせる）、頬の赤みの強さ、ほくろとそばかす（中央から左へ mm、あごから上へ mm、半径 mm、色） |

- 例は [`docs/anime_look_three.jpg`](docs/anime_look_three.jpg)（3人の顔）、[`docs/anime_look_same_hair.jpg`](docs/anime_look_same_hair.jpg)（同じ髪で顔だけ変えた6通り）、[`docs/anime_look_expressions.jpg`](docs/anime_look_expressions.jpg)（表情と口の動き）、[`docs/anime_look_range.jpg`](docs/anime_look_range.jpg)（最小と最大）。
- 範囲は、各項目の両端と、ランダムな12通りの組み合わせを描いて、目・口・まばたきが崩れない所に決めました。外れた値や、目が顔の横へ回り込む組み合わせは、理由を出して止まります。
- **まだできないこと**：瞳の模様、鼻や口の線の描き方、目の線の引き方は共通です。左右で違う顔にはできません。とがった耳は、耳だけの形を確かめました。髪と合わせた見た目は確かめていません。

### 絵から顔の数値を読み取る

```bash
pip install numba onnxruntime onnx
python model/anime/reader.py 絵.png out/face.json --check out/check.jpg                    # 正面の絵から。1枚 20〜40秒
python model/anime/reader.py 三面図.png --box 0,0,1024,1024 --side-box 1130,0,740,1024 --into my_character.json   # 左,上,幅,高さ
```

正面を向いたアニメ調の絵から、`"face"` のうち正面に写る22項目と、肌・瞳・眉・髪の色を計算します（`reader.py`）。真横の絵もあれば、鼻の高さと唇の厚みも読みます。`--into` は、キャラの設定ファイルの顔と色だけを書き換えます。`--check` は、絵、できた顔、重ねた図を並べた画像です。

- **しくみ**：公開されている2つの学習済みモデルで、絵の中の顔と28個の目印を見つけます（`landmarks.py`）。3D の顔も同じ方法で測り、絵と同じ測り値になるまで設定を直します（描画は `shot.py`）。
- **例**：[`docs/anime_read_faces.jpg`](docs/anime_read_faces.jpg)（6人の絵）、[`docs/anime_read_figures.jpg`](docs/anime_read_figures.jpg)（読み取った顔で作った全身。体型と服は用意済みの設定、髪型は手で選んだもの）、[`docs/anime_read_limits.jpg`](docs/anime_read_limits.jpg)（苦手な絵）。
- **正しさ**：設定がわかっている16人の顔を描いて読み戻しました。数字は、設定できる幅に対する誤差の中央値です。

  | 誤差 | 項目 |
  |---|---|
  | 1〜5% | 瞳の大きさ、目の開き、目尻の上がり、まつげ、あごの丸み、眉の傾き・曲がり・長さ、口の幅 |
  | 7〜10% | 目の幅と高さ、眉の高さと太さ、口の高さ |
  | 12〜15% | 頭の幅、あごの長さ、目の間隔、鼻の高さ、二重の線（ほぼ当てずっぽう） |
  | 18% | 頬の幅、エラ |

  首の太さは、0.92〜2.3倍の別の16人で確かめ、誤差の中央値は設定幅の約1%でした。ただし1人は、首が髪などで見分けられず大きく外れました（1.30倍を0.92倍と読みました）。

  下の2段は、互いに打ち消し合って見た目がほとんど変わらない組み合わせがあるためです。目印のずれは中央値で0.3〜0.8 mm でした。
- **注意が出るとき**：設定の範囲を超える顔、髪や服で隠れた眉や首、開いた口、閉じた目、18度より横を向いた顔は、`doubts` に理由を書きます。目を閉じた絵と、25度以上横を向いた絵は使えません。顔が見つからない絵は、理由を出して止まります。
- **読まないもの**：髪型、耳、鼻の幅、そばかす、瞳の模様、鼻筋や唇の描き方。前髪が横顔にかかる絵では、鼻の高さは読めません。
- **学習済みモデル**：初回に `~/.cache/anime-face` へ取得します。[deepghs/anime_face_detection](https://huggingface.co/deepghs/anime_face_detection) と [hysts/anime-face-detector-hrnetv2](https://huggingface.co/hysts/anime-face-detector-hrnetv2)、どちらも MIT ライセンスです。`reader.npz` は、このリポジトリの顔300通りから作った対応表で、`looks.py` の範囲や顔の形を変えたら `reader.py --learn` で作り直します（4コアで約7分）。

### 絵とモデルを並べて確かめる

```bash
python model/anime/compare.py my_character.json 絵.png out/compare.jpg --level standard --vrm out/my_character.vrm
```

絵と、前・横・後ろから見たモデルを、100 mm ごとの目盛りつきで並べます（`compare.py`）。体型と服の高さを決めるときに使います。例は [`docs/anime_baker.jpg`](docs/anime_baker.jpg)（設定は [`characters/baker.json`](model/anime/characters/baker.json)、顔は `reader.py` で読み、髪型・体型・服は手で選びました）。絵から全身を作る手順書は [`references/anime.md`](.claude/skills/3d-person-maker/references/anime.md) です。

まだできないこと（手書きの版）：

- 別のキャラクターを作るには、絵から座標を読み直して `face.py`・`hair.py`・`body.py` を書き換えます。顔エディタのスライダーとはつながっていません。
- **視線**：VRM の表情 `lookUp`・`lookDown`・`lookLeft`・`lookRight` が、瞳とまぶたを一緒に動かします（`face.py` の `GAZE`、`reach`）。左右は35度、上下は25度で動ききり、動く幅は目の大きさに合わせてキャラごとに変わります。瞳は薄い面のまま目の丸みに沿って動き、動いた先でまぶたの奥に収まるように全体がなめらかに反ります。視線は骨ではなく表情で動かす設定（`lookAt` の `type` が `expression`）です。目の骨も残していますが、骨だけを回すとまぶたは付いてきません。見本は [`docs/anime_gaze.jpg`](docs/anime_gaze.jpg) です。
- 瞳は、まっすぐ立った薄い円として、目の前寄りに置いています（`face.py` の `eyes`、`IRIS_TURN`、`IRIS_IN`）。目を閉じると奥へ下がり、まぶたから出ません。前後の比較は [`docs/anime_eyes.jpg`](docs/anime_eyes.jpg) です。真横から見ると、手本と違って、瞳の前にも白目が少し見えます。目を大きく見上げると、瞳の下の縁が少し崩れます。
- エラの角は、実際の下あごの骨（BodyParts3D）と同じく、あご先と耳のあいだの下から約5分の1の高さに置いています（`face.py` の `JAW_DROP`）。`corner` が 1 なら正面の輪郭はほぼ変わらず、1 を超えると正面からも角張って見えます。前後の比較は [`docs/anime_jaw.jpg`](docs/anime_jaw.jpg) です。
- 耳は、前の縁で頭につき、後ろへ開く殻です（`face.py` の `ears`）。くぼみと縁の線は、手本の絵3枚の横顔から取りました。大きさは実際の成人の平均（[高さ約6 cm、幅約3 cm](https://link.springer.com/doi/10.1007/s00266-005-6095-1)）に近く、男性は少し大きくしています。髪型の `behind_ears` に書いた房は、耳の後ろへ回ります。前後の比較は [`docs/anime_ears.jpg`](docs/anime_ears.jpg) です。
- 横顔の鼻からあごの線は、手本の絵の輪郭に重ねて合わせました。線どうしのずれは平均で、配達員が3.3→0.2 mm、天文台の女性が3.0→0.5 mm、鐘の歌い手が2.6→0.5 mm です（あご先のすぐ下を除く）。手本のない3人は、同じ基本の形に、鼻筋とあごの設定を手で決めています。前後の比較は [`docs/anime_profile.jpg`](docs/anime_profile.jpg) です。`recede`・`bridge`・`muzzle` は `reader.py` では読めません。
- 髪の房は手本より硬く、輪郭が角ばって見えます。上着の前と袖のしわは、手本より途切れています。ブーツの留め具は簡略にしています。
- 座ると、スカートの前が上がって太ももが出ます。
- three-vrm での表示だけを確かめています。VRChat で使うには変換が要り、試していません。

## 写実寄りの全身を作る

顔エディタで作った胸像を、骨の入った全身にします。例は5人です。

| 人物 | 姿 | 設計図との比較 |
|---|---|---|
| 船長（58歳の女性、コート） | [`docs/captain_poses.jpg`](docs/captain_poses.jpg) | [`docs/captain_compare.jpg`](docs/captain_compare.jpg) |
| 飛行士（42歳の男性、革の上着） | [`docs/pilot_poses.jpg`](docs/pilot_poses.jpg) | [`docs/pilot_compare.jpg`](docs/pilot_compare.jpg) |
| 山岳ガイド（28歳の女性、登山用の上着） | [`docs/guide_poses.jpg`](docs/guide_poses.jpg) | [`docs/guide_compare.jpg`](docs/guide_compare.jpg) |
| ピアニスト（30歳の女性、ドレス） | [`docs/pianist_poses.jpg`](docs/pianist_poses.jpg) | [`docs/pianist_compare.jpg`](docs/pianist_compare.jpg) |
| ゾンビ（50歳くらいの男性、破れた制服） | [`docs/zombie_poses.jpg`](docs/zombie_poses.jpg) | [`docs/zombie_compare.jpg`](docs/zombie_compare.jpg) |

### コートの人物（船長）

```bash
pip install bpy numpy scipy scikit-image pillow onnxruntime
model/figure/make.sh human_base_meshes_bundle.blend 船長.glb out/captain
```

1つめは Blender Studio の [Human Base Meshes](https://download.blender.org/demo/asset-bundles/human-base-meshes/) 1.4.1（CC0）、2つめは `face.mjs glb 船長.json --speech` で書き出した胸像です。`captain_full.glb`（大きい版）と `captain_web.glb`（ページ用）ができます。

1. 実際の人の体の形に胸像を載せた灰色の人形を描く（`guide.py`）。その上に、前・左・後ろの衣装の絵を画像生成AIで描く。描いた絵と指示文は `reference/captain/` にあります。
2. 絵の輪郭と、絵から読んだ面の向き（DAViD）に体の形を合わせる（`layer1.py`、`layer1b.py`）。コートの裾、ブーツ、手は別に作る（`skirt.py`、`boot.py`、`hand.py`）。
3. 襟・ベルト・ボタン・袖口・靴底などを別々の部品として組み立て（`parts.py`、`fit.py`）、絵を貼る（`paint.py`）。腕に隠れた脇は、腕を消した絵（`side.jpg`）で埋めます。
4. 59本の骨（指3関節ずつ、目、コートの裾）を入れ（`joints.py`、`rig.py`）、立つ・歩く・敬礼の動き（`motion.py`）を付けて書き出す（`export.py`）。胸像の22種類の口の形と5つの表情も残ります。

### 上着とズボンの人物（飛行士、山岳ガイド）

```bash
model/figure/make_suit.sh human_base_meshes_bundle.blend 飛行士.glb reference/pilot out/pilot
model/figure/make_suit.sh human_base_meshes_bundle.blend 山岳ガイド.glb reference/guide out/guide
```

3つめのフォルダに、設計図の絵（`design.jpg` 前・左・後ろ、`side.jpg` 腕を消した横、`hand.jpg` 手）と、その人物の寸法をまとめた `char.json` を置きます。絵を描いた指示文は `prompts.md` です。体は `body` で男女を選べます。

新しい人物は、胸像を作り、近い体格の `char.json` を写して始めます。`body.py` と `guide.py` で灰色の人形を描き、その上に設計図を描かせ、絵を見ながら `char.json` の値（裾・腰・袖口の高さ、襟の線、靴の輪郭、関節の位置など）を直します。腕と胴の境目が合わないと腕を上げたときに脇が伸びるので、体格が違うときは `arm`（高さと、中心からの距離）で指定します。

### 絵1枚から新しい人物を作る

上着とズボンの人物は、寸法の `char.json` を手で書かずに作れます（`model/figure/person.py`）。手順書は [`references/fullbody.md`](.claude/skills/3d-person-maker/references/fullbody.md)、描かせる指示文のひな形は同じフォルダの `figure-*-prompt.txt` です。

```bash
python model/figure/person.py new  work --bust 胸像.glb --sex male --height 1780   # 灰色の人形（この上に設計図を描く）
python model/figure/person.py hand work     # 設計図のずれと靴底の高さを直し、白い服や靴が背景に溶けるなら背景を置きかえ、手と横の絵の下敷きを作る
python model/figure/person.py read work     # 裾・袖口・襟・靴・色を絵から読む。check.jpg で確かめる
python model/figure/person.py make work     # 全身を組み立てる（4コアで約10分）
python model/figure/person.py show work     # 設計図との比較と、動きの絵
```

[`docs/engineer.jpg`](docs/engineer.jpg) は、1枚の絵からこの手順で作った例です（左から、元の絵、設計図、できたモデル、歩く、手を振る）。裾・袖口・襟・靴の寸法は自動で読んだままです。

### ドレスの人物（ピアニスト）

```bash
model/figure/make_gown.sh human_base_meshes_bundle.blend ピアニスト.glb reference/pianist out/pianist
```

肩・腕・背中・脚の肌が出る人物です。服の輪郭に体を合わせるのではなく、体をそのまま肌として使います。

1. 体の姿勢を整え、かかとを上げる（`pose.py`、`char.json` の `pose`）。
2. ドレス・肩ひも・ヒールの靴を、体の寸法から形にする（`gown.py`、`gown` と `shoe`）。
3. 体の首を胸像の首へなめらかにつなぎ、服に隠れる肌は切り取る（`skin.py`）。手まで1枚の面なので、手首に形のつなぎ目はありません。
4. その姿の上に設計図を描かせ（`guide.py` の `guide1.png`）、絵を貼る（`paint_gown.py`）。絵に描き込まれた光と影は、面の向きから見積もって抜きます。首の色は顔の絵に、手の色は腕に合わせます。
5. 胸元の肌はドレスと一緒に動き、スカートは前・横・後ろの6本の骨で動きます（`rig_gown.py`）。

### ゾンビ

```bash
model/figure/make_suit.sh human_base_meshes_bundle.blend ゾンビ.glb reference/zombie out/zombie
```

作り方は上着とズボンの人物と同じです。違いは `char.json` に足した次の項目で、書かなければほかの人物は変わりません。

| 項目 | 働き |
|---|---|
| `lean` | 体を細くする（高さごとに、胴と脚、腕から削るmm） |
| `dress` | 灰色の人形に無地の服を着せて描く。裸に見える人形は画像生成AIに断られることがある |
| `handlab` | 絵の中の手を見分ける色の範囲（Lab）。肌色でない手に使う |
| `tatter` | 上着とズボンの裾のほつれの深さ（mm） |
| `whole_right` | 左の横の絵にある穴が、裏返した右側にも出るのを布で埋める範囲と、写す元までの距離（mm） |
| `grade` | 顔・首・手の肌の色をずらす（Lab） |
| `mouth` | 歯と、歯ぐき・舌・口の奥の色の倍率。口を開けたとき、こけた顎から出る歯ぐきも奥へ下げる |
| `eyes` の `cloud` | 瞳の濁り（色と強さ） |
| `hairfade` | 生え際の髪を、この幅（mm）で肌へ薄く消す。生え際の切り絵のような縁がなくなるので、ほかの人物にも使える見込み（未確認） |
| `gait` | `shamble` で、前かがみの立ち姿と、片足を引きずる歩き方になる |
| `gesture` | `reach` で、両手を伸ばす動きになる |

`gait` が `shamble` のときは、立つ・歩く・手を伸ばす動きに、口を開ける動き（モーフ `A`）も入ります。

### まつ毛

拡大した見え方は [`docs/pianist_skin_lashes.jpg`](docs/pianist_skin_lashes.jpg) にあります。`char.json` に `lashes` を書くと、胸像のまつ毛の代わりに `lashes.py` のまつ毛が付きます（いまはピアニストだけ）。まぶたの縁に沿う薄い帯に、先細りの毛を1本ずつ描いた透ける絵を貼る方式です。上まぶたは3枚を重ね、下まぶたは1枚です。遠くから見てもちらつかず、まばたきではまぶたと一緒に倒れます。顔の絵に描かれていたまつ毛は、まぶたから消します。

- **調整:** `length`・`lower` は上下の長さ（mm）、`width` は根元の太さ（mm）、`hairs`・`low` は本数、`colour` は色です。

### 目とまばたき

胸像の目は、まぶたの間に見える部分だけの面なので、回せません。`eyes.py` が、まぶたの奥に収まる半径12mmの眼球に置き換え、瞳の色を胸像の絵から取ります。3人の見え方は [`docs/figure_eyes.jpg`](docs/figure_eyes.jpg) にあります。

- **視線:** 骨 `eye.L`・`eye.R` を回します。左右は21度、上は16度、下は20度くらいまでが自然です。
- **まぶた:** `head`・`lashes`・`eye_shade` の3つの面に、同じ名前の形（モーフ）`look_up`・`look_down`・`blink_half`・`blink` が入っています。3つとも同じ値にします。目を閉じる途中は、前半が `blink_half` 0→1、後半が `blink_half` 1→0 と `blink` 0→1 です。
- **動きの見本:** `look` に、左右・上下の視線と3回のまばたきが入っています。
- **人物ごとの調整:** `char.json` の `eyes` に書きます。`lid` は上まぶたの動く高さ（mm、標準7。眉が近い人は小さく）、`bulge` は角膜のふくらみ（標準1。瞳がまぶたに当たるときは小さく）、`iris`・`pupil_r` は瞳と瞳孔の半径（mm）、`white` は白目の色です。

### 表情

胸像の表情（筋肉の縮み）を、そのまま全身へ引き継ぎます。見え方は [`docs/figure_faces.jpg`](docs/figure_faces.jpg) にあります（左から喜び・怒り・悲しみ・楽しみ・驚き）。

- **名前:** `happy`（喜び）、`angry`（怒り）、`sad`（悲しみ）、`relaxed`（楽しみ）、`surprised`（驚き）。VRM の表情と同じ名前です。`head`・`head_bottom`・`mouth_lining`・`teeth_tongue`・`lashes`・`eye_shade`・`hair` のうち、その名前を持つ面を全部同じ値（0〜1）にします。
- **重ねる:** 口の形とまばたきに足し合わせて使えます。重ねたときに動きすぎないように、口の開きとまぶたの下がりは顔エディタの型より控えめです。表情どうしは、合計が1を超えないようにします。
- **しわ:** 額や鼻の横のしわは面の向き（モーフの `NORMAL`）で出します。Unity や Blender など、モーフの面の向きを読まないソフトでは弱くなります。
- **動きの見本:** `feel` に、5つを順に見せる動きが入っています。
- **変える:** 強さは `editor/speech.js` の `FEELINGS`（顔エディタのスライダーの値）です。変えたら、胸像の書き出し（`face.mjs glb --speech`）からやり直します。以前に書き出した胸像には表情が入っていないので、同じようにやり直します。
- **眼球との関係:** `eyes.py` が、表情で動いたまぶたを眼球の外に保ち、まぶたの影とまつ毛も一緒に動かします。

### 回して見るページ

`model/figure/viewer/` にあります。`gzip -9 -c captain_web.glb > captain.bin` のように `captain.bin`、`pilot.bin`、`guide.bin`、`pianist.bin`、`zombie.bin` を同じ場所に置き、Webサーバー越しに開きます。人物は `viewer.js` の `CAST` で増やせます。「表示」の「アニメ調」で、描き方を切り替えられます（見え方は [`docs/toon_figure.jpg`](docs/toon_figure.jpg)、左がオフ、右がオン。`toon.js`。`editor/toon.js` と同じ中身なので、直すときは両方をそろえます）。素材の名前と描き方の対応は `viewer.js` の `KINDS`、影の色や線の強さは `toon.js` の `KIND` です。

上着の人物は、腕を上げたときに袖の下側と胴の横が1本の曲線でつながるようにしています（`rig_suit.py` の `underarm`、`paint_suit.py` の `inner_sleeve`。`char.json` で値を変えられ、0で切れます）。上腕と前腕のひねりは、腕に沿った補助の骨（`upperarm_twist1`、`forearm_twist1`・`2`）へ分けるので、肘や肩の1か所に集まって布が絞られることはありません。肩先の段と二の腕の深いしわは `sleevehead` でならします（`char.json` の `folds` より浅いしわは残り、`sleevehead` を0にすると切れます）。組み立ての最後に `dents.py` が全部の動きで袖の凹みを測り、3mm（`dent`）より深いと `DENT` と知らせます。コート（`rig.py`）にも同じ直しが入っています。ドレスの人物では、肩ひもが折れないように、背中と胸の肌を上腕ではなく胴と肩に付いて動かします（`rig_gown.py`）。表情（笑顔、怒りなど）はまだ入りません。

## 増やす

| 増やすもの | 場所（`model/`） |
|---|---|
| 髪型 | `hairdos.py` に関数を書き、`looks.py` の `HAIRS` に同じ名前で足す |
| 服 | `garments.py` に関数を書き、`looks.py` の `OUTFITS` と `WEAR`（色を変えられる素材と標準色）に足す |
| ひな形、色見本 | `looks.py` の `STARTERS`、`SWATCHES` |
| 筋肉（通り道・太さ）、表情の動き、表情の型 | `muscles.py` の `STRAPS`・`RINGS`、`MOVES`、`EXPRESSIONS`。筋肉の形を変えたら `python model/muscles.py` で `muscles.npz` を作り直す |
| 口の開き方、歯、舌 | `mouth.py` |
| 話すときの口の形、書き出すモデルに入る表情、音の長さ、英語のつづりの読み方 | `editor/speech.js` の `SHAPES`、`FEELINGS`、`GROUPS`・`BEAT`、`RULES`・`ODD`（ここだけは作り直しが要りません） |
| スライダー、部位の型、骨格の型 | `facekit.py` の `P`、`PRESETS`、`MACROS` |

変えたあとは `python model/editor_export.py` で `face.glb` と目の画像を作り直します。頭蓋骨は `python model/skullfit.py <BodyParts3DのOBJフォルダ>` で作り直せます。

## VRChat用に書き出す

```bash
pip install bpy numpy scipy pillow numba "meshoptimizer==0.2.30a0"
python model/vrchat/export.py out/florist.vrm out/vrchat --name florist     # 全身のVRMかGLB → out/vrchat/florist.unitypackage
python model/vrchat/check.py out/florist.vrm out/vrchat/florist             # 書き出したFBXを読み直して、前後を見比べる
```

VRChatは GLB と VRM を直接は受け取らないので、FBX と絵と、Unityの中で自動で組み立てるスクリプトを1つの `.unitypackage` にまとめます。VRChatのアバター用プロジェクト（Unity 2022.3.22f1）に入れると、プレハブができます。[`docs/vrchat.jpg`](docs/vrchat.jpg) は、変換の前後と、腕を上げた姿・口・まばたき・目の動きです。

- **軽さ**：写実寄りの約60万ポリゴンを6万9千に減らし、消えるしわは法線の絵に写します。材質は4〜5個、メッシュは2個にまとめます。見本の12人は、公開されている上限の表と照らすと、どれもPCの「Good」に入る計算です。Unityで試した写実寄り6人とアニメ調4人は、VRChat SDK の計算でも「Good」でした。
- **動くところ**：VRChatの口の形15種、まばたき、視線、表情5種とウインク、髪とスカートの揺れ（PhysBone）、手首のひねり、コートとドレスの裾。口の形は、写実寄りでは録れている22種から選び、アニメ調では5つの母音を混ぜて作ります。
- **表情の切り替え**：手の形（こぶしで怒り、ピースで喜びなど）と、メニューの「表情」で変えられます。写実寄りもアニメ調も同じです。目を細める表情やもともと口が開く表情に、VRChatのまばたきと口の動きが重なると、まぶたや唇が行きすぎます。そこで、書き出すときに重なりを測り、行きすぎる表情のあいだだけ、VRChatのまばたきと視線、または口の動きを止めます。まばたきは、残りのぶんだけ閉じる動きに置きかえます。
- **VRChat用にだけ直すところ**：元のモデルのままでは崩れる姿勢があるので、書き出すときに直します。腕を真横より上げたときの脇の布の伸び、目を閉じたときのまぶたの筋（どちらも写実寄り）、膝を曲げたときに足がスカートを突き抜けること（スカートの前は太ももに、後ろは腰に付いていきます）、足を上げたときにアニメ調のスカートの輪郭線が布の表へはみ出すことと、セーターの下のスカートの上端がすそから前へ出ること。
- **確かめ方**：`check.py` は、書き出したFBXの点が元のモデルと同じ場所にあるか、腕を真横に上げても同じ形になるかを測ります。見本の12人では、ずれは最大0.04 mmでした。Unityでは 2022.3.62f3 と VRChat SDK 3.10.7 で組み立てを試し、表情つきの7人は、手の形とメニューの896通りの組み合わせで正しい表情に切り替わりました。VRChatへのアップロードと、VRChatの中での見た目や揺れは、まだ試していません。
- **まだできないこと**：Quest・スマートフォン向けの軽い版。アニメ調は [lilToon](https://lilxyzw.github.io/lilToon/) を入れていないと、影の段と輪郭線が出ません。

## 制限

- スライダーの効く場所はこの頭の寸法に合わせてあり、別の頭のモデルには使えません。
- 編集は左右対称だけで、片側だけの表情（ウインクなど）は作れません。
- 絵から作った髪は、長さや結び方を変えられません。横の絵が1枚のときは反対側が左右を返したものになります。
- 話す言葉のうち、漢字と数字は読めません（ひらがなで入れます）。英語はつづりの規則で読むので、規則から外れる単語は、`editor/speech.js` の `ODD` にないと違う音になります。声は出ず、録音した声に口を合わせることもまだできません。
- 口の形が入るのは `face.mjs glb` だけで、`model/character.py` と全身の騎士にはまだ入りません。
- 筋肉の発達は形だけに効き、表情の強さは変わりません。
- 髪と服はぶつかりを計算していません。ロングとウェーブだけは、フードのある服で髪をフードの上に出します（`looks.py` の `OVER`）。
- 見本のうち全身があるのは、騎士・船長・飛行士・山岳ガイド・ピアニスト・ゾンビ・信号技術者と、アニメ調の人物です。ほかは胸像までです。
- 肌に貼った絵と、絵から作った髪は、`face.mjs glb` で書き出したモデルには入りますが、`model/character.py` で作るモデルにはまだ入りません。

顔エディタの筋肉の形は、解剖学での付け根と付く場所をもとにこのプロジェクトで作ったもので、実測データではありません。

頭蓋骨の出典：BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International（https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html ）。この顔に合わせて変形・簡略化しています。`skull.npz` と `face.glb` を配るときは、この表示を残してください。アニメ調キャラクターの骨格と首の筋肉（`model/anime/bones.npz` と、そこから書き出した骨格のモデルやページ）も同じ出典で、同じ表示が要ります。

顔の元の形（`basehead.npz`）は、Blender Studio の [Human Base Meshes](https://download.blender.org/demo/asset-bundles/human-base-meshes/) 1.4.1 のリアルな女性の頭部（CC0）です。
