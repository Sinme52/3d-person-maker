# VRChat用に書き出す

できあがった全身（写実寄りの GLB、アニメ調の VRM）を、PC向けのVRChatアバターにする `.unitypackage` に変える。VRChatは GLB も VRM も直接は受け取らず、Unity で組み立てたアバターだけを受け取るため。胸像だけのモデルは使えない（骨がない）。先に `fullbody.md` か `anime.md` で全身を作る。

`V` は `<取得したリポジトリ>/model/vrchat`。Python に `pip install bpy numpy scipy pillow numba "meshoptimizer==0.2.30a0"` が要る（meshoptimizer は入れるときに C++ のコンパイラを使う）。

## 1. 書き出す
```bash
python3 V/export.py 名前.vrm OUT --name 名前          # 約10秒。写実寄りは 名前_full.glb か 名前_web.glb、約25秒
python3 V/check.py 名前.vrm OUT/名前                  # 約1分。FBXを読み直して、ずれを測り、OUT/名前_check.jpg を描く
```
- `OUT/名前.unitypackage`：Unityへ入れるもの。`OUT/名前/`：同じ中身（FBX、絵、`名前.person.json`）
- 性能の目安（rank）と数は最後の行と `person.json` の `numbers` に出る。標準は 69,000 ポリゴンで、PCの「Good」に入れるため。軽くするなら `--triangles 32000`（「Excellent」の上限）、絵を小さくするなら `--sheet 2048`

## 2. 見る
`check.py` が `all right` で終わるか（`PROBLEM` が出たら渡さない）。`_check.jpg` は、変換の前後を前・斜め・後ろで並べ、腕を真横に上げた姿、口（あ・う・え）、まばたき、左・上・下を見る目が続く。前後で顔、まつ毛、裾、指が崩れていないかを見る。

## 3. 渡す
`.unitypackage` と `_check.jpg` を渡し、使い方（下と同じ内容が `名前/README.txt` にある）を伝える。

1. VRChat Creator Companion（Macなら ALCOM）で「アバター」のプロジェクトを作る。Unityは **2022.3.22f1**。これより新しい版からはアップロードしない（変わっていないか https://creators.vrchat.com/sdk/upgrade/current-unity-version/ で確かめて伝える）
2. アニメ調なら lilToon も入れる
3. `.unitypackage` をUnityへ放り込んで Import。人型の設定、材質、口、目、まばたき、揺れが自動で付き、`Assets/3DPersonMaker/名前/名前.prefab` ができる
4. プレハブをシーンへ置き、VRChat SDK の Builder でアップロードする

必ず伝えること：
- PC向けだけ。Quest・スマートフォンでは表示されない
- 写実寄りの人物には表情の変化がない（口、まばたき、目だけが動く）。アニメ調の喜怒哀楽は FBX に入っているが、手の形で切り替える設定は付かない
- VRChat公式のアバターマーケットは、生成AIで作ったアバターを受け付けていない（2026年12月時点）。売る・配る話になったら、そのときの規約を確かめる
- 写実寄りには歯のデータの出典表示が要る（`README.txt` に入っている）

## しくみ（直すとき）
| ファイル | すること |
|---|---|
| `source.py` | GLB・VRM を読む |
| `body.py` | Unityの骨の名前、ひねりの骨の付け替え、VRChatの口の形15種、まぶたと目の分離。アニメ調の口は5つの母音の混ぜ合わせ（`ANIME`）。脇の布の伸び（`armpits`）、スカートの下の太もも（`tuck`）、閉じたまぶたの筋（`lids`） |
| `sheets.py` | 絵を材質ごとに1枚へまとめる。減らした面のしわを法線の絵に写す |
| `light.py` | ポリゴンを減らす。部品ごとの細かさは `CARE`（大きいほど細かく残る） |
| `export.py` | 揺れ（PhysBone）のまとめ、スカートが太ももに付いていく割合（`swaying` の .75 と .25、コートとドレスは `go` の .95・.5・.45）、アニメ調のスカートの輪郭線を奥へずらす量（材質 `ToonSkirt` の `back`。ないと、足を上げたときに布の表へ濃い面が出る。`check.py` の画像には輪郭線が写らないので、変えたらUnityで見る）、上着のすそに隠れるスカートの上端を腰に留める（`hold_hem`。すその下で動きを戻す長さは腰の高さの .12。長くすると太ももが布から出る）、FBX、`.unitypackage` |
| `unity/PersonSetup.cs` | Unityの中での組み立て。取り込みの設定は、既定に頼らず全部ここで決める（`.meta` に設定がないファイルは、Unityが古い版の既定で読み、材質が外れて真っ白になった） |
