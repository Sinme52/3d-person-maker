# ライセンスの範囲と、ほかの人の素材

コード（Python、JavaScript、HTML、シェル）と手順書は [MIT License](LICENSE) です。次のものは MIT の対象ではなく、それぞれの条件に従います。

The code and the instructions are under the MIT License. The items below are not; each has its own terms.

| 素材 | 場所 | 条件 |
|---|---|---|
| 頭蓋骨・歯・全身の骨・首の筋肉（BodyParts3D をこのキャラクターに合わせて変形・簡略化） | `model/skull.npz`、`editor/face.glb` の中の頭蓋骨と歯、`model/anime/bones.npz`、骨が写っている `docs/` の画像 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。下の表示を残してください |
| 顔の元の形（Blender Studio, Human Base Meshes 1.4.1） | `model/basehead.npz` | CC0 |
| three.js | `.claude/skills/3d-person-maker/scripts/vendor/three/` | MIT、© three.js authors（同じ場所の `LICENSE`） |
| 解剖学の図（J. Marshall, *A Rule of Proportion* と1836年の石版画、Wellcome Collection） | `docs/anime_stance_bones.jpg`、`docs/anime_sexes.jpg`、`docs/anime_balance.jpg` の一部 | 出典は [README](https://github.com/Sinme52/3d-person-maker#readme) の「立ち方」「肩幅と脚の開き」「男性と女性」にあります |
| 見本のキャラクターの絵と、その絵を貼った髪と肌（画像生成で作成） | `reference/`、`docs/`、`editor/front.jpg`、`editor/side.jpg`、`editor/hairs/`、`editor/skins/`、`evals/` の絵 | 使い方を示す見本です。MIT の対象には含めていません |

## 残していただく表示

> BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International
> https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html
> （このプロジェクトで変形・簡略化しています / modified for this project）

`face.mjs glb` や `model/vrchat/export.py` などで書き出したモデルにも、頭蓋骨の歯が入ることがあります。そのモデルを配るときも、この表示を添えてください。

## 実行時に取得するもの

このリポジトリには入っていません。初めて使うときに、それぞれの配布元から取得します。

- Microsoft DAViD（深度の推定モデル、MIT）：https://github.com/microsoft/DAViD
- deepghs/anime_face_detection と hysts/anime-face-detector-hrnetv2（アニメ顔の検出、MIT）
- Human Base Meshes 1.4.1（全身の体、CC0）：https://download.blender.org/demo/asset-bundles/human-base-meshes/
