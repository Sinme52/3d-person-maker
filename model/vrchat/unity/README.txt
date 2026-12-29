VRChat用アバター(PC向け) — 3d-person-maker で書き出したもの

使い方
1. VRChat Creator Companion (Macなら ALCOM) で「アバター」のプロジェクトを作る。Unityは 2022.3.22f1 (これより新しい版からはアップロードしない)
2. アニメ調の人物は、同じプロジェクトに lilToon を足しておく(https://lilxyzw.github.io/lilToon/)
3. 「名前.unitypackage」をUnityの画面へ放り込み、Import を押す。人型の設定、材質、口、目、まばたき、揺れは自動で付く
4. Assets/3DPersonMaker/名前/ にできた「名前.prefab」をシーンへ置く
5. メニューの VRChat SDK > Show Control Panel > Builder で確かめて、アップロードする

SDKやlilToonを後から足したときは、メニューの Tools > 3D Person Maker > Set up all を押す。手で直した材質とプレハブは上書きされる。
性能の目安(rank)と数は「名前.person.json」の numbers にある。Quest・スマートフォン向けの形ではない。
