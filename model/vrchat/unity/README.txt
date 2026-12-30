VRChat用アバター(PC向け) — 3d-person-maker で書き出したもの

使い方
1. VRChat Creator Companion (Macなら ALCOM) で「アバター」のプロジェクトを作る。Unityは 2022.3.22f1 (これより新しい版からはアップロードしない)
2. アニメ調の人物は、同じプロジェクトに lilToon を足しておく(https://lilxyzw.github.io/lilToon/)
3. 「名前.unitypackage」をUnityの画面へ放り込み、Import を押す。人型の設定、材質、口、目、まばたき、表情、揺れは自動で付く
4. Assets/3DPersonMaker/名前/ にできた「名前.prefab」をシーンへ置く
5. メニューの VRChat SDK > Show Control Panel > Builder で確かめて、アップロードする

表情の変え方
- 手の形: こぶし=怒り、手を開く=驚き、指さし=悲しみ、ピース・親指を立てる=喜び、ロックンロール=楽しみ、銃の形=ウインク。右手が優先
- メニュー: 「表情」から選ぶ。もう一度押すと戻る。「手の形で変える」を切ると、手では変わらなくなる
- 表情によっては、そのあいだ視線や口の動きが止まる

SDKやlilToonを後から足したとき、同じ人物の新しい版を入れ直したときは、メニューの Tools > 3D Person Maker > Set up all を押す。手で直した材質、プレハブ、表情の設定は上書きされる。
性能の目安(rank)と数は「名前.person.json」の numbers にある。Quest・スマートフォン向けの形ではない。
