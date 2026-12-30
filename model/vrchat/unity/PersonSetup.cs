// Turns the files written by 3d-person-maker (model/vrchat/export.py) into an avatar: humanoid skeleton, materials, and,
// when the VRChat avatar SDK is in the project, mouth, eyes, lids and sway. Runs by itself once for every new figure;
// to run it again select the .person.json file and choose Tools > 3D Person Maker > Set up selected.
#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;
using UnityEngine.Animations;
#if VRC_SDK_VRCSDK3 && !UDON
using VRC.SDK3.Avatars.Components;
using VRC.SDK3.Avatars.ScriptableObjects;
using VRC.SDK3.Dynamics.PhysBone.Components;
#endif

namespace ThreeDPersonMaker
{
    [Serializable] public class Human { public string bone, human; }
    [Serializable] public class Look { public string name, page, @base, relief, gloss, shade, line; public float width, back, cutoff, rough; }
    [Serializable] public class Twist { public string bone, follows, axis; public float share; }
    [Serializable] public class Sway { public string kind, root; public float pull, spring, stiffness, gravity, falloff, immobile, radius; public int[] colliders; }
    [Serializable] public class Bump { public string bone; public float[] a, b; public float radius; }
    [Serializable] public class Face { public string name, label; public int[] hands; public bool eyes, mouth; public float blink; }
    [Serializable] public class Info
    {
        public string name, kind, rank; public float height, eyeUp, eyeDown, eyeSide; public float[] view;
        public Human[] humans; public string[] mouths, lids; public Face[] faces; public Look[] materials; public Twist[] twists; public Sway[] sways; public Bump[] colliders;
    }

    public class PersonWatch : AssetPostprocessor
    {
        static void OnPostprocessAllAssets(string[] imported, string[] deleted, string[] moved, string[] movedFrom)
        {
            if (imported.Any(p => p.EndsWith(PersonSetup.Mark))) PersonSetup.Later();
        }
    }

    [InitializeOnLoad]
    public static class PersonSetup
    {
        public const string Mark = ".person.json";
        const string Menu = "Tools/3D Person Maker/";
        static PersonSetup() { Later(); }
        public static void Later() { EditorApplication.delayCall -= New; EditorApplication.delayCall += New; }

        static IEnumerable<string> All() { return AssetDatabase.FindAssets("person").Select(AssetDatabase.GUIDToAssetPath).Where(p => p.EndsWith(Mark)).Distinct(); }
        static string Prefab(string json) { return json.Substring(0, json.Length - Mark.Length) + ".prefab"; }

        static void New()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode) return;
            foreach (var p in All().ToArray()) if (!File.Exists(Prefab(p))) Guard(p);
        }

        [MenuItem(Menu + "Set up selected")]
        static void Selected()
        {
            var some = Selection.assetGUIDs.Select(AssetDatabase.GUIDToAssetPath).SelectMany(p => All().Where(j => j == p || Path.GetDirectoryName(j) == Path.GetDirectoryName(p) || Path.GetDirectoryName(j).Replace('\\', '/') == p)).Distinct().ToArray();
            if (some.Length == 0) Debug.LogWarning("3D Person Maker: select a figure's folder or its .person.json file first.");
            foreach (var p in some) Guard(p);
        }

        [MenuItem(Menu + "Set up all")]
        public static void Everything() { foreach (var p in All().ToArray()) Guard(p); }

        static void Guard(string json) { try { Build(json); } catch (Exception e) { Debug.LogError("3D Person Maker: could not set up " + json + "\n" + e); } }

        public static GameObject Build(string json)
        {
            var info = JsonUtility.FromJson<Info>(File.ReadAllText(json)); var folder = Path.GetDirectoryName(json).Replace('\\', '/'); var fbx = folder + "/" + info.name + ".fbx";
            var mats = info.materials.ToDictionary(m => m.name, m => Paint(info, m, folder)); Import(info, fbx, mats);
            var made = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(fbx)); made.name = info.name;
            try
            {
                var bones = Bones(made); var hips = bones[info.humans.First(h => h.human == "Hips").bone]; var chest = info.humans.Where(h => h.human == "Chest" || h.human == "Spine").Select(h => bones[h.bone]).Last();
                foreach (var r in made.GetComponentsInChildren<SkinnedMeshRenderer>())
                {       // one box and one light for the whole figure, so that no part vanishes or is lit on its own
                    r.rootBone = hips; r.probeAnchor = chest; var side = Mathf.Min(2.4f, info.height * 1.3f); r.localBounds = new Bounds(hips.InverseTransformPoint(made.transform.position + Vector3.up * info.height / 2), Vector3.one * side); r.updateWhenOffscreen = false;
                }
                foreach (var t in info.twists) Follow(bones[t.bone], bones[t.follows], t);
                Avatar(info, made, bones, folder);
                var saved = PrefabUtility.SaveAsPrefabAsset(made, Prefab(json)); Selection.activeObject = saved; EditorGUIUtility.PingObject(saved); return saved;
            }
            finally { UnityEngine.Object.DestroyImmediate(made); }
        }

        static Dictionary<string, Transform> Bones(GameObject g) { var d = new Dictionary<string, Transform>(); foreach (var t in g.GetComponentsInChildren<Transform>(true)) if (!d.ContainsKey(t.name)) d[t.name] = t; return d; }

        // ---- pictures and materials
        static Texture2D Picture(string path, bool data, bool normal, bool clear)
        {
            var i = AssetImporter.GetAtPath(path) as TextureImporter; if (i == null) throw new FileNotFoundException(path);
            i.textureShape = TextureImporterShape.Texture2D; i.textureType = normal ? TextureImporterType.NormalMap : TextureImporterType.Default; i.sRGBTexture = !data && !normal; i.alphaIsTransparency = clear; i.mipmapEnabled = true; i.streamingMipmaps = true; i.maxTextureSize = 4096; i.wrapMode = TextureWrapMode.Clamp; i.textureCompression = TextureImporterCompression.Compressed; i.SaveAndReimport(); return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
        }

        static Material Paint(Info info, Look k, string folder)
        {
            Func<string, bool, bool, bool, Texture2D> pic = (n, data, normal, clear) => string.IsNullOrEmpty(n) ? null : Picture(folder + "/" + n, data, normal, clear);
            var lines = k.width > 0; Shader s;
            if (k.page == "toon")
            {
                s = Shader.Find(lines ? "Hidden/lilToonOutline" : "lilToon") ?? Shader.Find("lilToon");
                if (s == null) { s = Shader.Find("VRChat/Mobile/Toon Lit") ?? Shader.Find("Standard"); Debug.LogWarning("3D Person Maker: lilToon is not in this project, so " + info.name + " has no shading steps or outlines. Add lilToon and run Tools > 3D Person Maker > Set up all."); }
            }
            else s = Shader.Find(k.page == "fade" ? "3D Person Maker/Person Fade" : "3D Person Maker/Person");
            if (s == null) throw new Exception("the shaders of 3D Person Maker are missing");
            var path = folder + "/" + info.name + "_" + k.name + ".mat"; var m = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (m == null) { m = new Material(s); AssetDatabase.CreateAsset(m, path); } else if (m.shader != s) m.shader = s;
            m.SetTexture("_MainTex", pic(k.@base, false, false, k.page == "cut" || k.page == "fade"));
            if (k.page == "toon" && m.HasProperty("_UseShadow"))
            {
                Set(m, "_UseShadow", 1); Set(m, "_ShadowBorder", .45f); Set(m, "_ShadowBlur", .04f); Set(m, "_ShadowBorderRange", 0); Set(m, "_ShadowStrength", 1); Set(m, "_ShadowEnvStrength", 0); Set(m, "_ShadowReceive", 0); Set(m, "_Cull", lines ? 2 : 0); Set(m, "_LightMinLimit", .1f);
                m.SetColor("_ShadowColor", Color.white); m.SetTexture("_ShadowColorTex", pic(k.shade, false, false, false)); m.SetColor("_Shadow2ndColor", Color.clear); m.SetColor("_Shadow3rdColor", Color.clear);
                if (lines) { m.SetTexture("_OutlineTex", pic(k.line, false, false, false)); m.SetColor("_OutlineColor", Color.white); Set(m, "_OutlineWidth", k.width * 100); Set(m, "_OutlineFixWidth", .5f); Set(m, "_OutlineZBias", k.back); }      // lilToon counts in centimetres
            }
            else if (k.page == "solid" || k.page == "cut")
            {
                m.SetTexture("_BumpMap", pic(k.relief, true, true, false)); Set(m, "_Cutoff", k.page == "cut" ? k.cutoff : -.01f);
                if (string.IsNullOrEmpty(k.gloss)) { m.SetTexture("_MetallicGlossMap", null); Set(m, "_Metallic", 0); Set(m, "_Glossiness", 1 - k.rough); } else { m.SetTexture("_MetallicGlossMap", pic(k.gloss, true, false, false)); Set(m, "_Metallic", 1); Set(m, "_Glossiness", 1); Set(m, "_Shut", 1); }
                m.renderQueue = k.page == "cut" ? 2450 : 2000;
            }
            EditorUtility.SetDirty(m); return m;
        }

        static void Set(Material m, string n, float v) { if (m.HasProperty(n)) m.SetFloat(n, v); }

        // ---- the skeleton
        static void Import(Info info, string fbx, Dictionary<string, Material> mats)
        {
            var i = AssetImporter.GetAtPath(fbx) as ModelImporter; if (i == null) throw new FileNotFoundException(fbx);
            i.globalScale = 1; i.isReadable = true; i.importAnimation = false; i.importCameras = false; i.importLights = false; i.importVisibility = false; i.meshCompression = ModelImporterMeshCompression.Off; i.optimizeGameObjects = false; i.importBlendShapes = true; i.importNormals = ModelImporterNormals.Import; i.importBlendShapeNormals = ModelImporterNormals.None;      // Unity takes in only half of them, which leaves seams on the chin
            i.importTangents = ModelImporterTangents.CalculateMikk;
            i.materialImportMode = ModelImporterMaterialImportMode.ImportViaMaterialDescription; i.materialLocation = ModelImporterMaterialLocation.InPrefab; i.materialName = ModelImporterMaterialName.BasedOnMaterialName; foreach (var m in mats) i.AddRemap(new AssetImporter.SourceAssetIdentifier(typeof(Material), m.Key), m.Value);
            i.animationType = ModelImporterAnimationType.Generic; i.avatarSetup = ModelImporterAvatarSetup.NoAvatar; i.SaveAndReimport();
            var g = UnityEngine.Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(fbx)); g.name = AssetDatabase.LoadAssetAtPath<GameObject>(fbx).name;
            try
            {
                g.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity); var bones = Bones(g); var of = info.humans.ToDictionary(h => h.human, h => bones[h.bone]);
                foreach (var side in new[] { "Left", "Right" })      // Unity wants to know how the arms look when they are held straight out
                    foreach (var p in new[] { new[] { "UpperArm", "LowerArm" }, new[] { "LowerArm", "Hand" }, new[] { "Hand", "MiddleProximal" } })
                    {
                        Transform a = of[side + p[0]], b; if (!of.TryGetValue(side + p[1], out b)) continue;
                        a.rotation = Quaternion.FromToRotation(b.position - a.position, side == "Left" ? Vector3.left : Vector3.right) * a.rotation;
                    }
                i.animationType = ModelImporterAnimationType.Human; i.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
                i.humanDescription = new HumanDescription
                {
                    human = info.humans.Select(h => new HumanBone { boneName = h.bone, humanName = Spaced(h.human), limit = new HumanLimit { useDefaultValues = true } }).ToArray(),
                    skeleton = g.GetComponentsInChildren<Transform>(true).Select(t => new SkeletonBone { name = t.name, position = t.localPosition, rotation = t.localRotation, scale = t.localScale }).ToArray(),
                    upperArmTwist = .5f, lowerArmTwist = .5f, upperLegTwist = .5f, lowerLegTwist = .5f, armStretch = .05f, legStretch = .05f, feetSpacing = 0, hasTranslationDoF = false
                };
                i.SaveAndReimport();
            }
            finally { UnityEngine.Object.DestroyImmediate(g); }
            var avatar = AssetDatabase.LoadAllAssetsAtPath(fbx).OfType<UnityEngine.Avatar>().FirstOrDefault();
            if (avatar == null || !avatar.isValid || !avatar.isHuman) throw new Exception("Unity does not take the skeleton for a person");
        }

        static string Spaced(string h)      // Unity writes the fingers with spaces: "Left Index Proximal"
        {
            foreach (var f in new[] { "Thumb", "Index", "Middle", "Ring", "Little" }) { var k = h.IndexOf(f, StringComparison.Ordinal); if (k > 0) return h.Substring(0, k) + " " + f + " " + h.Substring(k + f.Length); }
            return h;
        }

        static void Follow(Transform bone, Transform source, Twist t)      // VRChat turns Unity's constraints into its own
        {
            var c = bone.gameObject.AddComponent<RotationConstraint>(); c.AddSource(new ConstraintSource { sourceTransform = source, weight = 1 });
            c.rotationAtRest = bone.localEulerAngles; c.rotationOffset = (Quaternion.Inverse(source.rotation) * bone.rotation).eulerAngles; c.rotationAxis = t.axis == "y" ? Axis.Y : Axis.X | Axis.Y | Axis.Z; c.weight = t.share; c.locked = true; c.constraintActive = true;
        }

        // ---- VRChat
        static Vector3 V(float[] v) { return new Vector3(v[0], v[1], v[2]); }

#if VRC_SDK_VRCSDK3 && !UDON
        static void Avatar(Info info, GameObject g, Dictionary<string, Transform> bones, string folder)
        {
            var d = g.AddComponent<VRCAvatarDescriptor>(); d.ViewPosition = V(info.view); var body = g.GetComponentsInChildren<SkinnedMeshRenderer>().First(r => r.name == "Body"); Func<string, Transform> of = h => info.humans.Where(x => x.human == h).Select(x => bones[x.bone]).FirstOrDefault();
            if (info.mouths.Length == 15) { d.lipSync = VRC.SDKBase.VRC_AvatarDescriptor.LipSyncStyle.VisemeBlendShape; d.VisemeSkinnedMesh = body; d.VisemeBlendShapes = info.mouths.ToArray(); }
            Transform l = of("LeftEye"), r_ = of("RightEye");
            if (l != null && r_ != null)
            {
                Func<Vector3, float, VRCAvatarDescriptor.CustomEyeLookSettings.EyeRotations> turn = (axis, a) => new VRCAvatarDescriptor.CustomEyeLookSettings.EyeRotations { linked = true, left = Local(l, axis, a), right = Local(r_, axis, a) };
                var s = d.customEyeLookSettings; s.leftEye = l; s.rightEye = r_; s.eyesLookingStraight = turn(Vector3.up, 0); s.eyesLookingUp = turn(Vector3.right, -info.eyeUp); s.eyesLookingDown = turn(Vector3.right, info.eyeDown); s.eyesLookingLeft = turn(Vector3.up, -info.eyeSide); s.eyesLookingRight = turn(Vector3.up, info.eyeSide);
                s.eyeMovement = new VRCAvatarDescriptor.CustomEyeLookSettings.EyeMovements { confidence = .5f, excitement = .5f };
                if (info.lids.Length == 3) { s.eyelidType = VRCAvatarDescriptor.EyelidType.Blendshapes; s.eyelidsSkinnedMesh = body; s.eyelidsBlendshapes = info.lids.Select(n => body.sharedMesh.GetBlendShapeIndex(n)).ToArray(); }
                d.customEyeLookSettings = s; d.enableEyeLook = true;
            }
            Func<VRCAvatarDescriptor.AnimLayerType, VRCAvatarDescriptor.CustomAnimLayer> own = t => new VRCAvatarDescriptor.CustomAnimLayer { type = t, isDefault = true };
            var fx = Faces(info, g, d, folder);
            d.customizeAnimationLayers = fx != null; d.baseAnimationLayers = new[] { own(VRCAvatarDescriptor.AnimLayerType.Base), own(VRCAvatarDescriptor.AnimLayerType.Additive), own(VRCAvatarDescriptor.AnimLayerType.Gesture), own(VRCAvatarDescriptor.AnimLayerType.Action), fx == null ? own(VRCAvatarDescriptor.AnimLayerType.FX) : new VRCAvatarDescriptor.CustomAnimLayer { type = VRCAvatarDescriptor.AnimLayerType.FX, isEnabled = true, isDefault = false, animatorController = fx } }; d.specialAnimationLayers = new[] { own(VRCAvatarDescriptor.AnimLayerType.Sitting), own(VRCAvatarDescriptor.AnimLayerType.TPose), own(VRCAvatarDescriptor.AnimLayerType.IKPose) };
            var hits = new List<VRCPhysBoneCollider>();
            foreach (var c in info.colliders)
            {
                var b = bones[c.bone]; Vector3 p = g.transform.TransformPoint(V(c.a)), q = g.transform.TransformPoint(V(c.b)); var h = b.gameObject.AddComponent<VRCPhysBoneCollider>(); h.shapeType = VRC.Dynamics.VRCPhysBoneColliderBase.ShapeType.Capsule; h.radius = c.radius; h.height = (p - q).magnitude + 2 * c.radius;
                h.position = b.InverseTransformPoint((p + q) / 2); h.rotation = Quaternion.Inverse(b.rotation) * (p == q ? Quaternion.identity : Quaternion.FromToRotation(Vector3.up, p - q)); hits.Add(h);
            }
            foreach (var w in info.sways)
            {
                var b = bones[w.root].gameObject.AddComponent<VRCPhysBone>(); b.rootTransform = bones[w.root]; b.multiChildType = VRC.Dynamics.VRCPhysBoneBase.MultiChildType.Ignore; b.pull = w.pull; b.spring = w.spring; b.stiffness = w.stiffness; b.gravity = w.gravity; b.gravityFalloff = w.falloff; b.immobile = w.immobile; b.radius = w.radius; b.colliders = w.colliders.Select(k => (VRC.Dynamics.VRCPhysBoneColliderBase)hits[k]).ToList();
            }
            Debug.Log("3D Person Maker: " + info.name + " is ready for VRChat (estimated rank on PCs: " + info.rank + "). Drag its prefab into the scene, then VRChat SDK > Show Control Panel > Builder.");
        }

        // ---- expressions: the shape of a hand or the menu puts one on. The menu goes before the hands, the right hand before the left.
        const string Pick = "Person/Face", Hands = "Person/Hands";
        static AnimatorController Faces(Info info, GameObject g, VRCAvatarDescriptor d, string folder)
        {
            if (info.faces == null || info.faces.Length == 0) return null;
            var path = folder + "/" + info.name + "_FX.controller"; AssetDatabase.DeleteAsset(path); var fx = AnimatorController.CreateAnimatorControllerAtPath(path);
            fx.AddParameter(Pick, AnimatorControllerParameterType.Int); fx.AddParameter(new AnimatorControllerParameter { name = Hands, type = AnimatorControllerParameterType.Bool, defaultBool = true }); fx.AddParameter("GestureRight", AnimatorControllerParameterType.Int); fx.AddParameter("GestureLeft", AnimatorControllerParameterType.Int);
            var layers = fx.layers; layers[0].name = "Faces"; fx.layers = layers; var m = fx.layers[0].stateMachine;
            Func<Face, AnimatorState> state = f =>
            {
                var s = m.AddState(f == null ? "Neutral" : f.name); s.writeDefaultValues = false; var clip = Clip(info, g, f); AssetDatabase.AddObjectToAsset(clip, fx); s.motion = clip;      // every clip sets every expression, so nothing is left over from the one before
                var t = s.AddStateMachineBehaviour<VRCAnimatorTrackingControl>(); t.trackingEyes = f != null && f.eyes ? VRC.SDKBase.VRC_AnimatorTrackingControl.TrackingType.Animation : VRC.SDKBase.VRC_AnimatorTrackingControl.TrackingType.Tracking; t.trackingMouth = f != null && f.mouth ? VRC.SDKBase.VRC_AnimatorTrackingControl.TrackingType.Animation : VRC.SDKBase.VRC_AnimatorTrackingControl.TrackingType.Tracking; return s;
            };
            // the ways never overlap: two that hold at once would make the face flicker between them
            Action<AnimatorState, int, bool, int, int> way = (to, pick, hands, right, left) =>
            {
                var t = m.AddAnyStateTransition(to); t.hasExitTime = false; t.hasFixedDuration = true; t.duration = .12f; t.canTransitionToSelf = false; t.AddCondition(AnimatorConditionMode.Equals, pick, Pick); if (pick > 0) return;
                t.AddCondition(hands ? AnimatorConditionMode.If : AnimatorConditionMode.IfNot, 0, Hands); if (!hands) return;
                t.AddCondition(AnimatorConditionMode.Equals, right, "GestureRight"); if (right == 0) t.AddCondition(AnimatorConditionMode.Equals, left, "GestureLeft");
            };
            var none = state(null); m.defaultState = none; way(none, 0, false, 0, 0); way(none, 0, true, 0, 0);
            for (var i = 0; i < info.faces.Length; i++) { var s = state(info.faces[i]); way(s, i + 1, false, 0, 0); foreach (var h in info.faces[i].hands) { way(s, 0, true, h, 0); way(s, 0, true, 0, h); } }
            for (var h = 1; h < 8; h++) if (!info.faces.Any(f => f.hands.Contains(h))) { way(none, 0, true, h, 0); way(none, 0, true, 0, h); }
            EditorUtility.SetDirty(fx);

            var given = Asset<VRCExpressionParameters>(folder + "/" + info.name + "_Parameters.asset"); given.parameters = new[]
            {
                new VRCExpressionParameters.Parameter { name = Pick, valueType = VRCExpressionParameters.ValueType.Int, defaultValue = 0, saved = false, networkSynced = true }, new VRCExpressionParameters.Parameter { name = Hands, valueType = VRCExpressionParameters.ValueType.Bool, defaultValue = 1, saved = true, networkSynced = true },
                new VRCExpressionParameters.Parameter { name = "VRCEmote", valueType = VRCExpressionParameters.ValueType.Int, defaultValue = 0, saved = false, networkSynced = true }
            };
            EditorUtility.SetDirty(given);
            Func<string, string, float, VRCExpressionsMenu.Control> toggle = (label, parameter, value) => new VRCExpressionsMenu.Control { name = label, type = VRCExpressionsMenu.Control.ControlType.Toggle, parameter = new VRCExpressionsMenu.Control.Parameter { name = parameter }, value = value };
            Func<string, VRCExpressionsMenu, VRCExpressionsMenu.Control> sub = (label, menu) => new VRCExpressionsMenu.Control { name = label, type = VRCExpressionsMenu.Control.ControlType.SubMenu, parameter = new VRCExpressionsMenu.Control.Parameter { name = "" }, value = 1, subMenu = menu };
            var faces = Asset<VRCExpressionsMenu>(folder + "/" + info.name + "_Faces.asset"); faces.controls = info.faces.Select((f, i) => toggle(f.label, Pick, i + 1)).Concat(new[] { toggle("手の形で変える", Hands, 1) }).ToList(); EditorUtility.SetDirty(faces);
            var root = Asset<VRCExpressionsMenu>(folder + "/" + info.name + "_Menu.asset"); root.controls = new List<VRCExpressionsMenu.Control> { sub("表情", faces) };
            var emotes = AssetDatabase.FindAssets("DefaultExpressionsMenu").Select(AssetDatabase.GUIDToAssetPath).Select(AssetDatabase.LoadAssetAtPath<VRCExpressionsMenu>).FirstOrDefault(x => x != null); if (emotes != null) root.controls.Add(sub("エモート", emotes));      // a menu of one's own takes the place of the usual one, so the dances go into it
            EditorUtility.SetDirty(root); d.customExpressions = true; d.expressionsMenu = root; d.expressionParameters = given; AssetDatabase.SaveAssets(); return fx;
        }

        static T Asset<T>(string path) where T : ScriptableObject { var a = AssetDatabase.LoadAssetAtPath<T>(path); if (a == null) { a = ScriptableObject.CreateInstance<T>(); AssetDatabase.CreateAsset(a, path); } return a; }

        static AnimationClip Clip(Info info, GameObject g, Face f)
        {
            var c = new AnimationClip { name = f == null ? "Neutral" : f.name, frameRate = 60 }; const float len = 7;
            var blink = new AnimationCurve(); var shut = f == null ? 0 : f.blink * 100; foreach (var t in new[] { 1.7f, 4.9f }) foreach (var k in new[] { new Vector2(0, 0), new Vector2(.08f, shut), new Vector2(.12f, shut), new Vector2(.28f, 0) }) blink.AddKey(new Keyframe(t + k.x, k.y, 0, 0)); blink.AddKey(new Keyframe(0, 0, 0, 0)); blink.AddKey(new Keyframe(len, 0, 0, 0));
            foreach (var r in g.GetComponentsInChildren<SkinnedMeshRenderer>())
            {
                var at = AnimationUtility.CalculateTransformPath(r.transform, g.transform);
                Action<string, AnimationCurve> set = (n, v) => { if (r.sharedMesh.GetBlendShapeIndex(n) >= 0) AnimationUtility.SetEditorCurve(c, EditorCurveBinding.FloatCurve(at, typeof(SkinnedMeshRenderer), "blendShape." + n), v); };
                foreach (var k in info.faces) set(k.name, AnimationCurve.Constant(0, len, k == f ? 100 : 0));
                if (f != null && f.eyes) foreach (var n in info.lids) set(n, n == "vrc.blink" && f.blink > 0 ? blink : AnimationCurve.Constant(0, len, 0));      // what VRChat was doing to lids and lips stops half way when it hands them over
                if (f != null && f.mouth) foreach (var n in info.mouths) set(n, AnimationCurve.Constant(0, len, 0));
            }
            var how = AnimationUtility.GetAnimationClipSettings(c); how.loopTime = true; AnimationUtility.SetAnimationClipSettings(c, how); return c;
        }

        static Quaternion Local(Transform eye, Vector3 axis, float angle) { return Quaternion.Inverse(eye.parent.rotation) * Quaternion.AngleAxis(angle, axis) * eye.rotation; }
#else
        static void Avatar(Info info, GameObject g, Dictionary<string, Transform> bones, string folder)
        {
            Debug.LogWarning("3D Person Maker: " + info.name + " is a humanoid now, but the VRChat avatar SDK is not in this project. Add it, then run Tools > 3D Person Maker > Set up all.");
        }
#endif
    }
}
#endif
