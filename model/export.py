"""Build everything and write the deliverables.

    python export.py model      knight.blend + knight.glb (rigged, keyed: frame 1 A-pose, frame 20 stance)
    python export.py hero|sheet|face   renders of the stance
    (add 'plain' for the model without the drawings on it)
    python export.py check      silhouette overlap between the A-pose and the turnaround
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
from PIL import Image
import kit, scene, rig, build
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'out/knight')
REF = os.path.join(ROOT, 'reference/knight_b1_turnaround.png')
os.makedirs(OUT, exist_ok=True)
what = sys.argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
images = build.model(drawn=what != 'check' and 'plain' not in sys.argv)


def cam(az, dist, target, h=0.0, lens=85, ortho=None):
    t = math.radians(az)
    return scene.camera(f'Cam{az}', (target[0] + dist * math.sin(t), target[1] - dist * math.cos(t), target[2] + h), target, ortho, lens)


def ground():
    me = bpy.data.meshes.new('Floor')
    prof = [(-6, 0), (1.6, 0)] + [(1.6 + 1.4 * math.sin(a), 1.4 - 1.4 * math.cos(a)) for a in np.linspace(.1, math.pi / 2, 12)] + [(3, 6)]
    V = [(x, y, z) for y, z in prof for x in (-9, 9)]
    me.from_pydata(V, [], [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(prof) - 1)])
    me.shade_smooth()
    m = bpy.data.materials.new('Floor'); m.use_nodes = True
    m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.33, .315, .30, 1)
    m.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .9
    me.materials.append(m)
    o = bpy.data.objects.new('Floor', me); bpy.context.scene.collection.objects.link(o)
    return o


if what == 'model':
    # shield and sword are authored around their own origin, which is also their bones' rest position
    print('faces', sum(len(p['F']) for p in kit.PARTS), 'triangles', sum(len(f) - 2 for p in kit.PARTS for f in p['F']))
    objs = scene.make_objects(images, rig.weights)
    arm = rig.make_armature()
    rig.bind(arm, objs)
    G, pos = rig.pose_stance()
    eye = {b: np.eye(3) for b in rig.BONES}
    rest = {b: rig.BONES[b][0].copy() for b in rig.BONES}
    # in the A-pose the equipment stands beside her
    rest['shield'] = np.array([720., 0, 322]); rest['sword'] = np.array([-560., 0, 930]); eye['sword'] = rig.rot([1, 0, 0], 180)
    rig.apply_pose(arm, eye, rest, 1); rig.apply_pose(arm, G, pos, 20)
    arm.animation_data.action.name = 'Stance'
    s = bpy.context.scene; s.frame_start, s.frame_end = 1, 20; s.frame_set(20); s.render.fps = 24
    rg = scene.studio(); rg.name = 'LightRig'
    s.camera = cam(16, 6.2, (0, 0, .87), -.05, 100)
    s.render.resolution_x, s.render.resolution_y = 1200, 1600
    ground()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(os.path.join(OUT, 'knight.blend')), compress=True)
    for o in bpy.data.objects:
        o.select_set(o in objs or o is arm)
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, 'knight.glb'), use_selection=True, export_format='GLB', export_yup=True, export_animations=True,
                              export_vertex_color='MATERIAL', export_draco_mesh_compression_enable='draco' in sys.argv, export_image_format='AUTO')
elif what == 'check':
    kit.PARTS[:] = [p for p in kit.PARTS if p['group'] not in ('Shield', 'Sword')]
    scene.make_objects(images); scene.studio()
    bpy.context.scene.render.film_transparent = True
    S = 1700 / 1432; ref = np.asarray(Image.open(REF).convert('RGB')).astype(int)
    bg = np.median(ref[:30].reshape(-1, 3), 0)
    for v, az, cx, hw in (('front', 0, 490, 345), ('side', 90, 1145, 205), ('back', 180, 1812, 345)):
        w, h = 2 * hw, 1480
        c = cam(az, 5, (0, 0, (1472 - 740) * S / 1000), 0, ortho=h * S / 1000)
        scene.shoot(c, w, h, '/tmp/knight_check.png', 4)
        a = np.asarray(Image.open('/tmp/knight_check.png'))[..., 3] > 127
        r = np.abs(ref[:h, cx - hw:cx + hw] - bg).max(2) > 30
        from scipy.ndimage import binary_fill_holes, binary_opening, binary_closing
        # ivory plate is close to the sheet's grey, so bridge the gaps the threshold leaves in it
        r = np.pad(binary_opening(r, iterations=2), 20)
        r = binary_fill_holes(binary_closing(r, iterations=9))[20:-20, 20:-20]
        if len(sys.argv) > 2:
            Image.fromarray(np.stack([r, a, r & a], -1).astype('uint8') * 255).save(os.path.join(sys.argv[2], f'diff_{v}.png'))
        print(v, 'IoU %.3f' % ((a & r).sum() / (a | r).sum()))
else:
    rig.lbs(*rig.pose_stance())
    scene.make_objects(images); rg = scene.studio(bg=.30); ground()
    n = int(next((a for a in sys.argv[2:] if a.isdigit()), 64))
    if what == 'hero':
        rg.rotation_euler[2] = math.radians(10)
        scene.shoot(cam(16, 6.4, (-.03, 0, .86), -.10, 105), 1200, 1600, os.path.join(OUT, 'render_hero.png'), n)
    elif what == 'face':
        rg.rotation_euler[2] = math.radians(10)
        scene.shoot(cam(6, 2.6, (.03, 0, 1.50), .02, 135), 1200, 1200, os.path.join(OUT, 'render_face.png'), n)
    elif what == 'sheet':
        ims = []
        for az in (0, 60, 135, 180, 240, 310):
            rg.rotation_euler[2] = math.radians(az)
            for o in bpy.data.objects:
                if o.name == 'Floor':
                    o.rotation_euler[2] = math.radians(az)
            scene.shoot(cam(az, 7, (0, 0, .86), 0, 100), 480, 720, '/tmp/knight_s.png', n)
            ims.append(Image.open('/tmp/knight_s.png').convert('RGB'))
        o = Image.new('RGB', (480 * 3, 720 * 2))
        for i, im in enumerate(ims):
            o.paste(im, (480 * (i % 3), 720 * (i // 3)))
        o.save(os.path.join(OUT, 'render_turnaround.png'))
print('done', what)
