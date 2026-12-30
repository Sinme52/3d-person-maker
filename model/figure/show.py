"""pictures of a finished figure (Blender, on the processor): show.py figure.glb design.jpg OUT [samples]  ->  compare.jpg, poses.jpg, head.jpg, faces.jpg"""
import sys, os, math, bpy, numpy as np
from mathutils import Vector
from PIL import Image
glb, design, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int((sys.argv + ['16'])[4])
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb); S = bpy.context.scene; arm = next(o for o in S.objects if o.type == 'ARMATURE'); clips = {a.name.split('_')[0].split('.')[0]: a for a in bpy.data.actions if a.slots and a.slots[0].target_id_type == 'OBJECT'}; print('clips', sorted(clips), 'bones', len(arm.data.bones))
S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = n; S.cycles.use_denoising = True; S.cycles.max_bounces = 4; S.cycles.transparent_max_bounces = 16; S.view_settings.view_transform = 'Standard'
W = bpy.data.worlds.new('w'); S.world = W; W.use_nodes = True; W.node_tree.nodes['Background'].inputs[0].default_value = (.62, .62, .62, 1); W.node_tree.nodes['Background'].inputs[1].default_value = .75
for at, e in (((-2.5, -4, 4), 150), ((3, -3, 2.5), 60), ((0, 4, 3), 70)):
    l = bpy.data.lights.new('l', 'AREA'); l.energy = e; l.size = 2.5; o = bpy.data.objects.new('l', l); o.location = at; o.rotation_euler = (Vector((0, 0, 1)) - Vector(at)).to_track_quat('-Z', 'Y').to_euler(); S.collection.objects.link(o)
cd = bpy.data.cameras.new('c'); cam = bpy.data.objects.new('c', cd); S.collection.objects.link(cam); S.camera = cam; cd.type = 'ORTHO'
def pose(clip, t):
    a = clips.get(clip)
    if a is None: return False
    arm.animation_data_create(); arm.animation_data.action = a; arm.animation_data.action_slot = a.slots[0]; f0, f1 = a.frame_range; f = f0 + (f1 - f0) * t; S.frame_set(int(f), subframe=f % 1); return True
def rest(): arm.data.pose_position = 'REST'; S.frame_set(1); bpy.context.view_layer.update()
def shot(name, yaw, z=.93, high=1.95, w=560, h=1040):
    """yaw: from where it is seen, 0 in front, 90 from the figure's own left"""
    a = math.radians(yaw); d = Vector((math.sin(a), -math.cos(a), 0)); cam.location = Vector((0, 0, z)) + d * 5; cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); cd.ortho_scale = high * max(1, w / h); S.render.resolution_x, S.render.resolution_y = w, h; S.render.filepath = os.path.join(out, 'out', f'shot_{name}.png'); bpy.ops.render.render(write_still=True); return Image.open(S.render.filepath).convert('RGB')
def row(ims, f): o = Image.new('RGB', (sum(i.width for i in ims), max(i.height for i in ims)), 'white'); x = 0; [(o.paste(i, (sum(q.width for q in ims[:k]), 0))) for k, i in enumerate(ims)]; o.save(f, quality=90); print(f)
dg = bpy.context.evaluated_depsgraph_get(); tall = max((o.matrix_world @ Vector(c)).z for o in S.objects if o.type == 'MESH' for c in o.bound_box); mid, high = tall / 2, tall * 1.06
rest(); D = Image.open(design).convert('RGB').resize((int(3840 * .5), 1080), Image.LANCZOS); model = [shot(f'rest_{y}', y, mid, high, 560, 1040) for y in (0, 90, 180)]; pic = []
import json; c = json.load(open(os.path.join(out, 'ref', 'char.json'))); px = c['px'] * 2; s = high * 1000 / 1040 / px      # the design at the scale of the model
for i in range(3):
    p = D.crop((i * 640, 0, i * 640 + 640, 1080)).resize((int(640 / s), int(1080 / s)), Image.LANCZOS); y = int(1040 / 2 - (c['top'] - c.get('ground', 0) - mid * 1000) / (px * s)); q = Image.new('RGB', (560, 1040), p.getpixel((5, 5))); q.paste(p, (280 - p.width // 2, y)); pic.append(q)
row([im for p in zip(pic, model) for im in p], os.path.join(out, 'compare.jpg'))
arm.data.pose_position = 'POSE'; L = []
for clip, t, y in (('stand', 0, -30), ('walk', .12, 40), ('walk', .62, 90), ('wave', .45, 0), ('salute', .45, 0), ('stand', .5, 150)):
    if pose(clip, t): L.append(shot(f'{clip}_{y}', y, mid, high, 560, 1040))
row(L, os.path.join(out, 'poses.jpg')); pose('stand', 0); eye = c['joints']['eye'][2] / 1000; row([shot(f'head_{y}', y, eye - .04, .36, 800, 800) for y in (0, 40, -90)], os.path.join(out, 'head.jpg'))
keys = [o.data.shape_keys.key_blocks for o in S.objects if o.type == 'MESH' and o.data.shape_keys]
for o in S.objects:
    if o.type == 'MESH' and o.data.shape_keys: o.data.shape_keys.animation_data_clear()      # or a clip goes on moving the face
def shape(n, v):
    for K in keys:
        if n in K: K[n].value = v
L = []
for k in ('happy', 'angry', 'sad', 'relaxed', 'surprised'):
    if any(k in K for K in keys): shape(k, 1); L.append([shot(f'face_{k}_{y}', y, eye - .02, .3, 560, 560) for y in (0, 40)]); shape(k, 0)
if L: o = Image.new('RGB', (560 * len(L), 1120)); [o.paste(im, (560 * i, 560 * j)) for i, q in enumerate(L) for j, im in enumerate(q)]; o.save(os.path.join(out, 'faces.jpg'), quality=90); print(os.path.join(out, 'faces.jpg'))
