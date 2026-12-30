"""Read the finished FBX again and look at it: check.py figure.glb OUTDIR/NAME  ->  NAME_check.jpg beside the folder, and numbers

Top row: the figure before and the FBX (front, three quarters, back), then the FBX with its arms out. Below: the face at rest, with mouth shapes, lids and eyes. Last row: the expressions, as they are and with the lids shut or while speaking, whichever VRChat may add.
"""
import json, math, os, sys, tempfile
import bpy, numpy as np
from mathutils import Matrix, Quaternion, Vector
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body, source

src, folder = sys.argv[1], sys.argv[2].rstrip('/'); samples = int((sys.argv + ['12'])[3]); name = os.path.basename(folder); info = json.load(open(f'{folder}/{name}.person.json')); anime = info['kind'] == 'anime'
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; bpy.ops.import_scene.fbx(filepath=f'{folder}/{name}.fbx'); arm = next(o for o in S.objects if o.type == 'ARMATURE'); mesh = [o for o in S.objects if o.type == 'MESH']; bad = []
humans = {h['human']: h['bone'] for h in info['humans']}; bones = arm.data.bones
for h, b in humans.items():
    if b not in bones: bad.append(f'bone {b} is missing')
for a, b in (('Hips', 'Spine'), ('Spine', 'Head'), ('LeftUpperArm', 'LeftLowerArm'), ('LeftLowerArm', 'LeftHand'), ('RightLowerArm', 'RightHand'), ('LeftUpperLeg', 'LeftLowerLeg'), ('LeftLowerLeg', 'LeftFoot')):
    if bones[humans[a]] not in bones[humans[b]].parent_recursive: bad.append(f'{b} does not hang on {a}')
tri = sum(len(o.data.polygons) for o in mesh); keys = {k.name for o in mesh if o.data.shape_keys for k in o.data.shape_keys.key_blocks}
if tri != info['numbers']['triangles']: bad.append(f"{tri} triangles instead of {info['numbers']['triangles']}")
bad += [f'shape {k} is missing' for k in info['mouths'] + info['lids'] + [f['name'] for f in info['faces']] if k not in keys]
for o in mesh:
    W = np.zeros(len(o.data.vertices)); n = np.zeros(len(W), int)
    for v in o.data.vertices: W[v.index] = sum(g.weight for g in v.groups); n[v.index] = len(v.groups)
    if abs(W - 1).max() > .01 or n.max() > 4: bad.append(f'{o.name}: weights add up to {W.min():.3f}-{W.max():.3f}, up to {n.max()} bones')
# arms straight out: does the FBX bend as the figure does?
def between(a, b):
    a, b = (np.asarray(v, float) / np.linalg.norm(v) for v in (a, b)); v = np.cross(a, b); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + a @ b)
fig = source.read(src); body.prepare(fig); B = fig['bones']; h = {b['human']: i for i, b in enumerate(B) if b['human']}; low = min(p['V'][:, 1].min() for p in fig['parts']); G = [np.eye(3) for _ in B]; pb = arm.pose.bones; X = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])      # glTF -> Blender
for s, x in (('Left', 1.), ('Right', -1.)):
    for a, b in (('UpperArm', 'LowerArm'), ('LowerArm', 'Hand'), ('Hand', 'MiddleProximal')):
        R = between(B[h[s + b]]['at'] - B[h[s + a]]['at'], [x, 0, 0]); todo = [h[s + a]]
        while todo: i = todo.pop(); G[i] = R; todo += [k for k, b_ in enumerate(B) if b_['parent'] == i]
def turned(n, R): b = pb[humans[n]]; A = arm.matrix_world.to_3x3().normalized(); M = (A.inverted() @ R.to_matrix() @ A @ b.bone.matrix_local.to_3x3()).to_4x4(); M.translation = b.matrix.translation; b.matrix = M; bpy.context.view_layer.update()
def spread():
    for s in ('Left', 'Right'):
        for a in ('UpperArm', 'LowerArm', 'Hand'): turned(s + a, Matrix(X @ G[h[s + a]] @ X.T).to_quaternion())
def zero():
    for b in pb: b.matrix_basis = Matrix()
    for o in mesh:
        if o.data.shape_keys:
            for k in o.data.shape_keys.key_blocks: k.value = 0
    bpy.context.view_layer.update()
def points(): d = bpy.context.evaluated_depsgraph_get(); return np.vstack([np.array([o.matrix_world @ v.co for v in o.evaluated_get(d).to_mesh().vertices]) for o in mesh])
def off(V): return cKDTree(np.c_[V[:, 0], -V[:, 2], V[:, 1] - low]).query(points())[0].max() * 1000
from scipy.spatial import cKDTree
on = [k.name for o in mesh if o.data.shape_keys for k in o.data.shape_keys.key_blocks[1:] if k.value]; bad += [f'{len(on)} shapes are switched on from the start'] if on else []; zero(); pos = []
for i, b in enumerate(B): p = b['parent']; pos.append(b['at'] if p is None else pos[p] + G[p] @ (b['at'] - B[p]['at']))
G, pos, at = np.array(G), np.array(pos), np.array([b['at'] for b in B]); still = off(np.vstack([p['V'] for p in fig['parts']])); spread(); bent = off(np.vstack([np.einsum('nk,nki->ni', p['W'], np.einsum('nkij,nkj->nki', G[p['J']], p['V'][:, None] - at[p['J']]) + pos[p['J']]) for p in fig['parts']])); zero(); print(f'off the figure by {still:.3f} mm at rest, {bent:.3f} mm with the arms out')
if max(still, bent) > .5: bad.append('the FBX is not where the figure is')
# pictures
bpy.ops.import_scene.gltf(filepath=src); before = [o for o in S.objects if o not in mesh and o.type == 'MESH']; other = next(o for o in S.objects if o.type == 'ARMATURE' and o is not arm); other.data.pose_position = 'REST'; other.location.z -= low
S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = samples; S.cycles.use_denoising = True; S.cycles.max_bounces = 3; S.cycles.transparent_max_bounces = 24; S.view_settings.view_transform = 'Standard'; W = bpy.data.worlds.new('w'); S.world = W; W.use_nodes = True; W.node_tree.nodes['Background'].inputs[0].default_value = (.62, .62, .62, 1); W.node_tree.nodes['Background'].inputs[1].default_value = .75
for p, e in (((-2.5, -4, 4), 150), ((3, -3, 2.5), 60), ((0, 4, 3), 70)): l = bpy.data.lights.new('l', 'AREA'); l.energy = e; l.size = 2.5; o = bpy.data.objects.new('l', l); o.location = p; o.rotation_euler = (Vector((0, 0, 1)) - Vector(p)).to_track_quat('-Z', 'Y').to_euler(); S.collection.objects.link(o)
def surface(m, i):
    m.use_nodes = True; T = m.node_tree; T.nodes.clear(); out = T.nodes.new('ShaderNodeOutputMaterial'); link = T.links.new
    def pic(k, data=False): n = T.nodes.new('ShaderNodeTexImage'); n.image = bpy.data.images.load(f'{folder}/{i[k]}'); n.image.colorspace_settings.name = 'Non-Color' if data else 'sRGB'; return n
    base = pic('base')
    if i['page'] == 'toon':      # light and shade side by the angle to one light, as the toon shader does
        g = T.nodes.new('ShaderNodeNewGeometry'); d = T.nodes.new('ShaderNodeVectorMath'); d.operation = 'DOT_PRODUCT'; d.inputs[1].default_value = Vector((-.18, -1, .42)).normalized(); link(g.outputs['Normal'], d.inputs[0]); r = T.nodes.new('ShaderNodeMapRange'); r.inputs[1].default_value = -.12; r.inputs[2].default_value = -.06; link(d.outputs['Value'], r.inputs[0]); x = T.nodes.new('ShaderNodeMix'); x.data_type = 'RGBA'; link(r.outputs[0], x.inputs[0]); link(pic('shade').outputs[0], x.inputs[6]); link(base.outputs[0], x.inputs[7]); e = T.nodes.new('ShaderNodeEmission'); link(x.outputs[2], e.inputs[0]); link(e.outputs[0], out.inputs[0]); return
    b = T.nodes.new('ShaderNodeBsdfPrincipled'); link(base.outputs[0], b.inputs['Base Color']); link(b.outputs[0], out.inputs[0]); b.inputs['Roughness'].default_value = i['rough']
    if i['page'] == 'cut': c = T.nodes.new('ShaderNodeMath'); c.operation = 'GREATER_THAN'; c.inputs[1].default_value = i['cutoff']; link(base.outputs[1], c.inputs[0]); link(c.outputs[0], b.inputs['Alpha'])
    if i['page'] == 'fade': link(base.outputs[1], b.inputs['Alpha'])
    if i['relief']: n = T.nodes.new('ShaderNodeNormalMap'); link(pic('relief', True).outputs[0], n.inputs[1]); link(n.outputs[0], b.inputs['Normal'])
    if i['gloss']: q = pic('gloss', True); v = T.nodes.new('ShaderNodeMath'); v.operation = 'SUBTRACT'; v.inputs[0].default_value = 1; link(q.outputs[1], v.inputs[1]); link(v.outputs[0], b.inputs['Roughness']); z = T.nodes.new('ShaderNodeSeparateColor'); link(q.outputs[0], z.inputs[0]); link(z.outputs[0], b.inputs['Metallic'])
for m in bpy.data.materials:
    i = next((i for i in info['materials'] if i['name'] == m.name), None)
    if i and any(m.name in o.data.materials for o in mesh): surface(m, i)
cd = bpy.data.cameras.new('c'); cam = bpy.data.objects.new('c', cd); S.collection.objects.link(cam); S.camera = cam; cd.type = 'ORTHO'; tall = info['height']
def shot(label, yaw, z, high, w, h, who=mesh):
    for o in mesh + before: o.hide_render = o not in who
    a = math.radians(yaw); d = Vector((math.sin(a), -math.cos(a), 0)); cam.location = Vector((0, 0, z)) + d * 5; cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); cd.ortho_scale = high * max(1, w / h); S.render.resolution_x, S.render.resolution_y = w, h; S.render.filepath = os.path.join(tempfile.gettempdir(), f'_check_{os.getpid()}.png'); bpy.ops.render.render(write_still=True); im = Image.open(os.path.join(tempfile.gettempdir(), f'_check_{os.getpid()}.png')).convert('RGB'); ImageDraw.Draw(im).text((8, 6), label, fill='black'); return im
def shape(**k):
    for o in mesh:
        if o.data.shape_keys:
            for n, v in k.items():
                n = 'vrc.' + n if 'vrc.' + n in o.data.shape_keys.key_blocks else n
                if n in o.data.shape_keys.key_blocks: o.data.shape_keys.key_blocks[n].value = v
def look(side=0, rise=0):      # degrees to the figure's left, and up
    for n in ('LeftEye', 'RightEye'):
        if n in humans: turned(n, Quaternion((0, 0, 1), math.radians(side)) @ Quaternion((1, 0, 0), math.radians(-rise)))
def row(L): o = Image.new('RGB', (sum(i.width for i in L), max(i.height for i in L)), 'white'); x = 0; [o.paste(i, (sum(q.width for q in L[:k]), 0)) for k, i in enumerate(L)]; return o
full = dict(z=tall / 2, high=tall * 1.05, w=300, h=660); A = []
for y in (0, 40, 180): A += [shot('before', y, who=before, **full), shot('FBX', y, **full)]
spread(); A.append(shot('FBX arms out', 0, tall / 2, tall * 1.05, 660, 660)); zero(); eye = info['view'][1]; near = dict(z=eye - .02, high=.3, w=330, h=330); B = [shot('before', 0, who=before, **near), shot('FBX', 0, **near), shot('before', 60, who=before, **near), shot('FBX', 60, **near)]; C = []
for l, k, e in (('aa', dict(v_aa=1), None), ('ou', dict(v_ou=1), None), ('e', dict(v_e=1), None), ('blink half', dict(blink=.5), None), ('blink', dict(blink=1), None), ('eyes left', {}, (info['eyeSide'], 0)), ('eyes up', dict(look_up=1), (0, info['eyeUp'])), ('eyes down', dict(look_down=1), (0, -info['eyeDown']))):
    shape(**k)
    if e: look(*e)
    C.append(shot(l, 0, **near)); zero()
E, F = [], []
for f in info['faces']:
    n = f['name']; shape(**{n: 1}); E.append(shot(n, 0, **near)); add = dict(blink=f['blink'] if f['eyes'] else 1) if f['blink'] or not f['eyes'] else dict(v_aa=1) if not f['mouth'] else None
    if add: shape(**add); F.append(shot(f"{n} + {next(iter(add))}", 0, **near))
    else: F.append(shot(n, 40, **near))
    zero()
rows = [row(A), row(B + C[:3]), row(C[3:])] + ([row(E), row(F)] if E else []); im = Image.new('RGB', (max(r.width for r in rows), sum(r.height for r in rows)), 'white'); y = 0
for r in rows: im.paste(r, (0, y)); y += r.height
im.save(folder + '_check.jpg', quality=90); print(folder + '_check.jpg'); print('\n'.join('PROBLEM: ' + b for b in bad) or f'all right: {len(humans)} bones Unity knows, {tri:,} triangles, {len(keys) - 1} shapes'); sys.exit(bool(bad))
