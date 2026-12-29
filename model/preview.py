"""Quick work-in-progress renders: python preview.py OUT.png view:x0:x1:z0:z1[:scale] ... [--only group,group]

Views use the turnaround's framing (f front, s side, b back, q three-quarter); --ref puts the reference next to each."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import bpy, numpy as np, math
from PIL import Image
import kit, scene
R = os.path.join(os.path.dirname(__file__), '../reference/knight_b1_turnaround.png')
args = [a for a in sys.argv[1:] if not a.startswith('--')]
opt = dict(a[2:].split('=') if '=' in a else (a[2:], '1') for a in sys.argv[1:] if a.startswith('--'))
bpy.ops.wm.read_factory_settings(use_empty=True)
import build
images = build.model(set(opt['only'].split(',')) if 'only' in opt else None)
if 'pose' in opt:
    import rig
    rig.lbs(*rig.pose_stance())
elif 'gear' in opt:                                       # lay the equipment out beside the figure
    for p in kit.PARTS:
        if p['group'] == 'Shield':
            p['V'] = p['V'] + [0, -900, 1000]
        elif p['group'] == 'Sword':
            p['V'] = p['V'] + [450, -900, 600]
else:
    kit.PARTS[:] = [p for p in kit.PARTS if p['group'] not in ('Shield', 'Sword')]
print('faces', sum(len(p['F']) for p in kit.PARTS), 'parts', len(kit.PARTS))
scene.make_objects(images)
rig = scene.studio()
S = 1700 / 1432.; CX = {'f': 490, 's': 1145, 'b': 1812}
tiles = []
for a in args[1:]:
    v, *n = a.split(':'); x0, x1, z0, z1 = map(float, n[:4]); k = float(n[4]) if len(n) > 4 else 1
    w, h = int((x1 - x0) / S * k), int((z1 - z0) / S * k)
    cx, cz = (x0 + x1) / 2000, (z0 + z1) / 2000
    ang = {'f': 0, 's': 90, 'b': 180}.get(v)
    ang = float(v[1:]) if ang is None else ang          # q35 = 35 degrees round to the character's left
    t = math.radians(ang)
    right, fwd = np.array([math.cos(t), math.sin(t), 0]), np.array([-math.sin(t), math.cos(t), 0])
    tgt = right * cx + np.array([0, 0, cz])
    el = math.radians(float(opt.get('el', 0)))
    cam = scene.camera(a, tgt - fwd * 5 * math.cos(el) + np.array([0, 0, 5 * math.sin(el)]), tgt, ortho=max(x1 - x0, z1 - z0) / 1000)
    rig.rotation_euler = (0, 0, t)
    p = args[0] + f'.{len(tiles)}.png'
    scene.shoot(cam, w, h, p, int(opt.get('spp', 16)))
    im = Image.open(p).convert('RGB'); os.remove(p)
    if 'ref' in opt and v in CX:
        r = Image.open(R).convert('RGB').transform((w, h), Image.EXTENT, (CX[v] + x0 / S, 1472 - z1 / S, CX[v] + x1 / S, 1472 - z0 / S), Image.BICUBIC)
        tiles.append(r)
    tiles.append(im)
o = Image.new('RGB', (sum(t.width for t in tiles) + 6 * len(tiles), max(t.height for t in tiles)), 'white')
x = 0
for t in tiles:
    o.paste(t, (x, 0)); x += t.width + 6
o.save(args[0]); print(args[0], o.size)
