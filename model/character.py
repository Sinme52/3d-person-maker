"""Build one character of the face editor as a bust: python character.py FACE.json OUTDIR [--name=NAME] [--views=0,38,90,180] [--spp=24] [--draft]

FACE.json is what the editor's save dialog copies: {values, look}. Writes NAME.png and, without --draft, NAME.blend and NAME.glb.
"""
import json, math, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
from PIL import Image
import kit, head, looks, facekit, scene

CUT = 1345                                    # the bust ends here, mm above the ground


def build(d):
    kit.PARTS.clear()
    tex = head.build(os.path.join(tempfile.mkdtemp(), 'eyes.png'), facekit.check(d), body=False)
    for p in kit.PARTS:
        if p.get('kind') == 'cloth':
            looks.level(p, CUT)
    bare = d.get('look', {}).get('lash', 'line') in ('hair', 'none')      # the painted band of lashes is not wanted; single hairs and makeup are only in the editor and in "face.mjs glb"
    kit.PARTS[:] = [p for p in kit.PARTS if len(p['F']) and not (bare and p['mat'] == 'lash')]
    im = {k: bpy.data.images.load(v) for k, v in tex.items()}
    for i in im.values():
        i.pack()
    return im


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]; opt = dict((a[2:].split('=') + ['1'])[:2] for a in sys.argv[1:] if a.startswith('--'))
    name = opt.get('name') or os.path.splitext(os.path.basename(args[0]))[0]; out = args[1]; os.makedirs(out, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objs = scene.make_objects(build(json.load(open(args[0])))); rig = scene.studio()
    tiles = []
    for a in map(float, opt.get('views', '0,38,90,180').split(',')):
        t = math.radians(a); c = np.array([0, .02, 1.545])
        cam = scene.camera(f'Cam{a:g}', c + 2.6 * np.array([math.sin(t), -math.cos(t), 0]), c, lens=170)
        rig.rotation_euler = (0, 0, t); f = os.path.join(tempfile.mkdtemp(), 'v.png'); scene.shoot(cam, 560, 640, f, int(opt.get('spp', 24)))
        tiles.append(Image.open(f).convert('RGB'))
    o = Image.new('RGB', (560 * len(tiles), 640))
    for i, t in enumerate(tiles):
        o.paste(t, (560 * i, 0))
    o.save(os.path.join(out, name + '.png'))
    if 'draft' not in opt:
        rig.rotation_euler = (0, 0, 0)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(os.path.join(out, name + '.blend')), compress=True)
        for q in bpy.data.objects:
            q.select_set(q in objs)
        bpy.ops.export_scene.gltf(filepath=os.path.join(out, name + '.glb'), use_selection=True, export_yup=True)
    print(name, 'triangles', sum(len(f) - 2 for p in kit.PARTS for f in p['F']))


if __name__ == '__main__':
    main()
