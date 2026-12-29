"""Read a full body made by this project (the realistic GLB of model/figure, the anime VRM 1.0 of model/anime) into one common form.

read(path) -> dict(kind='real'|'anime', bones, parts, images, sway)
  bones: [dict(name, parent (index or None), at (metres, y up, front +z), human (Unity's name of the bone, or None))], parents first
  parts: [dict(name, V, N, uv, F, J, W, morphs {name: moves}, mat, col)]; uv: v runs down, as in glTF
  mat:   dict(name, page 'solid'|'cut'|'fade'|'toon', image, tint, rough, metal, cutoff, and for toon: shade (colour), dusk (image), line (colour), width (m), flat)
"""
import io, json, re, struct
import numpy as np
from PIL import Image

TYPES = {5120: 'i1', 5121: 'u1', 5122: 'i2', 5123: 'u2', 5125: 'u4', 5126: 'f4'}; WIDTH = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)
SIDE = {'.L': 'Left', '.R': 'Right'}
REAL = dict(hips='Hips', spine='Spine', chest='Chest', neck='Neck', head='Head', eye='Eye', shoulder='Shoulder', upperarm='UpperArm', forearm='LowerArm', hand='Hand', thigh='UpperLeg', shin='LowerLeg', foot='Foot', toe='Toes')
FINGER = {'1': 'Proximal', '2': 'Intermediate', '3': 'Distal'}


class Glb:
    def __init__(self, path):
        d = open(path, 'rb').read()
        if d[:4] != b'glTF': raise SystemExit(f'{path}: not a GLB or VRM file')
        n = struct.unpack('<I', d[12:16])[0]; self.doc = json.loads(d[20:20 + n]); self.bin = d[28 + n:]

    def _raw(self, view, kind, count, width, start=0):
        v = self.doc['bufferViews'][view]; size = np.dtype(kind).itemsize * width; step = v.get('byteStride', size); at = v.get('byteOffset', 0) + start
        if step == size: return np.frombuffer(self.bin, kind, count * width, at).reshape(count, width)
        return np.ndarray((count, width), kind, self.bin, at, (step, np.dtype(kind).itemsize)).copy()

    def get(self, i):
        a = self.doc['accessors'][i]; kind = TYPES[a['componentType']]; w = WIDTH[a['type']]
        x = self._raw(a['bufferView'], kind, a['count'], w, a.get('byteOffset', 0)) if 'bufferView' in a else np.zeros((a['count'], w), kind)
        if 'sparse' in a:
            s = a['sparse']; x = x.copy(); k = self._raw(s['indices']['bufferView'], TYPES[s['indices']['componentType']], s['count'], 1, s['indices'].get('byteOffset', 0))[:, 0]
            x[k] = self._raw(s['values']['bufferView'], kind, s['count'], w, s['values'].get('byteOffset', 0))
        if a.get('normalized'): return np.maximum(x / np.iinfo(kind).max, -1.)
        return x.astype(int) if kind[0] in 'iu' else x.astype(float)

    def image(self, i):
        v = self.doc['bufferViews'][self.doc['images'][i]['bufferView']]; at = v.get('byteOffset', 0); im = Image.open(io.BytesIO(self.bin[at:at + v['byteLength']])); im.load(); return im


def human(name, anime):
    """Unity's name for a bone of ours, or None"""
    if anime:
        if '_' in name: return None
        n = name[0].upper() + name[1:]
        for a, b in (('ThumbProximal', 'ThumbIntermediate'), ('ThumbMetacarpal', 'ThumbProximal')):       # VRM and Unity count the thumb differently
            if n.endswith(a): return n[:-len(a)] + b
        return n
    m = re.fullmatch(r'([a-z]+)([123]?)(\.[LR])?', name)
    if not m: return None
    b, k, s = m.groups(); s = SIDE.get(s, '')
    return f'{s}{b.capitalize()}{FINGER[k]}' if k else s + REAL[b] if b in REAL else None


def read(path):
    g = Glb(path); d = g.doc; anime = 'VRMC_vrm' in d.get('extensions', {})
    if not d.get('skins'): raise SystemExit(f'{path}: no skeleton in it. Only full bodies can go to VRChat, not busts.')
    joints = d['skins'][0]['joints']; nodes = d['nodes']; up = {c: i for i, n in enumerate(nodes) for c in n.get('children', [])}; order = []
    def walk(i):
        if i in joints: order.append(i)
        for c in nodes[i].get('children', []): walk(c)
    walk(next(i for i in joints if up.get(i) not in joints)); place, at = {}, {}
    for i in order:
        p = up.get(i) if up.get(i) in place else None; at[i] = np.array(nodes[i].get('translation', [0, 0, 0]), float) + (at[p] if p is not None else 0); place[i] = len(place)
    bones = [dict(name=nodes[i]['name'], parent=place.get(up.get(i)), at=at[i], human=human(nodes[i]['name'], anime)) for i in order]; new = np.array([place[i] for i in joints])
    need = {'Hips', 'Spine', 'Head'} | {s + b for s in ('Left', 'Right') for b in ('UpperArm', 'LowerArm', 'Hand', 'UpperLeg', 'LowerLeg', 'Foot')}; lack = need - {b['human'] for b in bones}
    if lack: raise SystemExit(f'{path}: these bones are missing: {", ".join(sorted(lack))}')
    images, seen = [], {}
    def picture(t):
        if t is None: return None
        s = d['textures'][t['index']]['source']
        if s not in seen: seen[s] = len(images); images.append(g.image(s))
        return seen[s]
    def material(m):
        p = m.get('pbrMetallicRoughness', {}); f = p.get('baseColorFactor', [1, 1, 1, 1]); x = m.get('extensions', {}).get('VRMC_materials_mtoon')
        o = dict(name=m['name'], image=picture(p.get('baseColorTexture')), tint=np.array(f, float), rough=p.get('roughnessFactor', 1.), metal=p.get('metallicFactor', 1.), cutoff=m.get('alphaCutoff', .5), page={'MASK': 'cut', 'BLEND': 'fade'}.get(m.get('alphaMode'), 'solid'))
        if x: o.update(page='toon', shade=np.array(x.get('shadeColorFactor', [1, 1, 1]), float), dusk=picture(x.get('shadeMultiplyTexture')), line=np.array(x.get('outlineColorFactor', [0, 0, 0]), float), width=x.get('outlineWidthFactor', 0.) if x.get('outlineWidthMode', 'none') != 'none' else 0., flat=x.get('shadingShiftFactor', 0) <= -.9)
        return o
    mats = [material(m) for m in d['materials']]; parts = []
    for n in nodes:
        if 'mesh' not in n: continue
        me = d['meshes'][n['mesh']]; names = me.get('extras', {}).get('targetNames', [])
        for q in me['primitives']:
            a = q['attributes']; V = g.get(a['POSITION']); N = g.get(a['NORMAL'])[:, :3]; N = N / np.linalg.norm(N, axis=1, keepdims=True).clip(1e-9); W = g.get(a['WEIGHTS_0']); W = W / W.sum(1, keepdims=True)
            parts.append(dict(name=me['name'], V=V, N=N, uv=g.get(a['TEXCOORD_0']) if 'TEXCOORD_0' in a else np.zeros((len(V), 2)), F=g.get(q['indices']).reshape(-1, 3), J=new[g.get(a['JOINTS_0'])], W=W, mat=mats[q['material']], col=g.get(a['COLOR_0']) if 'COLOR_0' in a else None,
                              morphs={k: g.get(t['POSITION']) for k, t in zip(names, q.get('targets', []))}))
    sway = None
    if anime:
        s = d['extensions'].get('VRMC_springBone', {}); C = s.get('colliders', []); gr = s.get('colliderGroups', [])
        sway = dict(colliders=[dict(bone=place[c['node']], a=np.array(c['shape']['capsule']['offset'], float), b=np.array(c['shape']['capsule']['tail'], float), r=c['shape']['capsule']['radius']) for c in C],
                    chains=[dict(name=k['name'], bones=[place[j['node']] for j in k['joints']], radius=k['joints'][0].get('hitRadius', .006), stiff=k['joints'][0].get('stiffness', 1.), gravity=k['joints'][0].get('gravityPower', 0.), drag=k['joints'][0].get('dragForce', .5), colliders=sorted({c for i in k.get('colliderGroups', []) for c in gr[i]['colliders']})) for k in s.get('springs', [])])
    return dict(kind='anime' if anime else 'real', bones=bones, parts=parts, images=images, sway=sway)
