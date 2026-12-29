"""Write the data of the browser face editor: python editor_export.py  ->  editor/{face.glb, eyes_a.png, eyes_b.png, front.jpg, side.jpg}

face.glb is a glTF container (one JSON chunk, one gzipped binary chunk) whose extras describe plain arrays: a lighter copy of the head and skull,
and for every slider the displacement per unit of the points it moves.
"""
import bpy, gzip, json, os, pickle, struct, tempfile
from PIL import Image
from kit import *
import kit, head, lids, looks, mouth, muscles, facekit as fk
from skullfit import decimate, compact
from scene import MATS, srgb
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
OUT = os.path.join(ROOT, 'editor'); os.makedirs(OUT, exist_ok=True)
S, GY, CX = 1700 / 1432., 1472, dict(front=490, side=1145)
tri = lambda F: np.array([(f[0], f[i], f[i + 1]) for f in F for i in range(1, len(f) - 1)])


def lighter(p, ratio, keep=None, detail=None):
    V, F = p['V'], tri(p['F'])
    if keep is not None:
        V, F = compact(V, F[keep(V)[F].all(1)])
    if ratio < 1 and len(V) > 40:
        V, F = decimate(V, F, ratio, None if detail is None else detail(V))
    side = lambda V, F: np.hstack([V, 2 * fk.normals(V, F)])         # so that touching lips keep apart
    i = cKDTree(side(p['V'], p['F'])).query(side(V, [tuple(f) for f in F]))[1] if 'J' in p else cKDTree(p['V']).query(V)[1]
    q = dict(p, V=V, F=[tuple(map(int, f)) for f in F])
    for k in ('col', 'uv', 'R', 'R0', 'J', 'deep', 'tone'):
        if q.get(k) is not None:
            q[k] = np.asarray(q[k])[i]
    return q


def features(V):
    """Where the light copy may lose points: 1 on cranium and neck, near 0 on eyes, brows, nose, mouth and ears."""
    a, y, z = abs(V[:, 0]), V[:, 1], V[:, 2]
    near = np.maximum.reduce([smoothstep(66, 58, a) * smoothstep(1546, 1552, z) * smoothstep(1602, 1596, z) * smoothstep(-10, -25, y), smoothstep(32, 26, a) * smoothstep(1490, 1498, z) * smoothstep(1556, 1550, z) * smoothstep(-45, -58, y),
                              smoothstep(64, 70, a) * smoothstep(8, 14, y) * smoothstep(60, 52, y) * smoothstep(1536, 1542, z) * smoothstep(1604, 1598, z),
                              .93 * smoothstep(54, 48, a) * smoothstep(1596, 1600, z) * smoothstep(1642, 1636, z) * smoothstep(-20, -35, y)])
    return 1 - .97 * near


def main():
    keep = os.environ.get('FACE_CACHE')       # while trying out sliders: reuse the finished head, hair and clothes
    if keep and os.path.exists(keep):
        parts, kinds, clothes = pickle.load(open(keep, 'rb'))
    else:
        parts, kinds, clothes = pieces()
        if keep:
            pickle.dump((parts, kinds, clothes), open(keep, 'wb'))
    write(parts, kinds, clothes)


def pieces():
    kit.PARTS.clear(); cast = head.head(); mouth.build(cast)
    for k, _ in looks.HAIRS:
        looks.hair(k, cast)
    head.circlet(); parts = list(kit.PARTS); kit.PARTS.clear()
    for k, _ in looks.OUTFITS:
        looks.outfit(k)
    clothes = [lighter(p, 1 if len(p['V']) < 300 else 1 if p['name'] == 'under' else .45 if p['outfit'] == 'knight' else .16 if len(p['V']) > 9000 else .6, lambda V: V[:, 2] > -1) for p in map(lambda p: looks.level(p, 1375), kit.PARTS) if (p['V'][:, 2] > 1395).any()]
    head.paint_eyes(os.path.join(tempfile.gettempdir(), 'eyes.png'), split=[os.path.join(OUT, f'eyes_{k}.png') for k in 'ab'])
    parts = [lighter(p, .46 if p['name'] == 'face' else 1 if p['group'] == 'Head' else .24 if p['group'] == 'Hair' else .5,
                     (lambda V: V[:, 2] > 1400) if p['name'] == 'face' else None, features if p['name'] == 'face' else None) for p in parts]
    order = lambda p: dict(face=0, eye=1, brow=2, lash=3, teeth=4, tongue=4)[p['name'].split('.')[0].split('_')[0]] if p['group'] == 'Head' else 5 if p['group'] == 'Hair' else 6
    parts.sort(key=order)
    kinds = [('face', 'eye', 'brow', 'lash', 'mouth', 'hair', 'circlet')[order(p)] for p in parts] + ['cloth'] * len(clothes); parts += clothes
    return parts, kinds, clothes


def write(parts, kinds, clothes):
    rig = fk.Rig(parts); nb = len(rig.B); clad = nb + rig.clad

    def final(V):                             # clothes are made for the final head and are not lengthened with it
        q = head.lengthen(V); q[clad] = V[clad]
        return q
    mus = muscles.meshes(); MV = np.vstack([m[1] for m in mus]).astype(float); mt = np.concatenate([muscles.store()[m[0] + '_t'] for m in mus]); mo = np.cumsum([0] + [len(m[1]) for m in mus])
    mc = fk.Pts(MV, np.full(len(MV), 'muscle')); hang = fk.Skin(MV, rig.B, rig.BF); skin = np.flatnonzero(rig.kind == 'skin'); dist, near = cKDTree(rig.V[skin]).query(MV, 6); near = skin[near]; w = 1 / (dist + 1); w /= w.sum(1, keepdims=True); mc.J = (w * np.concatenate([p.get('J', np.zeros(len(p['V']))) for p in parts])[near]).sum(1)

    def inner(p, b, out):
        """Muscles go with the bone at their root and with the skin where they come close to it; their own sliders shape them."""
        if p['layer'] == fk.A: return p['f'](mc)
        if p['layer'] == fk.B: return hang.follow(b)
        k = muscles.OWNER.get(p['id']); d = np.einsum('nk,nkc->nc', w, out[near]) * (mt ** 1.5)[:, None]
        if k:
            i = slice(mo[muscles.ORDER.index(k)], mo[muscles.ORDER.index(k) + 1]); d[i] = .35 * d[i] + muscles.own(p, MV[i], k)
        return d
    base = np.vstack([rig.B, rig.V, MV]); long = final(base); nm = nb + len(rig.V)
    blob, desc = bytearray(), {}

    def put(name, a, t):
        a = np.ascontiguousarray(a, t)
        while len(blob) % 4:
            blob.append(0)
        desc[name] = [t, len(blob), int(a.size)]; blob.extend(a.tobytes())

    # figures are rounded to what can be seen (about 0.01 mm), which makes the file compress much better
    fine = lambda a, n: np.round(np.asarray(a) * n) / n
    put('pos', fine(long, 128), 'float32')
    # segments of the point list, one mesh each
    segs, F, o = [dict(name='skull', v=[0, nb], f=[0, len(rig.BF) * 3])], [rig.BF], nb
    nf = len(rig.BF) * 3
    keys = [(k, p.get('style'), p.get('outfit'), p['mat']) if k in ('hair', 'cloth') else (k, None, None, None) for k, p in zip(kinds, parts)]
    move = sorted(range(len(parts)), key=lambda i: list(dict.fromkeys(keys)).index(keys[i])); assert move == list(range(len(parts))) or all(kinds[i] == 'cloth' for i in range(len(parts)) if move[i] != i)
    starts = np.cumsum([nb] + [len(p['V']) for p in parts])
    for key in dict.fromkeys(keys):           # points of one mesh are one run, so clothes are taken part by part
        ids = [i for i, k in enumerate(keys) if k == key]
        for run in np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1):
            fa = nf
            for i in run:
                f = np.array(parts[i]['F'])
                if key[0] == 'face':              # the lining of the mouth is a mesh of its own over the same points
                    in_ = (parts[i]['deep'][f] > .25).all(1); lining = f[in_]; f = f[~in_]
                f = f + starts[i]; F.append(f); nf += f.size
            q = dict(name=key[0], v=[int(starts[run[0]]), int(starts[run[-1] + 1] - starts[run[0]])], f=[fa, nf - fa])
            segs.append({**q, **({} if key[1] is None else dict(style=key[1])), **({} if key[2] is None else dict(outfit=key[2], mat=key[3]))})
            if key[0] == 'face': F.append(lining + starts[run[0]]); segs.append(dict(name='lining', v=segs[-1]['v'], f=[nf, lining.size])); nf += lining.size
    for (k, _, f, _), a, b in zip(mus, mo, mo[1:]):
        f = np.vstack([f[:, :3], f[:, [0, 2, 3]]]); F.append(f + nm + a); segs.append(dict(name='muscle', id=k, v=[int(nm + a), int(b - a)], f=[nf, f.size])); nf += f.size
    put('tri', np.concatenate(F), 'uint32')
    col = np.ones((len(base), 3)); uv = np.zeros((len(base), 2)); o = nb
    for p in parts:
        n = len(p['V'])
        if p.get('col') is not None: col[o:o + n] = p['col']
        if p.get('uv') is not None: uv[o:o + n] = p['uv']
        o += n
    col[nm:] = np.vstack([m[3] for m in mus])
    put('col', np.clip(col ** .5, 0, 1) * 65535, 'uint16'); put('uv', fine(uv, 8192), 'float32')
    put('lid', np.round(lids.place(parts[0]['V'], -15) * 100), 'int16'); at_, w_ = lids.roots(parts[0]['V'], parts[0]['F']); put('root', at_, 'uint32'); put('rootw', fine(w_, 4096), 'float32')
    put('tone', np.round(np.clip(parts[0]['tone'], 0, 1) * 255), 'uint8')
    # which part a click selects
    ids = [k for k, _ in fk.PARTS_JA]
    x, y, z = base.T; a = abs(x); part = np.full(len(base), ids.index('cheek'))
    for k, m in (('head', (z > 1597) | (y > 20)), ('jaw', (z < np.interp(a, [0, 22, 45, 62], [1497, 1500, 1513, 1530])) | (z < 1472)), ('mouth', (a < 27) & (z > 1497) & (z < 1522) & (y < -45)),
                 ('brow', (a < 62) & (z > 1577) & (z < 1597) & (y < -20)), ('eye', (((a - 34.5) / 24) ** 2 + ((z - 1567) / 11.5) ** 2 < 1) & (y < -15)),
                 ('nose', (a < 17) & (z > 1522) & (z < 1569) & (y < -68)), ('ear', (a > 64) & (y > 12) & (y < 56) & (z > 1536) & (z < 1604))):
        part[m] = ids.index(k)
    for g, k in ((fk.LOWER, 'jaw'), (fk.UPPER, 'mouth'), (fk.CHEEK, 'cheek'), (fk.NASAL, 'nose')):
        part[:nb][rig.G == g] = ids.index(k)
    part[:nb][(rig.G == fk.CRANIUM)] = ids.index('head')
    part[nb:nm][np.isin(rig.kind, ['teeth', 'tongue'])] = ids.index('mouth'); part[nb:nm][rig.kind == 'brow'] = ids.index('brow'); part[nb:nm][rig.kind == 'eye'] = ids.index('eye'); part[nb:nm][rig.kind == 'lash'] = ids.index('lash')
    part[nm:] = ids.index('muscle')
    put('part', part, 'uint8')
    # flesh may sink towards the bone only so far
    U, lim = np.zeros((len(base), 3)), np.full(len(base), 999.)
    U[nb + rig.on] = rig.skin.U; lim[nb + rig.on] = rig.skin.limit
    put('U', fine(U, 512), 'float32'); put('lim', fine(lim, 64), 'float32')
    sliders = []
    for p in fk.P:
        q = {k: p[k] for k in ('id', 'part', 'label', 'lo', 'hi', 'unit', 'layer')}
        if p['f'] is not None:
            b_, o_ = rig.delta(p); d = np.vstack([b_, o_, inner(p, b_, o_)]); far = 100 if p['id'] == 'x_jaw' else 1; d = (final(base + d * far) - long) / far          # the jaw goes far enough to leave the evenly stretched part
            m = max(abs(p['lo']), abs(p['hi'])); i = np.flatnonzero(np.linalg.norm(d, axis=1) * m > .03)
            q['k'] = float(max(abs(d[i]).max() / 32000, .02 / m))
            put('i_' + p['id'], np.diff(i, prepend=0), 'uint16') if len(i) and np.diff(i, prepend=0).max() < 65536 else put('i_' + p['id'], np.diff(i, prepend=0), 'uint32')
            put('d_' + p['id'], np.round(d[i] / q['k']), 'int16')
        sliders.append(q)
    head_ = dict(arrays=desc, segs=segs, sliders=sliders, parts=fk.PARTS_JA, presets=fk.PRESETS, macros=fk.MACROS, owner=muscles.OWNER, muscles=muscles.NAME, hairs=looks.HAIRS, outfits=looks.OUTFITS, wear=looks.WEAR, over=looks.OVER, look=looks.DEFAULT, starters=looks.STARTERS, swatches=looks.SWATCHES, bmax=head.B_MAX,
                 base=dict(skin=head.SKIN.tolist(), hair=head.HAIR.tolist(), lip=head.LIP.tolist(), lid=head.SKIN.tolist()), cloth={m: dict(color='#' + MATS[m][0].lower(), metal=MATS[m][1], rough=MATS[m][2]) for m in dict.fromkeys(p['mat'] for p in clothes)}, iris=[fk.iris_centre(True), fk.iris_centre(False)],
                 mats={k: srgb(MATS[k][0])[:3] for k in ('brow', 'lash', 'steel')}, ref=[-118, 118, 1440, 1700])
    raw = len(blob); blob = bytearray(gzip.compress(bytes(blob), 9, mtime=0))
    packed = len(blob)
    while len(blob) % 4:
        blob.append(0)
    j = json.dumps(dict(asset=dict(version='2.0'), buffers=[dict(byteLength=len(blob))], extras=dict(head_, gzip=packed)), ensure_ascii=False).encode(); j += b' ' * (-len(j) % 4)
    with open(os.path.join(OUT, 'face.glb'), 'wb') as f:
        f.write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(j) + len(blob), len(j), 0x4E4F534A) + j + struct.pack('<II', len(blob), 0x004E4942) + blob)
    import skinmap; got = skinmap.load(); skinmap.add(*got); skinmap.save(*got)
    im = Image.open(os.path.join(ROOT, 'reference/knight_b1_turnaround.png')).convert('RGB'); a, b, c, d = head_['ref']
    for k, cx in CX.items():
        im.resize((944, 1040), Image.LANCZOS, box=(cx + a / S, GY - d / S, cx + b / S, GY - c / S)).save(os.path.join(OUT, k + '.jpg'), quality=86)
    print('points', len(base), {k: sum(s['f'][1] // 3 for s in segs if s['name'] + ':' + s.get('style', s.get('outfit', '')) == k) for k in dict.fromkeys(s['name'] + ':' + s.get('style', s.get('outfit', '')) for s in segs)}, 'meshes', len(segs), '%.1f MB, gzipped %.1f MB' % (raw / 1e6, len(blob) / 1e6))


if __name__ == '__main__':
    main()
