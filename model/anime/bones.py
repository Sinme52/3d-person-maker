"""The skeleton inside the figure: what neck, shoulders and joints are built on.

  python model/anime/bones.py [character.json] [out.vrm]      how deep the bones lie under the skin, at rest and with the head turned; out.vrm: the skeleton alone, moving like the figure (for pack_viewer.mjs)

bones.npz (made by bonefit.py): bones, cartilage and the muscles of the neck in the courier's size. BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International, changed to fit this figure.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
import skeleton as sk
import body
import face as fc
from sewing import limb_of
from shape import Parts, norm, step

HERE = os.path.dirname(os.path.abspath(__file__)); TOPS = ('bone', 'cartilage', 'muscle')
MATS = {k: dict(color=c, shade=s, toony=.2, shift=-.1, line='#4d4338', width=.35) for k, c, s in (('bone', '#ece3cf', '#a3957d'), ('cartilage', '#b9cfdd', '#7490a3'), ('muscle', '#c9685c', '#7d3a35'))}
ORDER = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh')


def load():
    """[dict(name, kind, V, F)] in the pose and size the courier is modelled in."""
    z = np.load(f'{HERE}/bones.npz'); p, f = z['points'], z['faces']
    return [dict(name=str(n), kind=str(k), V=z['V'][p[i]:p[i + 1]].astype(float), F=z['F'][f[i]:f[i + 1]]) for i, (n, k) in enumerate(zip(z['name'], z['kind']))]


def owner(b):
    """The joints that carry a bone: [(joint, share of each point)]. A bone is stiff, so all its points have the same shares; muscles stretch as the skin does."""
    n, V = b['name'], b['V']; one = np.ones(len(V)); s = n.split()[0] if n.startswith(('left', 'right')) else None; stiff = lambda w: [(j, one * float(np.ravel(x)[0])) for j, x in w]
    if b['kind'] == 'muscle': return fc._head_bones(V)
    for w in ('index', 'middle', 'ring', 'little'):
        if f'{w} finger' in n: return [(s + w.title() + {'proximal': 'Proximal', 'middle': 'Intermediate', 'distal': 'Distal'}[n.replace(s + ' ', '').split()[0]], one)]
    if 'thumb' in n or 'first metacarpal' in n: return [(s + 'Thumb' + ('Metacarpal' if 'metacarpal' in n else 'Proximal' if 'proximal' in n else 'Distal'), one)]
    if 'toe' in n: return [(s + 'Toes', one)]
    for w, j in (('clavicle', 'Shoulder'), ('scapula', 'Shoulder'), ('humerus', 'UpperArm'), ('radius', 'LowerArm'), ('ulna', 'LowerArm'), ('femur', 'UpperLeg'), ('patella', 'UpperLeg'), ('tibia', 'LowerLeg'), ('fibula', 'LowerLeg')):
        if w in n: return [(s + j, one)]
    c = V.mean(0)
    if c[2] < 130: return [(s + 'Foot', one)]
    if s and abs(c[0]) > 200: return [(s + 'Hand', one)]
    if 'hip bone' in n or n == 'sacrum': return [('hips', one)]
    if 'cervical' in n or n in ('axis', 'thyroid cartilage', 'hyoid bone'): return stiff(fc._head_bones(c[None]))
    if c[2] > 1330: return [('head', one)]
    return stiff(body.trunk(c[None][:, 2]))


def womanly(b, V):
    """A woman's ribs and pelvis, from the man's that were scanned (measured on plates II and V of J. Marshall, A Rule of Proportion): ribs about an eighth narrower; hip bones lower, with a wide ring and a wide arch under the pubic bones. The hip joints stay where they are."""
    n = b['name']; x, y, z = V.T; side = np.sign(x); a = abs(x); hip = sk.HIP[2]
    if ' rib' in n or b['kind'] == 'cartilage' and 1040 < z.mean() < 1250: x = x - side * .125 * np.maximum(a - 22, 0)
    if 'hip bone' in n:
        low = step(hip + 4, hip - 34, z); ring = np.exp(-((z - hip - 14) / 30) ** 2) * step(74, 48, a)
        x = x + side * (15 * low * step(6, 34, a) + 7 * ring * step(4, 24, a)); z = z + .2 * np.maximum(hip - 6 - z, 0) - .09 * np.maximum(z - hip - 20, 0)
    if n == 'sacrum' or 'coccy' in n: x = x * 1.08; z = z - .09 * np.maximum(z - hip - 20, 0) + .12 * np.maximum(hip + 20 - z, 0)
    return np.stack([x, y, z], -1)


def parts(shape=None):
    P = Parts(); female = getattr(shape, 'sex', 'female') == 'female'
    for b in load():
        w = owner(b); V = womanly(b, b['V']) if female else b['V'].copy()
        if b['kind'] == 'muscle': k = (body.NECK - 1) * step(1232, 1290, V[:, 2]) * step(1405, 1345, V[:, 2]) if body.NECK > 1 else 0; V[:, 0] *= 1 + .5 * k; V[:, 1] = -8 + (V[:, 1] + 8) * (1 + .3 * k)      # a thick neck is thick with muscle
        P.add(b['name'], shape(V, limb_of(w[0][0]), .25) if shape else V, b['F'], b['kind'], w, b['kind'].title(), line=b['kind'] != 'muscle')
    for p in P:                                                  # paper-thin places, where the two sides cancel out
        k = np.linalg.norm(p['N'], axis=1) < .5; p['N'][k] = norm(p['V'][k] - p['V'].mean(0) + 1e-6)
    return P


def joints():
    """Where the neck and the head turn, read off the bones: middle of the disc under the seventh neck vertebra, and of the two hollows of the atlas that carry the skull."""
    B = {b['name']: b['V'] for b in load()}; solid = lambda V: V[(abs(V[:, 0]) < 9) & (V[:, 1] < V[:, 1].min() + 16)]; a, t = solid(B['seventh cervical vertebra']), solid(B['first thoracic vertebra'])
    top = B['atlas']; q = top[(abs(top[:, 0]) > 9) & (abs(top[:, 0]) < 24)]; q = q[q[:, 2] > np.percentile(q[:, 2], 70)]
    return dict(neck=np.array([0, a[:, 1].mean(), (a[:, 2].min() + t[:, 2].max()) / 2]), head=np.array([0, q[:, 1].mean(), q[:, 2].mean()]))


def turned(p, pose):
    """Points of a part with the neck and head turned: pose {joint: 3x3}."""
    n, h = (np.asarray(sk.BONES[j][0], float) for j in ('neck', 'head')); A, B = pose['neck'], pose['head']; V = p['V']; go = dict(neck=(V - n) @ A.T + n, head=((V - h) @ B.T + h - n) @ A.T + n); out = np.zeros_like(V); s = 0
    for j, w in p['bones']: out += w[:, None] * go.get(j, V); s = s + w
    return out / np.asarray(s)[:, None]


def _closed(V, F):
    """The skin with every opening (eyes, mouth) shut by a fan; from its lower edge it goes on downwards."""
    k, i = np.unique(np.round(V, 2), axis=0, return_inverse=True); F = i.ravel()[F]; V = k; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); own = set(map(tuple, e)); nxt = {}
    for a, b in e:
        if (b, a) not in own: nxt.setdefault(int(b), []).append(int(a))
    V, F = [V], [F]; n = len(V[0])
    while nxt:
        a = next(iter(nxt)); loop = [a]
        while True:
            q = nxt.get(loop[-1])
            if not q: break
            b = q.pop()
            if not q: del nxt[loop[-1]]
            if b == a: break
            loop.append(b)
        r = np.array(loop); m = V[0][r].mean(0); V.append((m - [0, 0, 1000 if m[2] < V[0][:, 2].min() + 60 else 0])[None]); F.append(np.stack([r, np.roll(r, -1), np.full(len(r), n)], 1)); n += 1
    return np.vstack(V), np.vstack(F)


@njit(cache=True, parallel=False)
def _turns(q, A, B, C):
    """How often the closed skin goes round each point: 0 outside, 1 inside, more where it is folded over itself."""
    out = np.zeros(len(q))
    for i in range(len(q)):
        w = 0.
        for t in range(len(A)):
            a, b, c = A[t] - q[i], B[t] - q[i], C[t] - q[i]; la, lb, lc = np.sqrt((a * a).sum()), np.sqrt((b * b).sum()), np.sqrt((c * c).sum())
            det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]); w += np.arctan2(det, la * lb * lc + (a * b).sum() * lc + (b * c).sum() * la + (c * a).sum() * lb)
        out[i] = w / (2 * np.pi)
    return out


def depths(skin, bones, low, high):
    """{name: mm} how far under the skin the nearest point of each piece lies, between two heights of the resting figure. Below 0: it sticks out."""
    V, F = _closed(*skin[:2]); A, B, C = (np.ascontiguousarray(V[F[:, i]].astype(float)) for i in range(3)); n = norm(np.cross(B - A, C - A)); c = (A + B + C) / 3; t = cKDTree(np.vstack([c, A, B, C])); out = {}; m = len(F)
    for p, q in bones:
        k = (p['V'][:, 2] > low) & (p['V'][:, 2] < high)
        if not k.any(): continue
        q = q[k]; i = t.query(q, 8)[1] % m; far = abs(((A[i] - q[:, None]) * n[i]).sum(-1)); far = np.median(far, 1); near = np.argsort(far)[:25]; s = np.where(abs(_turns(np.ascontiguousarray(q[near].astype(float)), A, B, C)) > .5, 1, -1); out[p['name']] = float((far[near] * s).min())
    return out


POSES = {'rest': (0, 0, 0), 'nod': (35, 0, 0), 'up': (-32, 0, 0), 'turn': (0, 60, 0), 'tilt': (0, 0, 30)}


def check(shape=None):
    """{pose: {piece: depth}} for the bones from the crown down to the collarbones. Half of each turn is in the neck, half in the head. The upper arm bones lie in the arm, which is not part of this skin."""
    from scipy.spatial.transform import Rotation
    H = Parts(); fc.build(H); f = next(p for p in H if p['name'] == 'face')
    if shape: f['V'] = shape(f['V'])
    B = [p for p in parts(shape) if p['mat'] != 'muscle' and 'humerus' not in p['name']]; up = (lambda z: float(shape.z(z))) if shape else float; out = {}
    for k, (x, z, y) in POSES.items():
        R = Rotation.from_euler('xyz', [x / 2, y / 2, z / 2], degrees=True).as_matrix(); pose = dict(neck=R, head=R); out[k] = depths((turned(f, pose), f['F'], None), [(p, turned(p, pose)) for p in B], up(1228), up(1600))
    return out


def main(args):
    import sewing, looks, vrm
    c = json.load(open(next(a for a in args if a.endswith('.json')))) if any(a.endswith('.json') for a in args) else {}; shape = sewing.Shape(**c.get('body', {})); keep = dict(sk.BONES)
    with looks.worn(c.get('face')):
        for j, p in joints().items(): print(f'{j}: bones {p.round(1)}, figure {sk.BONES[j][0]}')
        try:
            for b, (h, up) in list(sk.BONES.items()): sk.BONES[b] = (shape(h, limb_of(b)), up)
            for k, d in check(shape).items(): n = sorted(d, key=d.get)[:4]; print(f'{k:5}', ', '.join(f'{m} {d[m]:.1f} mm' for m in n))
            for a in args:
                if a.endswith(('.vrm', '.glb')): print(vrm.write(a, parts(shape), MATS, {}, meta=dict(name='skeleton', authors=['Sinme52', 'BodyParts3D'], copyrightInformation='BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International')))
        finally: sk.BONES.clear(); sk.BONES.update(keep)


if __name__ == '__main__':
    main(sys.argv[1:])
