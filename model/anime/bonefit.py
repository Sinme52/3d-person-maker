"""python model/anime/bonefit.py <folder with isa_BP3D_4.0_obj_99.zip and isa_element_parts.txt>      (needs bpy; only to make bones.npz again)

A whole human skeleton and the muscles of the neck (BodyParts3D), bent into the anime courier. The trunk, neck and head follow pairs of landmarks (thin-plate spline);
arms, legs, hands and feet are laid from joint to joint. Left and right are made alike.
"""
import collections, os, sys, zipfile
import numpy as np
from scipy.interpolate import RBFInterpolator
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import skeleton as sk
from shape import norm

# (place in the real body, place in the courier), mm. x: her left, -y: forward, z: up
MID = (((0, -62, 1636), (0, -4, 1561)), ((0, 0, 1610), (0, 57, 1540)), ((0, 18, 1550), (0, 76, 1470)), ((0, 3, 1500), (0, 60, 1408)),                                   # crown, back of the skull
       ((0, -176, 1570), (0, -104, 1486)), ((0, -164, 1600), (0, -90.5, 1514)), ((0, -140, 1620), (0, -69, 1538)), ((0, -179, 1540), (0, -106, 1440)), ((0, -174, 1430), (0, -89, 1335)), ((0, -150, 1424), (0, -66, 1332)),                      # forehead, root of the nose, chin
       ((0, -88, 1470), (0, -24, 1376)), ((0, -41, 1472), (0, 14, 1378)), ((0, -89, 1420), (0, -22, 1333)), ((0, -41, 1412), (0, 13.5, 1325)),                             # atlas and fourth neck vertebra: front, spine
       ((0, -90, 1375), (0, -19, 1292)), ((0, -21, 1370), (0, 33, 1287)), ((0, -83, 1345), (0, -10, 1266)), ((0, -1, 1310), (0, 46, 1238)),                              # seventh neck vertebra, second and third of the chest
       ((0, -132, 1330), (0, -41, 1258)), ((0, -206, 1168), (0, -94, 1120)), ((0, -212, 1200), (0, -98, 1148)), ((0, -6, 1160), (0, 48, 1110)), ((0, -60, 1190), (0, 3, 1140)),                             # top and bottom of the breastbone, spine
       ((0, -93, 1063), (0, -26, 1045)), ((0, -30, 1040), (0, 28, 1035)), ((0, -105, 950), (0, -34, 968)), ((0, -30, 945), (0, 28, 962)), ((0, -10, 850), (0, 44, 890)), ((0, -130, 775), (0, -68, 850)))
SIDE = (((75, -60, 1560), (75, -2, 1478)), ((66, -70, 1505), (67, 2, 1410)), ((62, -150, 1510), (60, -74, 1410)), ((50, -100, 1440), (47, -25, 1348)), ((30, -168, 1427), (24, -82, 1335)),      # temple, ear, cheekbone, corner of the jaw, chin
        ((40, -64, 1472), (35, -6, 1378)), ((28, -66, 1420), (24, -3, 1332)), ((33, -55, 1380), (29, 8, 1296)), ((35, -45, 1335), (31, 22, 1262)),                        # sides of the vertebrae
        ((11, -135, 1328), (10, -43, 1257)), ((140, -60, 1345), (95, 13, 1242)), ((160, -40, 1340), (101, 24, 1230)), ((165, -75, 1318), sk.SHO), ((110, -15, 1190), (80, 50, 1128)),     # collarbone, shoulder, shoulder blade
        ((130, -100, 1150), (100, -26, 1108)), ((110, -80, 1040), (88, -10, 1030)), ((85, -80, 812), sk.HIP), ((140, -90, 930), (112, -24, 950)), ((60, -150, 1040), (48, -86, 1040)))    # ribs, hip
JOINT = dict(shoulder=(165, -75, 1318), elbow=(212, -63, 1040), wrist=(250, -112, 806), hip=(85, -80, 812), knee=(78, -95, 372), ankle=(71, -76, 0))
MUSCLES = {'trapezius': ('FJ1521', 'FJ1554'), 'sternocleidomastoid': ('FJ1595',), 'levator scapulae': ('FJ1532',), 'splenius capitis': ('FJ1545',), 'semispinalis capitis': ('FJ1538',), 'scalene muscle': ('FJ1592', 'FJ1593', 'FJ1594'), 'sternohyoid': ('FJ1596',)}
CARTILAGE = {'thyroid cartilage': ('FJ2808',), 'costal cartilage': ('FJ3239', 'FJ3242', 'FJ3245', 'FJ3248', 'FJ3251', 'FJ3254', 'FJ3255')}; BREASTBONE = ('FJ3290', 'FJ3178', 'FJ3153')
TEETH = [f'FJ{i}' for i in range(1254, 1282)]
HIDDEN = ('ethmoid', 'vomer', 'palatine', 'concha', 'lacrimal', 'sesamoid')                                     # inside the skull, or too small to see


def limb(V, a, b, A, B, thick):
    """Lay a bone from joint a to b onto A to B; thick: its girth."""
    a, b, A, B = (np.array(p, float) for p in (a, b, A, B)); u = norm(b - a); q = V - a; along = q @ u; R = sk.between(u, B - A)
    return A + (q - along[:, None] * u) @ R.T * thick + (along * np.linalg.norm(B - A) / np.linalg.norm(b - a))[:, None] * norm(B - A)


def frame(a, b):
    """Axes of a hand or foot: along it (a), across (b), out of it."""
    a = norm(a); b = norm(b - (b @ a) * a); return np.stack([a, b, np.cross(a, b)])


def other(V, F):
    """The same piece on the other side."""
    return V * [-1, 1, 1], np.asarray(F)[:, ::-1]


def main(src):
    from skullfit import compact, decimate
    z = zipfile.ZipFile(os.path.join(src, 'isa_BP3D_4.0_obj_99.zip')); part = collections.defaultdict(set)
    for l in open(os.path.join(src, 'isa_element_parts.txt')).read().splitlines()[1:]: _, n, f = l.split('\t'); part[n].add(f)
    name = {}
    for n in sorted(part, key=lambda n: (-len(part[n]), -len(n))): name.update({f: n for f in part[n]})
    name.update(dict.fromkeys(BREASTBONE, 'sternum'))

    def obj(i):
        V, F = [], []
        for l in z.read(f'isa_BP3D_4.0_obj_99/{i}.obj').decode().splitlines():
            if l.startswith('v '): V.append([float(t) for t in l.split()[1:4]])
            elif l.startswith('f '): q = [int(t.split('/')[0]) - 1 for t in l.split()[1:]]; F += [(q[0], q[k], q[k + 1]) for k in range(1, len(q) - 1)]
        u, k = np.unique(np.round(V, 3), axis=0, return_inverse=True); return compact(u, np.ravel(k)[np.array(F)])      # some files repeat the points of every triangle
    A = np.array([p for p, _ in MID] + [p for p, _ in SIDE] + [(-p[0], *p[1:]) for p, _ in SIDE], float); B = np.array([q for _, q in MID] + [q for _, q in SIDE] + [(-q[0], *q[1:]) for _, q in SIDE], float)
    warp = RBFInterpolator(A, B, kernel='thin_plate_spline', smoothing=20.); bones = {}
    for i in [*sorted(part['bone organ']), *BREASTBONE]:
        if any(w in name[i] for w in HIDDEN): continue
        V, F = obj(i)
        if V[:, 0].mean() > -3 and not (name[i] == 'hyoid bone' and i != 'FJ2772'): bones[i] = (V, F)
    mean = {name[i]: v.mean(0) for i, (v, _) in bones.items()}; far = lambda n: max(bones[next(i for i in bones if name[i] == n)][0], key=lambda p: -p[2] if 'finger' in n else -p[1])
    J = {k: np.array(v, float) for k, v in JOINT.items()}
    tip = far('distal phalanx of left middle finger'); H = frame(tip - J['wrist'], mean['left second metacarpal bone'] - mean['left fifth metacarpal bone']); H2 = frame(sk.FINGERS['Middle'][-1] - sk.WRI, sk.FORE); hs = np.linalg.norm(sk.FINGERS['Middle'][-1] - sk.WRI) / np.linalg.norm(tip - J['wrist'])
    toe = mean['distal phalanx of left second toe'] * [1, 1, 0] + [0, 0, J['ankle'][2]]; T2 = sk.BONES['leftToes'][0] * [1, 1, 0] + [0, 0, sk.ANK[2]]; K = frame(toe - J['ankle'], np.array([0, 0, 1.])); K2 = frame(T2 - sk.ANK, np.array([0, 0, 1.])); fs = hs      # the boots have thick soles
    print('hand %.2f, foot %.2f of the real one' % (hs, fs))

    def place(i, V):
        n, c = name[i], V.mean(0)
        if c[2] < 0: return sk.ANK + (V - J['ankle']) @ K.T @ K2 * fs
        if n in ('left femur', 'left patella'): return limb(V, J['hip'], J['knee'], sk.HIP, sk.KNEE, .82)
        if n in ('left tibia', 'left fibula'): return limb(V, J['knee'], J['ankle'], sk.KNEE, sk.ANK, .82)
        if n == 'left humerus': return limb(V, J['shoulder'], J['elbow'], sk.SHO, sk.ELB, .72)
        if n in ('left radius', 'left ulna'):                     # turned about its length until it meets the hand
            q = limb(V, J['elbow'], J['wrist'], sk.ELB, sk.WRI, .72); u = norm(sk.WRI - sk.ELB); f = limb((J['wrist'] + H[1])[None], J['elbow'], J['wrist'], sk.ELB, sk.WRI, 1.)[0] - sk.WRI; f, g = norm(f - f @ u * u), norm(H2[1] - H2[1] @ u * u); a = np.arctan2(np.cross(f, g) @ u, f @ g); d = q - sk.ELB; t = a * np.clip(d @ u / np.linalg.norm(sk.WRI - sk.ELB), 0, 1)[:, None]
            return sk.ELB + d * np.cos(t) + np.cross(u, d) * np.sin(t) + (d @ u)[:, None] * u * (1 - np.cos(t))
        if c[2] < 830 and c[0] > 200: return sk.WRI + (V - J['wrist']) @ H.T @ H2 * hs
        return warp(V)
    out = []
    size = lambda n, V: 1500 if n in ('mandible', 'occipital bone', 'frontal bone', 'left parietal bone', 'left temporal bone', 'left maxilla') else 620 if 'vertebra' in n else 1500 if n in ('left scapula', 'sacrum', 'left hip bone') else 420 if 'rib' in n else 160 if V[:, 2].mean() < 0 else 70 if V[:, 2].mean() < 830 and V[:, 0].mean() > 200 else 700

    def add(n, kind, i, V, F, most):
        if len(V) > most: V, F = decimate(V, F, most / len(V))
        V = np.asarray(V, float); F = np.asarray(F); area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1); V, F = compact(V, F[area > 1e-3])
        V = place(i, np.asarray(V, float)) if kind == 'bone' else warp(np.asarray(V, float)); two = abs(V[:, 0].mean()) > 3; n = n.replace('left ', '').replace('  ', ' ')
        for s, (v, f) in (('left ', (V, F)), ('right ', other(V, F))) if two else (('', (V, F)),): out.append((s + n, kind, v, f))
    for i, (V, F) in bones.items(): add(name[i], 'bone', i, V, F, size(name[i], V))
    for i in TEETH:
        V, F = obj(i)
        if V[:, 0].mean() > 0: add('tooth', 'bone', i, V, F, 90)
    for group, kind, most in ((MUSCLES, 'muscle', 700), (CARTILAGE, 'cartilage', 300)):
        for n, ids in group.items():
            for i in ids:
                V, F = obj(i)
                add(n, kind, i, *((V, F) if V[:, 0].mean() > -3 else other(V, F)), most)      # the muscles are of the right side
    k = np.cumsum([0] + [len(v) for _, _, v, _ in out]); np.savez_compressed(os.path.join(HERE, 'bones.npz'), V=np.vstack([v for _, _, v, _ in out]).astype('float32'), F=np.vstack([f for *_, f in out]).astype('int32'), points=k, faces=np.cumsum([0] + [len(f) for *_, f in out]), name=np.array([o[0] for o in out]), kind=np.array([o[1] for o in out]))
    print(len(out), 'pieces', k[-1], 'points', os.path.getsize(os.path.join(HERE, 'bones.npz')), 'bytes')


if __name__ == '__main__':
    main(sys.argv[1])
