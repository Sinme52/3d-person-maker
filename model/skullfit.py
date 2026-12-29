"""Fit a real skull inside the knight's head and write skull.npz. Run once: python skullfit.py <folder of BodyParts3D .obj files>

Skull: BodyParts3D, (c) The Database Center for Life Science, licensed under CC Attribution 4.0 International
(https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html, isa_BP3D_4.0_obj_99.zip).
Changes: warped to the knight's face, simplified and mirrored-landmark symmetrised.
Each landmark on the bone goes to the knight's skin moved inwards by about the usual depth of the soft tissue there.
"""
import bpy, glob, os, re, sys
from kit import *
import basehead, head
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.interpolate import RBFInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
CRANIUM, CHEEK, NASAL, UPPER, LOWER = range(5)        # bone groups
GROUP = {'FJ3289': LOWER, 'FJ3269': UPPER, 'FJ3375': UPPER, 'FJ3273': UPPER, 'FJ3379': UPPER, 'FJ3287': CHEEK, 'FJ3392': CHEEK, 'FJ3272': NASAL, 'FJ3378': NASAL}

# (skull x, y, z), then skin point on the knight seen from the front ('f', x, z) or side ('s', y, z), and tissue depth
MARKS = (((0, -178, 1595), 'f', 0, 1637, 5), ((0, -178, 1570), 'f', 0, 1613, 5), ((0, -177, 1550), 'f', 0, 1592, 5.5), ((0, -176, 1541), 'f', 0, 1580, 6),
         ((0, -174, 1532), 'f', 0, 1566.5, 6.5), ((0, -190, 1511), 'f', 0, 1549, 3.5),
         ((0, -172, 1438), 'f', 0, 1492, 9.5), ((0, -173, 1430), 'f', 0, 1486, 9.5),
         ((31, -170, 1542), 'f', 34, 1586, 6), ((12, -168, 1525), 'f', 14, 1568, 7), ((30, -163, 1503), 'f', 34, 1551, 6), ((50, -147, 1522), 'f', 57.5, 1567, 5.5),
         ((52, -150, 1535), 'f', 57, 1581, 6), ((40, -160, 1492), 'f', 44, 1541, 9), ((44, -150, 1482), 's', -36, 1530, 15),
         ((65, -118, 1506), 's', -6, 1557, 7.5), ((60, -135, 1505), 's', -24, 1555, 7.5),
         ((43, -101, 1456), 's', -1, 1512, 9), ((46, -98, 1475), 's', 5, 1530, 12), ((42, -125, 1455), 's', -24, 1505, 11), ((30, -150, 1440), 's', -42, 1494, 9.5),
         ((60, -118, 1550), 's', -8, 1603, 8), ((72, -80, 1570), 's', 35, 1625, 7), ((66, -118, 1590), 's', 0, 1645, 6))
# (skull point, bone position on the knight)
FIXED = (((0, -179, 1479), (0, -75.5, 1526.5)), ((12, -168, 1484), (10.5, -69, 1530)), ((11, -168, 1498), (9.5, -70, 1541)), ((0, -178, 1469), (0, -74, 1519)),
         ((18, -174, 1469), (17, -68.5, 1519.5)), ((30, -160, 1470), (29, -56, 1521)),
         ((8, -183, 1455), (7.5, -72.5, 1511.5)), ((26, -170, 1455), (25, -61, 1512)), ((8, -177, 1451), (7.5, -70.5, 1508)), ((0, -167, 1422), (0, -53, 1481)),
         ((25, -155, 1427), (21, -42, 1487)), ((40, -130, 1441), (31.5, -25, 1494)), ((50, -96, 1504), (55, 13, 1561)), ((0, -80, 1636), (0, 6, 1682)))


def obj(p):
    V, F = [], []
    for l in open(p):
        if l.startswith('v '):
            V.append([float(t) for t in l.split()[1:4]])
        elif l.startswith('f '):
            F.append([int(t.split('/')[0]) - 1 for t in l.split()[1:]])
    return np.array(V), F


def decimate(V, F, ratio, group=None):
    """Collapse edges with Blender's modifier. group: per-vertex weight, 0 keeps the detail there."""
    m = bpy.data.meshes.new('d'); m.from_pydata(V.tolist(), [], [tuple(map(int, f)) for f in F]); o = bpy.data.objects.new('d', m)
    bpy.context.scene.collection.objects.link(o)
    d = o.modifiers.new('d', 'DECIMATE'); d.ratio = ratio
    if group is not None:
        g = o.vertex_groups.new(name='g')
        for i, w in enumerate(group):
            g.add([i], float(w), 'REPLACE')
        d.vertex_group = 'g'
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles()
    v = np.array([p.co for p in e.vertices]); f = np.array([t.vertices for t in e.loop_triangles])
    bpy.data.objects.remove(o)
    return v, f


def outer(V, F, reach=400, need=1):
    """Faces that can be seen from outside: at least one of many directions leaves the head without hitting anything."""
    t = BVHTree.FromPolygons(V.tolist(), [tuple(map(int, f)) for f in F])
    k = np.arange(46) + .5; h = np.arccos(1 - 2 * k / 46); a = np.pi * (1 + 5 ** .5) * k
    D = np.stack([np.cos(a) * np.sin(h), np.sin(a) * np.sin(h), np.cos(h)], -1)
    keep = np.zeros(len(F), bool)
    for i, f in enumerate(F):
        p = V[list(f)]; c = p.mean(0); n = norm(np.cross(p[1] - p[0], p[2] - p[0]))
        q = Vector(c); hits = 0
        for d in D[abs(D @ n) > .25]:
            if t.ray_cast(q + Vector(d) * .05, Vector(d), reach)[0] is None:
                hits += 1
                if hits >= need:
                    keep[i] = True; break
    return keep


def compact(V, F):
    F = np.asarray(F); u, inv = np.unique(F, return_inverse=True)
    return V[u], inv.reshape(F.shape)


def main(src):
    parts = [(re.sub(r'.*/|\.obj', '', p), *obj(p)) for p in sorted(glob.glob(os.path.join(src, '*.obj')))]
    V = np.concatenate([v for _, v, _ in parts]); F = []; n = 0
    for _, v, f in parts:
        F += [tuple(i + n for i in q) for q in f]; n += len(v)
    t = BVHTree.FromPolygons(V.tolist(), F)
    _, up, lo = head.eye_outline()
    K, KF, *_ = basehead.fitted(up, lo[::-1])
    skin = basehead.Cast(K, KF)
    quad = np.array([f for f in KF if len(f) == 4])
    skin_out = basehead.Cast(K, quad[outer(K, quad, 60, 5)])                # without mouth, nostril and eye cavities
    S, T = [], []
    for p, view, a, z, d in MARKS:
        h = skin.t.ray_cast(Vector((a, -900, z)), Vector((0, 1, 0))) if view == 'f' else skin.t.ray_cast(Vector((400, a, z)), Vector((-1, 0, 0)))
        N = np.array(h[1]); N = N if N @ ([0, -1, 0] if view == 'f' else [1, 0, 0]) > 0 else -N
        S.append(p); T.append(np.array(h[0]) - N * d)
    for p, q in FIXED:
        S.append(p); T.append(np.array(q, float))
    for z, z2 in ((1500, 1540), (1560, 1590), (1600, 1640)):          # back of the head
        S.append((0, *np.array(t.ray_cast(Vector((0, 900, z)), Vector((0, -1, 0)))[0])[1:])); T.append(skin.back(z2) - [0, 6, 0])
    S, T = np.array(S, float), np.array(T, float)
    m = np.array([-1., 1, 1]); two = abs(S[:, 0]) > 1
    S, T = np.vstack([S, S[two] * m]), np.vstack([T, T[two] * m])
    S = np.array([t.find_nearest(Vector(p))[0] for p in S])            # snap both sides to the bone: evens out its asymmetry
    warp = RBFInterpolator(S, T - S, kernel='thin_plate_spline', smoothing=2)
    allf = np.concatenate([[(q[0], q[i], q[i + 1]) for q in f for i in range(1, len(q) - 1)] + 0 * o for (_, v, f), o in
                           zip(parts, np.cumsum([0] + [len(v) for _, v, _ in parts])[:-1]) for f in [[tuple(i + o for i in q) for q in f]]])
    vis = outer(V, allf)
    out, tri, grp, th, n, n0 = [], [], [], [], 0, 0
    for k, v, f in parts:
        tri_ = np.array([(q[0], q[i], q[i + 1]) for q in f for i in range(1, len(q) - 1)])
        a = vis[n0:n0 + len(tri_)]; n0 += len(tri_)
        if a.sum() < 20:
            continue
        v, f = compact(v, tri_[a])
        v, f = decimate(v, f, min(1, (260 if 1254 <= int(k[2:]) <= 1281 else 2600 if k in GROUP else 1500 if len(v) < 6000 else 2600) / len(v)))
        g = GROUP.get(k, CRANIUM)
        if 1254 <= int(k[2:]) <= 1281:
            g = LOWER if v[:, 2].mean() < 1453 else UPPER
        out.append(v + warp(v)); tri.append(f + n); grp.append(np.full(len(v), g)); th.append(np.full(len(v), 1254 <= int(k[2:]) <= 1281)); n += len(v)
    V, F, G = np.concatenate(out), np.concatenate(tri), np.concatenate(grp); tooth = np.concatenate(th)
    still = tooth | ((G == UPPER) & (abs(V[:, 0]) < 32) & (V[:, 2] < 1548))      # pinned well inside by the landmarks above
    # nowhere closer to the surface than 2.5 mm
    for k in range(3):
        D = np.zeros((len(V), 3)); worst = 0
        for i, p in enumerate(V):
            q, nn, _, d = skin_out.t.find_nearest(Vector(p)); q, nn = np.array(q), np.array(nn)
            s = (q - p) @ nn                                          # > 0 inside
            if s < 2.5 and d < 12 and not still[i]:
                D[i] = -nn * (2.5 - s); worst = max(worst, 2.5 - s)
        print('pass', k, 'pushed', int((abs(D).sum(1) > 0).sum()), 'worst %.1f' % worst)
        V = V + D
    print('skull', len(V), len(F), np.bincount(G))
    np.savez_compressed(os.path.join(HERE, 'skull.npz'), V=V.astype('float32'), F=F.astype('int32'), G=G.astype('uint8'), tooth=tooth)


if __name__ == '__main__':
    main(sys.argv[1])
