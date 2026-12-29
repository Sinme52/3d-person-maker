"""The flat map of the skin, on which pictures are painted: python skinmap.py  ->  adds "map" and "cover" to editor/face.glb

The skin is cut down the back of the head, unfolded in one piece and evened out (as rigid as possible), so nothing overlaps.
Every point keeps one place on the map; "cover" fades the picture out along the cut, where hair or plain skin takes over.
"""
import bpy, gzip, heapq, json, os, struct
import numpy as np, scipy.sparse as sp
from collections import defaultdict
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

GLB = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'editor', 'face.glb')
ED = [(1, 2), (2, 0), (0, 1)]
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def load(path=GLB):
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); x = j['extras']
    return j, bytearray(gzip.decompress(b[28 + n:28 + n + x['gzip']]))


def array(j, blob, k):
    t, o, c = j['extras']['arrays'][k]; return np.frombuffer(bytes(blob), t, c, o)


def save(j, blob, path=GLB):
    z = bytearray(gzip.compress(bytes(blob), 9, mtime=0)); j['extras']['gzip'] = len(z); z += b'\0' * (-len(z) % 4); j['buffers'] = [dict(byteLength=len(z))]
    h = json.dumps(j, ensure_ascii=False).encode(); h += b' ' * (-len(h) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(h) + len(z)) + struct.pack('<I4s', len(h), b'JSON') + h + struct.pack('<I4s', len(z), b'BIN\0') + z)


def cut(P, T):
    """Points along the back of the head, from the neck to the crown."""
    A = defaultdict(set)
    for t in T:
        for i in range(3): A[t[i]].add(t[i - 1]); A[t[i - 1]].add(t[i])
    b = np.flatnonzero((P[:, 2] < 1428) & (P[:, 1] > 50)); s = b[abs(P[b, 0]).argmin()]; e = np.linalg.norm(P - [0, 10, P[:, 2].max()], axis=1).argmin()
    D, prev, h = {s: 0}, {}, [(0, s)]
    while h:
        d, i = heapq.heappop(h)
        if i == e: break
        if d > D[i]: continue
        for j in A[i]:
            c = d + np.linalg.norm(P[i] - P[j]) * (1 + abs(P[j, 0]) * 2) * (1 if P[j, 1] > 5 else 50)
            if c < D.get(j, 1e18): D[j] = c; prev[j] = i; heapq.heappush(h, (c, j))
    path = [e]
    while path[-1] != s: path.append(prev[path[-1]])
    return path


def unfold(P, T, path):
    seam = {tuple(sorted(q)) for q in zip(path, path[1:])}; me = bpy.data.meshes.new('skin'); me.from_pydata(P.tolist(), [], T.tolist())
    o = bpy.data.objects.new('skin', me); bpy.context.collection.objects.link(o); bpy.context.view_layer.objects.active = o; o.select_set(True)
    for e in me.edges: e.use_seam = tuple(sorted(e.vertices)) in seam
    me.uv_layers.new(); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.unwrap(method='ANGLE_BASED', fill_holes=True, margin=.004); bpy.ops.object.mode_set(mode='OBJECT')
    uv = np.empty(len(T) * 6, 'f4'); me.uv_layers[0].data.foreach_get('uv', uv); li = np.empty(len(T) * 3, 'i4'); me.loops.foreach_get('vertex_index', li)
    return uv.reshape(-1, 3, 2).astype(float), li.reshape(-1, 3)


def even(P, T, uvc, skin, rounds=150):
    """Give every part its share of the map: X (places), F (triangles of places), vid (place -> point)."""
    U, inv = np.unique(np.c_[T.ravel(), np.round(uvc.reshape(-1, 2) * 1e5)], axis=0, return_inverse=True); F = inv.reshape(-1, 3); vid = U[:, 0].astype(int); N = len(U); X = np.zeros((N, 2)); X[F.ravel()] = uvc.reshape(-1, 2)
    Q = P[vid]; C = Q[F].mean(1); a = abs(C[:, 0]); y, h = C[:, 1], C[:, 2]
    s = .8 + .3 * ss(40, -45, y) * ss(1440, 1500, h) * ss(1465, 1490, h) * ss(1640, 1605, h) + .55 * (y < 25) * ss(1492, 1478, h) * ss(1425, 1440, h) + .35 * np.exp(-((a - 34) / 19) ** 4 - ((h - 1567) / 11) ** 4) * (y < -25)
    s = np.where(skin, s, .3); p = Q[F]; e1 = p[:, 1] - p[:, 0]; l1 = np.linalg.norm(e1, axis=1); e1 /= l1[:, None]; n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); ar = np.linalg.norm(n, axis=1); e2 = np.cross(n / ar[:, None], e1)
    R = np.zeros((len(F), 3, 2)); R[:, 1, 0] = l1; d = p[:, 2] - p[:, 0]; R[:, 2, 0] = (d * e1).sum(1); R[:, 2, 1] = (d * e2).sum(1); R *= s[:, None, None]; co = np.zeros((len(F), 3))
    for k, (i, j) in enumerate(ED):
        u, v = R[:, i] - R[:, k], R[:, j] - R[:, k]; co[:, k] = np.clip((u * v).sum(1) / abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).clip(1e-9), .02, 8)
    I = np.concatenate([F[:, q] for i, j in ED for q in (i, j)]); J = np.concatenate([F[:, q] for i, j in ED for q in (j, i)]); L = sp.coo_matrix((np.concatenate([co[:, k] for k in range(3) for _ in 'ab']), (I, J)), (N, N)).tocsc(); L = sp.diags(np.asarray(L.sum(1)).ravel()) - L; S = splu((L + 1e-7 * sp.identity(N)).tocsc())
    area = lambda X: (lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    if np.median(area(X)) < 0: X[:, 0] *= -1
    X -= X[F].mean((0, 1)); X *= np.sqrt(abs(R[:, 1, 0] * R[:, 2, 1]).sum() / abs(area(X)).sum())
    for _ in range(rounds):
        M = sum(co[:, k, None, None] * np.einsum('ni,nj->nij', X[F[:, i]] - X[F[:, j]], R[:, i] - R[:, j]) for k, (i, j) in enumerate(ED)); u, _, v = np.linalg.svd(M); u[:, :, 1] *= np.linalg.det(u @ v)[:, None]; O = u @ v; b = np.zeros((N, 2))
        for k, (i, j) in enumerate(ED):
            g = co[:, k, None] * np.einsum('nij,nj->ni', O, R[:, i] - R[:, j]); np.add.at(b, F[:, i], g); np.add.at(b, F[:, j], -g)
        X = S.solve(b)
    big = connected_components(sp.coo_matrix((np.ones(len(F) * 2), (np.r_[F[:, 0], F[:, 0]], np.r_[F[:, 1], F[:, 2]])), (N, N)), False)[1]; m = big == np.bincount(big).argmax()
    X -= X[m].min(0) - 3; X /= X[m].max(0).max() + 3; X[~m] = 0; return X, F, vid, m


def add(j, blob):
    f, l = j['extras']['segs'][1:3]; assert (f['name'], l['name']) == ('face', 'lining'); a, n = f['v']; tri = array(j, blob, 'tri'); T = [tri[s['f'][0]:sum(s['f'])].reshape(-1, 3).astype(int) - a for s in (f, l)]; P = array(j, blob, 'pos').reshape(-1, 3)[a:a + n].astype(float)
    T, k = np.vstack(T), len(T[0]); path = cut(P, T); uvc, T2 = unfold(P, T, path); skin = np.arange(len(T)) < k; assert (np.sort(T2, 1) == np.sort(T, 1)).all()
    X, F, vid, _ = even(P, T2, uvc, skin); uv = np.zeros((n, 2)); uv[vid] = X; cover = ss(6, 22, cKDTree(P[path]).query(P)[0]); area = lambda q: (lambda a, b: abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); torn = area(uv[T]) > 1.0001 * area(X[F]) + 1e-9; cover[np.unique(T[torn])] = 0; cover[np.unique(T[k:])] = 0          # no picture inside the mouth
    for name, v, t in (('map', np.round(uv * 65535), 'uint16'), ('cover', np.round(cover * 255), 'uint8')):
        blob += b'\0' * (-len(blob) % 4); v = np.ascontiguousarray(v, t); j['extras']['arrays'][name] = [t, len(blob), int(v.size)]; blob += v.tobytes()
    print('skin map: one point is', round(1 / np.sqrt(area(X[F[skin]]).sum() / np.linalg.norm(np.cross(P[T[:k, 1]] - P[T[:k, 0]], P[T[:k, 2]] - P[T[:k, 0]]), axis=1).sum()) / 2048, 3), 'mm on a map of 2048')


if __name__ == '__main__':
    j, blob = load()
    if 'map' in j['extras']['arrays']: raise SystemExit('the file already has a map; build it anew with editor_export.py')
    add(j, blob); save(j, blob)
