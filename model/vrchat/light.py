"""Fewer triangles: every point that stays is one of the old ones, so its picture, weights and moves stay exactly right."""
import ctypes
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from meshoptimizer._loader import lib
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

_SIMPLIFY = lib.meshopt_simplifyWithAttributes; _P = ctypes.c_void_p; _N = ctypes.c_size_t      # called directly: the wrapper of the package (0.2.30a0) leaves out the kind of the error and fails
_SIMPLIFY.restype = _N; _SIMPLIFY.argtypes = [_P, _P, _N, _P, _N, _N, _P, _N, _P, _N, _P, _N, ctypes.c_float, ctypes.c_uint, _P]

# how much finer than the clothes a part is kept
CARE = dict(head=5., Face=5., eyes=4., lashes=14., Brows=4., eye_shade=2., eye_corners=2., hands=1.6, skin=1.3, hair=1.3, Hair=1.3, boots=1.2, trousers=.7, teeth_tongue=.8, mouth_lining=.5)
TEETH = 5.      # the front ones
THIN = ('lashes', 'hair', 'Hair', 'Brows')      # small loose pieces that must not be swept away
KEY = ('vrc.v_aa', 'vrc.v_oh', 'vrc.v_ss', 'vrc.blink', 'vrc.look_down', 'happy', 'angry', 'sad', 'surprised')


def whole(F):
    """without triangles that have no surface or lie twice on the same points"""
    s = np.sort(F, 1); F, s = (x[(s[:, 0] != s[:, 1]) & (s[:, 1] != s[:, 2])] for x in (F, s)); return F[np.sort(np.unique(s, axis=0, return_index=True)[1])]


def smile(p, wide=.02, deep=.016):
    """The triangles of the teeth that show when the mouth opens: small pieces near the front. Thinned as much as the gums and the tongue behind them, they would look like broken glass."""
    V, F = p['V'], p['F']; _, k = np.unique(np.round(V / 2e-5).astype(np.int64), axis=0, return_inverse=True); G = np.ravel(k)[F]; n = G.max() + 1
    c = connected_components(coo_matrix((np.ones(2 * len(G)), (G[:, :2].ravel('F'), G[:, 1:].ravel('F'))), (n, n)), directed=False)[1][G[:, 0]]; lo = np.full((c.max() + 1, 3), 9e9); hi = -lo
    for j in range(3): np.minimum.at(lo, c, V[F[:, j]]); np.maximum.at(hi, c, V[F[:, j]])
    return ((hi - lo)[:, 0] < wide)[c] & (hi[:, 2] > hi[:, 2].max() - deep)[c]


def lighten(parts, limit, log=print):
    total = sum(len(p['F']) for p in parts)
    if total <= limit: return [whole(p['F']) for p in parts]
    key = [np.round(p['V'] / 2e-5).astype(np.int64) for p in parts]; _, inv = np.unique(np.vstack(key), axis=0, return_inverse=True); inv = np.ravel(inv); own = np.repeat(np.arange(len(parts)), [len(p['V']) for p in parts])
    lo = np.full(inv.max() + 1, len(parts)); hi = np.zeros(inv.max() + 1, int); np.minimum.at(lo, inv, own); np.maximum.at(hi, inv, own); shared = np.split((lo != hi)[inv], np.cumsum([len(p['V']) for p in parts])[:-1])      # points two parts have in common must not move apart
    jobs = []
    for i, (p, lock) in enumerate(zip(parts, shared)):
        size = float(np.ptp(p['V'], axis=0).max()); A = [p['N'], p['uv']]; w = [.004] * 3 + [.7] * 2
        if p['col'] is not None: A.append(p['col'][:, :3]); w += [.01] * 3
        for k in KEY:
            if k in p['morphs']: A.append(p['morphs'][k]); w += [.6] * 3
        seen = smile(p) if p['name'] == 'teeth_tongue' else np.zeros(len(p['F']), bool)
        for F, care in ((p['F'][~seen], CARE.get(p['name'], 1.)), (p['F'][seen], TEETH)):
            if len(F): jobs.append((i, F.astype('u4').ravel().copy(), p['V'].astype('f4').copy(), np.ascontiguousarray(np.hstack(A).astype('f4')), (np.array(w) / size).astype('f4'), (lock | p['keep'] if 'keep' in p else lock).astype('u1'), care, 0 if p['name'] in THIN else 8))
    def one(j, e):
        _, F, V, A, w, lock, care, rest = j; out = np.zeros_like(F); n = _SIMPLIFY(out.ctypes.data, F.ctypes.data, len(F), V.ctypes.data, len(V), 12, A.ctypes.data, A.shape[1] * 4, w.ctypes.data, len(w), lock.ctypes.data, 0, e / care, 4 | rest, None); return whole(out[:n].reshape(-1, 3).astype(int))      # error in metres; loose crumbs smaller than it go
    with ThreadPoolExecutor() as pool:
        a, b, best = 1e-5, .03, None
        for _ in range(11):
            e = (a * b) ** .5; done = list(pool.map(lambda j: one(j, e), jobs)); r = [np.vstack([f for j, f in zip(jobs, done) if j[0] == i]) for i in range(len(parts))]; n = sum(len(f) for f in r)
            if n <= limit: b, best = e, r
            else: a = e
    if best is None: raise SystemExit(f'cannot go below {limit} triangles')
    log(f'triangles {total:,} -> {sum(len(f) for f in best):,} (within {b * 1000:.2f} mm on clothes, finer on the face): ' + ', '.join(f"{p['name']}/{p['mat']['name']} {len(p['F']):,}>{len(f):,}" for p, f in zip(parts, best) if len(p['F']) != len(f)))
    return best
