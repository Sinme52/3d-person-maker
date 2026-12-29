"""measures dents in the sleeves over all clips: python dents.py (in the out folder, after rig_*.py)  ->  a line per clip, exit code 1 and "DENT" when one is deeper than char.json "dent" (mm)

A dent is where the cloth lies deeper than the wider shape around it. The crook of the elbow and the armpit fold in any sleeve and do not count; the forearm, with its cuffs and straps, counts by 0.6."""
import pickle, sys, numpy as np
from scipy.sparse import coo_matrix, diags
import motion as mo; from util import CFG, vnorm
R, J = mo.R, mo.J; limit = CFG.get('dent', 3.); ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
P = {p['name']: p for p in pickle.load(open('parts2.pkl', 'rb'))}; name = 'coat' if 'coat' in P else 'skin'; c = P[name]; V, T, W = np.asarray(c['V'], float), np.asarray(c['T']), R['W'][name]
e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); A = coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(V),) * 2).tocsr(); A.data[:] = 1; A = diags(1 / np.asarray(A.sum(1)).ravel().clip(1)) @ A
def place(S, s):
    """along the arm (0 shoulder, 1 elbow, 2 wrist) and how much a point counts"""
    a, b, h = (J[f'{n}.{S}'] for n in ('upperarm', 'forearm', 'hand')); d, f = b - a, h - b; t = (V - a) @ d / (d @ d); u = (V - b) @ f / (f @ f); q = np.linalg.norm(V - a - t.clip(0, 1)[:, None] * d, axis=1); q2 = np.linalg.norm(V - b - u.clip(0, 1)[:, None] * f, axis=1)
    out = s * (V[:, 0] - a[0]) - t.clip(0, 1) * abs(d[0]); up = (t > -.25) & (t < .8) & (q < 130) & (out > -15); lo = (u > .25) & (u < .85) & (q2 < 110); return np.where(lo, 1 + u, t), up | lo
def depth(X):
    N = vnorm(X, T); Q = X
    for _ in range(40): Q = .4 * Q + .6 * (A @ Q)
    O = Q
    for _ in range(40): O = .4 * O + .6 * (A @ O)
    return ((2 * Q - O - X) * N).sum(1)
def clips():
    own = CFG.get('gesture', 'salute'); yield 'stand', [mo.stand(0)]; yield 'walk', [mo.walk(t) for t in np.arange(6) / 6]
    yield own, dict(salute=lambda: [mo.salute()], wave=lambda: [mo.wave(t) for t in (0., .25, .75)], reach=lambda: [mo.reach(t) for t in np.arange(4) / 4]).get(own, lambda: [mo.wave(.25)])()
bad = 0; at = [(S, *place(S, s)) for S, s in (('L', 1), ('R', -1))]
for clip, K in clips():
    top = (0, '')
    for i, k in enumerate(K):
        d = depth(mo.deform(V, W, mo.split(k[0]), *k[1:]))
        for S, t, on in at:
            d_ = np.where(t > 1, d * .6, d); j = np.flatnonzero(on); m = j[d_[j].argsort()[-12:]]      # a dozen points: not a single stray one
            if d_[m[0]] > top[0]: top = (d_[m[0]], f'arm {S}, {np.median(t[m]):.2f} of the way (0 shoulder, 1 elbow, 2 wrist), picture {i} of {len(K)}')
    bad |= top[0] > limit; print(f'{clip:7s} deepest {top[0]:4.1f} mm  {top[1]}' + ('   <-- DENT' if top[0] > limit else ''))
sys.exit(int(bad))
