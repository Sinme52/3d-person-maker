"""Modeling kit for the knight: parametric surfaces, armor plates, trims, straps, rivets, sweeps.

Everything is authored in millimetres. X+ is the character's left, Y- is the front, Z is up.
Parts are collected in PARTS as plain numpy arrays; build.py turns them into Blender objects.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline

PARTS = []          # dicts: group, name, V, F, mat, bone, col, uv


def norm(a):
    a = np.asarray(a, float)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def table(rows):
    """rows of (key, a, b, ...) -> smooth interpolator returning the columns, clamped at the ends."""
    r = np.array(sorted(rows), float)
    f = PchipInterpolator(r[:, 0], r[:, 1:], axis=0)
    return lambda k: np.moveaxis(f(np.clip(k, r[0, 0], r[-1, 0])), -1, 0)


def spline(points, n, closed=False):
    """Centripetal curve through points, n samples."""
    p = np.asarray(points, float)
    if closed:
        p = np.vstack([p, p[:1]])
    if len(p) == 2:
        return p[0] + (p[1] - p[0]) * np.linspace(0, 1, n)[:, None]
    t = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(p, axis=0), axis=1)) + 1e-6)]
    s = CubicSpline(t, p, bc_type='periodic' if closed else 'natural')
    return s(np.linspace(0, t[-1], n, endpoint=not closed))


def gauss(x, c, s):
    return np.exp(-0.5 * ((x - c) / s) ** 2)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ part registry

def add(group, name, V, F, mat, bone, mirror=False, col=None, uv=None, sharp=35):
    V = np.asarray(V, float)
    F = [tuple(int(i) for i in f) for f in F]
    base = dict(group=group, name=name, mat=mat, sharp=sharp, col=col, uv=uv)
    PARTS.append(dict(base, V=V, F=F, bone=bone))
    if mirror:
        PARTS.append(dict(base, name=name + '.R', V=V * [-1, 1, 1], F=[f[::-1] for f in F],
                          bone=mirror_bone(bone)))


def mirror_bone(b):
    if isinstance(b, str):
        return b.replace('.L', '.R')
    return [(n.replace('.L', '.R'), w) for n, w in b]


def quads(nu, nv, closed_u=False, closed_v=False, base=0):
    """Faces of an nu x nv vertex grid stored row-major (u first)."""
    i, j = np.meshgrid(np.arange(nu if closed_u else nu - 1), np.arange(nv if closed_v else nv - 1), indexing='ij')
    i, j = i.ravel(), j.ravel()
    i2, j2 = (i + 1) % nu, (j + 1) % nv
    return (np.stack([i * nv + j, i2 * nv + j, i2 * nv + j2, i * nv + j2], 1) + base)


# ------------------------------------------------------------------ surfaces

class Surf:
    """Parametric surface with outward normals. probe=(u, v, outward direction) fixes the sign."""

    def __init__(self, f, probe, eps=(1e-3, 0.5)):
        self.f, self.eps, self.sign = f, eps, 1.0
        u, v, d = probe
        self.sign = np.sign(np.dot(self.n(np.array([u]), np.array([v]))[0], d)) or 1.0

    def __call__(self, u, v):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        return self.f(u, v)

    def n(self, u, v):
        eu, ev = self.eps
        du = self(u + eu, v) - self(u - eu, v)
        dv = self(u, v + ev) - self(u, v - ev)
        return norm(np.cross(du, dv)) * self.sign

    def off(self, d):
        """Surface offset outward by d (number or function of u, v)."""
        g = d if callable(d) else (lambda u, v: np.full(np.shape(u), float(d)))
        s = Surf.__new__(Surf)
        s.f = lambda u, v: self.f(u, v) + self.n(u, v) * g(u, v)[..., None]
        s.eps, s.sign = self.eps, self.sign
        return s


def edge(pts, smooth=False):
    """Boundary value as a function of u from control points [(u, v), ...] or a constant."""
    if np.isscalar(pts):
        return (lambda u: np.full(np.shape(u), float(pts))), []
    p = np.array(pts, float)
    if smooth:
        f = PchipInterpolator(p[:, 0], p[:, 1])
        return (lambda u: f(np.clip(u, p[0, 0], p[-1, 0]))), []
    return (lambda u: np.interp(u, p[:, 0], p[:, 1])), list(p[:, 0])


def usamples(u0, u1, n, breaks):
    u = np.linspace(u0, u1, n)
    for b in breaks:
        if u0 < b < u1:
            u[np.argmin(abs(u - b))] = b
    return np.sort(u)


def skin(group, name, S, us, vs, mat, bone, mirror=False, closed=False, cap=False, **k):
    """Open or closed single-sided sheet of a surface."""
    U, W = np.meshgrid(us, vs, indexing='ij')
    P = S(U, W)
    F = quads(len(us), len(vs), closed_u=closed)
    F = orient(P.reshape(-1, 3), F, S.n(U, W).reshape(-1, 3))
    V = P.reshape(-1, 3)
    if cap:
        nv = len(vs)
        for j in (0, nv - 1):
            V = np.vstack([V, P[:, j].mean(0)])
            c = len(V) - 1
            r = [(i * nv + j, ((i + 1) % len(us)) * nv + j, c) for i in range(len(us))]
            out = P[:, j].mean(0) - P[:, 1 if j == 0 else nv - 2].mean(0)
            q = np.cross(V[r[0][1]] - V[r[0][0]], V[c] - V[r[0][0]])
            F = [tuple(f) for f in F] + (r if np.dot(q, out) > 0 else [f[::-1] for f in r])
    add(group, name, V, F, mat, bone, mirror, **k)


def orient(V, F, N):
    """Flip a consistently wound face set when it disagrees with the reference normals."""
    F = np.asarray(F)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    s = np.sum(np.cross(b - a, c - a) * N[F[:, 0]])
    return F if s >= 0 else F[:, ::-1]


def ribbon(group, name, P, N, w, h, mat, bone, closed=False, down=1.0, bevel=None, mirror=False,
           crown=0.0, col=None, sharp=35):
    """Flat strip with bevelled edges following P with surface normals N. w may vary along the path."""
    P, N = np.asarray(P, float), norm(N)
    n = len(P)
    w = np.broadcast_to(np.asarray(w, float), (n,))
    seg = np.roll(P, -1, 0) - P
    if not closed:
        seg[-1] = seg[-2]
    seg = norm(seg)
    prev = np.roll(seg, 1, 0)
    if not closed:
        prev[0] = seg[0]
    s1, s2 = norm(np.cross(prev, N)), norm(np.cross(seg, N))
    m = s1 + s2
    m = 2 * m / np.maximum(np.sum(m * m, -1, keepdims=True), 1.2)
    b = min(h * 0.6, w.max() * 0.2) if bevel is None else bevel
    cols = []
    for side, inset, hh in ((-1, 0, -down), (-1, 0, h - b), (-1, b, h), (0, 0, h + crown), (1, b, h), (1, 0, h - b), (1, 0, -down)):
        off = side * np.maximum(w / 2 - inset, 0.05)
        cols.append(P + m * off[:, None] + N * hh)
    k = len(cols)
    V = np.stack(cols, 1).reshape(-1, 3)
    F = quads(n, k, closed_u=closed, closed_v=True)
    mid = np.repeat(P, k, 0)
    F = orient(V, F, V - mid + np.repeat(N, k, 0) * 1e-3)
    F = [tuple(f) for f in F]
    if not closed:
        a, z = tuple(range(k)), tuple(range((n - 1) * k, n * k))
        q = np.cross(V[2] - V[0], V[4] - V[0])
        F += [a if np.dot(q, seg[0]) < 0 else a[::-1]]
        q = np.cross(V[z[2]] - V[z[0]], V[z[4]] - V[z[0]])
        F += [z if np.dot(q, seg[-1]) > 0 else z[::-1]]
    add(group, name, V, F, mat, bone, mirror, col=col, sharp=sharp)


def plate(group, name, S, u0, u1, lo, hi, mat, bone, nu=41, nv=16, th=2.5, trim=None, trim_mat='steel',
          trim_h=1.8, edges='blrt', mirror=False, smooth=False, **k):
    """Solid armor plate or cloth panel cut from S: u in [u0, u1], v between lo(u) and hi(u).

    trim = width of the raised border along the listed edges (b, l, r, t). Returns the outer surface."""
    (flo, b1), (fhi, b2) = edge(lo, smooth), edge(hi, smooth)
    us = usamples(u0, u1, nu, b1 + b2)
    t = np.linspace(0, 1, nv)
    U = np.repeat(us[:, None], nv, 1)
    W = flo(us)[:, None] * (1 - t) + fhi(us)[:, None] * t
    P, N = S(U, W), S.n(U, W)
    O = P + N * th
    nn = nu * nv
    V = np.vstack([O.reshape(-1, 3), P.reshape(-1, 3)])
    q = orient(V, quads(nu, nv), N.reshape(-1, 3))
    F = [tuple(f) for f in q] + [tuple(f[::-1] + nn) for f in q]
    loop = [i * nv for i in range(nu)] + [(nu - 1) * nv + j for j in range(1, nv)] + \
           [i * nv + nv - 1 for i in range(nu - 2, -1, -1)] + [j for j in range(nv - 2, 0, -1)]
    ctr = O.reshape(-1, 3).mean(0)
    wall = [(loop[i], loop[(i + 1) % len(loop)], loop[(i + 1) % len(loop)] + nn, loop[i] + nn) for i in range(len(loop))]
    # The outer face uses each boundary edge in one direction; walls must use the other one.
    used = {(f[i], f[(i + 1) % 4]) for f in F[:len(q)] for i in range(4)}
    F += [w[::-1] if (w[0], w[1]) in used else w for w in wall]
    add(group, name, V, F, mat, bone, mirror, **k)
    if trim:
        runs = {'b': [i * nv for i in range(nu)], 'r': [(nu - 1) * nv + j for j in range(nv)],
                't': [i * nv + nv - 1 for i in range(nu - 1, -1, -1)], 'l': [j for j in range(nv - 1, -1, -1)]}
        Of, Nf = O.reshape(-1, 3), N.reshape(-1, 3)
        if set(edges) == set('blrt'):
            paths = [(loop, True)]
        else:                                     # chain neighbouring edges into single strips
            seq, paths, cur = 'brtl', [], []
            start = next((i for i in range(4) if seq[i] not in edges), 0)
            for i in range(start, start + 5):
                e = seq[i % 4]
                if e in edges and i < start + 4:
                    cur += runs[e] if not cur else runs[e][1:]
                elif cur:
                    paths.append((cur, False)); cur = []
        for n, (idx, closed) in enumerate(paths):
            pp, nn_ = Of[idx], Nf[idx]
            side = norm(np.cross(np.gradient(pp, axis=0), nn_))
            sgn = np.sign(np.sum(side * (ctr - pp))) or 1
            inner = pp + mitre(pp, nn_, closed) * sgn * (trim / 2 - 1.0)
            ribbon(group, f'{name}_trim{n}', inner, nn_, trim, trim_h, trim_mat, bone, closed=closed,
                   down=th + 0.8, mirror=mirror)
    return S.off(th)


def mitre(P, N, closed):
    seg = np.roll(P, -1, 0) - P
    if not closed:
        seg[-1] = seg[-2]
    prev = np.roll(seg, 1, 0)
    if not closed:
        prev[0] = seg[0]
    m = norm(np.cross(norm(prev), N)) + norm(np.cross(norm(seg), N))
    return 2 * m / np.maximum(np.sum(m * m, -1, keepdims=True), 1.2)


def on(S, uv, n=40, smooth=True, closed=False):
    """Sample a curve given by (u, v) control points on S -> points, normals."""
    uv = np.asarray(uv, float)
    if smooth:
        c = spline(uv * [100, 1], n, closed) / [100, 1]
    else:
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(uv * [100, 1], axis=0), axis=1))]
        s = np.unique(np.r_[np.linspace(0, t[-1], n), t])
        c = np.stack([np.interp(s, t, uv[:, i]) for i in range(2)], 1)
    return S(c[:, 0], c[:, 1]), S.n(c[:, 0], c[:, 1])


def rivets(group, name, P, N, r, mat, bone, h=None, mirror=False, seg=10):
    """Dome-headed rivets at P facing N."""
    P, N = np.atleast_2d(P).astype(float), norm(np.atleast_2d(N))
    h = r * 0.6 if h is None else h
    V, F = [], []
    ang = np.arange(seg) * 2 * np.pi / seg
    for p, n in zip(P, N):
        a = norm(np.cross(n, [0.31, 0.2, 0.93])); b = np.cross(n, a)
        base = len(V)
        for e, hh in ((1.0, -0.8), (0.97, h * 0.35), (0.62, h * 0.85)):
            V += list(p + (np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b) * r * e + n * hh)
        V.append(p + n * h)
        for j in range(2):
            F += [(base + j * seg + i, base + j * seg + (i + 1) % seg, base + (j + 1) * seg + (i + 1) % seg,
                   base + (j + 1) * seg + i) for i in range(seg)]
        F += [(base + 2 * seg + i, base + 2 * seg + (i + 1) % seg, base + 3 * seg) for i in range(seg)]
    add(group, name, V, F, mat, bone, mirror, sharp=60)


def sweep(group, name, P, rx, ry, N, mat, bone, seg=12, closed=False, mirror=False, power=1.0, **k):
    """Rounded tube along P. rx is the half width across, ry the half height along N."""
    P = np.asarray(P, float); n = len(P)
    T = np.gradient(P, axis=0) if not closed else np.roll(P, -1, 0) - np.roll(P, 1, 0)
    T = norm(T)
    N = np.broadcast_to(np.asarray(N, float), P.shape)
    N = norm(N - T * np.sum(N * T, -1, keepdims=True))
    B = np.cross(T, N)
    rx, ry = (np.broadcast_to(np.asarray(r, float), (n,))[:, None, None] for r in (rx, ry))
    a = np.arange(seg) * 2 * np.pi / seg
    c, s = np.cos(a), np.sin(a)
    c, s = np.sign(c) * abs(c) ** power, np.sign(s) * abs(s) ** power
    R = P[:, None] + B[:, None] * rx * c[None, :, None] + N[:, None] * ry * s[None, :, None]
    V = R.reshape(-1, 3)
    F = orient(V, quads(n, seg, closed_u=closed, closed_v=True), V - np.repeat(P, seg, 0))
    F = [tuple(f) for f in F]
    if not closed:
        V = np.vstack([V, P[0], P[-1]])
        i = np.arange(seg); j = (i + 1) % seg
        f0 = [(b_, a_, n * seg) for a_, b_ in zip(i, j)]
        f1 = [(a_ + (n - 1) * seg, b_ + (n - 1) * seg, n * seg + 1) for a_, b_ in zip(i, j)]
        q = np.cross(V[f0[0][1]] - V[f0[0][0]], V[n * seg] - V[f0[0][0]])
        if np.dot(q, T[0]) > 0:
            f0 = [f[::-1] for f in f0]
        q = np.cross(V[f1[0][1]] - V[f1[0][0]], V[n * seg + 1] - V[f1[0][0]])
        if np.dot(q, T[-1]) < 0:
            f1 = [f[::-1] for f in f1]
        F += f0 + f1
    add(group, name, V, F, mat, bone, mirror, **k)


def implicit(group, name, f, lo, hi, step, mat, bone, mirror=False, smooth=2, **k):
    """Mesh the zero level of a signed distance style function on a box (organic shapes)."""
    from skimage.measure import marching_cubes
    ax = [np.arange(a, b + step, step) for a, b in zip(lo, hi)]
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1)
    d = f(G)
    V, F, _, _ = marching_cubes(d, 0.0, spacing=(step,) * 3)
    V += np.asarray(lo, float)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if np.sum(a * np.cross(b, c)) < 0:
        F = F[:, ::-1]
    for _ in range(smooth):
        V = laplace(V, F, 0.5)
    add(group, name, V, F, mat, bone, mirror, sharp=80, **k)


def laplace(V, F, k):
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    acc, cnt = np.zeros_like(V), np.zeros(len(V))
    for a, b in ((0, 1), (1, 0)):
        for ax in range(3):
            acc[:, ax] += np.bincount(E[:, a], V[E[:, b], ax], len(V))
        cnt += np.bincount(E[:, a], minlength=len(V))
    return V + k * (acc / np.maximum(cnt, 1)[:, None] - V)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def capsule(p, a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(np.sum((p - a) * d, -1) / np.dot(d, d), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)


def buckle(group, name, c, n, along, w, h, r, mat, bone, mirror=False):
    """Rounded rectangular frame plus tongue. along = strap direction, w along it, h across it."""
    n = norm(n); t = norm(np.asarray(along, float) - n * np.dot(along, n)); b = np.cross(n, t)
    a = np.linspace(0, 2 * np.pi, 33)[:-1]
    cs, sn = np.cos(a), np.sin(a)
    P = np.asarray(c) + np.outer(np.sign(cs) * abs(cs) ** .3 * w / 2, t) + np.outer(np.sign(sn) * abs(sn) ** .3 * h / 2, b)
    sweep(group, name, P, r, r, n, mat, bone, seg=8, closed=True, mirror=mirror)
    q = np.asarray(c) + np.outer(np.linspace(-.5, .5, 5) * w, t) + np.outer([1, 1.5, 1.5, 1.2, 1], n) * r
    sweep(group, name + '_tongue', q, r * .7, r * .7, n, mat, bone, seg=8, mirror=mirror)
