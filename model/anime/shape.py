"""Small modelling kit for the anime figures: parts, smooth tables and curves, swept strips, triangulated outlines.

Millimetres; x+ is the character's left, y- the front, z up (the same axes as the rest of model/).
A part is a dict: name, mesh (which exported mesh it joins), mat, V, F (triangles), N, uv, bones [(bone, weights)], morphs {name: dV}.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.spatial import Delaunay, cKDTree
from matplotlib.path import Path

D = np.pi / 180


def norm(a):
    a = np.asarray(a, float)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def step(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def gauss(x, c, s):
    return np.exp(-.5 * ((x - c) / s) ** 2)


def power(x, e):
    return np.sign(x) * np.abs(x) ** e


def table(rows):
    """rows of (key, a, b, ...) -> smooth function of key that returns the columns, clamped at the ends."""
    r = np.array(sorted(rows), float); f = PchipInterpolator(r[:, 0], r[:, 1:], axis=0)
    return lambda k: np.moveaxis(f(np.clip(k, r[0, 0], r[-1, 0])), -1, 0)


def curve(points, n):
    """n points along a smooth curve through the given ones."""
    p = np.asarray(points, float)
    if len(p) == 2:
        return p[0] + (p[1] - p[0]) * np.linspace(0, 1, n)[:, None]
    t = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(p, axis=0), axis=1)) + 1e-6)]
    return CubicSpline(t, p, bc_type='natural')(np.linspace(0, t[-1], n))


def even(P, n):
    """The same curve with evenly spaced points."""
    P = np.asarray(P, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, t[-1], n), t, P[:, i]) for i in range(P.shape[1])], -1)


def normals(V, F):
    n = np.zeros_like(V); c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for i in range(3): np.add.at(n, F[:, i], c)
    return norm(n)


def welded(V, F, tol=1e-3):
    """Normals that ignore where points are doubled for texture seams."""
    _, i, j = np.unique(np.round(V / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True); j = j.ravel()
    return normals(V[i], j[F])[j]


def grid(nu, nv, closed=False):
    """Triangles of an nu x nv point grid (u first); closed joins the last u to the first."""
    i, j = (k.ravel() for k in np.meshgrid(np.arange(nu if closed else nu - 1), np.arange(nv - 1), indexing='ij')); i2 = (i + 1) % nu
    a, b, c, d = i * nv + j, i2 * nv + j, i2 * nv + j + 1, i * nv + j + 1
    return np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def outward(V, F, N):
    """Wind the triangles so that they face along N (one vector per point)."""
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return F if np.sum(c * N[F].mean(1)) > 0 else F[:, ::-1]


def fill(outline, h, holes=(), extra=None):
    """Triangulate the inside of a 2D outline with points about h apart -> points, triangles. The outline's points come first."""
    P = np.asarray(outline, float); lo, hi = P.min(0), P.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + h, h), np.arange(lo[1], hi[1] + h, h * .866)); gx[1::2] += h / 2
    q = np.stack([gx.ravel(), gy.ravel()], -1); path = Path(P)
    if len(q): q = q[path.contains_points(q)]
    if len(q): q = q[cKDTree(P).query(q)[0] > .55 * h]
    pts = np.vstack([P, q]); T = Delaunay(pts + 1e-7 * np.random.default_rng(0).random(pts.shape)).simplices
    c = pts[T].mean(1); T = T[path.contains_points(c)]
    a = np.cross(np.c_[pts[T[:, 1]] - pts[T[:, 0]], 0 * T[:, 0]], np.c_[pts[T[:, 2]] - pts[T[:, 0]], 0 * T[:, 0]])[:, 2]
    T[a < 0] = T[a < 0][:, ::-1]
    return pts, T[abs(a) > 1e-9]


def stroke(points, width, n=24):
    """Outline (closed polygon) of a drawn line: points along it and its width at evenly spread places."""
    P = even(curve(points, 200), n); t = norm(np.gradient(P, axis=0)); m = np.stack([-t[:, 1], t[:, 0]], -1)
    w = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(width)), width)[:, None] / 2
    return P, m, w


class Parts(list):
    def add(self, name, V, F, mat, bones, mesh='Body', N=None, uv=None, morphs=None, **k):
        V = np.asarray(V, float); F = np.asarray(F, int)
        a = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1); F = F[a > 1e-9]
        p = dict(name=name, V=V, F=F, mat=mat, mesh=mesh, N=welded(V, F) if N is None else norm(N), uv=np.zeros((len(V), 2)) if uv is None else np.asarray(uv, float).reshape(-1, 2),
                 bones=[(bones, np.ones(len(V)))] if isinstance(bones, str) else bones, morphs=morphs or {}, **k)
        assert len(p['uv']) == len(p['N']) == len(V), name
        self.append(p); return p

    def mirror(self, p, name=None):
        """The same part on the other side."""
        m = np.array([-1., 1, 1]); flip = lambda s: s.replace('left', '\0').replace('right', 'left').replace('\0', 'right') if 'left' in s or 'right' in s else s.replace('.L', '\0').replace('.R', '.L').replace('\0', '.R')
        q = dict(p, name=name or p['name'] + '.R', V=p['V'] * m, N=p['N'] * m, F=p['F'][:, ::-1], bones=[(flip(b), w) for b, w in p['bones']], morphs={flip(k): d * m for k, d in p['morphs'].items()})
        self.append(q); return q


def tube(P, rx, ry, N, seg=16, cap=True):
    """Tube along P. rx across, ry along N. -> V (n*seg points, then the two caps), F"""
    P = np.asarray(P, float); n = len(P); T = norm(np.gradient(P, axis=0)); N = np.broadcast_to(np.asarray(N, float), P.shape)
    N = norm(N - T * np.sum(N * T, -1, keepdims=True)); B = np.cross(T, N); a = np.arange(seg) * 2 * np.pi / seg
    rx, ry = (np.broadcast_to(np.asarray(r, float), (n,))[:, None, None] for r in (rx, ry))
    R = P[:, None] + B[:, None] * rx * np.cos(a)[None, :, None] + N[:, None] * ry * np.sin(a)[None, :, None]
    V = R.transpose(1, 0, 2).reshape(-1, 3); F = grid(seg, n, True); F = outward(V, F, V - np.tile(P, (seg, 1)))
    if cap:
        for k, s in ((0, -1), (n - 1, 1)):
            c = len(V); V = np.vstack([V, P[k]]); r = np.arange(seg) * n + k; f = np.stack([r, np.roll(r, -1), np.full(seg, c)], 1)
            F = np.vstack([F, f if np.sum(np.cross(V[f[0, 1]] - V[f[0, 0]], V[c] - V[f[0, 0]]) * T[k]) * s > 0 else f[:, ::-1]])
    return V, F
