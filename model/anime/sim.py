"""A small solver for thin things that hang: points joined by springs that hardly stretch, pulled down, kept outside a body (extended position based dynamics).

Hair (strands.py) and clothes (sewing.py) are both nets of points; only the rest lengths and what holds them differ.
"""
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from shape import norm, normals


@njit(cache=True, fastmath=True)
def _links(p, w, a, b, rest, soft, both, dt2):
    for k in range(len(a)):
        i, j = a[k], b[k]; s = w[i] + w[j]
        if s == 0: continue
        d0 = p[i, 0] - p[j, 0]; d1 = p[i, 1] - p[j, 1]; d2 = p[i, 2] - p[j, 2]; l = (d0 * d0 + d1 * d1 + d2 * d2) ** .5
        if l < 1e-9 or (not both[k] and l < rest[k]): continue
        c = (l - rest[k]) / (s + soft[k] / dt2) / l; u, v = -w[i] * c, w[j] * c
        p[i, 0] += u * d0; p[i, 1] += u * d1; p[i, 2] += u * d2; p[j, 0] += v * d0; p[j, 1] += v * d1; p[j, 2] += v * d2


@njit(cache=True, fastmath=True)
def _goals(p, w, goal, hold):
    for i in range(len(p)):
        if w[i] > 0 and hold[i] > 0:
            for c in range(3): p[i, c] += (goal[i, c] - p[i, c]) * hold[i]


@njit(cache=True, fastmath=True)
def _planes(p, x, w, at, n, gap, near, grip):
    """Points stay gap above the plane of the nearest point of what they lie on; what slides there is held back by grip."""
    for i in range(len(p)):
        if w[i] == 0 or not near[i]: continue
        d = (p[i, 0] - at[i, 0]) * n[i, 0] + (p[i, 1] - at[i, 1]) * n[i, 1] + (p[i, 2] - at[i, 2]) * n[i, 2] - gap[i]
        if d < 0:
            for c in range(3): p[i, c] -= d * n[i, c]
            m0 = p[i, 0] - x[i, 0]; m1 = p[i, 1] - x[i, 1]; m2 = p[i, 2] - x[i, 2]; q = m0 * n[i, 0] + m1 * n[i, 1] + m2 * n[i, 2]
            p[i, 0] -= grip * (m0 - q * n[i, 0]); p[i, 1] -= grip * (m1 - q * n[i, 1]); p[i, 2] -= grip * (m2 - q * n[i, 2])


class Body:
    """What things lie on: points with directions, close enough together to stand for the surface."""

    def __init__(self, V, N): self.V, self.N = np.asarray(V, float), norm(N); self.tree = cKDTree(self.V)

    @classmethod
    def of(cls, meshes, step=5.):
        """meshes: [(V, F)] facing outwards."""
        A, B = [], []
        for V, F in meshes:
            N = normals(V, F); T, M = V[F], N[F]; e = np.linalg.norm(T - np.roll(T, 1, 1), axis=2).max(1); k = np.clip(np.ceil(e / step).astype(int), 1, 24)
            for q in np.unique(k):
                i, j = np.meshgrid(np.arange(q + 1), np.arange(q + 1), indexing='ij'); u = np.stack([i, j, q - i - j], -1).reshape(-1, 3); u = u[u[:, 2] >= 0] / q
                A.append(np.einsum('kc,tcx->tkx', u, T[k == q]).reshape(-1, 3)); B.append(np.einsum('kc,tcx->tkx', u, M[k == q]).reshape(-1, 3))
        return cls(np.vstack(A), np.vstack(B))

    def __add__(self, o): return Body(np.vstack([self.V, o.V]), np.vstack([self.N, o.N]))

    def near(self, p, far=60.):
        d, i = self.tree.query(p, workers=4); return self.V[i], self.N[i], d < far


class Net:
    def __init__(self, x):
        self.x = np.array(x, float); n = len(self.x); self.v = np.zeros_like(self.x); self.w = np.ones(n); self.goal = self.x.copy(); self.hold = np.zeros(n); self.gap = np.full(n, 2.); self.links = []

    def link(self, a, b, soft=0., rest=None, both=True):
        a, b = np.asarray(a, np.int64).ravel(), np.asarray(b, np.int64).ravel(); rest = np.linalg.norm(self.x[a] - self.x[b], axis=1) if rest is None else np.broadcast_to(np.asarray(rest, float), a.shape)
        self.links.append((a, b, rest.copy(), np.broadcast_to(np.asarray(soft, float), a.shape).copy(), np.full(a.shape, both))); return len(self.links) - 1

    def run(self, seconds, body=None, gravity=9800., drag=2.5, sub=8, turns=2, grip=.4, each=None, rate=60):
        """body: Body or a function of the time that gives one. each: called with (net, frame) after every frame."""
        a, b, rest, soft, both = (np.concatenate(q) for q in zip(*self.links)); o = np.random.default_rng(0).permutation(len(a)); a, b, rest, soft, both = a[o], b[o], rest[o], soft[o], both[o]
        dt = 1 / rate / sub; g = np.array([0, 0, -gravity]); free = (self.w > 0)[:, None]
        for f in range(int(round(seconds * rate))):
            B = body((f + 1) / rate) if callable(body) else body
            if B is not None: at, n, near = B.near(self.x)
            for _ in range(sub):
                self.v = (self.v + g * dt * free) * np.exp(-drag * dt); p = self.x + self.v * dt
                for _ in range(turns):
                    _links(p, self.w, a, b, rest, soft, both, dt * dt); _goals(p, self.w, self.goal, self.hold)
                if B is not None: _planes(p, self.x, self.w, at, n, self.gap, near, grip)
                self.v = (p - self.x) / dt; s = np.linalg.norm(self.v, axis=1, keepdims=True); self.v *= np.minimum(1, 3000 / np.maximum(s, 1e-9)); self.x = p
            if each: each(self, f)
        return self
