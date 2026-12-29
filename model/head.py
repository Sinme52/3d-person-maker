"""Head: face fitted from a sculpt (basehead.py), painted eyes, brows and lashes, hair locks, circlet."""
import os
from scipy.interpolate import PchipInterpolator, RectBivariateSpline
from kit import *
import basehead
from matplotlib.path import Path as _Path

D = np.pi / 180
SKIN = np.array([.87, .495, .325])          # linear RGB
LIP = np.array([.70, .215, .155])
BLUSH = np.array([.86, .32, .235])

# ------------------------------------------------------------------ face shape

# ring keys: front (z, y), side (z, half width), back (z, y), centre y
_rings = np.array([
    (1689, 8, 1689, 1.5, 1689, 12, 10), (1684, -22, 1684, 32, 1684, 44, 10), (1672, -52, 1672, 54, 1670, 72, 8), (1655, -74, 1653, 67, 1650, 90, 6),
    (1635, -85.5, 1632, 74, 1625, 100, 4), (1610, -90.5, 1605, 76.5, 1595, 103, 3), (1590, -89, 1582, 75.5, 1570, 101, 2),
    (1572, -84, 1562, 74, 1550, 94, 1), (1552, -83, 1545, 72.5, 1532, 82, 0), (1532, -82, 1530, 68, 1518, 72, 0), (1512, -80, 1517, 60.5, 1509, 64, 1),
    (1496, -76, 1509, 52.5, 1505, 60, 2), (1484, -71.5, 1504, 45.5, 1502, 58, 3), (1476, -62, 1500, 40.5, 1499, 57, 5), (1476.5, -45, 1495, 37.5, 1494, 56, 9),
    (1477, -26, 1484, 37.5, 1486, 56, 14), (1462, -21, 1466, 38.5, 1470, 57, 16), (1435, -25, 1435, 43, 1440, 61, 17), (1395, -34, 1395, 50, 1400, 68, 18)], float)
_t = np.r_[0, np.cumsum(np.abs(np.diff(_rings[:, 0])) + .55 * np.abs(np.diff(_rings[:, 1])) + .3 * np.abs(np.diff(_rings[:, 3])))]
_ring = PchipInterpolator(_t, _rings, axis=0)
T_CHIN = _t[13]

EYE = np.array([(17.5, 1561.5), (20.5, 1566.5), (25, 1571), (31, 1574), (38, 1575), (45, 1574), (51.5, 1571.5),   # upper lid, inner to outer
                (49.5, 1566.5), (45, 1562.2), (38.5, 1559.8), (31, 1559.2), (24.5, 1559.8), (19.5, 1560.6)])
IRIS, IR = (35, 1567), (8.7, 9.1)
EC = (34.5, 1567)                             # centre of the eye opening
EW = (10, 66, 1540, 1582)                   # window covered by the painted eye texture


def eye_outline(n=160):
    up = spline(EYE[:7], n // 2)
    lo = spline(np.vstack([EYE[6:], EYE[:1]]), n // 2)
    return np.vstack([up[:-1], lo[:-1]]), up, lo


def head_grid():
    th = np.r_[np.linspace(-68, 68, 231), np.linspace(68, 292, 92)[1:-1]] * D
    t = np.unique(np.r_[np.linspace(0, _t[4], 22), np.linspace(_t[4], _t[6], 34), np.linspace(_t[6], T_CHIN, 150), np.linspace(T_CHIN, _t[-1], 34)])
    H, W = np.meshgrid(th, t, indexing='ij')
    k = np.moveaxis(_ring(W), -1, 0)
    c, s = np.cos(H), np.sin(H)
    fr = c > 0
    x = k[3] * spow(s, .93)
    jaw = .95 + .45 * smoothstep(1522, 1482, k[0]) * smoothstep(-15, -50, k[1])
    y = np.where(fr, k[6] + (k[1] - k[6]) * abs(c) ** jaw, k[6] + (k[5] - k[6]) * abs(c) ** .95)
    z = np.where(fr, k[2] + (k[0] - k[2]) * abs(c) ** (1.8 + 1.3 * smoothstep(1522, 1482, k[0])), k[2] + (k[4] - k[2]) * abs(c) ** 1.5)
    return th, t, np.stack([x, y, z], -1)


def spow(x, e):
    return np.sign(x) * abs(x) ** e


class Face:
    """Front of the face as a height field, for placing eyes, brows and lashes."""

    def __init__(self, cast):
        self.f = lambda x, z: np.array([cast.front(a, b)[1] for a, b in zip(x, z)])

    def __call__(self, xz, out=0.0):
        xz = np.asarray(xz, float)
        g = lambda dx, dz: self.f(xz[:, 0] + dx, xz[:, 1] + dz)
        n = norm(np.stack([(g(1.5, 0) - g(-1.5, 0)) / 3, -np.ones(len(xz)), (g(0, 1.5) - g(0, -1.5)) / 3], -1))
        return np.stack([xz[:, 0], g(0, 0), xz[:, 1]], -1) + n * out, n


def head():
    g = 'Head'
    outline, up, lo = eye_outline()
    V, F, R, R1 = basehead.fitted(up, lo[::-1])
    cast = basehead.Cast(V, F)
    # height field with the eye openings bridged: the lids' own curve carries the lashes
    from scipy.interpolate import LinearNDInterpolator
    gx, gz = np.meshgrid(np.arange(-72, 72.1, 1.5), np.arange(1500, 1612, 1.5), indexing='ij')
    q = np.stack([gx.ravel(), gz.ravel()], -1)
    big = (outline - EC) * [1.07, 1.16] + EC
    q = q[~_Path(big).contains_points(q * np.where(q[:, :1] < 0, [-1, 1], [1, 1]))]
    y = np.array([cast.front(*p)[1] for p in q]); ok = np.isfinite(y)
    face = Face(cast); face.f = LinearNDInterpolator(q[ok], y[ok])
    for s in (1, -1):
        eye(g, s, face, outline * [s, 1], cast)
    col = np.tile(SKIN, (len(V), 1))
    x, y, z = V.T; a = abs(x); fr = smoothstep(-5, -45, y)
    xr, zr = abs(R[:, 0]), R[:, 2]                      # the sculpt's own coordinates find its lips and nostrils
    mixc = lambda m, c: col * (1 - m[:, None]) + c * m[:, None]
    col = mixc(.42 * fr * gauss(a, 47, 13) * gauss(z, 1541, 10), BLUSH)
    col = mixc(.30 * fr * gauss(a, 0, 8) * gauss(z, 1535, 7), BLUSH)
    col = mixc(.34 * fr * np.exp(-((a - 39) / 21) ** 4) * gauss(z, 1579, 5), np.array([.60, .26, .17]))
    top = np.interp(xr, [0, 5.5, 14, 24], [1474.5, 1476.5, 1472.5, 1466.8]); bot = 1467 - 10.2 * np.sqrt(np.clip(1 - (xr / 23.5) ** 2, 0, 1))
    col = mixc(.82 * smoothstep(top + 1.2, top - 1.2, zr) * smoothstep(bot - 1.6, bot + 1.6, zr) * (xr < 24.5) * fr, LIP)
    col = mixc(.55 * np.exp(-((zr - 1466.8) / 1.0) ** 2) * smoothstep(25.5, 22, xr) * fr, np.array([.25, .06, .05]))
    jaw = basehead.jaw(y)
    col = mixc(.55 * smoothstep(jaw + 1.5, jaw - 5, z) * smoothstep(-58, -48, y) * smoothstep(46, 24, y), np.array([.50, .21, .14]))   # shade under the jaw
    add(g, 'face', V, F, 'skin', 'face', col=col, sharp=60)
    lid = fr * np.exp(-((a - 36) / 23) ** 4) * np.clip(gauss(z, 1575, 6) + .55 * gauss(z, 1555, 3.5), 0, 1)
    lip = smoothstep(top + 1.2, top - 1.2, zr) * smoothstep(bot - 1.6, bot + 1.6, zr) * (xr < 24.5) * fr
    PARTS[-1].update(R0=R, R=R1, tone=np.stack([lip, lid], -1))         # where the lip and eyelid colours go
    brows_lashes(g, face, up, lo)
    return cast


def eye(g, s, face, outline, cast):
    """Slightly domed eye surface fitted behind the lids; iris and sclera come from the painted texture."""
    b, _ = face(outline)
    A = lambda x, z: np.stack([np.ones_like(x), x, z - EC[1], x * x], -1)
    k = np.linalg.lstsq(A(b[:, 0], b[:, 2]), b[:, 1], rcond=None)[0]
    x, z = np.meshgrid(np.linspace(EW[0], EW[1], 48) * s, np.linspace(EW[2], EW[3], 36), indexing='ij')
    r2 = ((abs(x) - EC[0]) / 24) ** 2 + ((z - EC[1]) / 18) ** 2
    y = (A(x, z) @ k) + 2.3 - 1.7 * np.clip(1 - r2, -.6, 1)
    V = np.stack([x, y, z], -1).reshape(-1, 3)
    for i in np.flatnonzero(~_Path(outline).contains_points(V[:, [0, 2]])):       # tuck the margin behind the lids
        h = cast.front(V[i, 0], V[i, 2])[1]
        if abs(h - V[i, 1]) < 9:
            V[i, 1] = max(V[i, 1], h + 1.2)
    F = orient(V, quads(48, 36), np.tile([0, -1, 0], (len(V), 1)))
    # keep only what the opening can show, so that the surface never comes out through the cheek
    from scipy.spatial import cKDTree
    c = V[F].mean(1)[:, [0, 2]]
    F = F[_Path(outline).contains_points(c) | (cKDTree(outline).query(c)[0] < 5.5)]       # wide enough for lids drawn further open
    u = (abs(x) - EW[0]) / (EW[1] - EW[0]); u = u if s > 0 else 1 - u
    u = u * .5 + (0 if s > 0 else .5)
    add(g, 'eye.L' if s > 0 else 'eye.R', V, F, 'eye', 'head', uv=np.stack([u, (z - EW[2]) / (EW[3] - EW[2])], -1).reshape(-1, 2))


AMBER = np.array([1.0, .66, .15])
B_MAX = 1.7                                    # range of the second picture of paint_eyes


def paint_eyes(path, iris=None, split=None, calm=False):
    """Iris, pupil, catchlight and lid shadow. Left half: left eye, right half: mirrored right eye (same light side).

    The picture is A + B * iris colour, so that the editor can recolour it: with split, A and B / B_MAX are written there as well.
    B's channels belong to the strongest, middle and weakest channel of the iris colour.
    calm: the drawing's own eyes, darker under the lid and with a small catchlight."""
    c = (np.array([1, .74, .27]) if calm else AMBER) if iris is None else np.asarray(iris, float); rank = np.argsort(np.argsort(-c, kind='stable'), kind='stable')
    from PIL import Image
    n, m = 1120, 840
    X, Z = np.meshgrid((np.arange(n) + .5) / n * (EW[1] - EW[0]) + EW[0], EW[3] - (np.arange(m) + .5) / m * (EW[3] - EW[2]))
    out = []
    for s in (1, -1):
        dx, dz = (X - IRIS[0]) / IR[0], (Z - IRIS[1]) / IR[1]
        r = np.hypot(dx, dz)
        img = np.ones((m, n, 3)) * [.955, .935, .92]
        t = np.clip((dz + 1) / 2, 0, 1)[..., None]                          # 0 bottom, 1 top
        B = (1 - t) + np.array([.50, .21, .03]) / AMBER * t; A = np.zeros_like(img)
        glow = np.exp(-((np.hypot(dx, dz + .52) / .52) ** 2))[..., None]     # light pooling in the lower half
        B = B + np.array([.25, .17, .08]) / AMBER * glow
        ang = np.arctan2(dz, dx)
        fib = (.5 + .5 * np.sin(ang * 30 + 1.5 * np.sin(ang * 7))) * smoothstep(.45, .8, r) * smoothstep(.25, -.4, dz)
        B = B * (1 + .10 * fib[..., None])
        ring = smoothstep(.84, .95, r)[..., None]
        B = B * (1 - ring) + np.array([.17, .06, .02]) / AMBER * ring
        pup = smoothstep(.46, .40, np.hypot(dx, dz - .24))[..., None]
        B = B * (1 - pup); A = A + np.array([.055, .02, .015]) * pup
        k = smoothstep(1.02, .98, r)[..., None]
        A = img * (1 - k) + A * k; B = B * k
        lid = np.interp(X, EYE[:7, 0], EYE[:7, 1])
        q = 1 - np.array([.42, .50, .52]) * smoothstep(4.6, 2.2, lid - Z)[..., None]; A = A * q; B = B * q    # crisp lid shadow
        if calm:
            q = 1 - (.45 * smoothstep(-.45, .75, dz) + .10)[..., None] * k; A = A * q; B = B * q
        side = s                                    # catchlights sit on the same side of both eyes
        for ox, oz, rx, rz, w in ((.10 * side, .46, .14, .15, 1), (-.40 * side, -.52, .07, .07, .4)) if calm else ((.14 * side, .50, .22, .23, 1), (-.40 * side, -.52, .10, .10, .6)):
            h = smoothstep(1.06, .94, np.hypot((dx - ox) / rx, (dz - oz) / rz))[..., None] * w
            A = A * (1 - h) + h; B = B * (1 - h)
        out.append([q if s > 0 else q[:, ::-1] for q in (A, B)])
    A, B = (np.hstack(q) for q in zip(*out)); png = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + 1e-6).astype('uint8'))
    png(A + B[..., rank] * c).save(path)
    if split:
        png(A).save(split[0]); png(B / B_MAX).save(split[1])
    return path


def brows_lashes(g, face, up, lo):
    for s in (1, -1):
        m = np.array([s, 1.0]); nm = '.L' if s > 0 else '.R'
        t = np.linspace(0, 1, 40)
        p, n = face(spline([(13.3, 1579.8), (18.5, 1582.8), (28.5, 1587), (38.2, 1591.2), (43, 1592.9), (48, 1593.3), (53, 1592.2), (58.5, 1589.8)], 40) * m, .15)
        ribbon(g, 'brow' + nm, p, n, np.interp(t, [0, .09, .25, .45, .7, .85, 1], [2.2, 5.0, 5.6, 5.2, 3.2, 1.9, .5]), .6, 'brow', 'head', bevel=.4, sharp=80)
        # upper lash line: thin at the nose, heavy and winged at the outer corner
        t = np.linspace(0, 1, 70)
        w = np.interp(t, [0, .15, .4, .72, .87, 1], [.6, 1.9, 3.5, 4.2, 3.0, .2])
        q = spline(np.vstack([up[4::6], [(55.5, 1572.8), (59.5, 1575.6)]]), 70) + np.stack([0 * w, w * .30], -1)
        p, n = face(q * m, .5)
        ribbon(g, 'lash' + nm, p, n, w, .9, 'lash', 'head', bevel=.3, down=1.5, sharp=80)
        q = spline(lo[1:44:6], 40)
        p, n = face(q * m, .2)
        ribbon(g, 'lash_low' + nm, p, n, np.interp(np.linspace(0, 1, 40), [0, .3, 1], [1.5, .7, .1]), .4, 'lash', 'head', bevel=.1, sharp=80)


# ------------------------------------------------------------------ hair

HAIR = np.array([.70, .485, .265])
_hv = table([  # z, right (x-), left (x+), front, back
    (1701, 4, 14, -4, 22), (1697, 25, 32, -28, 40), (1690, 42, 46, -48, 56), (1680, 56, 60, -68, 70), (1660, 76, 78, -93, 88), (1640, 90, 91, -106, 101),
    (1620, 99, 99, -112, 110), (1600, 105, 106, -115, 117), (1580, 110, 113, -116, 123), (1560, 113, 119, -115, 128), (1540, 115, 122, -112, 130),
    (1520, 113, 119, -108, 126), (1500, 106, 109, -100, 114), (1480, 96, 96, -92, 98), (1460, 86, 84, -84, 84)])


def hv(th, z, off=0.0):
    """Point on the outer hair volume. th in degrees: 0 front, 90 her left, 180 back, -90 her right."""
    r, l, f, b = _hv(z)
    s, c = np.sin(th * D), np.cos(th * D)
    return np.array([(l if s > 0 else r) * s + off * s, 8 + (abs(f - 8) if c > 0 else b - 8) * -c - off * c, z], float)


def lock(name, pts, w, th=5.0, tone=1.0, tip=.75, root=.55, ridges=4, twist=0.0, n=34, g='Hair', fine=False):
    """Sculpted strand: a lens section with shallow grooves, swept along pts and tapered to a point.
    fine: a smooth clump with uneven painted streaks and a sharp tip instead of even ridges."""
    P = np.array([p[1:] if p[0] == 'xyz' else hv(*p) for p in pts], float)
    if pts[0][0] == 'xyz' and P[0, 2] > 1650:
        P = np.vstack([P[0] - norm(P[1] - P[0]) * 4 - [0, 0, 7], P[0] + [0, 0, 1.0], P[1:]])
    P = spline(P, n)
    T = norm(np.gradient(P, axis=0))
    c = np.stack([0 * P[:, 0], np.full(n, 8.), np.minimum(P[:, 2] - 4, 1600)], -1)
    N = norm(P - c)
    if twist:
        B = np.cross(T, N); a = np.linspace(0, twist * D, n)[:, None]
        N = N * np.cos(a) + B * np.sin(a)
    N = norm(N - T * np.sum(N * T, -1, keepdims=True)); B = np.cross(T, N)
    t = np.linspace(0, 1, n)
    prof = np.interp(t, [0, .25, 1], [root, 1, 1]) * np.clip((1 - t) / (1 - tip), 0, 1) ** (.85 if fine else .62)
    if fine:                                     # a rounded root instead of a cut one
        prof = prof * np.sqrt(np.clip(t / .07, .02, 1))
    m = 25 if fine else 21
    s = np.linspace(-1, 1, m)
    arc = (1 - abs(s) ** 2.4) ** .8
    seed = (sum(map(ord, name)) * .618) % 1
    gro = .5 + .5 * np.cos(np.pi * ridges * s + 6.28 * seed)
    if fine:
        q = np.random.default_rng(sum((i + 1) * ord(ch) for i, ch in enumerate(name))).uniform(0, 6.28, 4)
        gro = .5 + .5 * (.42 * np.cos(4.3 * s + q[0]) + .33 * np.cos(9.7 * s + q[1]) + .25 * np.cos(17 * s + q[2]))
    hh = arc * (1 - (.045 if fine else .09) * (1 - gro) * (1 - s ** 4))
    top = P[:, None] + B[:, None] * (s * w / 2)[None, :, None] * prof[:, None, None] + N[:, None] * (hh * th)[None, :, None] * (np.interp(t, [0, .10, .24, 1], [.22, .55, 1, 1]) * (.35 + .65 * prof))[:, None, None]
    # hug the head: the edges of a wide strand curve inwards
    top -= N[:, None] * ((s * w / 2) ** 2 / 210)[None, :, None] * (prof ** 2)[:, None, None]
    low = top[:, ::-1][:, 1:-1] - N[:, None] * (hh[::-1][1:-1] * th * 1.25 + .4)[None, :, None] * prof[:, None, None]
    R = np.concatenate([top, low], 1); k = R.shape[1]
    V = R.reshape(-1, 3)
    F = [tuple(f) for f in orient(V, quads(n, k, closed_v=True), V - np.repeat(R.mean(1), k, 0))]
    F += [tuple(range(k))]
    shade = np.concatenate([.76 + .26 * gro * arc ** .3 - .18 * abs(s) ** 6, np.full(m - 2, .42)])
    alongv = np.interp(t, [0, .12, .3, .42, .55, 1], [.80, .95, 1.04, 1.16, 1.0, .88])
    if fine:                                     # streaks of uneven width, a dark line along both edges, a soft band of light
        shade = np.concatenate([.62 + .30 * gro - .30 * abs(s) ** 7, np.full(m - 2, .62)])
        alongv = np.interp(t, [0, .10, .28, .40, .55, .85, 1], [.62, .88, 1.02, 1.10, 1.0, .92, .84])
    col = HAIR * (shade[None, :, None] * alongv[:, None, None] * tone * (1 + .06 * (seed - .5))) * ([1.02, .985, 1.12] if fine else 1)
    add(g, name, V, F, 'hair', 'head', col=np.broadcast_to(col, R.shape).reshape(-1, 3), sharp=70)


def combed(name, at, nu=120, nk=48, g='Hair'):
    """Hair combed flat to the head: one sheet over the scalp points at(u, k), with fine uneven grooves along k. It rises out of the skin at the hairline k = 0."""
    a, b = np.linspace(-.03, 1.03, 16), np.linspace(0, 1, 14)
    G = np.array([[at(u, k) for k in b] for u in a])
    u, k = np.linspace(-.03, 1.03, nu), np.linspace(0, 1, nk)
    P = np.stack([RectBivariateSpline(a, b, G[..., i], s=2)(u, k) for i in range(3)], -1)
    N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)); N = norm(N * np.sign(np.sum(N * (P - [0, 8, 1590]), -1, keepdims=True)))
    U, K = np.meshgrid(u, k, indexing='ij'); W = U + .012 * np.sin(5 * K + 9 * U)          # the grooves wander a little
    fine = .5 + .5 * (.40 * np.cos(47 * W) + .33 * np.cos(83 * W + 1.3) + .27 * np.cos(139 * W + 4))
    edge = smoothstep(0, .05, U + .03) * smoothstep(0, .05, 1.03 - U)
    start = .02 * (.5 + .5 * np.cos(61 * U)) * (.6 + .4 * np.cos(23 * U))                  # a hairline of small points
    rise = smoothstep(-.04, .16, K - start) * edge
    top = P + N * (1 + 5.6 * rise + 1.1 * (fine - .5) * rise)[..., None]
    low = P - N * 3
    R = np.concatenate([top, low[::-1]], 0).transpose(1, 0, 2); n, m = R.shape[:2]
    V = R.reshape(-1, 3); F = [tuple(f) for f in orient(V, quads(n, m, closed_v=True), V - np.repeat(R.mean(1), m, 0))]
    shade = (.60 + .40 * fine) * np.interp(K, [0, .1, .35, .6, 1], [.80, .92, 1.06, 1.0, .84])
    shade = np.concatenate([shade, np.full_like(shade, .6)], 0).T
    add(g, name, V, F, 'hair', 'head', col=(HAIR * [1.02, .985, 1.12] * shade[..., None]).reshape(-1, 3), sharp=70)


def part(k, dx=0):
    """Parting line: 0 at the forehead, 1 at the crown. Roots start a little past it so both sides meet in a groove."""
    return ('xyz', *spline([(37, -76, 1655), (37, -62, 1674), (33, -40, 1688), (26, -14, 1696), (16, 14, 1699)], 101)[int(k * 100)] + [dx * (1 - k), 0, .8 if dx else -3])


HAIRLINE = ([-180, -140, -130, -122, -112, -97, -84, -73, -60, -45, -25, 0, 25, 45, 60, 73, 84, 97, 112, 122, 130, 140, 180],
            [1498, 1506, 1540, 1585, 1602, 1601, 1599, 1602, 1615, 1633, 1645, 1650, 1645, 1633, 1615, 1602, 1599, 1601, 1602, 1585, 1540, 1506, 1498])


def cap(cast):
    th, t, P = head_grid()
    # scalp cap under the strands, shared by all hair styles
    U = np.degrees((th + np.pi) % (2 * np.pi) - np.pi)
    lim = np.interp(U, *HAIRLINE)
    m = 46
    Q = np.zeros((len(th), m, 3))
    for i in range(len(th)):                     # resample every column so that the cap ends exactly on the hairline
        stop = np.argmax(P[i, :, 2] < lim[i])
        f = stop - 1 + (P[i, stop - 1, 2] - lim[i]) / (P[i, stop - 1, 2] - P[i, stop, 2])
        q = np.linspace(0, f, m)
        for k in range(3):
            Q[i, :, k] = np.interp(q, np.arange(len(t)), P[i, :, k])
    d = Q[..., 2] - lim[:, None]
    c = np.array([0, 8, 1590.])
    for i in range(len(th)):                     # lay the cap on the fitted head
        for k in range(m):
            u = norm(Q[i, k] - c); h = cast.hit(c + u * 400, -u)
            if np.isfinite(h[0]) and abs(h[0]) < 80:
                Q[i, k] = h
    Q += norm(Q - c) * (.6 + 5.9 * smoothstep(0, 14, d))[..., None]
    V = Q.reshape(-1, 3)
    F = orient(V, quads(len(th), m, closed_u=True), V - [0, 8, 1590])
    groove = .86 + .14 * np.sin(np.repeat(U, m) * 1.1 + V[:, 2] * .35)
    add('Hair', 'cap', V, F, 'hair', 'head', col=HAIR * .70 * groove[:, None], sharp=80)


def hair(cast):
    """The knight's bob: parted on her left, swept across the forehead to her right, combed flat behind her left ear."""
    cap(cast); PARTS[-1]['col'] = PARTS[-1]['col'] * [1.02, .985, 1.12]
    rng = np.random.default_rng(7)
    j = lambda a: rng.uniform(-a, a)
    X, n0 = 'xyz', len(PARTS)
    L = lambda *a, **k: lock(*a, **{'fine': True, 'root': .9, **k})

    def side(y, z, off):                         # on the scalp of her left side
        c = np.array([0, 8, 1590.]); u = norm(np.array([76 * np.sqrt(max(.03, 1 - ((y - 8) / 98) ** 2 - ((z - 1590) / 100) ** 2)), y - 8, z - 1590]))
        return (X, *(cast.hit(c + u * 400, -u) + u * off))

    def temple(u, k):                            # u: down the hairline from the parting to the ear, k: from there back to behind the ear
        y0, z0 = np.interp(u, [0, .35, .7, 1], [-73, -50, -24, -5]), np.interp(u, [0, .35, .7, 1], [1650, 1631, 1604, 1583])
        return y0 + (48 - 5 * u - y0) * k, z0 + (1637 - 31 * u - z0) * k + 7 * (1 - .4 * u) * np.sin(np.pi * k), 0

    def low(k):                                  # root on her left of the parting, sunk under the strands of the other side
        return (X, *(np.array(part(k)[1:]) + [4, 10 * (1 - k), -8]))
    # --- back: a dark under layer, long clumps, and shorter ones over them, all falling from the crown
    for i, a in enumerate(np.arange(120, 268, 12.5)):
        L(f'back_under{i}', [part(1), (a, 1682, -9), (a, 1640, -11), (a + j(2), 1580, -11), (a + j(3), 1530, -12), (a + j(4), 1500 + j(4), -20), (a + j(4), 1484 + j(6), -30)], 38, 5, .92, tip=.72)
    for i, a in enumerate(np.arange(138, 268, 14.5)):
        b = a + j(4)
        L(f'back{i}', [part(1), (a, 1690, -2), (a, 1655, -2), (b, 1600, -1), (b + j(3), 1550, 0), (b + j(5), 1518 + j(4), -4), (b + j(8), 1487 + j(8), -19)], 43 + j(5), 6.5, .95 + j(.05), tip=.62 + j(.08))
    for i, (a, w, z, d) in enumerate(((133, 27, 1506, 5), (156, 34, 1521, -6), (181, 27, 1500, 5), (203, 36, 1524, 7), (228, 27, 1507, -5), (247, 32, 1518, 5))):
        L(f'back_over{i}', [part(1), (a, 1694, 0), (a, 1660, 1), (a, 1612, 2.5), (a + d * .5, 1565, 3), (a + d, 1535, 1), (a + 1.6 * d, z, -6)], w, 5.5, 1.04 + j(.04), tip=.42)
    # --- her right side: long strands from the parting to the jaw line
    for i, (k, a, z) in enumerate(((.95, -99, 1486), (.85, -89, 1479), (.72, -79, 1484), (.6, -70, 1476), (.48, -61, 1483))):
        L(f'right_under{i}', [part(k), (a + 14, 1684, -9), (a + 8, 1645, -10), (a + 3, 1590, -11), (a, 1540, -11), (a + 1, 1505, -16), (a + 3, z - 3, -26)], 37, 5, .98, tip=.70)
        L(f'right{i}', [part(k), (a + 8, 1688, -1), (a + 5, 1652, 0), (a + 1, 1600, 0), (a - 1 + j(2), 1550, 1), (a + j(3), 1515, -1), (a + 3 + j(4), z, -13)], 38 + j(4), 6.5, .98 + j(.05), tip=.60)
    for i, (k, a, z, w) in enumerate(((.8, -86, 1503, 25), (.66, -72, 1512, 22), (.9, -101, 1514, 26))):
        L(f'right_over{i}', [part(k), (a + 8, 1692, 1), (a + 4, 1650, 3), (a, 1600, 4), (a - 3, 1555, 5), (a - 5, 1525, 5), (a - 8, z, 3)], w, 5, 1.05, tip=.35)
    # --- fringe swept across the forehead to her right, ending in thin flicks
    L('fringe_top', [part(.62), (X, 5, -58, 1692), (X, -38, -74, 1671), (X, -72, -72, 1636), (X, -98, -58, 1598), (X, -112, -44, 1563), (X, -114, -36, 1525)], 46, 8, 1.0, tip=.50)
    L('fringe_a', [part(.42), (X, 8, -77, 1683), (X, -30, -93, 1663), (X, -64, -92, 1630), (X, -90, -80, 1600), (X, -112, -71, 1581), (X, -139, -66, 1577)], 41, 7.5, 1.05, tip=.48)
    L('fringe_b', [part(.24), (X, 14, -90, 1672), (X, -18, -106, 1651), (X, -48, -106, 1620), (X, -72, -96, 1588), (X, -100, -82, 1555), (X, -137, -72, 1531)], 42, 7.5, 1.0, tip=.42)
    L('fringe_c', [part(.08), (X, 20, -95, 1663), (X, -6, -109, 1651), (X, -34, -109, 1624), (X, -60, -98, 1594), (X, -84, -85, 1568), (X, -110, -72, 1543)], 34, 6.5, 1.04, tip=.45)
    L('fringe_d', [part(.0), (X, 25, -92, 1654), (X, 6, -102, 1645), (X, -16, -105, 1627), (X, -39, -99, 1605), (X, -66, -86, 1582)], 20, 5, .90, tip=.35)
    L('face_strand', [part(.3), (X, -30, -98, 1650), (X, -66, -88, 1605), (X, -80, -72, 1560), (X, -84, -63, 1520), (X, -78, -62, 1490), (X, -70, -66, 1466)], 26, 5.5, .95, tip=.42)
    L('face_strand2', [part(.5), (X, -45, -84, 1655), (X, -82, -68, 1600), (X, -96, -54, 1550), (X, -98, -47, 1510), (X, -88, -48, 1472)], 32, 6, .88, tip=.50)
    L('face_strand3', [part(.4), (X, -40, -90, 1652), (X, -76, -76, 1600), (X, -92, -64, 1552), (X, -98, -58, 1516), (X, -104, -58, 1492)], 15, 4, 1.05, tip=.35)
    for i, q in enumerate(([(X, -58, -92, 1642), (X, -92, -76, 1604), (X, -116, -60, 1570), (X, -126, -52, 1536), (X, -121, -50, 1506)],
                           [(X, -44, -78, 1668), (X, -88, -62, 1626), (X, -115, -48, 1586), (X, -128, -42, 1552), (X, -134, -42, 1530)],
                           [(X, -62, -99, 1610), (X, -84, -88, 1580), (X, -101, -76, 1553), (X, -112, -70, 1522), (X, -106, -68, 1498)])):
        L(f'stray{i}', q, 4.5, 2.6, 1.08, tip=.1, root=.2)
    # --- her left side: flat strands combed from the hairline to behind the ear
    combed('temple', lambda u, k: side(*temple(u, k))[1:])
    for i, (k, w) in enumerate(((.0, 19), (.07, 21), (.15, 22), (.24, 23), (.33, 24))):
        y0 = -66 + 11 * i
        L(f'crown_left{i}', [low(k), side(y0 + 14, 1664 + 4 * i, 9), side(y0 + 44, 1654 + 4.5 * i, 11), side(46 + 4 * i, 1634 + 4 * i, 12), side(58 + 4 * i, 1606 + 3 * i, 12)], w, 2.6, .92 + .12 * ((i * .618) % 1), tip=.85, root=.3)
    L('sideburn', [side(6, 1606, 3), side(1, 1590, 6), side(3, 1573, 2.6), side(6, 1558, .6)], 11, 2, .9, tip=.3, root=.8)
    for i, (k, z) in enumerate(((.30, 1494), (.42, 1483), (.52, 1490), (.7, 1481), (.88, 1488))):
        a = 121 + 7.8 * i
        L(f'left{i}', [low(k), (62 + 14 * i, 1681, -3), (86 + 11 * i, 1660, -3), (103 + 9 * i, 1628, -3 + i * .5), (a - 1, 1590, -1), (a + 2 + j(2), 1550, 0), (a + 1 + j(3), 1515, -2), (a - 4 + j(4), z, -13)], 37, 6, .97 + j(.06), tip=.60, n=40)
        L(f'left_under{i}', [part(k, -8), (70 + 14 * i, 1676, -9), (98 + 10 * i, 1640, -10), (a + 4, 1580, -10), (a + 5, 1530, -11), (a + 2, z - 5, -24)], 35, 5, .98, tip=.70)
    for i, (k, a, z, w) in enumerate(((.36, 119, 1512, 20), (.6, 134, 1520, 26))):
        L(f'left_over{i}', [low(k), (72 + 20 * i, 1684, 0), (96 + 14 * i, 1656, 1), (a - 5, 1618, 2), (a, 1580, 3), (a + 1, 1545, 4), (a - 3, z, 3)], w, 5, 1.05, tip=.35, n=40)
    L('nape_front', [(X, 82, 38, 1606), (X, 86, 45, 1570), (X, 87, 40, 1535), (X, 82, 23, 1507), (X, 72, 4, 1493)], 24, 5, .92, tip=.40)
    L('nape_front2', [(X, 84, 44, 1610), (X, 90, 52, 1565), (X, 92, 48, 1528), (X, 86, 32, 1500), (X, 74, 16, 1483)], 26, 5, .98, tip=.45)
    L('left_front', [(X, 86, 44, 1613), (X, 91, 57, 1585), (X, 91, 58, 1548), (X, 87, 48, 1512), (X, 74, 32, 1484)], 24, 6, .97, tip=.42)
    for i, q in enumerate(([(X, 92, 52, 1604), (X, 104, 56, 1570), (X, 116, 48, 1532), (X, 110, 34, 1500)], [(X, 98, 66, 1610), (X, 116, 70, 1566), (X, 124, 62, 1530), (X, 116, 52, 1506)])):
        L(f'stray_left{i}', q, 4.5, 2.6, 1.08, tip=.1, root=.2)
    for p in PARTS[n0:]:                         # the crown lies as low as on the turnaround once the head has been lengthened
        p['V'][:, 2] -= 7 * smoothstep(1645, 1698, p['V'][:, 2])


def circlet():
    g = 'Circlet'
    p = spline([(0, -94.5, 1609), (14, -93.5, 1611), (32, -87.5, 1616), (51, -75, 1622.5), (67.5, -56.5, 1629), (80, -31, 1635), (91, 0, 1641), (94.5, 30, 1646), (86, 57, 1649)], 60)
    n = norm(p - [0, 8, 1600]) * [1, 1, .2]
    w = np.interp(np.linspace(0, 1, 60), [0, .12, .5, 1], [2.8, 2.2, 1.9, 1.7])
    sweep(g, 'band', p, w, 1.5, n, 'steel', 'head', seg=10)
    q = p * [-1, 1, 1]
    sweep(g, 'band_r', q[:44], w[:44], 1.5, n[:44] * [-1, 1, 1], 'steel', 'head', seg=10)
    rivets(g, 'band_end', p[-1:], n[-1:], 3.2, 'steel', 'head')
    # gem: short curved arms, a small tip above and a long one below, with a raised rib
    arm = lambda a, b, k: [np.array(a) * (1 - t) ** 2 + np.array(k) * 2 * t * (1 - t) + np.array(b) * t * t for t in (0, .25, .5, .75)]
    o = np.array(arm((0, 11), (12, 3), (2.6, 3.4)) + arm((12, 3), (0, -21), (3.6, -1.5)) + arm((0, -21), (-12, 3), (-3.6, -1.5)) + arm((-12, 3), (0, 11), (-2.6, 3.4)))
    at = lambda q, y: np.stack([q[:, 0], np.full(len(q), y) + .004 * q[:, 0] ** 2 - .06 * q[:, 1], q[:, 1] + 1609], -1)
    k = len(o)
    V = np.vstack([at(o, -92.5), at(o, -95.8), at(np.array([[0, 1.]]), -99.5)])
    F = [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)] + [(k + i, k + (i + 1) % k, 2 * k) for i in range(k)]
    c = np.cross(V[k + 1] - V[k], V[2 * k] - V[k])
    add(g, 'gem', V, F if c[1] < 0 else [f[::-1] for f in F], 'steel', 'head', sharp=10)


LONGER = .06                                # how much longer the face is than the turnaround's


def lengthen(V):
    """Stretch the head vertically about the nose, widths unchanged; eases off above the forehead and fades out down the neck inside the collar."""
    V = cords(V)
    z = V[:, 2]
    V[:, 2] = z + LONGER * np.where(z > 1474, np.minimum(z - 1545, 75 + .15 * (z - 1620)), (1474 - 1545) * smoothstep(1436, 1474, z))
    return column(V)


# the turnaround's collar hides the neck, and the sculpt pulled it in there: how much wider it has to be at each height (final space)
NECK = np.array([(1418, 1.06), (1426, 1.07), (1434, 1.09), (1442, 1.12), (1450, 1.135), (1458, 1.12), (1466, 1.09), (1476, 1.045), (1490, 1.)])


def cords(V):
    """The two cords of the neck at rest (sternomastoid, on the path of muscles.PATHS['scm']): from behind the ear to the inner ends of the collarbones,
    with the hollow of the throat between them and the shallow one behind them."""
    z = V[:, 2]; r = np.hypot(V[:, 0], V[:, 1] - 17) + 1e-6; t = np.degrees(np.arctan2(abs(V[:, 0]), 17 - V[:, 1])); way = PchipInterpolator([1400, 1424, 1452, 1492, 1535], [12, 17, 50, 98, 122]); q = z.clip(1400, 1535)
    lean = way(q, 1) * np.pi / 180 * 40; s = (t - way(q)) * np.pi / 180 * r / np.hypot(1, lean); low = smoothstep(1462, 1428, z)      # s: mm across the cord, + is behind it
    up = (1.8 + 3.2 * smoothstep(1470, 1436, z)) * np.exp(-(s / np.where(s < 0, 10, 12)) ** 2) - 1.5 * np.exp(-((s - 25) / 12) ** 2) * low - 3.8 * np.exp(-(t / 16) ** 2) * smoothstep(1460, 1428, z) - 1.4 * np.exp(-((s + 18) / 9) ** 2) * smoothstep(1484, 1458, z)      # broad and low: the skin of the neck has a point only every 9 mm
    up = up * smoothstep(1512, 1484, z) * smoothstep(75, 60, r) * np.where(z > 1466, smoothstep(-34, -14, V[:, 1]), 1); V = V.copy(); V[:, 0] += up * V[:, 0] / r; V[:, 1] += up * (V[:, 1] - 17) / r
    return V


def column(V):
    """The neck keeps its width below the jaw and spreads towards the shoulders instead of narrowing into the collar. The chin stays."""
    k = PchipInterpolator(*NECK.T)(np.clip(V[:, 2], NECK[0, 0], NECK[-1, 0])) - 1
    V = V.copy(); V[:, 0] *= 1 + k * np.maximum(smoothstep(-55, -25, V[:, 1]), smoothstep(1464, 1454, V[:, 2]))
    return V


def build(tex, face=None, body=True):
    """face: {values, look} from the face editor; default face.json. body: the parts so far are the knight's own body."""
    import facekit, looks, mouth
    n = len(PARTS)
    face = facekit.load() if face is None else facekit.character(face); look = looks.full(face['look']); v = facekit.expand(face['values'])
    cast = head()
    if any(v.get(k) for k in mouth.USES):
        mouth.build(cast)
    looks.hair(look['hair'], cast)
    if look['circlet']:
        circlet()
    rig = facekit.Rig(PARTS[n:]) if any(v.values()) else None
    if rig:
        rig.apply(v)
    for p in PARTS[n:]:
        p['V'] = lengthen(p['V'])
    if not body:
        looks.outfit(look['outfit'])
    for p in PARTS[:n] if body else PARTS[n:]:
        if rig and (p['group'] == 'Torso' if body else p.get('kind') == 'cloth'):
            p['V'] = p['V'] + facekit.cloth(p['V'], {k: x for k, x in v.items() if not body or k == 'neck_w'})
    for p in PARTS[n:]:
        if p.get('style') in looks.OVER['hair']:
            p['V'] = looks.over(p['V'], look['outfit'])
    looks.paint(PARTS[n:], look)
    return {'eye': paint_eyes(tex, looks.iris(look), calm=body)}
