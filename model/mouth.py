"""The inside of the mouth: which skin goes with the lower jaw, teeth and gums (from the skull), tongue.

The sculpt's lips are two surfaces that touch, with a cavity behind them, so the mouth opens without a cut."""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.interpolate import make_smoothing_spline
from scipy.spatial import ConvexHull, cKDTree
from kit import add, orient, quads, smoothstep

D = np.pi / 180

HINGE, OPEN = np.array([24., 1534.]), 21.     # where the jaw turns (y, z), a little below the joint because the joint also slides forward; degrees at 100 %
USES = ('x_jaw', 'x_dli', 'x_lev', 'x_tuck')            # sliders that can part the lips
LINING, GUM, TOOTH, TONGUE = np.array([.22, .06, .055]), np.array([.56, .20, .18]), np.array([.90, .86, .76]), np.array([.50, .19, .175])


def graph(n, F):
    a = np.concatenate([np.asarray(q)[:, k] for q in F for k in range(q.shape[1])]); b = np.concatenate([np.roll(np.asarray(q), -1, 1)[:, k] for q in F for k in range(q.shape[1])])
    A = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr(); A = A + A.T; A.data[:] = 1; return A


def skin(face, cast):
    """Adds to the face part: J, how far each point goes with the lower jaw (0…1); colours the cavity."""
    import basehead
    V = face['V']; F = np.array([list(map(int, f)) for f in face['F']]); n = len(V); A = graph(n, [F]); x, y, z = V.T; a = abs(x)
    behind = np.zeros(n); m = (a < 34) & (y < 12) & (z > 1484) & (z < 1546); behind[m] = [v[1] - cast.front(v[0], v[2])[1] for v in V[m]]
    hid = m & (behind > 1); k = diags(hid.astype(float)); comp = connected_components((k @ A @ k).tocsr(), False)[1]
    seed = np.flatnonzero(hid)[np.argmin(np.linalg.norm(V[hid] - [0, -62, 1491], axis=1))]; bag = hid & (comp == comp[seed])
    J = np.full(n, np.nan); jaw = basehead.jaw(y); shell = ~hid
    J[shell & ((z > 1532) | (y > 34) | (z < 1450))] = 0; J[hid & ~bag] = 0
    J[shell & (a < 16) & (y < -50) & (z > 1511.5)] = 0; J[shell & (a < 17) & (y < -48) & (z < 1503) & (z > 1476)] = 1
    J[shell & (y > -62) & (y < 2) & (abs(z - jaw - 3) < 5) & (a > 24)] = 1
    J[bag & (z < 1501) & (y < -30) & (a < 22)] = 1; J[bag & ((z > 1516) | (y > -8))] = 0
    free = np.isnan(J); L = diags(np.asarray(A.sum(1)).ravel()) - A; q = np.flatnonzero(free); w = np.flatnonzero(~free)
    J[q] = spsolve(L[q][:, q].tocsc(), -L[q][:, w] @ J[w])
    deg = np.asarray(A.sum(1)).ravel()
    for _ in range(14): J = .5 * J + .5 * (A @ J) / deg
    t = smoothstep(1, 9, behind) * bag; face['col'] = shade(face['col'], t, V); face['J'] = np.clip(J, 0, 1); face['deep'] = t
    return face


def shade(col, t, V):
    """The skin turns into the lining right behind the lips; the corners and the back get no light."""
    u = smoothstep(0, .45, t)[:, None]; return col * (1 - u) + LINING * ((1 - .88 * smoothstep(-72, -34, V[:, 1])) * (1 - .5 * smoothstep(17, 26, abs(V[:, 0]))))[:, None] * u


# One side of the mouth from the middle to the back: kind, width along the row, depth from lip to tongue, height above the gum (mm, about 0.88 of the textbook
# figures because the sculpt's mouth is smaller), and how far the edge stands from the lip line (upper: below it, lower: above it)
UPPER = [('incisor', 7.5, 6.2, 9.4, 3.6), ('incisor', 5.9, 5.4, 8.2, 3.0), ('canine', 6.7, 7.0, 9.0, 2.9), ('premolar', 6.1, 7.9, 7.4, 2.3), ('premolar', 5.9, 7.9, 6.9, 1.8), ('molar', 8.8, 9.6, 6.6, .9), ('molar', 8.2, 9.4, 5.6, -.7)]
LOWER = [('incisor', 4.7, 5.2, 7.9, -.3), ('incisor', 5.2, 5.5, 7.9, -.4), ('canine', 6.0, 6.8, 9.0, .1), ('premolar', 6.2, 6.9, 7.4, -.7), ('premolar', 6.3, 7.2, 6.9, -1.1), ('molar', 9.6, 9.0, 6.2, -.8), ('molar', 8.6, 8.6, 5.0, .7)]
LIPS = 1508.6                                  # where the closed lips meet
ROW = {0: [(0, -74.6), (4, -74.2), (8.4, -72.0), (13, -67.6), (17, -61.6), (20.6, -54), (23.6, -44), (25.4, -33), (26, -20)],        # the outer faces of the teeth: (x, y)
       1: [(0, -71.6), (3.6, -71.2), (7.6, -69.0), (12, -64.6), (15.6, -59), (19.2, -51), (22, -42), (23.8, -31), (24.4, -18)]}


def row(low):
    """The curve along the outer faces: point and outward direction at a distance from the middle (negative: the other side)."""
    q = np.array(ROW[low], float); q = np.concatenate([q[:0:-1] * [-1, 1], q]); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t -= t[len(t) // 2]
    fx, fy = make_smoothing_spline(t, q[:, 0], lam=3), make_smoothing_spline(t, q[:, 1], lam=3); s = np.linspace(t[0], t[-1], 1200); p = np.stack([fx(s), fy(s)], -1); d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]
    n = np.stack([d[:, 1], -d[:, 0]], -1); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; s -= np.interp(0, p[:, 0], s); at = lambda a, w: np.stack([np.interp(w, s, a[:, k]) for k in (0, 1)], -1)
    return lambda w: (at(p, w), at(n, w))


def crown(kind, w, d, h):
    """A tooth standing on its neck, x along the row (away from the middle), y towards the tongue with the lip side at 0, z up to the edge; and how high each point is, 0…1."""
    U, wall, top = 32, 11, 9; a = np.linspace(0, 2 * np.pi, U, endpoint=False); c, s = np.cos(a), np.sin(a); e = dict(incisor=.75, canine=.85, premolar=.8, molar=.62)[kind]
    u, v = np.sign(c) * abs(c) ** e, np.sign(s) * abs(s) ** e                                                # rounded rectangles; v = -1 on the lip side
    def edge(x, y):                                                                                          # the biting surface over the middle of the crown
        if kind == 'incisor': return 1 - .045 * smoothstep(.35, 1, x) - .02 * smoothstep(.4, 1, -x)
        if kind == 'canine': return 1 - .15 * abs(x + .08) ** 1.5
        if kind == 'premolar': return 1 - .13 * abs(x) ** 1.6 - .26 * np.exp(-((y - .12) / .30) ** 2) - .07 * (y > .12) * smoothstep(.12, .5, y)
        return 1 - .20 * np.exp(-((y - .02) / .26) ** 2) - .11 * np.exp(-((x + .02) / .20) ** 2) - .07 * smoothstep(.55, 1, abs(x)) - .04 * (y > 0)
    # half width, and the lip and tongue faces, from the neck (0) to the edge (1)
    T = [0, .25, .55, .8, 1]; W = dict(incisor=[.74, .84, .94, 1, .985], canine=[.76, .88, 1, .97, .86], premolar=[.76, .90, 1, .98, .90], molar=[.82, .93, 1, .98, .92])[kind]
    lip = dict(incisor=[.09, .01, .0, .035, .10], canine=[.09, .0, .0, .06, .16], premolar=[.08, .0, .02, .09, .17], molar=[.07, .0, .02, .08, .15])[kind]
    back = dict(incisor=[.96, .98, .62, .38, .27], canine=[.95, 1, .74, .50, .36], premolar=[.93, 1, 1, .95, .87], molar=[.95, 1, 1, .96, .90])[kind]
    P, H = [], []; r = .16 if kind in ('premolar', 'molar') else .09
    for k in range(wall + top):
        if k < wall: t = -.18 + (1 - r + .18) * k / (wall - 1); q = 1.
        else: q = np.cos(np.pi / 2 * (k - wall + 1) / top); t = None
        tt = np.full(U, t if t is not None else 1 - r + r * np.sqrt(np.clip(1 - q ** 3, 0, 1))); f = lambda y: np.interp(np.clip(tt, 0, 1), T, y)
        x = u * q * f(W) * w / 2; l, b = f(lip) * d, f(back) * d; y = (l + b) / 2 + v * q * (b - l) / 2
        P.append(np.stack([x, y, tt * h - h * (1 - edge(u * q, v * q)) * smoothstep(.45, 1, tt)], -1)); H.append(tt)
    P = np.stack(P, 1).reshape(-1, 3); return P, np.stack(H, 1).ravel(), quads(U, wall + top, closed_u=True)


def teeth():
    """Two rows of modelled teeth in their gums. Each tooth goes as one piece with the bone it stands in (the skull's own teeth, scanned, are worn and gappy)."""
    import facekit as fk
    V, F, G = fk.skull(); out = []
    def put(P, F, C, low, bone): out.append((P, np.asarray(F), C, low, bone))
    for low, T in ((0, UPPER), (1, LOWER)):
        at, up = row(low), 1 if low else -1; i = np.flatnonzero((G == (fk.LOWER if low else fk.UPPER)) & (V[:, 1] < -8) & (abs(V[:, 2] - LIPS) < 24)); tree = cKDTree(V[i]); near = lambda P: i[tree.query(P)[1]]
        W = np.array([t[1] for t in T]); m = np.cumsum(W) - W / 2; neck = np.array([LIPS + up * (t[4] - t[3]) if low else LIPS - t[4] + t[3] for t in T]); lean = [.30, .27, .18, .05, 0, -.04, -.06] if low else [.10, .10, .04, 0, 0, 0, 0]
        for (kind, w, d, h, _), c, z, tip in zip(T, m, neck, lean):
            for side in (-1, 1):
                P, t, f = crown(kind, w * 1.01, d, h); (o,), (n,) = at([side * c]); g = at([side * (c + .5)])[0][0] - at([side * (c - .5)])[0][0]; g /= np.linalg.norm(g); y = P[:, 1] - tip * (P[:, 2] - .8 * h)
                Q = np.c_[o + g * P[:, :1] - n * y[:, None], z + up * P[:, 2]]; k = np.clip(t, 0, 1)[:, None]; deep = 1 - (.82 if low else .55) * smoothstep(8, 36, c)          # little light gets to the back teeth, least to the lower ones
                C = (TOOTH * (1 - .16 * (1 - k) ** 2 * [.5, 1, 1.7]) * (1 - .10 * smoothstep(.72, 1, abs(P[:, 0]) / (w / 2)))[:, None] - .05 * smoothstep(.86, 1, k) * [1, .8, .3] * (kind == 'incisor')) * deep + LINING * [1.1, 1.6, 1.4] * (1 - deep)
                put(Q, orient(Q, f, Q - Q.mean(0)), C, low, np.full(len(Q), near(Q.mean(0)[None])[0]))
        gums(at, up, T, m, neck, lambda P, f, C: put(P, f, C, low, near(P)))
    P = np.concatenate([o[0] for o in out]); f, n = [], 0
    for o in out: f += [tuple(int(k) + n for k in q) for q in o[1]]; n += len(o[0])
    add('Head', 'teeth', P, f, 'mouth', 'head', col=np.concatenate([np.broadcast_to(o[2], o[0].shape) for o in out]), sharp=80)
    import kit
    kit.PARTS[-1].update(bone=np.concatenate([o[4] for o in out]), J=np.concatenate([np.full(len(o[0]), float(o[3])) for o in out]))


def gums(at, up, T, m, neck, put):
    """The gum hugs every neck and rises to a point between the teeth; the upper one carries the palate."""
    W = np.array([t[1] for t in T]); D = np.array([t[2] for t in T]); end = W.sum() + (1.5 if up < 0 else .2); s = np.linspace(-end, end, 281); a = abs(s); c, n = at(s)
    k = np.minimum(np.searchsorted(np.cumsum(W), a), len(T) - 1); gap = np.clip(abs(a - m[k]) / (W[k] / 2), 0, 1); fall = smoothstep(end, end - 4, a)
    z = np.interp(a, m, neck); d = np.interp(a, m, D); rise = gap ** 2.6 * np.interp(a, m, [2.9, 2.6, 2.4, 2.1, 1.9, 1.6, 1.4]) * fall; fat = (.75 - .95 * gap ** 3) * fall         # crest: along the necks and up between them; thick over the roots
    # across the ridge, from the lip side over the crest to the tongue side: (share of the depth, extra outwards, height from the crest)
    X = [(0, 1.1, -11), (0, 1.25, -7.5), (0, 1.2, -4.5), (0, .95, -2.2), (0, .62, -.9), (0, .15, -.1), (.08, 0, .25), (.35, 0, .1), (.65, 0, .1), (.92, 0, .25), (1, .15, -.1), (1, .7, -1.2), (1, 1.1, -3.2), (1, 1.4, -6.5), (1, 1.6, -10)]
    slope = np.interp(a, [0, 12, 22, 40], [1.3, 1.5, 1.3, .3]) if up > 0 else np.zeros(len(s)); rows = []          # the lower lip's pocket is shallow and runs back towards the chin: the lower gum follows it
    for q, e, h in X:
        on, deep = smoothstep(-6, -1, h), max(-h - 1, 0) * (np.interp(a, [0, 18, 34], [.3, .25, 0]) if up > 0 else 1); out = 1 if q < .5 else -1 if q > .5 else 0
        o = q * d - out * e * (fat * on + .75 * (.35 + .65 * fall) * (1 - on)) / .75 * (1 if on else fall) + slope * deep
        rows.append(np.c_[c - n * o[:, None], z + up * (max(h, -1) - deep + rise * smoothstep(-5, -.5, h) - (-1.5 if up > 0 else 4) * (1 - fall) * smoothstep(-6, -2, h))])
    P = np.stack(rows, 1)
    dark = (1 - .55 * smoothstep(6, 42, a))[:, None, None]; hs = np.array([q[2] for q in X]); pale = np.exp(-((hs + 1.4) / 1.6) ** 2)[None, :, None]; C = (GUM * (1 - .35 * pale) + np.array([.78, .36, .32]) * .35 * pale) * dark * (1 - .45 * smoothstep(-5, -11, hs))[None, :, None]
    N = np.zeros_like(P); N[..., :2] = np.where(np.array([q[0] < .5 for q in X])[None, :, None], n[:, None], -n[:, None]); N[..., 2] = .3 * up; P = P.reshape(-1, 3); put(P, orient(P, quads(281, len(X)), N.reshape(-1, 3)), np.broadcast_to(C, N.shape).reshape(-1, 3))
    if up > 0: return
    y = np.linspace(-66.5, -14, 40); q, _ = at(np.linspace(0, end + 12, 400)); half = np.interp(y, q[:, 1], q[:, 0]) - np.interp(y, [-66, -50, -30], [5.0, 9.0, 10.2]); half = np.maximum(half, .5); u = np.linspace(-1, 1, 25)          # the palate, a vault between the rows with folds behind the front teeth
    vault = np.interp(y, [-66.5, -60, -48, -30, -14], [0, 5, 10, 12, 9]); base = np.interp(y, [-66.5, -45, -14], [neck[0] + 1.5, neck[4] + 3, neck[6] + 3])
    P = np.stack([half[:, None] * u, np.broadcast_to(y[:, None], (40, 25)), base[:, None] + vault[:, None] * (1 - abs(u) ** 2.6) + .35 * (np.sin((y[:, None] + 7 * abs(u)) * 1.9) * smoothstep(-44, -52, y)[:, None] * (1 - u ** 2)) - .4 * np.exp(-(u * half[:, None] / 1.2) ** 2)], -1).reshape(-1, 3)
    C = np.array([.66, .27, .23]) * (1 - .72 * smoothstep(-64, -24, P[:, 1]))[:, None]; put(P, orient(P, quads(40, 25), np.tile([0, 0, -1.], (len(P), 1))), C)


def tongue():
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 40, endpoint=False), np.linspace(.02, np.pi - .02, 30), indexing='ij')
    x, y, z = 15.5 * np.sin(v) * np.cos(u), -np.cos(v), np.sin(v) * np.sin(u); wide = 1 - .20 * smoothstep(.2, -1, y)
    V = np.stack([x * wide, -35.5 + 27 * y, 1498 + 6 * z + 5 * np.sin(np.pi * np.clip((y + 1) / 2, 0, 1)) - 1.4 * np.exp(-(x / 2.4) ** 2) * (z > 0) * np.sin(v)], -1).reshape(-1, 3)
    F = orient(V, quads(40, 30, closed_u=True), V - V.mean(0)); dark = 1 - .7 * smoothstep(-58, -22, V[:, 1]); add('Head', 'tongue', V, F, 'mouth', 'head', col=TONGUE * dark[:, None], sharp=80)
    import kit
    kit.PARTS[-1].update(J=np.ones(len(V)))


def build(cast):
    """After head.head(): everything an opening mouth needs."""
    import kit
    skin(next(p for p in kit.PARTS if p['name'] == 'face'), cast); teeth(); tongue()


def turn(V, J):
    """Displacement of points that go with the opening jaw, per %."""
    a = OPEN * D; q = V[:, 1:] - HINGE; c, s = np.cos(a), np.sin(a); d = np.stack([q[:, 0] * c - q[:, 1] * s, q[:, 0] * s + q[:, 1] * c], -1) - q
    side = 4 * J * (1 - J) * smoothstep(-30, -50, V[:, 1])                # the corners come together a little
    return np.concatenate([-.10 * V[:, :1] * side[:, None], d * J[:, None]], 1) * .01
