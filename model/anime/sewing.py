"""Clothes from settings: pieces of cloth are cut wide or narrow, hung round the body and left to settle (sim.py); folds are what the cloth does by itself.

A garment is a dict (styles/*.json); heights and lengths in mm, everything measured on the body it is worn by, so that it fits another one:
  kind: 'skirt' | 'trousers' | 'top'; mat: name of its colour
  skirt: waist (height), length, flare (hem width : hip width), round (hem depth : hem width), bell (below 1 it widens near the waist, above 1 near the hem), pleats (count, 0 = none) and depth of a pleat, fullness (cloth : waist where there are none)
  trousers: waist, length (1 = to the ankle), ease (mm of room), hem (mm of room at the hem)
  top: hem (height), ease, sleeve (1 = to the wrist), cuff (mm of room), neck [front, side, back] heights
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
import skeleton as sk
import body as bd
from shape import *
from sim import Body, Net


# lowest, highest, plain
BUILD = dict(legs=(.8, 1.3, 1, 'length of the legs'), trunk=(.85, 1.25, 1, 'length of the trunk'), shoulders=(.85, 1.55, 1, 'width of the shoulders'), waist=(.85, 1.6, 1, 'width of the waist'), hips=(.85, 1.4, 1, 'width of the hips'), chest=(.75, 1.35, 1, 'how far the chest stands out'), deep=(.85, 1.5, 1, 'depth of the trunk'),
             arms=(.8, 1.9, 1, 'thickness of the arms'), thighs=(.85, 1.5, 1, 'thickness of the legs'), hands=(.85, 1.35, 1, 'size of the hands'), pecs=(0, 24, 0, 'mm the chest muscles stand out'))
# "sex" chooses the skeleton: the courier, and with her every number above, is a woman; a man's shoulders are wider for his pelvis. Acromion to acromion against crest to crest of the hip bones: men 1.28, women 1.17 (J. Marshall, A Rule of Proportion, plates II and V); 1.39 and 1.26 on living adults (NHANES III, tables 54, 55, 57, 58). bones.py gives women the lower and wider pelvis and the narrower ribs.
SEX = dict(female={}, male=dict(shoulders=1.07, hips=.92, waist=1.03))


# How she stands: mm backwards (+) or forwards (-) from the turnaround, whose neck sprouts from the front of the chest and whose shoulders sit too far back. Measured on whole skeletons drawn from the side with the outline of the body (J. Marshall, A Rule of Proportion, plates I and IV): the neck rises out of the rounded upper back, over the shoulder joints, and leans forward to a head that stays where it was.
HEAD, THROAT, NAPE, BACK, SHOULDER = 5., 9., 20., 16., -17.
_front = PchipInterpolator([900, 1195, 1250, 1285, 1350, 1900], [0, 0, THROAT, THROAT, HEAD, HEAD]); _back = PchipInterpolator([900, 980, 1060, 1130, 1190, 1250, 1285, 1350, 1900], [0, 0, 5, 13, BACK, NAPE, NAPE * .92, HEAD, HEAD])


# mm the shoulder joints lie further out and higher than on the turnaround, whose collarbones are too short for the ribs and hips and slope down. On a whole skeleton (BodyParts3D; Squanquerillo's front view of 1836) the shoulder blades reach beyond the hip bones, and the collarbones run level or rise.
WIDER, HIGHER = 22., 16.
# mm the legs stand further in than on the turnaround, where the knees lie well outside the hip joints: on a skeleton the thigh bones lean inwards
close = PchipInterpolator([-100, 0, 105, 470, 868, 1900], [32, 32, 32, 20, 0, 0])


def _shoulders(x, z):
    """How much a point goes along when the shoulders are set wider and higher."""
    a = abs(x); far = step(24, 116, a); return far * np.interp(z, [1070, 1110, 1160, 1212, 1290, 1330], [0, .06, .38, 1, 1, 0]), far * step(1080, 1212, z) * step(1330, 1285, z)


def stand(V):
    x, y, z = np.moveaxis(np.asarray(V, float), -1, 0); k = step(-70, 40, y); own = _front(z.clip(900, 1900)) * (1 - k) + _back(z.clip(900, 1900)) * k
    side = step(42 + 30 * step(0, 50, y), 110, abs(x)) * step(1030, 1125, z) * step(1318, 1278, z); wide, high = _shoulders(x, z); return np.stack([x + np.sign(x) * WIDER * wide, y + own * (1 - side) + SHOULDER * side, z + HIGHER * high], -1)


class Shape:
    """Another body made from this one: every number is a factor (BUILD). The trunk is stretched as a whole; arms and legs are carried along by their joints and get thicker round them."""

    def __init__(self, sex='female', **c):
        if sex not in SEX: raise ValueError(f'body: sex is {" or ".join(SEX)}, not {sex}')
        self.sex = sex
        for k, v in c.items():
            if k not in BUILD: raise ValueError(f'body: no {k}; there are {", ".join(BUILD)}')
            if not BUILD[k][0] <= v <= BUILD[k][1]: raise ValueError(f'body: {k} = {v} is outside {BUILD[k][0]} .. {BUILD[k][1]}')
        legs, trunk, shoulders, waist, hips, chest, deep, arms, thighs, self.hands, self.pecs = (c.get(k, v[2]) * SEX[sex].get(k, 1) for k, v in BUILD.items())
        f = lambda z, v: PchipInterpolator(z, v, extrapolate=True); a = 110 + 758 * legs; b = a + 372 * trunk
        self.z, self.back = f([-100, 0, 110, 300, 868, 1240, 1300, 1900], [-100, 0, 110, 110 + 190 * legs, a, b, b + 60, b + 660]), None; q = np.linspace(-100, 1900, 4001); self.back = lambda z: np.interp(z, self.z(q), q); self.lift = np.array([0, HEAD, float(self.z(1400.) - 1400)])       # where the head goes, as a whole
        self.x = f([-100, 500, 760, 880, 1010, 1130, 1215, 1262, 1300, 1900], [1, 1, (1 + hips) / 2, hips, waist, (waist + shoulders) / 2, shoulders, (1 + shoulders) / 2, 1, 1]); self.y = f([-100, 700, 900, 1000, 1200, 1300, 1900], [1, 1, deep, deep, deep, 1, 1]); self.front = f([-100, 1040, 1140, 1190, 1255, 1900], [1, 1, chest, chest, 1, 1])
        # arm: thickness along it (0 shoulder .. 1 wrist), and where its joints come to lie: as far out from the shoulder as before, further out when it is thick
        k = arms - 1; self.arm = f([-.3, 0, .3, .5, .66, .9, 1.1], 1 + k * np.array([1, 1, 1, .85, 1, .6, .5])); J = np.array([sk.SHO, sk.ELB, sk.WRI]); N = self.trunk(J); low = self.z(J[:, 2]); up = N[0, 2] - low[0]; far = (low[0] - low) / (J[0, 2] - J[:, 2] + 1e-9); far[0] = 1; N[:, 2] = low + up - 20 * k          # a thick arm is thick on top as well: its axis lies lower, so that it does not stand above the shoulder
        N[:, 0] = np.maximum(N[:, 0], N[0, 0] + (J[:, 0] - J[0, 0]) * far) + k * np.array([0, 16, 30]); N[:, 1] = J[:, 1] + N[0, 1] - J[0, 1]; t = [0, .51, 1]; self.t0, self.t1 = (lambda q, J=J: _along(q, t, J)), (lambda q, N=N: _along(q, t, N)); self.wrist = N[2]
        # leg: thickness by height, both further apart when they are thick
        k = thighs - 1; self.leg = f([-100, 60, 105, 200, 330, 470, 700, 880, 1900], 1 + k * np.array([.35, .35, .4, .6, 1, .7, 1, .6, .6])); self.apart = 40 * k

    def trunk(self, V):
        V = stand(V); z = V[..., 2]; return np.stack([V[..., 0] * self.x(z), V[..., 1] * self.y(z) * np.where(V[..., 1] < 0, self.front(z), 1), self.z(z)], -1)

    def __call__(self, V, limb=None, thick=1.):
        """limb: 'arm' or 'leg' for what hangs on one; thick: how much of the thickness it takes (bones less than skin)."""
        if limb is None: return self.trunk(V)
        V = np.asarray(V, float); side = np.where(V[..., :1] < 0, -1., 1.) * [1, 0, 0] + [0, 1, 1]; V = V * side
        if limb == 'leg':
            z = V[..., 2]; C = np.stack([np.interp(z, [105, 470, 868], [sk.ANK[i], sk.KNEE[i], sk.HIP[i]]) for i in (0, 1)] + [z], -1); A = self.trunk(C); return (A + (self.trunk(V) - A) * (1 + (self.leg(z) - 1) * thick)[..., None] + np.stack([self.apart * (1 if thick == 1 else step(850, 600, z)) - close(z), 0 * z, 0 * z], -1)) * side          # bones stay in the hip joint
        far = np.linalg.norm(sk.WRI - sk.SHO); t = (V - sk.SHO) @ (sk.WRI - sk.SHO) / far ** 2; q = self.t1(t) + (V - self.t0(t)) * (1 + (self.arm(t.clip(-.3, 1.1)) - 1) * thick)[..., None]
        if thick < 1: q = q - np.stack([22 * (self.x(sk.SHO[2]) - 1) * step(.35, 0, t), 0 * t, 0 * t], -1)          # the ball of the upper arm keeps touching the stretched shoulder blade
        h = step(-34, 4, (V - sk.WRI) @ sk.HAND)[..., None]; return (q * (1 - h) + h * (self.wrist + (V - sk.WRI) * self.hands)) * side

    def undo(self, V, limb=None):
        V = np.asarray(V, float); z = self.back(V[..., 2]); own = lambda V, z: np.stack([V[..., 0] / self.x(z), V[..., 1] / self.y(z) / np.where(V[..., 1] < 0, self.front(z), 1), z], -1); q = own(V, z)
        for _ in range(24 if limb else 8): q = q + .55 * (V - self(q, limb))
        return q


def _along(t, at, J):
    """Point of the line through the joints J, straight on beyond its ends."""
    t = np.asarray(t, float); i = np.where(t < at[1], 0, 1); a = np.asarray(at, float); f = (t - a[i]) / (a[i + 1] - a[i]); return J[i] + (J[i + 1] - J[i]) * f[..., None]


def dressed(shape, p, limb=None):
    """A part made in the courier's size, on this body."""
    V = p['V']; d = np.stack([(shape(V + e, limb) - shape(V - e, limb)) * 5 for e in np.eye(3) * .1], -1); p['V'] = shape(V, limb); p['N'] = norm(np.einsum('nji,nj->ni', np.linalg.inv(d), p['N']))


def limb_of(name):
    """Which limb a part or a joint belongs to."""
    n = name.lower(); arm = ('hand', 'palm', 'thumb', 'index', 'middle', 'ring', 'little', 'sleeve', 'cuff', 'arm.', 'upperarm', 'lowerarm'); leg = ('leg.', 'boot', 'sole', 'upperleg', 'lowerleg', 'foot', 'toes'); return 'arm' if any(k in n for k in arm) else 'leg' if any(k in n for k in leg) else None


PLAIN = Shape()


def figure(shape=PLAIN):
    """The body under the clothes: [(V, F)] of trunk, hips, legs and arms."""
    P = Parts(); bd.legs(P); out = [(shape(p['V'], limb_of(p['name'])), p['F']) for p in P]; az = np.linspace(-180, 180, 65)[:-1]; z = np.linspace(1290, 962, 34); T = bd.torso(az[:, None], z[None], -5); s, c = np.sin(az * D), np.cos(az * D); k = step(1090, 1000, z)
    waist = np.stack(np.broadcast_arrays(90. * s[:, None] + 0 * z, -16 - 74 * c[:, None] + 0 * z, z), -1); V = (T * (1 - k)[None, :, None] + waist * k[None, :, None]).reshape(-1, 3); x, y, z = V.T; V[:, 1] -= shape.pecs * (y < 0) * np.exp(-((abs(x) - 50) / 36) ** 4) * np.where(z > 1188, np.exp(-((z - 1188) / 40) ** 2), np.exp(-((z - 1188) / 30) ** 4)); out.append((shape(V), outward(V, grid(64, 34, True), V * [1, 1, 0] + [0, 16, 0])))
    C = curve([sk.SHO + [-40, 0, 6], sk.SHO, (sk.SHO + sk.ELB) / 2, sk.ELB, (sk.ELB + sk.WRI) / 2, sk.WRI], 40); r = np.interp(np.linspace(0, 1, 40), [0, .15, .55, 1], [40, 38, 28, 21]); V, F = tube(C, r, r, [0, -1., 0], 20)
    return out + [(shape(V, 'arm'), F), (shape(V * [-1, 1, 1], 'arm'), F[:, ::-1])]


def rounded(V, az, z, mid, thick=14.):
    """The body's convex outline at a height, by direction from the middle."""
    from scipy.spatial import ConvexHull
    q = V[abs(V[:, 2] - z) < thick][:, :2] - mid[:2]; h = q[ConvexHull(q).vertices]; a = np.arctan2(h[:, 0], -h[:, 1]); o = np.argsort(a); h = h[o]; h = np.vstack([h, h[:1]]); d = np.stack([np.sin(az), -np.cos(az)], -1); r = np.zeros(len(az))
    for i in range(len(h) - 1):
        a, b = h[i], h[i + 1]; e = b - a; den = d[:, 0] * e[1] - d[:, 1] * e[0]; t = (a[0] * e[1] - a[1] * e[0]) / np.where(abs(den) < 1e-9, 1e-9, den); s = (a[0] * d[:, 1] - a[1] * d[:, 0]) / np.where(abs(den) < 1e-9, 1e-9, den); ok = (t > 0) & (s >= -1e-6) & (s <= 1 + 1e-6); r = np.where(ok, np.maximum(r, t), r)
    return r


def links(net, I, closed, bend=1e-5, shear=2e-7, rest=None):
    """A woven grid of points I (u, v): threads that do not stretch, a little give across, stiffness against folding."""
    R = (lambda a, b: None) if rest is None else (lambda a, b: np.linalg.norm(rest[a.ravel()] - rest[b.ravel()], axis=1)); u = (lambda k: (I, np.roll(I, -k, 0))) if closed else (lambda k: (I[:-k], I[k:]))
    for a, b, c in ((*u(1), 0), (I[:, 1:], I[:, :-1], 0), (u(1)[0][:, 1:], u(1)[1][:, :-1], shear), (u(1)[0][:, :-1], u(1)[1][:, 1:], shear), (*u(2), bend), (I[:, 2:], I[:, :-2], bend)): net.link(a, b, c, R(a, b))


def ironed(G, body, gap=3., much=1., along=False, fixed=None):
    """What the solver leaves behind between neighbouring points is taken out; the folds stay."""
    if G.size and much:
        for _ in range(3):
            Q = gaussian_filter1d(G, much, axis=1, mode='nearest'); Q = Q if along else gaussian_filter1d(Q, much, axis=0, mode='wrap'); Q[:, [0, -1]] = G[:, [0, -1]]; G = Q if fixed is None else np.where(fixed[..., None], G, Q); at, n, near = body.near(G.reshape(-1, 3), 40.); d = np.sum((G.reshape(-1, 3) - at) * n, 1) - gap; d = gaussian_filter1d((np.minimum(d, 0) * near).reshape(G.shape[:2]), .7, axis=1).ravel()
            G = G - (n * d[:, None]).reshape(G.shape) * (1 if fixed is None else ~fixed[..., None])
    return G


LEVELS = dict(light=dict(round=.5, down=.5, sub=6), standard=dict(round=1, down=1, sub=10), fine=dict(round=1.8, down=1.8, sub=16))      # points round and down a garment, solver steps


def skirt(g, body, level='standard', shape=PLAIN, mid=np.array([0., -20, 0])):
    """-> grid (u, v, 3), closed, and where on its pleat every column lies."""
    q = LEVELS[level]; T_ = body.V[abs(body.V[:, 0]) < g.get('reach', 178)]                         # without the arms
    top = float(shape.z(g['waist'])); g = dict(g, length=top - float(shape.z(g['waist'] - g['length']))); P = g.get('pleats', 0); az = lambda a: a * 2 * np.pi - np.pi; nv = int(22 * q['down']); t = np.linspace(0, 1, nv)
    if P:                                                         # knife pleats: over its face, back under the next one
        k = dict(light=[(0, .0), (.04, 1), (.90, .95), (.985, .05)], standard=[(0, .0), (.03, 1), (.35, 1.05), (.70, 1.), (.93, .92), (.985, .05)], fine=[(0, .0), (.015, .6), (.04, 1), (.2, 1.04), (.38, 1.06), (.56, 1.04), (.74, 1.), (.90, .93), (.96, .6), (.985, .05)])[level]; k = np.array(k); u = np.concatenate([i + k[:, 0] for i in range(P)]) / P; h = np.tile(k[:, 1], P); on = np.tile(k[:, 0], P)
    else: n = int(144 * q['round']); u = np.arange(n) / n; h = 0 * u; on = u
    even_ = np.arange(180) / 180; ring = lambda z, w: np.interp(u, even_, gaussian_filter1d(rounded(T_, az(even_), z, mid, w), 3, mode='wrap'), period=1)
    hip = max(ring(z, 14).max() for z in np.linspace(top - 160, top - 60, 4)); r0 = ring(top - 6, 14) + g.get('ease', 3); d = np.stack([np.sin(az(u)), -np.cos(az(u))], -1); G = np.zeros((len(u), nv, 3)); wide = hip * g['flare'] / np.sqrt(np.sin(az(u)) ** 2 + (np.cos(az(u)) / g.get('round', 1.)) ** 2); out = (wide - r0) * .9; w = g.get('waves', 0); swing = np.sin(az(u) * w + 1.1 * np.sin(az(u) * 2 + .7) + .5 * np.sin(az(u) * 3))
    for j, x in enumerate(t):
        r = np.maximum(r0 + out * x ** g.get('bell', .85), ring(top - x * g['length'], 20) + 3 if x * g['length'] < 220 else 0)
        r = r + (h * np.interp(x, [0, .15, 1], [1.5, 4, g.get('depth', 14)]) if P else swing * r / max(w, 1) * 2 * max(g.get('fullness', 1.2) - 1, 0) ** .5 * step(-.05, .7, x)); G[:, j] = np.column_stack([mid[0] + d[:, 0] * r, mid[1] + d[:, 1] * r, np.full(len(u), top - x * g['length'])])
    net = Net(G.reshape(-1, 3)); I = np.arange(len(u) * nv).reshape(len(u), nv); net.w[I[:, 0]] = 0; links(net, I, True, 10 ** -g.get('stiff', 5.5 if P else 6.)); net.gap[:] = g.get('gap', 3.)
    net.hold[:] = np.repeat((.05 * (1 - t) + g.get('press', .004 if P else 0))[None], len(u), 0).ravel()          # sewn down at the top; pressed creases remember their depth
    net.run(g.get('seconds', 1.8), body, sub=q['sub'], turns=2, drag=3., grip=.3); return ironed(net.x.reshape(len(u), nv, 3), body, 2.5, .6 * q['down'], bool(P)), on


def trousers(g, body, level='standard', shape=PLAIN):
    """Her left leg as a closed grid (u, v, 3), open along the middle line above the crotch; the right one is its mirror image."""
    q = LEVELS[level]; hip, ank = shape(sk.HIP), shape(sk.ANK); top = float(shape.z(g['waist'])); n = int(40 * q['round']) // 2 * 2; nv = int(46 * q['down']); a = np.arange(n) / n * 2 * np.pi; crotch = hip[2] - g.get('rise', 62); end = ank[2] + (1 - g.get('length', 1)) * (hip[2] - ank[2]) - 12; m1 = max(int(nv * .26), 5)
    z = np.r_[np.linspace(top, crotch, m1), np.linspace(crotch, end, nv - m1 + 1)[1:]]; G = np.zeros((n, nv, 3)); V = body.V[abs(body.V[:, 0]) < g.get('reach', 178)]; L = V[V[:, 0] > 0]; foot = L[:, 2].min() + 14; th = np.r_[np.linspace(0, np.pi, n // 2 + 1), np.linspace(np.pi, 2 * np.pi, n // 2 + 1)[1:-1]]
    for j, zz in enumerate(z):
        near = L[abs(L[:, 2] - max(zz, foot)) < 12]
        if zz > crotch:                                           # hips: half of the body's outline, closed along the middle
            m = np.array([0., -14, 0]); t = th[:n // 2 + 1]; r = rounded(V, t, zz, m) + g.get('ease', 6) * step(top, top - 60, zz) + 1.5; o = np.column_stack([np.sin(t) * r, m[1] - np.cos(t) * r]); y = np.linspace(o[-1, 1], o[0, 1], n // 2 + 1)[1:-1]; ring = np.vstack([o, np.column_stack([0 * y, y])])
        else:
            c = (near[:, :2].max(0) + near[:, :2].min(0)) / 2; e = g.get('ease', 6) + (g.get('hem', 10) - g.get('ease', 6)) * step(crotch, end, zz); r = rounded(near, th, max(zz, foot), c, 12) + e; ring = np.column_stack([c[0] + np.sin(th) * r, c[1] - np.cos(th) * r]); ring[:, 0] = np.maximum(ring[:, 0], .5)
        G[:, j] = np.column_stack([ring, np.full(n, zz)])
    G = gaussian_filter1d(G, 1.2 * q['down'], axis=1, mode='nearest'); G[..., 0] = np.maximum(G[..., 0], 0); loose = 1 + g.get('slack', .02) * step(crotch, crotch - 90, z); rest = G.copy(); rest[..., 2] = top - np.r_[0, np.cumsum(-np.diff(z) * loose[1:])][None]
    net = Net(G.reshape(-1, 3)); I = np.arange(n * nv).reshape(n, nv); net.w[I[:, 0]] = 0; links(net, I, True, 10 ** -g.get('stiff', 5.6), rest=rest.reshape(-1, 3)); net.w[I[n // 2 + 1:, :m1 - 1].ravel()] = 0; net.gap[:] = 3.; net.hold[I[:, -1]] = g.get('stack', .02)
    net.run(g.get('seconds', 1.4), body, sub=q['sub'], turns=2, drag=3., grip=.35); X = net.x.reshape(n, nv, 3); return ironed(X, body, 3., .6 * q['down'], fixed=(net.w == 0).reshape(n, nv))


def top(g, body, level='standard', shape=PLAIN):
    """Trunk and her left sleeve of a pullover or shirt -> two closed grids."""
    q = LEVELS[level]; n, nv = int(72 * q['round']), int(26 * q['down']); az = np.arange(n) / n * 360 - 180; a = abs(az); nf, ns, nb = g.get('neck', [1240, 1268, 1276]); up = np.interp(a, [0, 20, 55, 90, 180], [nf, nf + .25 * (ns - nf), ns - 6, ns, nb]); up = gaussian_filter1d(up, n / 30, mode='wrap'); t = np.linspace(0, 1, nv); z = up[:, None] + (g['hem'] - up)[:, None] * t; e = g.get('ease', 10); close_by = g.get('collar_ease', 3)          # collar_ease: room round the neck; a thick one needs more to turn in
    G = shape(figure_trunk(az, z, lambda z: close_by + (e - close_by) * step(1240, 1130, z))); high = z; z = G[..., 2]; up = z[:, 0]; long = 1 + g.get('slack', .03) * step(.3, .5, t); rest = G.copy(); rest[..., 2] = up[:, None] - np.concatenate([np.zeros((n, 1)), np.cumsum(-np.diff(z, axis=1) * long[1:], 1)], 1); rest[..., :2] = np.array([0, -16.]) + (rest[..., :2] - [0, -16.]) * (1 - g.get('gather', 0) * step(.9, 1, t))[None, :, None]
    net = Net(G.reshape(-1, 3)); I = np.arange(n * nv).reshape(n, nv); links(net, I, True, 10 ** -g.get('stiff', 5.6), rest=rest.reshape(-1, 3)); fix = (high > 1212) | (t < .02); net.w[I[fix]] = 0; gap = 3. + 3. * step(1040, 1000, high).ravel(); net.gap[:] = gap; net.hold[I[:, -1]] = .05; net.run(1.3, body, sub=q['sub'], turns=2, drag=3., grip=.35); trunk = ironed(net.x.reshape(n, nv, 3), body, gap, .6 * q['down'], fixed=fix)
    # sleeve
    n, nv = int(24 * q['round']), int(34 * q['down']); s = np.linspace(0, 1, nv); L = g.get('sleeve', 1); SHO, ELB, WRI = (shape(q, 'arm') for q in (sk.SHO, sk.ELB, sk.WRI)); thick = float(shape.arm(0.)) - 1; path = np.vstack([SHO + [-46, -6, 8 - 42 * thick], SHO + [-6, 0, 3 - 14 * thick], SHO + (ELB - SHO) * .5 + [2, 0, 3], ELB, (ELB + WRI) / 2, WRI + (ELB - WRI) * .06]); C = curve(path, 200); C = even(C[:max(int(200 * (.18 + .82 * L)), 10)], nv); e = g.get('sleeve_ease', e); r = np.interp(s * (.18 + .82 * L), [0, .16, .3, .6, 1], [38 + 24 * thick, 47, 42 + e * .4, 34 + e * .8, 24 + g.get('cuff', 8)]) * (1 + (shape.arm(s * (.18 + .82 * L) * 1.2 - .2) - 1) * step(-.02, .14, s * (.18 + .82 * L)))
    S = bd.limb([(c, x, x) for c, x in zip(C, r)], n); T = norm(np.gradient(C, axis=0)); rest = bd.limb([(c, x, x) for c, x in zip(C[0] + np.array([1., 0, 0]) * (np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))] * (1 + g.get('sleeve_slack', g.get('slack', .03) * 2.5) * step(.2, .5, s)))[:, None], r)], n)
    net = Net(S.reshape(-1, 3)); I = np.arange(n * nv).reshape(n, nv); links(net, I, True, 10 ** -g.get('stiff', 5.6), rest=rest.reshape(-1, 3)); net.w[I[:, s < .16].ravel()] = 0; net.gap[:] = 3.; net.hold[I[:, -1]] = .3; net.run(1.3, body, sub=q['sub'], turns=2, drag=3., grip=.35)
    return trunk, ironed(net.x.reshape(n, nv, 3), body, 3., .55 * q['down'], fixed=np.tile(s < .16, (n, 1)))


def figure_trunk(az, z, out):
    """The trunk with room for cloth: like the body, but hanging straight from the chest instead of following the waist."""
    return bd.torso(az[:, None], z, 0) + np.stack([np.sin(az * D)[:, None] * out(z), -np.cos(az * D)[:, None] * out(z), 0 * z], -1)


def creases(G, size=(1024, 1024), sharp=.02, soft=1.):
    """Picture (0..1) of the valleys of a closed grid: where the cloth bends inwards more tightly than 1 / sharp mm in some direction. Across = u, down = v."""
    from scipy.ndimage import map_coordinates
    n, m = G.shape[:2]; k = 12; H = np.concatenate([G[-k:], G, G[:k + 1]]); H = gaussian_filter1d(gaussian_filter1d(H, soft * n / 72, axis=0), soft * m / 40, axis=1, mode='nearest'); N = norm(np.cross(np.gradient(H, axis=0), np.gradient(H, axis=1))); c = H.mean(0, keepdims=True); N = N * np.sign(np.sum(N * (H - c))); best = np.zeros(H.shape[:2])
    for a, b in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)):
        P = np.pad(H, ((2, 2), (2, 2), (0, 0)), mode='edge'); at = lambda s: P[2 + s * a:P.shape[0] - 2 + s * a, 2 + s * b:P.shape[1] - 2 + s * b]; p, q = at(1), at(-1); best = np.maximum(best, np.sum((p + q - 2 * H) * N, -1) / np.maximum(np.sum((p - q) ** 2, -1) / 4, 1))
    best = best[k:-k] * step(0, .06, np.minimum(np.linspace(0, 1, m), 1 - np.linspace(0, 1, m)))[None]; y, x = np.mgrid[0:size[1], 0:size[0]]; v = map_coordinates(best, [(x + .5) / size[0] * n, (y + .5) / size[1] * (m - 1)], order=3, mode='nearest'); return np.clip((v / sharp - 1) * 4 + .5, 0, 1)
