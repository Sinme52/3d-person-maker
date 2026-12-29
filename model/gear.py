"""Gauntlets, shield and sword. Equipment sizes follow reference/knight_b1_equipment.png."""
from kit import *
from armor import WRI, star, spike

D = np.pi / 180
UPZ = np.array([0, 0, 1.])

# ------------------------------------------------------------------ hand

HD = norm([.30, 0, -.954])                    # wrist to knuckles
HF = np.array([0, -1., 0])                    # towards the index finger
HO = norm(np.cross(HD, HF)) * 1.0             # out of the back of the hand
if HO[0] < 0:
    HO = -HO


def H(a, b, c):
    """Hand space: a towards the fingertips, b towards the index side, c out of the back of the hand."""
    return WRI + HD * a + HF * b + HO * c


FINGERS = {}                                  # name -> joint positions, also used by the rig
for name, b, base, seg in (('index', 28.5, 90, (38, 24, 20)), ('middle', 9.5, 94, (42, 27, 21)), ('ring', -9.5, 91, (39, 25, 20)), ('pinky', -27.5, 85, (31, 19, 18))):
    p, ang, js = np.array([base, b, -1.0]), 0, [H(base, b, -1.0)]
    for L, bend in zip(seg, (10, 14, 14)):
        ang += bend
        p = p + np.array([np.cos(ang * D), 0, -np.sin(ang * D)]) * L
        js.append(H(*p))
    FINGERS[name] = js
FINGERS['thumb'] = [H(20, 24, -8), H(52, 47, -20), H(84, 53, -27), H(108, 51, -31)]
RAD = dict(index=(9.3, 8.1, 7.2, 6), middle=(9.5, 8.4, 7.4, 6.2), ring=(9.1, 8, 7.1, 5.9), pinky=(8.2, 7.1, 6.4, 5.3), thumb=(14, 11.5, 10, 7.5))


def hands():
    g = 'Hands'

    def f(p):
        q = p - WRI
        a, b, c = q @ HD, q @ HF, q @ HO
        half = np.interp(a, [-12, 10, 45, 95], [24, 27, 36, 38])
        th = np.interp(a, [-12, 20, 60, 95], [23, 18, 15, 11])
        k = 10.0
        dx = np.stack([np.maximum(abs(a - 40) - 52, 0) + 0, np.maximum(abs(b - 1) - (half - k), 0), np.maximum(abs(c + 1) - np.maximum(th - k, 1), 0)], -1)
        d = np.linalg.norm(dx, axis=-1) - k
        for n, js in FINGERS.items():
            r = RAD[n]
            e = np.full(d.shape, 1e3)
            for i in range(3):
                e = smin(e, capsule(p, js[i], js[i + 1], r[i], r[i + 1]), 1.5)
            d = smin(d, e, 12 if n == 'thumb' else 5)
        return d
    lo, hi = np.min([H(-22, -45, -50), H(-22, 70, 30), H(200, 0, -110), H(200, 0, 30)], 0) - 6, np.max([H(-22, 70, 30), H(200, 0, 30), H(-22, -45, 20)], 0) + 6
    implicit(g, 'glove', f, lo, hi, 2.0, 'leather', 'glove.L', mirror=True, smooth=3)
    # plate over the back of the hand
    def back(u, v):
        w = np.interp(v, [0, 20, 50, 96], [30, 32, 39, 41])
        th = np.interp(v, [0, 20, 60, 96], [28, 24, 21, 16.5])
        return WRI + HD * v[..., None] + HF * (w * np.sin(u) + 1)[..., None] + HO * (th * np.cos(u) ** .8 - 1 + 1.8 * np.exp(-abs(u) / .2))[..., None]
    B = Surf(back, (0, 40, HO))
    hem = [(-84 * D, 82), (-62 * D, 90), (-45 * D, 96), (-32 * D, 90), (-14 * D, 98), (0, 92), (14 * D, 99), (30 * D, 92), (45 * D, 97), (62 * D, 90), (84 * D, 82)]
    O = plate(g, 'hand_plate', B, -84 * D, 84 * D, 8, hem, 'ivory', 'hand.L', nu=61, nv=24, th=2, mirror=True, trim=4, trim_h=1, edges='lrt')
    # flared wrist lame
    W = B.off(lambda u, v: 4 + 5 * smoothstep(10, 30, v))
    plate(g, 'wrist_lame', W, -86 * D, 86 * D, -8, [(-86 * D, 18), (0, 33), (86 * D, 18)], 'ivory', 'hand.L', nu=41, nv=12, th=2, mirror=True, trim=6.5, edges='lrt')
    for n in ('index', 'middle', 'ring', 'pinky'):
        js, r = FINGERS[n], RAD[n]
        k = js[0] + HO * (r[0] + 3.0) - HD * 3
        star(g, f'knuckle_{n}', k, norm(HO + HD * .25), HF, -HD, 19 if n != 'pinky' else 16, 25, 'hand.L', mirror=True, lift=5, waist=.30)
        for i in range(3):
            a, b = js[i], js[i + 1]
            d = norm(b - a); L = np.linalg.norm(b - a)
            o = norm(HO - d * HO.dot(d))
            rr = lambda v, i=i: np.interp(v, [0, L], [r[i], r[i + 1]]) + 1.2

            def half(u, v, a=a, d=d, o=o, rr=rr, tip=(i == 2), L=L):
                q = rr(v) * (np.sqrt(np.clip(1 - ((v - (L - 1)) / 8).clip(0, 1) ** 2, 0, 1)) if tip else 1)
                return a + d * v[..., None] + (HF * np.sin(u)[..., None] + o * np.cos(u)[..., None]) * q[..., None]
            S = Surf(half, (0, L / 2, o))
            plate(g, f'{n}_plate{i}', S, -78 * D, 78 * D, 7 if i == 0 else 3, L - 2 if i < 2 else L + 6.5, 'ivory' if i < 2 else 'steel', f'{n}{i + 1}.L', nu=15, nv=8, th=1.5, mirror=True)
            if i:
                t = np.linspace(-80, 80, 15) * D
                ribbon(g, f'{n}_joint{i}', S.off(1.2)(t, np.full(15, .5)), S.n(t, np.full(15, .5)), 8, 1.6, 'steel', f'{n}{i + 1}.L', mirror=True)
    js, r = FINGERS['thumb'], RAD['thumb']
    d = norm(js[2] - js[1]); s = norm(np.cross(d, HO)); o = np.cross(s, d)
    c = js[1] + d * 4
    t = np.linspace(0, 2 * np.pi, 25)[:-1]
    n = np.cos(t)[:, None] * o + np.sin(t)[:, None] * s
    ribbon(g, 'thumb_ring', c + n * 11.8, n, 7, 1.6, 'steel', 'thumb2.L', closed=True, mirror=True)


# ------------------------------------------------------------------ shield (local: centre at origin, front = -Y)

R = 320.0


def dish(r):
    """Forward bulge of the face at radius r."""
    return 40 * (1 - (r / R) ** 2)


def lathe(group, name, prof, mat, bone, seg=128, sharp=30):
    """Surface of revolution about Y from (radius, forward) pairs, front facing -Y."""
    a = np.arange(seg) * 2 * np.pi / seg
    prof = np.asarray(prof, float)
    V = np.stack([np.outer(prof[:, 0], np.sin(a)), np.repeat(-prof[:, 1:2], seg, 1), np.outer(prof[:, 0], np.cos(a))], -1)
    F = orient(V.reshape(-1, 3), quads(len(prof), seg, closed_v=True), np.tile([0, -1., 0], (V.shape[0] * seg, 1)))
    add(group, name, V.reshape(-1, 3), F, mat, bone, sharp=sharp)


def polar(r, a, h=0.0):
    r, a = np.asarray(r, float), np.asarray(a, float)
    return np.stack([r * np.sin(a), -(dish(r) + h), r * np.cos(a)], -1)


def shield():
    g, b = 'Shield', 'shield'
    rr = np.linspace(60, R - 16, 24)
    lathe(g, 'face', np.stack([rr, dish(rr)], 1), 'ivory', b)
    rim = [(R - 31, 0), (R - 31, 5.5), (R - 28, 8), (R - 5, 6), (R, 2.5), (R + 1, -6), (R, -14), (R - 5, -17), (R - 28, -17), (R - 31, -14)]
    P = np.array(rim); a = np.arange(160) * 2 * np.pi / 160
    y = P[:, 1] + dish(np.full(len(P), R - 16.))
    V = np.stack([np.outer(P[:, 0], np.sin(a)), np.repeat(-y[:, None], 160, 1), np.outer(P[:, 0], np.cos(a))], -1).reshape(-1, 3)
    c = np.stack([np.sin(a) * (R - 15), 0 * a - dish(R - 16) + 5, np.cos(a) * (R - 15)], -1)
    add(g, 'rim', V, orient(V, quads(len(P), 160, closed_u=True, closed_v=True), V - np.tile(c, (len(P), 1))), 'steel', b)
    k = np.arange(28) * 2 * np.pi / 28
    q = np.stack([np.sin(k) * (R - 15), 0 * k - dish(R - 16) - 7, np.cos(k) * (R - 15)], -1)
    rivets(g, 'rim_rivets', q, np.tile([0, -1, 0], (28, 1)), 5.5, 'steel', b, seg=12)
    # boss: riveted flange and ridged cone
    h0 = dish(98)
    boss = [(100, h0 - 2), (99, h0 + 5), (96, h0 + 7), (74, h0 + 9), (72, h0 + 13), (69, h0 + 13)] + \
           [(q, h0 + 12 + 50 * (1 - (q / 68) ** 1.3)) for q in np.linspace(68, .3, 24)]
    lathe(g, 'boss', boss, 'steel', b, sharp=28)
    k = np.arange(12) * 2 * np.pi / 12
    rivets(g, 'boss_rivets', np.stack([np.sin(k) * 85, 0 * k - h0 - 8, np.cos(k) * 85], -1), np.tile([0, -1, 0], (12, 1)), 4.8, 'steel', b, seg=12)
    # fourteen raised rays
    da = np.pi / 14
    for i in range(14):
        a0 = i * 2 * da
        t = np.linspace(0, 1, 30)
        r = 94 + t * 178
        w = np.interp(t, [0, .16, 1], [.62, .88, .0]) * da * np.where(t > .16, 128 / r, 1)
        s = np.array([-1, -.92, 0, .92, 1])
        hh = np.array([-1.5, 2.2, 6.5, 2.2, -1.5])
        V = np.stack([polar(r, a0 + w * x, y * np.clip((1 - t) * 6, .35, 1)) for x, y in zip(s, hh)], 1).reshape(-1, 3)
        F = orient(V, quads(30, 5), np.tile([0, -1, 0], (len(V), 1)))
        add(g, f'ray{i}', V, F, 'red_enamel', b, sharp=14)
        for x in (-1, 1):
            p = polar(r, a0 + x * (w + .9 / r), 0)
            ribbon(g, f'ray_edge{i}{x}', p, np.tile([0, -1., 0], (30, 1)), 2.6, 2.4, 'steel', b)
        c = polar(270, a0, 1)
        star(g, f'ray_tip{i}', c, np.array([0, -1., 0]), np.array([np.cos(a0), 0, -np.sin(a0)]), np.array([np.sin(a0), 0, np.cos(a0)]), 17, 26, b, lift=3, waist=.34)
        a1 = a0 + da
        q = [polar(97, a1 - .085, -1), polar(97, a1 + .085, -1), polar(125, a1, -1), polar(97, a1 - .085, 3), polar(97, a1 + .085, 3), polar(125, a1, 1), polar(103, a1, 8)]
        F = [(3, 4, 6), (4, 5, 6), (5, 3, 6), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]
        if np.cross(q[4] - q[3], q[6] - q[3])[1] > 0:
            F = [f[::-1] for f in F]
        add(g, f'spur{i}', q, F, 'steel', b, sharp=10)
    # back: planks, forearm strap, grip
    n = 7; W = 2 * (R - 26) / n
    for i in range(n):
        x0, x1 = -(R - 26) + i * W + .9, -(R - 26) + (i + 1) * W - .9
        x = np.linspace(x0, x1, 7); z = np.linspace(-1, 1, 41)
        X = np.repeat(x[:, None], 41, 1); Z = z * np.sqrt(np.maximum((R - 26) ** 2 - x ** 2, 1))[:, None]
        edge_ = np.where((np.arange(7) == 0) | (np.arange(7) == 6), 2.0, 0)[:, None]
        Y = -dish(np.hypot(X, Z)) + 9 - edge_
        V = np.stack([X, Y, Z], -1).reshape(-1, 3)
        tone = np.array([.105, .050, .027]) * (.82 + .36 * ((i * .618) % 1)) * (1 + .16 * np.sin(X * 1.7 + np.sin(Z / 40) * 2 + i))[..., None]
        add(g, f'plank{i}', V, orient(V, quads(7, 41), np.tile([0, 1, 0], (len(V), 1))), 'wood', b, col=tone.reshape(-1, 3))
    yb = lambda x, z=0: 9 - dish(np.hypot(x, z))
    for i, (x, w, sag) in enumerate(((STRAP_X, 46, 140),)):
        t = np.linspace(-1, 1, 41)
        z = 66 * np.sin(t * np.pi / 2); y = yb(x) + sag * np.cos(t * np.pi / 2) ** .8 + 1
        p = np.stack([np.full(41, x), y, z], -1)
        nn = norm(np.stack([0 * t, np.cos(t * np.pi / 2), np.sin(t * np.pi / 2)], -1))
        ribbon(g, f'arm_loop{i}', p, nn, w, 3.5, 'leather', b, down=2.5)
        for s in (-1, 1):
            q = np.stack([np.full(8, x), np.full(8, yb(x, 78) + 1.5), s * np.linspace(60, 100, 8)], -1)
            ribbon(g, f'arm_loop_tab{i}{s}', q, np.tile([0, 1., 0], (8, 1)), w + 8, 3.5, 'leather_dark', b)
            rivets(g, f'arm_loop_rivet{i}{s}', [[x - 14, yb(x, 78) + 5, s * 88], [x + 14, yb(x, 78) + 5, s * 88]], np.tile([0, 1., 0], (2, 1)), 5, 'brass', b)
    x = GRIP_X
    z = np.linspace(-58, 58, 30)
    sweep(g, 'grip', np.stack([0 * z + x, 0 * z + GRIP_Y, z], -1), 12 + .9 * np.sin(z / 2.6), 12 + .9 * np.sin(z / 2.6), [0, 1, 0], 'leather', b, seg=20)
    for s in (-1, 1):
        p = spline([(x, yb(x, 74) - 2, s * 74), (x, GRIP_Y * .5 + yb(x) * .5, s * 72), (x, GRIP_Y - 4, s * 67), (x, GRIP_Y, s * 55)], 20)
        sweep(g, f'grip_bracket{s}', p, 7, 7, [1, 0, 0], 'steel_dark', b, seg=12)
        rivets(g, f'grip_foot{s}', [[x, yb(x, 74), s * 76]], [[0, 1, 0]], 19, 'steel_dark', b, h=6, seg=24)


GRIP_X, GRIP_Y, STRAP_X = -141.0, 84.0, 72.0


# ------------------------------------------------------------------ sword (local: grip centre at origin, blade along +Z, flat faces Y)

def sword():
    g, b = 'Sword', 'sword'
    z0 = 66.0; L = 790.0
    z = np.r_[np.linspace(0, .86, 40), np.linspace(.86, 1, 24)[1:]] * L
    w = 20.5 - 5 * z / L
    w = w * np.where(z > .86 * L, np.clip(1 - ((z - .86 * L) / (.14 * L)) ** 1.35, 0, 1), 1)
    th = 4.3 - 1.5 * z / L
    f = smoothstep(.93, .80, z / L)              # fuller fades out before the point
    th = th * np.minimum(1, .15 + w / 9)
    rows = []
    for x, y in ((-1, 0), (-.55, .80), (-.24, 1), (0, None), (.24, 1), (.55, .80), (1, 0), (.55, -.80), (.24, -1), (0, 'n'), (-.24, -1), (-.55, -.80)):
        if y is None or y == 'n':
            yy = th * (1 - .62 * f) * (1 if y is None else -1)
        else:
            yy = th * y
        rows.append(np.stack([w * x, yy, z0 + z], -1))
    V = np.stack(rows, 1); k = V.shape[1]
    c = np.repeat(np.stack([0 * z, 0 * z, z0 + z], -1), k, 0)
    V = V.reshape(-1, 3)
    add(g, 'blade', V, orient(V, quads(len(z), k, closed_v=True), V - c), 'blade', b, sharp=8)
    # crossguard: arms sweep towards the blade and end in hooked tips, long star boss in the middle
    for s in (1, -1):
        p = spline([(0, 0, 62), (s * 20, 0, 63), (s * 45, 0, 69), (s * 62, 0, 80), (s * 73, 0, 72)], 30)
        t = np.linspace(0, 1, 30)
        sweep(g, f'guard{s}', p, np.interp(t, [0, .3, .75, .9, 1], [12, 7, 6.5, 6, .8]), np.interp(t, [0, .3, .8, 1], [9, 6.5, 5, .8]), [0, 1, 0], 'bronze_steel', b, seg=8, power=.8)
    for s in (1, -1):
        star(g, f'guard_star{s}', np.array([0, s * 3.6, 74.]), np.array([0, s * 1., 0]), np.array([1., 0, 0]), np.array([0, 0, 1.]), 34, 84, b, 'bronze_steel', lift=3, waist=.26)
    z = np.linspace(-58, 56, 90)
    r = 13.6 + 1.6 * np.cos(z / 58 * 1.4) + 1.1 * np.abs(np.sin(z / 5.2)) ** .6
    sweep(g, 'grip', np.stack([0 * z, 0 * z, z], -1), r, r * .86, [0, 1, 0], 'leather', b, seg=24)
    for zc, rr in ((-60, 17), (55, 17.5)):
        sweep(g, f'collar{zc}', np.array([[0, 0, zc - 4], [0, 0, zc - 3], [0, 0, zc + 3], [0, 0, zc + 4.]]), [rr - 1.5, rr, rr, rr - 1.5], [rr * .9 - 1.5, rr * .9, rr * .9, rr * .9 - 1.5], [0, 1, 0], 'bronze_steel', b, seg=24)
    prof = [(-64, 11), (-70, 15), (-88, 25), (-93, 25), (-108, 13), (-111, 11)]
    a = np.arange(8) * np.pi / 4 + np.pi / 8
    V = np.concatenate([np.stack([np.cos(a) * q, np.sin(a) * q * .85, np.full(8, zz)], -1) for zz, q in prof] + [[[0, 0, -112.]]])
    F = [tuple(f) for f in orient(V, quads(len(prof), 8, closed_v=True), V * [1, 1, 0])]
    n = 8 * (len(prof) - 1)
    F += [(n + (i + 1) % 8, n + i, len(V) - 1) for i in range(8)]
    add(g, 'pommel', V, F, 'bronze_steel', b, sharp=5)


def build():
    hands(); shield(); sword()
