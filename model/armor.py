"""Clothing and armor, measured from reference/knight_b1_turnaround.png (1700 mm tall)."""
from kit import *

D = np.pi / 180
FRONT, BACK, LEFT = (0, -1, 0), (0, 1, 0), (1, 0, 0)


def spow(x, e):
    return np.sign(x) * abs(x) ** e


# ------------------------------------------------------------------ torso

_torso = table([  # z, half width, centre y, front y, back y
    (1452, 57, 18, -38, 78), (1440, 64, 15, -42, 82), (1425, 90, 8, -48, 88), (1405, 110, 0, -58, 92),
    (1382, 118, -5, -74, 94), (1350, 123, -8, -104, 95), (1320, 126, -10, -120, 95), (1290, 126, -12, -126, 93),
    (1260, 120, -14, -120, 90), (1230, 109, -16, -114, 84), (1200, 100, -18, -111, 78), (1165, 97, -20, -110, 74),
    (1125, 99, -20, -111, 74), (1100, 108, -18, -110, 80), (1060, 120, -12, -105, 90)])


BUST = 23


def bust_z(z):
    """The breastplate swells slowly from above and turns in more sharply below."""
    return np.where(z > 1302, gauss(z, 1302, 38), gauss(z, 1302, 27))


def torso_f(shrink=0.0, bust=1.0):
    def f(u, z):
        w, cy, yf, yb = _torso(z)
        s, c = np.sin(u), np.cos(u)
        x = (w - shrink) * spow(s, .92)
        dep = np.where(c > 0, cy - yf - shrink, yb - cy - shrink)
        y = cy - dep * spow(c, .92)
        fr = np.clip(c, 0, 1)
        y = y - bust * fr * BUST * (gauss(x, 54, 30) + gauss(x, -54, 30)) * bust_z(z)
        return np.stack([x, y, np.broadcast_to(z, x.shape)], -1)
    return f


T = Surf(torso_f(), (0, 1250, FRONT))
Tc = Surf(torso_f(7), (0, 1250, FRONT))


def torso():
    g = 'Torso'
    a = np.linspace(-np.pi, np.pi, 97)[:-1]
    V_ = Surf(lambda u, z: Tc(u, z) - np.stack([0 * u, 0 * u, 30 * np.exp(-abs(np.arctan2(np.sin(u), np.cos(u))) / .3) * smoothstep(1400, 1450, z)], -1), (0, 1250, FRONT))
    skin(g, 'cloth_torso', V_, a, np.linspace(1062, 1450, 60), 'crimson', 'torso', closed=True)
    # breastplate: crease down the middle, low pointed waist, cut-away armholes
    B = T.off(lambda u, z: 4 * np.exp(-abs(u) / .12) + 1.0)
    hi = [(-72 * D, 1272), (-64 * D, 1300), (-56 * D, 1335), (-49 * D, 1364), (-43 * D, 1382),
          (43 * D, 1382), (49 * D, 1364), (56 * D, 1335), (64 * D, 1300), (72 * D, 1272)]
    lo = [(-72 * D, 1160), (-48 * D, 1158), (0, 1126), (48 * D, 1158), (72 * D, 1160)]
    O = plate(g, 'breastplate', B, -72 * D, 72 * D, lo, hi, 'ivory', 'chest', nu=97, nv=56, th=2.5, trim=11)
    for s in (1, -1):
        p, n = on(O, [(s * 46 * D, 1356), (s * 24 * D, 1351), (s * 9 * D, 1340), (0, 1326)], 40)
        ribbon(g, f'breast_arc{s}', p, n, 4.5, 1.4, 'steel', 'chest')
        p, n = on(O, [(s * 50 * D, 1338), (s * 45 * D, 1290), (s * 34 * D, 1225), (s * 28 * D, 1160)], 50)
        ribbon(g, f'breast_seam{s}', p, n, .9, .15, 'line', 'chest')
        spike(g, f'breast_low{s}', O, s * 29 * D, 1165, 11, 28, 'chest', lift=2.6)
        rivets(g, f'breast_rivets{s}', *on(O, [(s * 64 * D, 1168), (s * 66 * D, 1262)], 2, False), 2.4, 'steel', 'chest')
    p, n = on(O, [(0, 1330), (0, 1240), (0, 1135)], 40)
    ribbon(g, 'breast_ridge', p, n, 2.2, .7, 'steel', 'chest')
    spike(g, 'breast_mid', O, 0, 1333, 18, 44, 'chest', lift=3)
    spike(g, 'breast_top', O, 0, 1371, 22, 30, 'chest', lift=4)
    spike(g, 'breast_foot', O, 0, 1143, 11, 34, 'chest', lift=4)
    # backplate
    Bk = Surf(lambda u, z: T.f(u + np.pi, z), (0, 1250, BACK)).off(1.0)
    hi = [(-74 * D, 1272), (-66 * D, 1310), (-58 * D, 1350), (-46 * D, 1408), (0, 1386),
          (46 * D, 1408), (58 * D, 1350), (66 * D, 1310), (74 * D, 1272)]
    lo = [(-74 * D, 1160), (-48 * D, 1158), (0, 1134), (48 * D, 1158), (74 * D, 1160)]
    Ob = plate(g, 'backplate', Bk, -74 * D, 74 * D, lo, hi, 'ivory', 'chest', nu=81, nv=48, trim=11)
    for s in (1, -1):
        p, n = on(Ob, [(s * 47 * D, 1376), (s * 22 * D, 1362), (0, 1345)], 30)
        ribbon(g, f'back_arc{s}', p, n, 4.5, 1.4, 'steel', 'chest')
        p, n = on(Ob, [(s * 52 * D, 1335), (s * 42 * D, 1270), (s * 28 * D, 1165)], 40)
        ribbon(g, f'back_seam{s}', p, n, .9, .15, 'line', 'chest')
    spike(g, 'back_mid', Ob, 0, 1352, 12, 36, 'chest')
    # leather side panel with two buckled straps
    side = T.off(-2)
    plate(g, 'side_leather', side, 66 * D, 116 * D, 1162, 1262, 'leather_dark', 'chest', nu=16, nv=10, th=1.5, mirror=True)
    St = T.off(3.5)
    for i, z in enumerate((1246, 1206)):
        p, n = on(St, [(57 * D, z + 5), (90 * D, z), (126 * D, z + 3)], 24)
        ribbon(g, f'side_strap{i}', p, n, 17, 2.2, 'leather', 'chest', mirror=True)
        rivets(g, f'side_strap_rivet{i}', p[[1, -2]], n[[1, -2]] , 3, 'brass', 'chest', h=4, mirror=True)
        buckle(g, f'side_buckle{i}', p[9] + n[9] * 1.4, n[9], p[10] - p[8], 14, 21, 1.5, 'brass', 'chest', mirror=True)
    p, n = on(T.off(1), [(70 * D, 1160), (90 * D, 1160), (110 * D, 1160)], 12)
    ribbon(g, 'side_band', p, n, 12, 3, 'steel', 'chest', mirror=True)
    # shoulder straps running from the medallions to the backplate
    y = np.array([[92, -78, 1366], [90, -62, 1400], [88, -32, 1428], [87, 8, 1441], [88, 48, 1436], [90, 82, 1408], [90, 96, 1372]])
    p = spline(y, 40)
    n = norm(p - [60, 8, 1330])
    ribbon(g, 'shoulder_strap', p, n, 27, 3, 'leather', 'chest', mirror=True, down=3)
    k = [8, 14, 30, 38]
    rivets(g, 'shoulder_rivets', p[k] + n[k] * 3, n[k], 2.6, 'brass', 'chest', mirror=True)
    medallion(g, np.array([92, -87, 1364.]), norm([.36, -1, .42]), 23)
    collar(g)


def spike(g, name, O, u, z, w, h, bone, mat='steel', mirror=False, lift=1.4, waist=None):
    """Four-pointed star boss lying on a surface (the recurring steel ornament)."""
    c, n = O(np.array([u]), np.array([z]))[0], O.n(np.array([u]), np.array([z]))[0]
    up = norm(np.array([0, 0, 1.]) - n * n[2]); rt = np.cross(up, n)
    star(g, name, c, n, rt, up, w, h, bone, mat, mirror, lift, waist or (.17 if mat == 'steel' else .3))


def star(g, name, c, n, rt, up, w, h, bone, mat='steel', mirror=False, lift=1.4, waist=.17):
    a = [(0, h / 2), (w * waist, h * waist), (w / 2, 0), (w * waist, -h * waist), (0, -h / 2), (-w * waist, -h * waist), (-w / 2, 0), (-w * waist, h * waist)]
    V = [c + rt * x + up * y - n * 1.5 for x, y in a] + [c + rt * x + up * y + n * .5 for x, y in a] + [c + n * (lift + 2)]
    F = [(i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i) for i in range(8)] + [(8 + i, 8 + (i + 1) % 8, 16) for i in range(8)]
    q = np.cross(V[9] - V[8], V[16] - V[8])
    if np.dot(q, n) < 0:
        F = [f[::-1] for f in F]
    add(g, name, V, F, mat, bone, mirror, sharp=10)


def medallion(g, c, n, r):
    rt = norm(np.cross([0, 0, 1], n)); up = np.cross(n, rt)
    prof = [(0, 1.5), (.62, 1.5), (.76, 1.2), (.80, 3.6), (.88, 4.6), (.97, 3.6), (1, 1), (1, -3)]
    a = np.arange(40) * 2 * np.pi / 40
    V = np.concatenate([[c + n * h + (rt * np.cos(t) + up * np.sin(t)) * r * q for t in a] for q, h in prof])
    F = orient(V, quads(len(prof), 40, closed_v=True), np.tile(n, (len(V), 1)))
    add(g, 'medallion', V, F, 'bronze', 'chest', True)
    for i in range(8):
        t = i * np.pi / 4
        d, s = rt * np.cos(t) + up * np.sin(t), -rt * np.sin(t) + up * np.cos(t)
        L = r * (.78 if i % 2 == 0 else .55)
        V = [c + n * 1.4 + s * 3, c + n * 1.4 - s * 3, c + n * 1.4 + d * L, c + n * 4]
        F = [(0, 3, 2), (3, 1, 2)]
        if np.dot(np.cross(V[3] - V[0], V[2] - V[0]), n) < 0:
            F = [f[::-1] for f in F]
        add(g, f'medallion_ray{i}', V, F, 'brass', 'chest', True, sharp=10)


def collar(g):
    def f(u, v):                                 # u = 0 at the back, v = 0..1 upward
        c, s = np.cos(u), np.sin(u)
        open_ = (1 - c) / 2                      # 0 back, 1 front
        bot, top = 1424 + 4 * open_, 1486 - 24 * open_ ** .8
        z = bot + (top - bot) * v
        rx, cy = 63 - 6 * v, 18 - 2 * v
        return np.stack([rx * s, cy + (62 - 3 * v) * c, z], -1)
    C = Surf(f, (0, .5, BACK), eps=(1e-3, 1e-2))
    plate(g, 'collar', C, -152 * D, 152 * D, 0, 1, 'crimson', 'neck_base', nu=81, nv=10, th=3, trim=8, trim_mat='cream',
          trim_h=1.0, edges='lrt')
    O = C.off(3)
    p, n = O(np.array([141 * D]), np.array([.6])), O.n(np.array([141 * D]), np.array([.6]))
    rt = norm(np.cross([0, 0, 1], n[0]))
    star(g, 'collar_stud', p[0], n[0], rt, np.cross(n[0], rt), 7, 13, 'neck_base', 'cream', True, waist=.3)
    # inner stand collar closed by a zip, then the lapel lines on the chest
    def fi(u, v):
        s, c = np.sin(u), np.cos(u)
        return np.stack([(50 - 6 * v) * s, 14 - (54 - 3 * v) * c, 1395 + 62 * v - 46 * v * np.exp(-abs(u) / .28)], -1)
    I = Surf(fi, (0, .5, FRONT), eps=(1e-3, 1e-2))
    plate(g, 'inner_collar', I, -75 * D, 75 * D, 0, 1, 'crimson', 'neck_base', nu=61, nv=12, th=2)
    p, n = on(Tc.off(1.5), [(0, 1386), (0, 1405), (0, 1424)], 14)
    ribbon(g, 'zip', p, n, 2.6, 1, 'steel', 'chest')
    L = Tc.off(1.0)
    p, n = on(L, [(29 * D, 1436), (24 * D, 1420), (33 * D, 1400), (43 * D, 1384)], 24)
    ribbon(g, 'lapel', p, n, 8, 1.4, 'cream', 'chest', mirror=True)


# ------------------------------------------------------------------ skirt and belts

_hip = table([  # z, half width, centre y, front depth, back depth
    (1145, 93, -20, 86, 88), (1120, 99, -20, 90, 94), (1100, 110, -15, 91, 98), (1075, 127, -8, 92, 101), (1050, 141, 0, 94, 104),
    (1000, 163, 5, 101, 115), (950, 181, 10, 104, 122), (900, 197, 14, 105, 129), (800, 225, 22, 100, 143), (700, 253, 28, 103, 158),
    (600, 283, 34, 106, 176), (515, 302, 38, 108, 191)])


def hip_f(u, z):
    w, cy, df, db = _hip(z)
    s, c = np.sin(u), np.cos(u)
    k = smoothstep(1090, 560, z)
    fold = 1 + k * (.022 * np.sin(9 * abs(u) + .6) + .012 * np.sin(17 * abs(u) + 2))
    return np.stack([w * s * fold, cy - np.where(c > 0, df, db) * c * fold, np.broadcast_to(z, s.shape)], -1)


K = Surf(hip_f, (0, 900, FRONT))


def skirt():
    g = 'Skirt'
    fy = table([(1150, -103), (1125, -110), (1080, -121), (900, -128), (700, -137), (530, -145)])

    def front(s, z):
        half = np.interp(z, [540, 1130], [80, 60])
        x = s * half
        k = smoothstep(1060, 560, z)
        y = fy(z)[0] + .0022 * x ** 2 + k * (3 * np.cos(s * 6 + .5) + 1.8 * np.sin(s * 11 + z / 160))
        return np.stack([x, y, np.broadcast_to(z, x.shape)], -1)
    P = Surf(front, (0, 900, FRONT))
    O = plate(g, 'front_panel', P, -1, 1, [(-1, 606), (0, 541), (1, 606)], 1150, 'crimson', 'skirt_front', nu=41, nv=60, th=2.5,
              trim=11, trim_mat='cream', trim_h=1.1, edges='lbr')
    # diamond emblem
    for s in (1, -1):
        p, n = on(O, [(0, 722), (s * .09, 676), (s * .31, 634), (0, 578)], 50, False)
        ribbon(g, f'emblem{s}', p, n, np.interp(np.linspace(0, 1, len(p)), [0, .4, .72, 1], [2, 8, 10, 6]), 1.2, 'cream', 'skirt_front')
    p, n = on(O, [(0, 706), (0, 640), (0, 552)], 40)
    ribbon(g, 'emblem_mid', p, n, np.interp(np.linspace(0, 1, 40), [0, .5, 1], [1, 6.5, 2]), 1.0, 'cream', 'skirt_front')
    for s in (1, -1):
        spike(g, f'front_stud{s}', O, s * .74, 620, 15, 21, 'skirt_front', 'cream')
    # side panels sweep back from the hip
    fr = lambda z: np.interp(z, [635, 850, 1095, 1140], [60, 51.5, 41, 38]) * D
    rear = 143 * D

    def sidef(s, z):
        a = fr(z)
        return hip_f(a + (rear - a) * s, z)
    Sd = Surf(sidef, (.4, 900, LEFT))
    O = plate(g, 'side_panel', Sd, 0, 1, [(0, 636), (.15, 618), (.4, 597), (.75, 580), (1, 602)], 1145, 'crimson', 'skirt_side.L', nu=61, nv=60,
              th=2.5, trim=11, trim_mat='cream', trim_h=1.1, edges='lbr', mirror=True)
    spike(g, 'side_stud_f', O, .075, 648, 15, 21, 'skirt_side.L', 'cream', True)
    spike(g, 'side_stud_b', O, .93, 622, 15, 21, 'skirt_side.L', 'cream', True)

    def rearf(s, z):                             # s = 0 at the centre vent, 1 at the outer edge
        gap = np.interp(z, [525, 650], [1.6, 0]) * D
        a0, a1 = np.pi - gap, np.interp(z, [590, 1080], [152, 146]) * D
        return hip_f(a0 + (a1 - a0) * s, z) + [0, 1.0, 0]
    R = Surf(rearf, (.5, 900, BACK))
    O = plate(g, 'rear_panel', R, 0, 1, [(0, 527), (1, 594)], 1145, 'crimson', 'skirt_back', nu=21, nv=60, th=2.5, trim=11, trim_mat='cream',
              trim_h=1.1, edges='br', mirror=True)
    spike(g, 'rear_stud', O, .84, 620, 15, 21, 'skirt_back', 'cream', True)
    # surcoat body under the panels, cut away diagonally over the thighs
    plate(g, 'under_skirt', K.off(-3.5), -np.pi, np.pi, [(-np.pi, 1000), (-90 * D, 880), (-62 * D, 900), (-34 * D, 1010), (0, 1030), (34 * D, 1010), (62 * D, 900), (90 * D, 880), (np.pi, 1000)],
          1128, 'crimson', 'hips', nu=121, nv=24, th=2)
    # crossed belts
    H = Surf(lambda u, z: hip_f(u, z) * [1, 1, 1] + np.stack([0 * u, np.where(np.cos(u) > 0, -23 * np.clip(np.cos(u), 0, 1), 0), 0 * u], -1), (0, 1100, FRONT))
    a = np.linspace(-np.pi, np.pi, 121)[:-1]
    for nm, slope, z0, off in (('belt_under', .25, 1090, 4.5), ('belt_over', -.28, 1087, 8.5)):
        z = z0 + slope * 120 * np.sin(a)
        for _ in range(4):
            z = z0 + slope * H(a, z)[:, 0]
        S = H.off(off)
        p, n = S(a, z), S.n(a, z)
        n = norm(n * [1, 1, .35])
        ribbon(g, nm, p, n, 27, 3.2, 'leather', 'hips', closed=True, down=2)
        k = np.arange(2, 120, 5)
        rivets(g, nm + '_rivets', p[k] + n[k] * 3.2, n[k], 2.3, 'brass', 'hips')
        if nm == 'belt_over':
            i = 59
            buckle(g, 'belt_buckle', p[i] + n[i] * 4.5, n[i], p[i + 2] - p[i - 2], 45, 41, 2.6, 'brass', 'hips')
            j = np.argmin(abs(p[:, 0] - 148) + 1e3 * (p[:, 1] > 10))
            buckle(g, 'belt_buckle2', p[j] + n[j] * 4.5, n[j], p[j + 1] - p[j - 1], 32, 36, 2.3, 'brass', 'hips')
            # strap end hanging from the hip
            q = spline([p[j + 3] + n[j + 3] * 4, p[j + 3] + [9, 6, -42], p[j + 3] + [24, 14, -92]], 16)
            ribbon(g, 'belt_tail', q, np.tile(n[j + 3], (16, 1)), np.r_[np.full(12, 22), 20, 16, 10, 3], 2.6, 'leather_dark', 'hips')


# ------------------------------------------------------------------ legs

_leg = table([  # z, centre x, half width, front y, back y
    (1070, 64, 62, -62, 70), (1010, 74, 68, -70, 80), (960, 81, 70, -73, 86), (900, 93, 68, -75, 85), (800, 117, 65, -70, 80), (700, 138, 60, -63, 76), (620, 150, 54, -50, 73),
    (560, 158, 52, -44, 71), (520, 162, 52, -38, 76), (480, 167, 57, -33, 92), (450, 171, 62, -33, 103), (400, 173, 64, -28, 110),
    (350, 180, 55, -18, 106), (300, 189, 41, -8, 93), (250, 194, 34, -4, 81), (200, 197, 32, -4, 76), (170, 198, 33, -7, 76),
    (150, 199, 35, -13, 79), (125, 201, 38, -36, 85), (95, 203, 41, -58, 92), (60, 204, 43, -60, 98), (40, 204, 43, -60, 98)])


def leg_f(shrink=0.0):
    def f(u, z):
        cx, w, yf, yb = _leg(z)
        cy, d = (yf + yb) / 2, (yb - yf) / 2
        return np.stack([cx + (w - shrink) * spow(np.sin(u), .95), cy - (d - shrink) * spow(np.cos(u), .95), np.broadcast_to(z, u.shape)], -1)
    return f


G = Surf(leg_f(), (0, 400, FRONT))


def legs():
    g = 'Legs'
    a = np.linspace(-np.pi, np.pi, 49)[:-1]

    def trousers(u, z):
        wr = smoothstep(640, 600, z) * smoothstep(470, 500, z)
        r = -3 + 2.2 * wr * np.sin(z / 5.2 + 1.5 * np.sin(2 * u)) + 1.7 * np.sin(z / 31 + 2 * u + 1.3 * np.sin(u)) * smoothstep(1000, 900, z) + 1.3 * np.sin(z / 13 + 3 * np.sin(u + .7)) * smoothstep(760, 660, z)
        return leg_f(0)(u, z) + np.stack([np.sin(u) * r, -np.cos(u) * r, 0 * u], -1)
    skin(g, 'trousers', Surf(trousers, (0, 700, FRONT)), a, np.linspace(460, 1070, 160), 'charcoal', 'leg.L', closed=True, mirror=True)
    p, n = on(Surf(trousers, (0, 700, FRONT)), [(8 * D, 1040), (8 * D, 820), (4 * D, 640)], 40)
    ribbon(g, 'trouser_seam', p, n, 1.4, .3, 'leather_dark', 'leg.L', mirror=True)
    skin(g, 'greave_lining', Surf(leg_f(3), (0, 400, FRONT)), a, np.linspace(150, 480, 50), 'leather_dark', 'shin.L', closed=True, mirror=True)
    # greave: ridged front shell, plain calf shell, dark gap between them
    ridge = G.off(lambda u, z: 1 + 8 * np.exp(-abs(u) / .3) * smoothstep(180, 260, z))
    top = [(-103 * D, 446), (-82 * D, 512), (-34 * D, 481), (0, 450), (34 * D, 481), (82 * D, 512), (103 * D, 446)]
    O = plate(g, 'greave_front', ridge, -103 * D, 103 * D, 188, top, 'ivory', 'shin.L', nu=81, nv=50, mirror=True, trim=10, edges='lrt')
    Gb = Surf(lambda u, z: leg_f()(u + np.pi, z), (0, 400, BACK)).off(lambda u, z: .5 + 2 * np.exp(-abs(u) / .06))
    plate(g, 'greave_back', Gb, -70 * D, 70 * D, 188, 452, 'ivory', 'shin.L', nu=51, nv=44, mirror=True, trim=4.5, trim_h=1, edges='lr')
    rivets(g, 'greave_rivets', *on(O, [(-88 * D, 478), (88 * D, 478)], 2, False), 4, 'steel', 'shin.L', mirror=True)
    # straps behind the knee and calf
    for i, (z, w, off, u0, u1) in enumerate(((552, 25, 5, 62, 298), (508, 22, 2, 95, 265), (470, 23, 4, 98, 262))):
        p, n = on(G.off(off), [(u0 * D, z), (180 * D, z - 4), (u1 * D, z)], 40)
        ribbon(g, f'leg_strap{i}', p, n, w, 2.6, 'leather', 'thigh.L' if i == 0 else 'shin.L', mirror=True)
        k = [6, 14, 25, 33]
        rivets(g, f'leg_strap_rivets{i}', p[k] + n[k] * 2.6, n[k], 2.4, 'brass', 'thigh.L' if i == 0 else 'shin.L', mirror=True)
    for s in (1, -1):
        p, n = on(G.off(5), [(s * 100 * D, 420), (s * 116 * D, 416)], 6)
        ribbon(g, f'calf_clip{s}', p, n, 22, 3, 'leather', 'shin.L', mirror=True)
        rivets(g, f'calf_clip_r{s}', p[[1, 4]] + n[[1, 4]] * 3, n[[1, 4]], 3.4, 'steel', 'shin.L', mirror=True)
        c, n = G.off(9)(np.array([s * 97 * D]), np.array([552.])), G.n(np.array([s * 97 * D]), np.array([552.]))
        rivets(g, f'knee_disc{s}', c, n, 21, 'leather', 'thigh.L', h=6, mirror=True, seg=24)
        rivets(g, f'knee_disc_pin{s}', c + n * 5, n, 5, 'steel', 'thigh.L', mirror=True)
    poleyn(g)
    ankle(g)


def poleyn(g):
    def bulge(u, z):
        tent = np.clip(1 - abs(z - 555) / 105, 0, 1)
        return 3 + 7 * np.clip(np.cos(u), 0, 1) + 24 * tent * np.clip(1 - abs(u) / 1.5, 0, 1) + 7 * np.exp(-abs(u) / .3)
    S = G.off(bulge)
    hi = [(-98 * D, 574), (-65 * D, 594), (-34 * D, 621), (0, 652), (34 * D, 621), (65 * D, 594), (98 * D, 574)]
    lo = [(-98 * D, 532), (-65 * D, 512), (-34 * D, 488), (0, 456), (34 * D, 488), (65 * D, 512), (98 * D, 532)]
    O = plate(g, 'poleyn', S, -98 * D, 98 * D, lo, hi, 'ivory', 'knee.L', nu=65, nv=41, mirror=True, trim=9)
    for nm, e, off in (('hi', hi, -36), ('lo', lo, 34)):
        e = dict(e)
        p, n = on(O, [(a, e[a] + off * (1 - .35 * abs(a) / (65 * D))) for a in (-65 * D, -34 * D, 0, 34 * D, 65 * D)], 50, False)
        ribbon(g, f'poleyn_{nm}', p, n, 6.5, 1.5, 'steel', 'knee.L', mirror=True)
    spike(g, 'poleyn_star_hi', O, 0, 612, 14, 26, 'knee.L', mirror=True)
    spike(g, 'poleyn_star_lo', O, 0, 494, 11, 20, 'knee.L', mirror=True)


# ------------------------------------------------------------------ boots

FOOT_A = np.array([204, 40, 0.])                       # ground point under the ankle
FOOT_D = norm([.165, -1, 0])                           # toes turned slightly out
FOOT_S = np.array([-FOOT_D[1], FOOT_D[0], 0])
_foot = table([  # forward distance, top height, half width
    (-62, 95, 26), (-50, 110, 37), (-20, 125, 41), (30, 128, 42), (60, 122, 43), (85, 112, 46), (110, 92, 47), (135, 74, 50), (165, 62, 51), (190, 55, 46), (205, 48, 38), (213, 41, 29), (218, 32, 17), (221, 20.5, 2)])


def sole_z(l):
    return 30 * smoothstep(95, 25, l)


def foot_f(g_=0.0):
    def f(p, l):
        h, w = _foot(l)
        zb = sole_z(l) + 20
        x = (w + g_) * spow(np.sin(p), .75)
        z = zb + (h + g_ - zb) * np.clip(np.cos(p), 0, 1) ** .72
        return FOOT_A + FOOT_D * l[..., None] + FOOT_S * x[..., None] + np.array([0, 0, 1.]) * z[..., None]
    return f


Fo = Surf(foot_f(), (0, 120, (0, -.3, 1)))


def ankle(g):
    a = np.linspace(-np.pi, np.pi, 41)[:-1]
    skin(g, 'boot_shaft', Surf(leg_f(1), (0, 120, FRONT)), a, np.linspace(45, 205, 30), 'leather', 'foot.L', closed=True, mirror=True)
    skin(g, 'boot_foot', Surf(foot_f(-1), (0, 120, (0, -.3, 1))), np.linspace(-90, 90, 33) * D, np.linspace(-35, 221, 60), 'leather', 'foot.L', mirror=True)
    # ankle lames, chevron pointing up the shin, flaring at the lower rim
    for i, (c, s, e, hi, base) in enumerate(((184, 150, 166, 206, 3), (131, 98, 112, 186, 4))):
        S = G.off(lambda u, z, c=c, b=base: b + 9 * smoothstep(c + 22, c - 30, z))
        lo = [(-104 * D, e), (-74 * D, s), (0, c), (74 * D, s), (104 * D, e)]
        plate(g, f'ankle_lame{i}', S, -104 * D, 104 * D, lo, [(-104 * D, e + 22), (0, hi), (104 * D, e + 22)], 'ivory', 'shin.L' if i == 0 else 'foot.L',
              nu=61, nv=14, mirror=True, trim=9, edges='lbr')
        for s_ in (1, -1):
            rivets(g, f'ankle_rivet{i}{s_}', *on(S.off(3), [(s_ * 82 * D, s + 20), (s_ * 83 * D, s + 20)], 2, False), 3, 'steel', 'shin.L' if i == 0 else 'foot.L', mirror=True)
    p, n = on(G.off(5), [(98 * D, 186), (180 * D, 188), (262 * D, 186)], 30)
    ribbon(g, 'ankle_strap', p, n, 22, 3, 'leather', 'shin.L', mirror=True)
    # boot leather: quarter seams and rivets
    for s_ in (1, -1):
        p, n = on(G.off(1), [(s_ * 60 * D, 60), (s_ * 78 * D, 100), (s_ * 118 * D, 140), (s_ * 122 * D, 160)], 24)
        ribbon(g, f'boot_quarter{s_}', p, n, 9, 1.4, 'leather', 'foot.L', mirror=True)
        rivets(g, f'boot_rivets{s_}', p[[5, 11, 17]] + n[[5, 11, 17]] * 1.4, n[[5, 11, 17]], 2.2, 'brass', 'foot.L', mirror=True)
    # sabaton: instep plate, vamp plate, steel toe cap
    e = lambda c, s: [(-88 * D, s), (-40 * D, (c + s) / 2 - 1), (0, c), (40 * D, (c + s) / 2 - 1), (88 * D, s)]
    plate(g, 'sabaton_instep', Fo.off(4.5), -80 * D, 80 * D, [(-80 * D, 76), (0, 44), (80 * D, 76)], [(-80 * D, 128), (-32 * D, 126), (0, 137), (32 * D, 126), (80 * D, 128)],
          'ivory', 'foot.L', nu=51, nv=20, mirror=True, trim=6, trim_h=1.4)
    plate(g, 'sabaton_vamp', Fo.off(2.5), -88 * D, 88 * D, [(-88 * D, 96), (0, 124), (88 * D, 96)], [(-88 * D, 178), (0, 186), (88 * D, 178)],
          'ivory', 'foot.L', nu=51, nv=20, mirror=True, trim=5, trim_h=1.2, edges='lbr')
    scallop = lambda l, d: [(-89 * D, l - 14), (-66 * D, l + d * .4), (-44 * D, l + d), (-20 * D, l + d * .7), (0, l - d), (20 * D, l + d * .7), (44 * D, l + d), (66 * D, l + d * .4), (89 * D, l - 14)]
    plate(g, 'toe_cap', Fo.off(4), -89 * D, 89 * D, scallop(166, 9), 221, 'ivory', 'foot.L', nu=61, nv=30, mirror=True, trim=5, trim_h=1.3, edges='b')
    petal = [(a_ * D, l_) for a_, l_ in ((-89, 172), (-66, 197), (-40, 204), (-16, 200), (0, 188), (16, 200), (40, 204), (66, 197), (89, 172))]
    plate(g, 'toe_rim', Fo.off(5.7), -89 * D, 89 * D, petal, 221, 'steel', 'foot.L', nu=61, nv=20, th=1.5, mirror=True, smooth=True)
    for s_ in (1, -1):                           # two petals with a steel edge, meeting in a ridge
        p, n = on(Fo.off(6.5), [(s_ * 86 * D, 175), (s_ * 66 * D, 197), (s_ * 40 * D, 204), (s_ * 16 * D, 200), (0, 188)], 30)
        ribbon(g, f'toe_petal{s_}', p, n, 4.5, 1.2, 'steel', 'foot.L', mirror=True)
    p, n = on(Fo.off(6.5), [(0, 158), (0, 180), (0, 200), (0, 217)], 24)
    ribbon(g, 'toe_ridge', p, n, 3.4, 1.4, 'steel', 'foot.L', mirror=True)
    p, n = on(Fo.off(4.5), [(0, 52), (0, 90), (0, 118)], 20)
    ribbon(g, 'instep_ridge', p, n, 2.4, 2.8, 'ivory', 'foot.L', mirror=True)
    # heel counter
    Hc = Surf(lambda u, z: leg_f()(u + np.pi, z), (0, 100, BACK)).off(3)
    plate(g, 'heel_counter', Hc, -58 * D, 58 * D, 56, [(-58 * D, 66), (-34 * D, 112), (0, 142), (34 * D, 112), (58 * D, 66)], 'ivory', 'foot.L', nu=41, nv=16, mirror=True, trim=5, trim_h=1.2, edges='lrt')
    # welted sole and stacked heel
    slab(g, 'sole', -60, 221, 4, 20, lambda l: sole_z(l), 'leather_sole')
    slab(g, 'heel_block', -61, -4, 3.5, 0, lambda l: 0 * l + 2, 'leather_sole', top=lambda l: 0 * l + 13)
    slab(g, 'heel_steel', -61, -4.5, 3, 0, lambda l: 0 * l + 12.5, 'steel', top=lambda l: 0 * l + 32)


def slab(g, name, l0, l1, grow, thick, bot, mat, top=None):
    l = l0 + (l1 - l0) * (1 - np.cos(np.linspace(0, np.pi, 60))) / 2
    w = _foot(np.clip(l, -62, 218))[1] + grow
    r = np.sqrt(np.clip(1 - ((l - (l1 - 24)) / 24).clip(0, 1) ** 2, 0, 1))
    q = 1 - .55 * ((l0 + 16 - l) / 16).clip(0, 1) ** 2
    w = np.maximum(w * np.minimum(np.maximum(r, .12), q), 3) if name == 'sole' else w * q
    b, t = bot(l), (bot(l) + thick if top is None else top(l))
    rows = []
    for sx, zz, ins in ((-1, b, 1.5), (-1, b + 1.5, 0), (-1, t - 1.5, 0), (-1, t, 1.5), (1, t, 1.5), (1, t - 1.5, 0), (1, b + 1.5, 0), (1, b, 1.5)):
        rows.append(FOOT_A + FOOT_D * l[:, None] + FOOT_S * (sx * (w - ins))[:, None] + np.array([0, 0, 1.]) * zz[:, None])
    R = np.stack(rows, 1)
    V = R.reshape(-1, 3)
    c = np.repeat(R.mean(1), 8, 0)
    F = [tuple(f) for f in orient(V, quads(60, 8, closed_v=True), V - c)]
    n = len(V)
    e0, e1 = tuple(range(8)), tuple(range(n - 8, n))
    if np.dot(np.cross(V[2] - V[0], V[4] - V[0]), FOOT_D) > 0:
        e0, e1 = e0[::-1], e1
    else:
        e1 = e1[::-1]
    add(g, name, V, F + [e0, e1], mat, 'foot.L', True)


# ------------------------------------------------------------------ arms

SHO, ELB, WRI = np.array([160, 40, 1392.]), np.array([245, 45, 1130.]), np.array([343, 28, 950.])


class Limb:
    """Tube along a straight bone. u = 0 faces away from the body, u = 90 deg faces the front. v is mm from the start."""

    def __init__(self, a, b, tab, out=(1, 0, 0)):
        self.a, self.d = a, norm(b - a)
        self.L = np.linalg.norm(b - a)
        self.o = norm(np.array(out, float) - self.d * np.dot(out, self.d))
        self.f_ = np.cross(self.o, self.d)
        if self.f_[1] > 0:
            self.f_ = -self.f_
        self.tab = table(tab)

    def surf(self, add_=None):
        def f(u, v):
            ro, rf, so = self.tab(v)
            e = 0 if add_ is None else add_(u, v)
            return self.a + self.d * v[..., None] + self.o * ((ro + e) * np.cos(u) + so)[..., None] + self.f_ * ((rf + e) * np.sin(u))[..., None]
        return Surf(f, (0, self.L / 2, self.o))


UP = Limb(SHO, ELB, [(-30, 20, 22, -8), (0, 40, 44, -4), (60, 48, 49, -8), (130, 45, 46, -10), (200, 45, 46, -9), (250, 45, 47, -5), (290, 42, 44, -2)])
FA = Limb(ELB, WRI, [(-20, 45, 47, 0), (0, 46, 48, 0), (40, 46, 48, -1), (90, 42, 44, -1), (140, 34, 37, 0), (180, 28, 31, 0), (206, 26, 30, 0), (230, 26, 30, 0)])


def pauldron(g):
    def shell(p0, pe, ry, cy=45, curl=0):
        """Lames: arcs over the shoulder. u = -90..90 deg front to back, v = 0 inner/top edge, 1 lower edge."""
        n = len(p0); t = np.linspace(0, 1, n)
        A, B = PchipInterpolator(t, np.array(p0, float)), PchipInterpolator(np.linspace(0, 1, len(pe)), np.array(pe, float))
        R = PchipInterpolator(np.linspace(0, 1, len(ry)), np.array(ry, float))

        def f(u, v):
            v = np.clip(v, 0, 1)
            k = (1 - np.cos(u))[..., None]
            xz = A(v) * (1 - k) + B(v) * k
            return np.stack([xz[..., 0], cy + R(v) * np.sin(u), xz[..., 1]], -1)
        return Surf(f, (0, .5, (.6, 0, .8)), eps=(1e-3, 5e-3))
    q = 90 * D
    main = shell([(141, 1441), (160, 1436), (184, 1424), (208, 1400), (224, 1373), (233, 1345)], [(119, 1376), (131, 1357), (148, 1344), (170, 1338)], [70, 80, 83, 80, 68])
    O = plate(g, 'pauldron', main, -q, q, 0, 1, 'ivory', 'pauldron.L', nu=61, nv=36, th=3, mirror=True, trim=9)
    # raised neck guard along the inner edge
    guard = shell([(134, 1457), (139, 1446), (144, 1436)], [(114, 1382), (117, 1377), (121, 1370)], [80, 78, 73])
    plate(g, 'neck_guard', guard, -q, q, 0, 1, 'steel', 'pauldron.L', nu=61, nv=8, th=2.5, mirror=True, trim=5, trim_h=1.5, edges='b')
    p, n = on(O, [(-84 * D, .24), (-45 * D, .17), (0, .16), (45 * D, .17), (84 * D, .24)], 50)
    ribbon(g, 'pauldron_line', p, n, 4, 1.2, 'steel', 'pauldron.L', mirror=True)
    lames = (([(212, 1360), (230, 1335), (242, 1302)], [(166, 1342), (175, 1326), (186, 1308)], [58, 64, 66], 'lame.L'),
             ([(224, 1311), (237, 1288), (244, 1264)], [(192, 1313), (195, 1292), (202, 1270)], [51, 56, 55], 'upper_arm.L'),
             ([(236, 1272), (242, 1256), (247, 1240)], [(198, 1276), (203, 1258), (209, 1241)], [54, 53, 50], 'upper_arm.L'))
    for i, (p0, pe, ry, b) in enumerate(lames):
        S = shell(p0, pe, ry, 45)
        plate(g, f'lame{i}', S, -q, q, 0, 1, 'ivory', b, nu=49, nv=12, th=2.5, mirror=True, trim=9 if i < 1 else 7.5, edges='lrt')
    c, n = O(np.array([0.]), np.array([.93])), O.n(np.array([0.]), np.array([.93]))
    star(g, 'pauldron_star', c[0], n[0], np.array([0, 1., 0]), norm(np.cross(n[0], [0, 1., 0])), 16, 24, 'pauldron.L', mirror=True, waist=.28)
    for s in (1, -1):
        c, n = O(np.array([s * 82 * D]), np.array([.36])), O.n(np.array([s * 82 * D]), np.array([.36]))
        star(g, f'pauldron_side{s}', c[0], n[0], norm(np.cross([0, 0, 1], n[0])), np.array([0, 0, 1.]), 15, 24, 'pauldron.L', mirror=True, waist=.28)


SEAM = 128      # mm down the upper arm where the one-piece shoulder meets the sleeve, hidden by arm_strap


def d_torso(p, shrink):
    """Approximate signed distance to the cloth torso."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    w, cy, yf, yb = _torso(z)
    y = y + BUST * np.clip((cy - y) / (cy - yf), 0, 1) * gauss(x, 54, 30) * bust_z(z) - cy
    s = shrink
    q = (abs(x / (w - s)) ** 2.174 + abs(y / np.where(y < 0, cy - yf - s, yb - cy - s)) ** 2.174) ** .46
    return np.hypot(x, y) * (1 - 1 / np.maximum(q, 1e-3))


def d_arm(p):
    """Approximate signed distance to the sleeve tube, rounded off over the shoulder joint."""
    r = p - SHO
    v = r @ UP.d
    ro, rf, so = UP.tab(np.maximum(v, 0))
    a = np.stack([(r @ UP.o - so) / ro, (r @ UP.f_) / rf, np.minimum(v, 0) / 40], -1)
    q = np.linalg.norm(a, axis=-1)
    return (q - 1) * (ro + rf) / 2


def shoulder(g):
    """Tunic cloth running from the chest over the shoulder and under the armpit into the sleeve, in one piece."""
    def f(p):
        x, z = p[..., 0], p[..., 2]
        # lies just over cloth_torso at the side and sinks into it towards the chest, so no edge shows
        t = d_torso(p, 6.2 + 7 * smoothstep(92, 70, x) + 7 * smoothstep(1215, 1180, z))
        t = np.maximum(t, z - 1432)
        t = smin(t, capsule(p, (76, 16, 1396), (160, 38, 1394), 30, 28), 14)
        d = smin(t, d_arm(p), 34)
        v = (p - SHO) @ UP.d
        return np.maximum(np.maximum(d, 60 - x), np.where(x > 135, v - SEAM - 5, -99))
    implicit(g, 'shoulder', f, (55, -120, 1165), (262, 135, 1450), 3.5, 'crimson', 'shoulder.L', mirror=True, smooth=3)
    # leather tab that hangs the pauldron from the shoulder strap
    p = spline(np.array([[78, 12, 1441], [95, 16, 1436], [110, 21, 1430.5], [128, 27, 1428], [150, 34, 1427.5]]), 26)
    n = norm(np.cross(np.gradient(p, axis=0), [0, -1., 0])); n = n * np.sign(n[:, 2:])
    ribbon(g, 'pauldron_tab', p, n, 30, 3, 'leather', 'pauldron_tab.L', mirror=True, down=3)
    k = [9, 14]
    rivets(g, 'pauldron_tab_rivets', p[k] + n[k] * 3, n[k], 2.6, 'brass', 'pauldron_tab.L', mirror=True)


def arms():
    g = 'Arms'
    a = np.linspace(-np.pi, np.pi, 57)[:-1]

    def wr(u, v):
        # a few slanting folds, gathered towards the crook of the elbow: broad rolls with narrow creases, no rings
        k = smoothstep(150, 215, v)
        a = v / 4.4 + 3.2 * np.sin(u + .5) + 1.1 * np.sin(2 * u + 1.1); b = v / 5.6 - 2.6 * np.sin(u - .9) + .9 * np.sin(3 * u)
        roll = lambda q: 1 - 2 * (1 - abs(np.sin(q / 2))) ** 1.6
        depth = .55 + .45 * np.cos(u - 2.2)
        return 2.4 * np.sin(v / 24 + 1.8 * np.sin(u - .6)) * (1 - k) * smoothstep(SEAM + 4, SEAM + 45, v) + k * (.62 + .38 * np.sin(v / 15 + 2 * u + 1)) * (2.3 * depth * roll(a) + 2.2 * (1.05 - depth) * roll(b)) + 2 * k
    skin(g, 'sleeve', UP.surf(wr), a, np.linspace(SEAM - 6, 285, 96), 'crimson', 'arm.L', closed=True, cap=True, mirror=True)
    S, t = UP.surf(lambda u, v: 1.5 + 0 * u), np.linspace(-180, 180, 73)[:-1] * D
    p, n = S(t, np.full(72, float(SEAM))), S.n(t, np.full(72, float(SEAM)))
    ribbon(g, 'arm_strap', p, n, 21, 3, 'leather', 'upper_arm.L', closed=True, mirror=True)
    rivets(g, 'arm_strap_rivets', p[[14, 22, 50, 58]] + n[[14, 22, 50, 58]] * 3, n[[14, 22, 50, 58]], 2.4, 'brass', 'upper_arm.L', mirror=True)
    shoulder(g)
    pauldron(g)
    F = FA.surf()
    skin(g, 'forearm_lining', FA.surf(lambda u, v: -3 + 0 * u), a, np.linspace(-14, 212, 40), 'leather_dark', 'forearm.L', closed=True, cap=True, mirror=True)
    for nm, v, w, off, m in (('elbow_cuff', 1, 25, 3.2, 'leather_dark'), ('elbow_strap', 24, 22, 3.6, 'leather'), ('wrist_strap', 176, 17, 1.5, 'leather'), ('wrist_band', 196, 9, 2.5, 'steel_dark')):
        t = np.linspace(-180, 180, 41)[:-1] * D
        S = FA.surf(lambda u, vv, o=off: o + 0 * u)
        p, n = S(t, np.full(40, float(v))), S.n(t, np.full(40, float(v)))
        ribbon(g, nm, p, n, w, 2.6, m, 'forearm.L', closed=True, mirror=True)
        if m == 'leather':
            rivets(g, nm + '_rivets', p[[7, 13, 27, 33]] + n[[7, 13, 27, 33]] * 2.6, n[[7, 13, 27, 33]], 2.4, 'brass', 'forearm.L', mirror=True)
    # vambrace: outer shell with a soft ridge, inner shell, dark gap
    So = F.off(lambda u, v: 3 + 2.5 * np.exp(-abs(u) / .18) + 7 * smoothstep(172, 200, v))
    O = plate(g, 'vambrace', So, -84 * D, 84 * D, 26, [(-84 * D, 186), (-60 * D, 194), (0, 200), (60 * D, 194), (84 * D, 186)], 'ivory', 'forearm.L', nu=49, nv=40, mirror=True, trim=6, edges='lrt')
    Si = Surf(lambda u, v: F.f(u + np.pi, v), (0, 80, -FA.o)).off(2)
    plate(g, 'vambrace_inner', Si, -82 * D, 82 * D, 34, 168, 'ivory', 'forearm.L', nu=41, nv=30, mirror=True, trim=5, trim_h=1, edges='b')
    rivets(g, 'vambrace_rivets', *on(O, [(76 * D, 40), (76 * D, 172)], 2, False), 3.6, 'steel', 'forearm.L', mirror=True)
    rivets(g, 'vambrace_rivets_b', *on(O, [(-76 * D, 40), (-76 * D, 172)], 2, False), 3.6, 'steel', 'forearm.L', mirror=True)
    # couter: faceted diamond over the elbow
    def bulge(u, v):
        tent = np.clip(1 - abs(v - 2) / 52, 0, 1)
        return 7 + 17 * tent * np.clip(1 - abs(u) / 1.5, 0, 1) + 5 * np.exp(-abs(u) / .3)
    Sc = Surf(FA.surf().f, (0, 20, FA.o)).off(bulge)
    O = plate(g, 'couter', Sc, -86 * D, 86 * D, [(-86 * D, 2), (0, -46), (86 * D, 2)], [(-86 * D, 14), (0, 47), (86 * D, 14)], 'ivory', 'elbow.L', nu=49, nv=31, mirror=True, trim=7)
    rivets(g, 'couter_rivets', *on(O, [(-74 * D, 6), (74 * D, 6)], 2, False), 4, 'steel', 'elbow.L', mirror=True)


def build():
    torso(); skirt(); legs(); arms()
