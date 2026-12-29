"""Hair styles of the shared head, built from the strands of head.lock. Points are in the head's own space, before head.lengthen."""
from kit import *
import kit, head

X, D = 'xyz', np.pi / 180
HALF = [0, 25, 45, 60, 73, 84, 97, 112, 122, 130, 140, 180], [1650, 1645, 1633, 1615, 1602, 1599, 1601, 1602, 1585, 1540, 1506, 1498]              # hairline: angle from the front, height


def scalp(cast):
    """Point off mm above the scalp at angle th (0 front, 90 her left) and height z; ears are ignored."""
    def ray(a, z):
        u = np.array([np.sin(a * head.D), -np.cos(a * head.D), 0]); c = np.array([0, 8, z])
        h = cast.hit(c + u * 400, -u)
        return np.hypot(*(h - c)[:2]) if np.isfinite(h[0]) else np.nan

    def S(a, z, off=0.0):
        r = ray(a, z); b = abs((a + 180) % 360 - 180)
        if 70 < b < 140 and z < 1614:
            r = min(r, ray(a, 1614) - .12 * (1614 - z))
        r = 10 if np.isnan(r) else r
        return (X, (r + off) * np.sin(a * head.D), 8 - (r + off) * np.cos(a * head.D), z + (off * .5 if z > 1670 else 0))
    return S


def short(cast):
    S = scalp(cast); rng = np.random.default_rng(11); j = lambda a: rng.uniform(-a, a); lock = head.lock
    crown = (X, 3, 24, 1698)
    end = lambda a: np.interp(abs(180 - a), [0, 35, 62, 78, 95, 112, 125], [1532, 1540, 1566, 1600, 1603, 1592, 1600])
    for i, a in enumerate(np.arange(58, 303, 11.7)):                      # close layer over the sides and the nape
        lock(f's_under{i}', [crown, S(a, 1684, 6), S(a, 1655, 8), S(a, 1625, 8), S(a, (1625 + end(a)) / 2, 7), S(a + j(2), end(a), 3)], 27, 4.5, .84 + j(.04), tip=.80, ridges=5)
    for i, a in enumerate(np.arange(64, 300, 13.8)):                      # upper layer, tips lifted a little
        z = max(end(a) + 34, 1606) + j(6)
        lock(f's_over{i}', [crown, S(a, 1688, 11), S(a - 3, 1664, 15), S(a - 4 + j(3), 1636, 15), S(a - 5 + j(4), z, 11 + j(2))], 31, 6.5, 1 + j(.06), tip=.62, ridges=4 + i % 2)
    for i, a in enumerate((64, 48, 33, 18, 3, -12, -27, -42, -56, -68)):  # top brushed forward and across to her right
        z = 1606 + 5 * (i % 3) + j(3)
        lock(f's_top{i}', [crown, S(a * .75, 1691, 13), S(a * .9, 1674, 19), S(a - 3, 1650, 20), S(a - 9, 1628, 16), S(a - 17 + j(3), z, 9)], 30, 7, 1.02 + j(.05), tip=.60, ridges=4 + i % 2)
    for i, a in enumerate((40, 10, -20, -46)):
        lock(f's_crest{i}', [(X, 3, 10, 1699), S(a * .7, 1692, 19), S(a * .8 - 6, 1676, 26), S(a - 14, 1655, 25), S(a - 24, 1634, 18)], 24, 6.5, 1.08, tip=.55)
    for s in (1, -1):
        lock(f's_side{s}', [S(s * 72, 1618, 5), S(s * 80, 1600, 3.5), S(s * 86, 1582, 2), S(s * 88, 1566, 1)], 15, 2.6, .9, tip=.5)


def middle(k):
    return (X, *spline([(6, -86, 1652), (6, -68, 1672), (5, -42, 1689), (4, -14, 1697), (2, 18, 1700)], 101)[int(k * 100)])


def long(cast):
    S = scalp(cast); hv = lambda *q: q; lock = head.lock; rng = np.random.default_rng(5); j = lambda a: rng.uniform(-a, a)

    def fall(a, z, off=0.0):                                             # below the nape the back hair closes in and lies on the back
        p = head.hv(a, max(z, 1530), off); t = smoothstep(1530, 1430, z)
        return (X, p[0] * (1 - .24 * t), p[1] * (1 - t) + max(p[1] * .93, 92 + .2 * abs(off)) * t, z)
    for i, a in enumerate(np.arange(112, 252, 11.5)):
        lock(f'l_under{i}', [middle(1), hv(a, 1684, -8), hv(a, 1645, -9), hv(a, 1580, -10), fall(a, 1520, -10), fall(a, 1450, -8), fall(a + j(3), 1376 + j(6), -8)], 38, 5, .72, tip=.86, n=44)
    for i, a in enumerate(np.arange(104, 262, 11.2)):
        o = 1.6 * (i % 2)
        lock(f'l_back{i}', [middle(1), hv(a, 1690, -1), hv(a, 1652, -1 + o), hv(a, 1595, -2 + o), fall(a + j(2), 1525, -2 + o), fall(a + j(2), 1450, o), fall(a + j(5), 1366 + j(12), 1)], 34 + j(4), 6.5, 1 + j(.07), tip=.78, ridges=4 + i % 2, n=46)
    for s in (1, -1):
        for i, (k, a) in enumerate(((.92, 92), (.78, 80), (.62, 69))):    # sides, passing in front of or behind the shoulder
            low = [(X, s * 97, 34, 1505), (X, s * 90, 76, 1452), (X, s * 84, 98, 1388 + j(8))] if i == 0 else [(X, s * (100 - 7 * i), 6 - 28 * i, 1500), (X, s * (92 - 9 * i), -36 - 17 * i, 1438), (X, s * (80 - 8 * i), -72 - 5 * i, 1376 + j(8))]
            lock(f'l_side_u{s}{i}', [middle(k), hv(s * (a - 24), 1684, -8), hv(s * (a - 10), 1645, -8), hv(s * a, 1590, -8), hv(s * a, 1545, -9)] + [(X, p[1] * .95, p[2] + 4, p[3] + 8) for p in low], 34, 5, .75, tip=.84, n=44)
            lock(f'l_side{s}{i}', [middle(k), hv(s * (a - 26), 1688, 0), hv(s * (a - 11), 1650, 0), hv(s * a, 1595, -1), hv(s * (a + 1), 1545, -2)] + low, 32, 6.5, 1 + j(.06), tip=.76, ridges=5, n=46)
        for i, (k, d) in enumerate(((.12, 0), (.30, 9), (.48, 19))):           # close layer behind the fringe
            lock(f'l_fringe_u{s}{i}', [middle(k), S(s * (16 + d), 1668, 6), S(s * (32 + d), 1646, 7), S(s * (48 + d), 1616, 8), S(s * (58 + d), 1586, 9), (X, s * (76 + i * 4), -54 + 12 * i, 1540), (X, s * (78 + i * 4), -50 + 12 * i, 1500)], 30, 5, .78, tip=.8)
        for i, (k, z) in enumerate(((.42, 1470), (.24, 1520), (.08, 1566))):    # curtain fringe
            x = 74 - 5 * i
            lock(f'l_fringe{s}{i}', [middle(k), (X, s * (22 + 3 * i), -83 - 6 * i, 1670 - 6 * i), (X, s * (48 - 3 * i), -87 - 3 * i, 1638 - 5 * i), (X, s * (x - 6), -78 - 2 * i, 1602), (X, s * (x + 5), -66, (1602 + z) / 2), (X, s * (x + 4 - 5 * (i == 0)), -62, z)], 27 - 3 * i, 6.5, 1.03 + j(.04), tip=.6, ridges=4)


def line(a):
    """Height of the hairline at angle a."""
    return np.interp(abs((a + 180) % 360 - 180), *HALF)


def gather(cast, S, j):
    """All hair combed back and up to one tie behind the crown."""
    lock = head.lock
    for s in (1, -1):
        for i, a in enumerate(np.arange(58, 178, 9.5)):                   # sides and nape combed back and up to the tie
            z = line(a); q = [S(s * (a + (180 - a) * f), z + (1652 - z) * f ** .9, 5 + 3 * np.sin(np.pi * f)) for f in (0, .22, .48, .76)]
            q[0] = S(s * a, z + 1, 1.5)
            lock(f't_side{s}{i}', q + [(X, s * 5, 112, 1654)], 24, 4.5, .93 + j(.07), tip=.92, root=.8, ridges=5)
    def top(x, y, off):
        return (X, x, y, cast.hit((x, y, 1800), (0, 0, -1))[2] + off)
    for i, a in enumerate(np.arange(-60, 61, 10)):                        # top combed straight back
        x = S(a, line(a) + 2, 2)[1:]
        lock(f't_top{i}', [(X, *x), S(a, line(a) + 14, 8), top(x[0] * .92, x[1] * .62, 10), top(x[0] * .84, 0, 11), top(x[0] * .70, 48, 10), top(x[0] * .42, 86, 8), (X, x[0] * .08, 113, 1657)], 25, 5.5, 1 + j(.06), tip=.92, root=.8, ridges=5, n=40)


def band(name, at, r, n, tube=4.5):
    """Hair tie round a bundle at `at` that runs along n."""
    u = norm(np.cross(n, [0, 0, 1.]) if abs(norm(n)[2]) < .9 else np.array([1., 0, 0])); v = np.cross(norm(n), u)
    q = np.array([u * np.cos(t) + v * np.sin(t) for t in np.linspace(0, 2 * np.pi, 33)[:-1]])
    sweep('Hair', name, np.asarray(at, float) + r * q, tube, tube * .78, q, 'hair', 'head', closed=True); p = kit.PARTS[-1]; p['col'] = np.tile(head.HAIR * .3, (len(p['V']), 1))


def tail(cast):
    S = scalp(cast); lock = head.lock; rng = np.random.default_rng(9); j = lambda a: rng.uniform(-a, a)
    gather(cast, S, j)
    for i, a in enumerate(np.arange(0, 360, 40)):                         # the tail
        c, s = np.cos(a * head.D), np.sin(a * head.D); w = 1 + .1 * (i % 3)
        lock(f't_tail{i}', [(X, 4 * c, 114, 1652 + 4 * s), (X, 10 * c, 138, 1660 + 6 * s), (X, 21 * c * w, 158 + 9 * s, 1634 + 4 * s), (X, 27 * c * w, 160 + 13 * s, 1575), (X, 25 * c * w, 150 + 12 * s, 1505), (X, 15 * c + j(4), 142 + 7 * s, 1430 + j(14))], 27, 7, 1 + .06 * s + j(.05), tip=.66, ridges=4, n=40)
    band('t_band', (0, 122, 1655), 13, (0, 1, 0))
    wisps(S, lock, j)


def wisps(S, lock, j):
    """Loose strands at the temples and a light fringe."""
    for s in (1, -1):
        lock(f't_strand{s}', [S(s * 47, 1634, 4), (X, s * 70, -74, 1604), (X, s * 80, -56, 1562), (X, s * 79, -52, 1522), (X, s * 71, -56, 1490)], 13, 4, 1.02, tip=.55)
    for i, (a, b, z) in enumerate(((16, 30, 1592), (4, 8, 1597), (-9, -14, 1590), (-24, -36, 1596))):    # light fringe
        lock(f't_fringe{i}', [S(a, 1656, 3), S(a + (b - a) * .3, 1645, 11), S(a + (b - a) * .6, 1624, 11), S(b, z + 6, 7)], 18, 4.5, 1.02 + j(.04), tip=.5)


# ------------------------------------------------------------------ helpers of the styles below

def comber(cast, S):
    """comb(p, q, off): points over the scalp along the great circle from p to q, off mm above it (more in the middle)."""
    c = np.array([0, 8, 1600.])

    def comb(p, q, off=5, n=5, end=None):
        a, b = norm(np.array(p[1:]) - c), norm(np.array(q[1:]) - c); w = np.arccos(np.clip(a @ b, -1, 1)); out = []
        for f in np.linspace(0, 1, n):
            u = (np.sin((1 - f) * w) * a + np.sin(f * w) * b) / max(np.sin(w), 1e-6)
            h = cast.hit(c + u * 400, -u); o = 1.5 + (off - 1.5) * np.interp(f, [0, .25, 1], [0, 1, 1 if end is None else end / off])
            if h[2] < 1614 and abs(h[0]) > 60 and h[1] > -4:              # over the ear, keep to the skull
                out.append(S(np.degrees(np.arctan2(h[0], 8 - h[1])), h[2], o))
            else:
                out.append((X, *(h + u * o)))
        return out
    return comb


def above(cast):
    def top(x, y, off):
        while not np.isfinite(z := cast.hit((x, y, 1800), (0, 0, -1))[2]) or z < 1600:       # past the edge of the skull: move in
            x, y = x * .95, y * .95
        return (X, x, y, z + off)
    return top


def rope(name, P, rx, ry, N, tone=1.0, seg=22, grooves=5):
    """Round bundle of hair along P with fine grooves; rx across, ry along N."""
    P = np.asarray(P, float); n = len(P); T = norm(np.gradient(P, axis=0)); N = np.broadcast_to(np.asarray(N, float), P.shape)
    N = norm(N - T * np.sum(N * T, -1, keepdims=True)); B = np.cross(T, N)
    rx, ry = (np.broadcast_to(np.asarray(r, float), (n,))[:, None, None] for r in (rx, ry))
    a = np.arange(seg) * 2 * np.pi / seg; g = np.cos(grooves * 2 * a + np.linspace(0, 2.5, n)[:, None]); k = (1 + .035 * g)[..., None]
    R = P[:, None] + (B[:, None] * rx * np.cos(a)[None, :, None] + N[:, None] * ry * np.sin(a)[None, :, None]) * k
    V = R.reshape(-1, 3); F = [tuple(f) for f in orient(V, quads(n, seg, closed_v=True), V - np.repeat(P, seg, 0))]
    F += [tuple(range(seg)), tuple(range((n - 1) * seg, n * seg))[::-1]]
    shade = (.88 + .12 * g) * (.74 + .28 * np.clip(np.sin(a), -.6, 1))[None] * tone
    add('Hair', name, V, F, 'hair', 'head', col=(head.HAIR * shade[..., None]).reshape(-1, 3), sharp=70)


def fringe(S, lock, j, tag, zs=1599, every=11.5, reach=50):
    """Full fringe, cut just above the brows."""
    for i, a in enumerate(np.arange(-reach, reach + 1, every)):
        lock(f'{tag}_fringe_u{i}', [S(a, 1678, 3), S(a, 1655, 7), S(a, 1628, 8), S(a + j(2), zs + 5, 5)], 25, 4, .8, tip=.85)
    for i, a in enumerate(np.arange(-reach + 5, reach - 4, every)):
        lock(f'{tag}_fringe{i}', [S(a * .8, 1684, 6), S(a * .95, 1658, 13), S(a, 1628, 13), S(a + j(3), zs + j(5) + abs(a) * .06, 9)], 22, 5.5, 1.03 + j(.05), tip=.62)


# ------------------------------------------------------------------ short styles

def crop(cast):
    """Clipped sides, textured top."""
    S = scalp(cast); top = above(cast); lock = head.lock; rng = np.random.default_rng(21); j = lambda a: rng.uniform(-a, a)
    for p in kit.PARTS:                                                   # the clipped sides are the cap alone, thinner and even
        if p['name'] == 'cap' and 'style' not in p:
            V = p['V']; d = V[:, 2] - line(np.degrees(np.arctan2(V[:, 0], 8 - V[:, 1])))
            p['V'] = V - norm(V - [0, 8, 1590]) * (3.6 * smoothstep(1668, 1640, V[:, 2]) * smoothstep(0, 14, d))[:, None]
    for i, a in enumerate(np.arange(56, 305, 8.2)):                       # clipped sides: short, flat strokes
        z = line(a)
        lock(f'c_side{i}', [S(a, 1668, 4), S(a, 1650, 4), S(a - 1, (1650 + z) / 2, 3.4), S(a - 2, z + 1, 1.2)], 19, 2.2, .74 + j(.05), tip=.92, root=.9, ridges=6)
    for i, a in enumerate(np.arange(48, 313, 12)):                        # edge of the top
        lock(f'c_edge{i}', [S(a, 1690, 6), S(a, 1677, 9), S(a - 3, 1661, 9), S(a - 6 + j(3), 1645 + j(3), 3)], 24, 5, .88 + j(.05), tip=.6, ridges=5)
    for k, y in enumerate((56, 32, 8, -16, -38)):
        w = np.interp(y, [-38, 0, 56], [46, 56, 44])
        for i, x in enumerate(np.linspace(-w, w, 7) + (k % 2) * 7 - 3.5):
            lock(f'c_top{k}{i}', [top(x, y + 22, 3), top(x + j(2), y + 4, 13), top(x * .98 + j(4), y - 16, 15 + j(2)), top(x * .96 - 5 + j(5), y - 32, 9 + j(3))], 21, 6.5, 1 + j(.08), tip=.5, root=.7, ridges=3)
    for i, a in enumerate(np.arange(-46, 47, 11.5)):                      # front edge, pushed up a little
        lock(f'c_front{i}', [S(a * .8, 1690, 6), S(a * .9, 1678, 15), S(a - 3, 1664, 17), S(a - 7 + j(4), 1650 + j(4), 11)], 21, 6.5, 1.04 + j(.05), tip=.5, ridges=3)


def spiky(cast):
    S = scalp(cast); lock = head.lock; rng = np.random.default_rng(3); j = lambda a: rng.uniform(-a, a); c = np.array([0, 8, 1600.])
    for i, a in enumerate(np.arange(60, 301, 12)):                        # close layer below
        z = np.interp(abs(180 - a), [0, 40, 62, 80, 100, 120], [1524, 1532, 1562, 1598, 1601, 1600])
        lock(f'p_under{i}', [S(a, 1688, 5), S(a, 1655, 7), S(a, 1622, 7), S(a, (1622 + z) / 2, 6), S(a + j(3), z, 3)], 27, 4.5, .82 + j(.04), tip=.7, ridges=5)
    def skull(a, e):                                                      # point of the scalp in direction (angle, elevation), and that direction
        t = a * D; u = np.array([np.sin(t) * np.cos(e * D), -np.cos(t) * np.cos(e * D), np.sin(e * D)]); h = cast.hit(c + u * 400, -u)
        return (np.array(S(a, h[2], 0)[1:]) if h[2] < 1614 and abs(h[0]) > 60 else h), u
    rows = ((70, 5, 36, 50, .30, 360), (52, 8, 22, 50, .32, 360), (34, 10, 180, 46, .30, 262), (15, 9, 180, 42, .16, 236), (-4, 7, 180, 34, .02, 150), (-22, 5, 180, 26, -.12, 104))
    for k, (e, n, a0, size, up, arc) in enumerate(rows):                  # big wedges that run down from the crown and kick out
        for i in range(n):
            a = a0 + (arc * i / n if arc == 360 else np.interp(i, [0, n - 1], [-arc / 2, arc / 2])) + j(4); g = size + j(5)
            q = e + rng.uniform(-6, 6); r, u0 = skull(a, min(q + 28, 88)); h, u = skull(a, q); d = norm(h - r)
            m = (.86, .42) if k < 2 else (.66, .56); tip = h + d * g * m[0] + u * g * m[1] + np.array([j(6), 6, up * g])
            lock(f'p_spike{k}{i}', [(X, *(r + u0 * 3)), (X, *((r + h) / 2 + (u + u0) * 6.5)), (X, *(h + u * 14)), (X, *(h * .45 + tip * .55 + u * 5)), (X, *tip)], 41 - k * 2, 12, 1 + j(.09), tip=.36, root=.8, ridges=3, n=30)
            kit.PARTS[-1]['col'] = np.maximum(kit.PARTS[-1]['col'], head.HAIR * .62)              # their undersides show
    for i, (a, b, z) in enumerate(((44, 52, 1602), (30, 33, 1590), (15, 20, 1600), (2, -2, 1584), (-13, -20, 1598), (-28, -35, 1587), (-43, -53, 1600))):
        lock(f'p_fringe{i}', [S(a * .8, 1686, 6), S(a, 1664, 17), S((a + b) / 2, 1634, 17), S(b, z, 9)], 25, 7, 1.04 + j(.05), tip=.42, ridges=3)
    for s in (1, -1):
        lock(f'p_side{s}', [S(s * 70, 1622, 7), S(s * 78, 1600, 5), S(s * 84, 1580, 3), S(s * 86, 1556, 2)], 17, 3.5, .95, tip=.45)


def slick(cast):
    """Combed straight back."""
    S = scalp(cast); top = above(cast); comb = comber(cast, S); lock = head.lock; rng = np.random.default_rng(14); j = lambda a: rng.uniform(-a, a)
    for i, a in enumerate(np.arange(118, 243, 11)):
        z = np.interp(abs(180 - a), [0, 40, 62], [1512, 1522, 1556])
        lock(f'k_under{i}', [S(a, 1660, 5), S(a, 1625, 6), S(a, 1580, 6), S(a, z, 2.5)], 28, 4.5, .84 + j(.03), tip=.8, ridges=5)
    for s in (1, -1):
        for i, a in enumerate((66, 77, 88, 99)):                          # temples, over and behind the ear
            q = S(s * (142 + 7 * i), 1566 - 9 * i)
            lock(f'k_side{s}{i}', comb(S(s * a, line(a) + 2), q, 6, 6, end=4), 23, 4.5, .92 + j(.05), tip=.8, root=.8, ridges=5, n=40)
        for i, (a, b, z) in enumerate(((63, 143, 1586), (59, 144, 1604), (55, 145, 1622), (51, 147, 1640))):
            lock(f'k_mid{s}{i}', comb(S(s * a, line(a) + 2 + 3 * i), S(s * b, z), 8 + 1.5 * i, 6, end=6) + [S(s * (b + 8), z - 26, 5)], 27, 5.5, .96 + j(.05), tip=.8, root=.8, ridges=5, n=44)
    for i, a in enumerate(np.arange(-48, 49, 9.6)):
        x = S(a, line(a) + 2, 2)[1:]; s = np.sign(a) or 1; b = s * (180 - abs(a) * .62); o = 2 * (i % 2)
        lock(f'k_top{i}', [(X, *x), S(a, line(a) + 15, 13), top(x[0] * 1.0, x[1] * .60, 16 + o), top(x[0] * .98, 0, 15 + o), top(x[0] * .92, 46, 12 + o), S(b, 1652, 10 + o), S(b, 1608, 8 + o), S(b + j(3), 1556 + j(6), 5)], 25, 6.5, 1.02 + j(.06), tip=.78, root=.8, ridges=4, n=48)


# ------------------------------------------------------------------ tied and long styles

def twin(cast):
    S = scalp(cast); comb = comber(cast, S); lock = head.lock; rng = np.random.default_rng(17); j = lambda a: rng.uniform(-a, a)
    for s in (1, -1):
        tie = S(s * 112, 1650, 5); t = np.array(tie[1:]); out = norm(np.array([s, .25, .25]))
        starts = [middle(k) for k in (.35, .55, .75, .95)] + [S(180, z) for z in (1686, 1664, 1640, 1614, 1586, 1556, 1526)] + [S(s * a, line(a) + 2) for a in (164, 150, 138, 128, 116)] + [S(s * a, line(a) + 2) for a in (72, 60, 48)]
        for i, p in enumerate(starts):
            lock(f'w_comb{s}{i}', comb(p, tie, 7 + 1.5 * (i % 2), 5, end=5), 25, 5, .95 + j(.06), tip=.92, root=.85, ridges=5, n=36)
        band(f'w_band{s}', t + out * 8, 11, out)
        q = spline([t + out * 6, t + out * 20 + [0, 0, 4], t + [s * 38, 14, -16], t + [s * 46, 14, -78], t + [s * 42, 8, -152], t + [s * 32, 1, -205]], 40)
        w = np.interp(np.linspace(0, 1, 40), [0, .2, .5, .8, 1], [5, 13, 17, 14, 4]); rope(f'w_core{s}', q, w, w, (0, -1, .1), .72)
        for i, a in enumerate(np.arange(0, 360, 45)):
            c, d = np.cos(a * D), np.sin(a * D); w = 1 + .12 * (i % 3)
            C = [t + out * 3, t + out * 20 + [0, 0, 5], t + [s * 38, 14, -14], t + [s * 47, 14, -78], t + [s * 43, 8, -152], t + [s * 30, 0, -238 + j(14)]]
            lock(f'w_tail{s}{i}', [(X, *(q + np.array([c * r, d * r * .8, d * r * .5 * (k < 2)]))) for k, (q, r) in enumerate(zip(C, (3, 8, 14 * w, 17 * w, 14 * w, 6)))], 29, 8, 1 + j(.07), tip=.62, ridges=4, n=44)
            kit.PARTS[-1]['col'] = np.maximum(kit.PARTS[-1]['col'], head.HAIR * .66)              # the inner side of the tail shows
        lock(f'w_strand{s}', [S(s * 52, 1634, 5), (X, s * 74, -70, 1602), (X, s * 82, -54, 1562), (X, s * 81, -50, 1520), (X, s * 74, -54, 1486)], 17, 4.5, 1.02, tip=.55)
    fringe(S, lock, j, 'w')


def bun(cast):
    S = scalp(cast); lock = head.lock; rng = np.random.default_rng(9); j = lambda a: rng.uniform(-a, a)
    gather(cast, S, j)
    d = norm(np.array([0, 1, .45])); u = np.array([1., 0, 0]); v = np.cross(d, u); c = np.array([0, 106, 1662.])
    band('u_band', c + d * 3, 29, d, 5)
    for k, (r, h, w, m) in enumerate(((28, 14, 19, 3), (19, 29, 17, 3), (7, 40, 14, 2))):
        for i in range(m):
            t = np.linspace(0, 1, 44); a = (360 / m * i + 40 * k + (360 / m + 75) * t) * D; e = np.sin(np.pi * t) ** .35
            n = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
            rope(f'u_coil{k}{i}', c + n * (r + 2 * np.sin(np.pi * t))[:, None] + d * (h - 4 + 5 * t)[:, None], w * (.25 + .75 * e), w * .82 * (.25 + .75 * e), n * (.9 - .3 * k) + d * (.35 + .4 * k), 1.02 + j(.06))
    wisps(S, lock, j)


def plait(name, C, N, r, turns, tone=1.0, start=.75):
    """Three-strand braid along C; N points away from the body."""
    C = spline(C, 110); T = norm(np.gradient(C, axis=0)); N = norm(N - T * np.sum(N * T, -1, keepdims=True)); B = np.cross(T, N); t = np.linspace(0, 1, 110); w = np.interp(t, [0, .12, .6, 1], [start, 1, .95, .6]) * r
    for k in range(3):
        a = 2 * np.pi * (turns * t + k / 3)
        rope(f'{name}{k}', C + B * (w * .92 * np.sin(a))[:, None] + N * (w * .42 * np.sin(2 * a))[:, None], w * .84, w * .66, N, tone * (1 + .03 * (k - 1)), seg=18, grooves=4)
    return C, T, N


def braid(cast):
    """Centre parting and two braids over the shoulders."""
    S = scalp(cast); comb = comber(cast, S); lock = head.lock; rng = np.random.default_rng(31); j = lambda a: rng.uniform(-a, a)
    for s in (1, -1):
        knot = S(s * 128, 1532, 9)
        for i, k in enumerate((.02, .16, .30, .46, .62, .80, .98)):       # from the parting, over the ear, to the nape
            a = 97 + 5.5 * i; z = 1617 + 2.5 * i
            lock(f'b_side{s}{i}', comb(middle(k), S(s * a, z), 7 + 1.5 * (i % 2), 4) + [S(s * (115 + 3 * i), 1590, 8), S(s * (125 + 1.5 * i), 1556, 9), knot], 27, 5.5, .97 + j(.06), tip=.9, root=.8, ridges=5, n=44)
        for i, z in enumerate((1672, 1645, 1616, 1586, 1556, 1528)):
            lock(f'b_back{s}{i}', comb(S(180 - s * 1, z), S(s * 134, 1534), 7 + 1.5 * (i % 2), 4, end=8), 26, 5, .93 + j(.05), tip=.9, root=.85, ridges=5)
        lock(f'b_front{s}', [middle(.0), S(s * 22, 1652, 7), S(s * 48, 1626, 9), S(s * 66, 1598, 7), (X, s * 82, -34, 1566), (X, s * 84, -28, 1530)], 21, 5, 1.03, tip=.6)
        k = np.array(knot[1:]); C = [k + [0, 0, 5], k + [s * 8, -10, -22], (s * 92, 8, 1470), (s * 90, -36, 1440), (s * 82, -74, 1402), (s * 78, -92, 1356)]
        n = np.array([np.interp(np.linspace(0, 1, 110), [0, .3, .6, 1], q) for q in ((s * 1, s * .7, s * .35, s * .15), (.3, -.1, -.7, -1), (0, .5, .7, .25))]).T
        P, T, N = plait(f'b_plait{s}', C, n, 11, 2.6)
        band(f'b_band{s}', P[-3], 8, T[-3], 4)
        for i, a in enumerate(np.arange(0, 360, 72)):
            q = np.array([np.cos(a * D), np.sin(a * D), 0]); lock(f'b_tuft{s}{i}', [(X, *(P[-3] + q * 2)), (X, *(P[-1] + q * 7 + T[-1] * 8)), (X, *(P[-1] + q * 8 + T[-1] * 22)), (X, *(P[-1] + q * 2 + T[-1] * 38))], 13, 5, 1 + j(.05), tip=.5, n=22)


def wave(cast):
    """The long style in loose waves."""
    n = len(kit.PARTS); long(cast)
    for p in kit.PARTS[n:]:
        V = p['V']; a = np.arctan2(V[:, 0], 8 - V[:, 1]); z = V[:, 2]; h = sum(map(ord, p['name'])) * .37 % .9
        w = smoothstep(1628, 1530, z); t = 2 * np.pi * (1628 - z) / 74 + h; e, r = 7.5 * w * np.sin(t), w * (3 + 4.5 * np.sin(t + 1.4))
        p['V'] = V + np.stack([e * np.cos(a) + r * np.sin(a), e * np.sin(a) - r * np.cos(a), 0 * z], -1)



def updo(cast):
    """Parted hair swept over the ears, a crown braid on each side, and a big braided bun low behind her right ear."""
    S = scalp(cast); comb = comber(cast, S); above_ = above(cast); lock = head.lock; rng = np.random.default_rng(41); j = lambda a: rng.uniform(-a, a)
    P0 = spline([(9, -88, 1641), (9, -70, 1667), (7, -40, 1686), (4, -14, 1694), (0, 18, 1697)], 101); c = np.array([-42, 114, 1573.])
    mid = lambda k, dx=0: above_(P0[int(k * 100)][0] + dx, P0[int(k * 100)][1], 1.5) if k > .04 else (X, *(P0[int(k * 100)] + [dx, 0, 0]))
    for s in (1, -1):
        knot = S(180 - s * 22 + 12, 1562, 7)
        # the sweep: from the parting, low over the temple, over the top of the ear, back to the nape
        for i, (k, a0, z0, a1, z1) in enumerate(((.00, 26, 1638, 60, 1602), (.09, 28, 1645, 62, 1608), (.13, 30, 1651, 65, 1614), (.18, 33, 1656, 68, 1620), (.24, 36, 1660, 71, 1626), (.31, 40, 1664, 75, 1632), (.37, 45, 1667, 80, 1638))):
            o = 6 + 1.2 * (i % 2)
            lock(f'o_sweep{s}{i}', [mid(k, s * 2) if i else mid(k, -s), S(s * a0, z0, o - 1), S(s * (a0 + a1) / 2, (z0 + z1) / 2 - 1, o + 1), S(s * a1, z1, o + 1), S(s * (84 + 2.5 * i), 1592 + 4.5 * i, o + max(9 - 2.2 * i, 1)), S(s * (106 + 2 * i), 1583 + 5 * i, o + max(9 - 2.2 * i, 1)), S(s * (130 + 2 * i), 1572 + 2 * i, o), knot], 22 + j(2), 5, 1 + j(.09), tip=.92, root=(.8, .2, .45, .7, .85, .85, .85)[i], ridges=6, n=52)
        lock(f'o_edge{s}', [mid(.0, -s * 2), S(s * 20, 1633, 3), S(s * 45, 1612, 4), S(s * 64, 1590, 5), S(s * 82, 1584, 12), S(s * 104, 1576, 13), S(s * 128, 1564, 8), knot], 20, 5, .86, tip=.9, root=.6, ridges=6, n=48)
        # hair behind the braid, combed down to the nape
        for i, k in enumerate((.36, .46, .56, .64, .72, .80, .88, .95, 1)):
            lock(f'o_back{s}{i}', comb(mid(k), S(s * (108 + 8 * i), 1604), 5.5 + 1.2 * (i % 2), 4) + [S(s * (126 + 6 * i), 1580, 6), (X, *(c + [s * 14, -14, 4]))], 24 + j(2), 5, .92 + j(.08), tip=.94, root=.8, ridges=6, n=46)
        for i, a in enumerate((134, 150, 166)):                            # nape combed up into the bun
            lock(f'o_nape{s}{i}', [S(s * a, line(a) + 1, 1.5), S(s * (a + 5), line(a) + 22, 5), (X, *(c + [s * 14, -16, -12]))], 22, 4.5, .82 + j(.05), tip=.94, root=.8, ridges=5, n=24)
        # the crown braid starts beside the parting and lies along the top of the sweep
        C = [np.array(q[1:]) for q in (S(s * 7, 1657, 3), S(s * 32, 1670, 9), S(s * 58, 1667, 11), S(s * 80, 1655, 11.5), S(s * 99, 1639, 11.5), S(s * 117, 1618, 11), S(s * 136, 1594, 11))] + [c + [s * 24, -8, 24]]
        N = spline(C, 110) - [0, 8, 1600]; plait(f'o_crown{s}', C, N, 10, 3.6, 1.10, start=.35)
        # loose strands at the temple
        if s > 0:
            lock('o_strand0', [S(36, 1640, 6), S(58, 1606, 7), (X, 75, -58, 1578), (X, 81, -44, 1548), (X, 77, -46, 1516), (X, 82, -44, 1474), (X, 76, -46, 1448)], 3.2, 2, 1.05, tip=.3, n=50)
            lock('o_strand1', [S(44, 1632, 6), S(64, 1600, 6), (X, 81, -38, 1570), (X, 91, -30, 1545), (X, 88, -32, 1512), (X, 80, -34, 1490)], 2.2, 1.6, .98, tip=.3, n=44)
        else:
            lock('o_strand2', [S(-32, 1638, 6), S(-50, 1610, 7), S(-60, 1588, 4), S(-66, 1568, 3), S(-74, 1550, 3), S(-84, 1536, 3)], 2.6, 1.6, 1.05, tip=.3, n=50)
        lock(f'o_ear{s}', [S(s * 72, 1604, 6), (X, s * 81, -14, 1578), (X, s * 82, -10, 1552), (X, s * 78, -12, 1528)], 4, 2, .95, tip=.3, n=30)
    # the bun: a thick braid wound round, with a smaller coil inside
    d = norm(np.array([-.42, 1, -.08])); u = norm(np.cross([0, 0, 1.], d)); v = np.cross(d, u)
    t = np.linspace(0, 2 * np.pi * 1.06, 40) + 1.2; Q = c + d * 6 + (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v * 1.08) * 35
    plait('o_bun', Q, (spline(Q, 110) - c) * .5 + d * 24, 21, 3.4, 1.02)
    t = np.linspace(0, 2 * np.pi * .95, 30); Q = c + d * 22 + (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v) * 14
    plait('o_core', Q, (spline(Q, 110) - c) * .3 + d * 24, 17, 1.7, 1.06)
    rope('o_heart', c + d * np.linspace(-30, 24, 24)[:, None], 28, 28, v, .8)
    for i, (x, z, w) in enumerate(((-52, 1486, 3.4), (-68, 1478, 2.6), (14, 1496, 3), (-34, 1492, 2.6))):          # curls that escaped under the bun
        lock(f'o_curl{i}', [(X, x, 100, 1535), (X, x * 1.15 - 4, 112, 1512), (X, x * 1.2 - 4, 104, z), (X, x * 1.02, 96, z - 14), (X, x * 1.1, 102, z - 30)], w, 2, .98, tip=.3, n=36)
