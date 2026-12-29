"""Clothes for the bust: shoulders and collar of each outfit, in the final space (heads are lengthened, clothes are not)."""
from kit import *
import kit, armor

D = np.pi / 180


def bust(p):
    """Signed distance of a plain garment over chest and shoulders."""
    q = p * 1.0; q[..., 0] = abs(q[..., 0]); x, z = q[..., 0], q[..., 2]
    t = np.maximum(armor.d_torso(q, 3), z - 1436)
    t = smin(t, capsule(q, (50, 18, 1407), (152, 36, 1399), 30, 31), 18)
    t = smin(t, capsule(q, (60, 4, 1346), (150, 26, 1356), 64, 50), 24)
    return smin(t, armor.d_arm(q), 40)


def shirt():
    hole = lambda p: np.hypot(p[..., 0] / 50, (p[..., 1] - 18) / 50) * 50 - 50
    implicit('Outfit', 'shirt', lambda p: np.maximum(bust(p), -np.maximum(hole(p), 1412 - p[..., 2])), (-270, -125, 1330), (270, 140, 1452), 4, 'cloth', 'chest', smooth=3)
    t = np.linspace(0, 2 * np.pi, 97)[:-1]
    q = np.stack([51 * np.sin(t), 18 - 52 * np.cos(t), 1435 - 9 * np.cos(t)], -1)
    n = norm((q - [0, 18, 0]) * [1, 1, 0])
    sweep('Outfit', 'rib', q, 9, 3.4, n, 'cloth', 'chest', closed=True, seg=14)


def coat():
    implicit('Outfit', 'coat', bust, (-270, -125, 1330), (270, 140, 1452), 4, 'cloth', 'chest', smooth=3)

    def f(u, v):                                                         # u = 0 at the back, closed at the throat
        c, s = np.cos(u), np.sin(u); o = (1 - c) / 2
        return np.stack([(58 - 5 * v) * s, 18 + (57 - 5 * v) * c, 1424 + (1478 - 22 * o - 1424) * v], -1)
    plate('Outfit', 'stand', Surf(f, (0, .5, (0, 1, 0)), eps=(1e-3, 1e-2)), -176 * armor.D, 176 * armor.D, 0, 1, 'cloth', 'chest', nu=97, nv=10, th=3, trim=5, trim_mat='cloth_trim', trim_h=.8, edges='lrt')
    z = np.linspace(1428, 1332, 30); P = np.stack([0 * z, 0 * z, z], -1); G = np.arange(-125, 20, .5)
    for i, k in enumerate(z):
        d = bust(np.stack([0 * G, G, 0 * G + k], -1)); P[i, 1] = G[np.argmax(d < 0)]
    n = norm(np.cross(np.gradient(P, axis=0), [1., 0, 0])); n *= -np.sign(n[:, 1:2])
    ribbon('Outfit', 'placket', P, n, 15, 1.8, 'cloth', 'chest', down=3)
    rivets('Outfit', 'buttons', P[[6, 16, 26]] + n[[6, 16, 26]] * 1.8, n[[6, 16, 26]], 4.2, 'cloth_trim', 'chest', h=2.4, seg=16)


# ------------------------------------------------------------------ helpers of the outfits below

BOX = (-270, -135, 1330), (270, 150, 1460)


def hole(p, r=50, low=1412):
    """Neck opening."""
    return np.maximum(np.hypot(p[..., 0], p[..., 1] - 18) - r, low - p[..., 2])


def wedge(p, w):
    """Front opening of half width w(z)."""
    return np.maximum(abs(p[..., 0]) - w(p[..., 2]), p[..., 1] - 10)


def snap(f, P, off, keep=None):
    """Move points to off mm above the garment f; keep = 1 leaves a point where it is."""
    P = np.array(P, float); Q = P.copy(); e = np.eye(3)
    for _ in range(14):
        d = f(Q) - off; g = np.stack([(f(Q + k) - f(Q - k)) / 2 for k in e], -1)
        Q -= np.clip(d / np.maximum((g ** 2).sum(-1), .2), -8, 8)[..., None] * g
    return Q if keep is None else Q + (P - Q) * np.asarray(keep)[..., None]


def slope(f, P):
    return norm(np.stack([(f(P + k) - f(P - k)) / 2 for k in 3 * np.eye(3)], -1))


def face_y(f, x, z):
    """Depth of the garment's front at x, z."""
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float)); lo, hi = np.full(x.shape, -150.), np.full(x.shape, 5.)
    for _ in range(22):
        m = (lo + hi) / 2; inside = f(np.stack([x, m, z], -1)) < 0; hi = np.where(inside, m, hi); lo = np.where(inside, lo, m)
    return hi


def ring(r, z, tilt=0, n=97, back=0):
    """Circle round the neck; tilt lowers the front and lifts the back, back widens it behind."""
    t = np.linspace(0, 2 * np.pi, n)[:-1]
    q = np.stack([r * np.sin(t), 18 - (r + back * (1 - np.cos(t)) / 2) * np.cos(t), z - tilt * np.cos(t)], -1)
    return q, norm((q - [0, 18, 0]) * [1, 1, 0])


# ------------------------------------------------------------------ outfits

def pouch(p, w=86, top=1452, deep=86, out=30):
    """Hood hanging down the back: wide at the shoulders, narrowing to a soft point, with a seam and sagging folds."""
    t = np.clip((top - p[..., 2]) / deep, -.6, 1.4); x = p[..., 0]
    half = w * np.sqrt(np.clip(1 - np.clip(t, 0, 1) ** 1.7 - np.clip(.14 - t, 0, .3) * 2.6, .004, 1)); back = 88 + out * np.sin(np.pi * np.clip(t * .75 + .22, 0, 1))
    q = np.stack([x / half, (p[..., 1] - 78) / np.maximum(back - 78, 6)], -1); d = (np.linalg.norm(q, axis=-1) - 1) * np.minimum(half, back - 60)
    d = np.maximum(d, np.maximum(p[..., 2] - top, top - deep - p[..., 2]))
    return d - 2.2 * np.cos((p[..., 2] - x ** 2 / 130) / 5.5) * smoothstep(-.2, .15, t) * smoothstep(1, .5, t) + 2.2 * np.exp(-(x / 3.5) ** 2)


def knit():
    implicit('Outfit', 'knit', lambda p: np.maximum(bust(p) - 2, -hole(p, 46)), *BOX, 4, 'cloth', 'chest', smooth=3)
    q, n = ring(54, 1442, 7, 181); t = np.arange(180)
    sweep('Outfit', 'neck_low', q, 15, 5 + .8 * np.cos(np.pi * t), n, 'cloth', 'chest', closed=True, seg=16, power=.7)
    q, n = ring(56.5, 1459, 8, 181)
    sweep('Outfit', 'neck_fold', q, 14, 6 + .9 * np.cos(np.pi * t), n, 'cloth', 'chest', closed=True, seg=16, power=.7)


def hoodie():
    f = lambda p: bust(p) - 4
    implicit('Outfit', 'hoodie', lambda p: np.maximum(f(p), -hole(p, 52)), *BOX, 4, 'cloth', 'chest', smooth=3)
    q, _ = ring(63, 1444, 12, 49, 10); w = (1 - np.cos(np.linspace(0, 2 * np.pi, 49)[:-1])) / 2

    def hood(p):
        d = np.full(p.shape[:-1], 1e3)
        for c, k in zip(q, w):
            d = np.minimum(d, np.linalg.norm((p - c) * [1, 1, .8], axis=-1) - (13 + 9 * k))
        out = (np.linalg.norm((p - [0, 74, 1490]) / [60, 34, 48], axis=-1) - 1) * 40
        return np.maximum(np.maximum(smin(d, pouch(p), 20), -out), -(np.hypot(p[..., 0], p[..., 1] - 18) - 51))
    implicit('Outfit', 'hood', hood, (-105, -80, 1370), (105, 150, 1496), 3.5, 'cloth', 'chest', smooth=4)
    for s in (1, -1):
        z = np.linspace(1424, 1352 - 6 * s, 24); x = s * (25 + 5 * np.sin((1424 - z) / 34)); y = face_y(f, x, z) - 2.5
        y = np.minimum(y, np.interp(z, [1404, 1424], [0, -62]))
        c = np.stack([x, y, z], -1); sweep('Outfit', f'cord{s}', c, 2.7, 2.7, (0, -1, 0), 'cloth_trim', 'chest', seg=10)
        sweep('Outfit', f'cord_end{s}', c[-4:] - [0, .3, 4], 3.7, 3.7, (0, -1, 0), 'steel', 'chest', seg=10)
        rivets('Outfit', f'eyelet{s}', c[0] - [0, 1, -2], (0, -1, .2), 5, 'steel', 'chest', h=1.6, seg=16)


def suit():
    V = lambda z: np.interp(z, [1330, 1346, 1436, 1460], [0, 3, 50, 58]); jacket = lambda p: bust(p) - 5
    implicit('Outfit', 'dress_shirt', lambda p: np.maximum(np.maximum(bust(p), abs(p[..., 0]) - 74), -hole(p, 47)), *BOX, 4, 'linen', 'chest', smooth=3)
    implicit('Outfit', 'jacket', lambda p: np.maximum(np.maximum(jacket(p), -wedge(p, V)), -hole(p, 54, 1400)), *BOX, 3.5, 'cloth', 'chest', smooth=3)
    q, n = ring(51, 1445, 5); sweep('Outfit', 'stand', q, 15, 2.2, n, 'linen', 'chest', closed=True, seg=12, power=.7)

    def leaf(u, v):                                                      # shirt collar, folded down; u from the throat round to the back
        lo = np.interp(u, [.10, .5, 1.2, 3.15], [1407, 1418, 1434, 1447]); r = 53 + 13 * v + 3 * np.sin(np.pi * v)
        p = np.stack([r * np.sin(u), 18 - r * np.cos(u), 1462 - 5 * np.cos(u) + (lo - 1457) * v], -1)
        d = bust(p); k = np.clip(6.5 - d, 0, 30) * v; return p + norm((p - [0, 18, 0]) * [1, 1, 0]) * k[..., None]
    plate('Outfit', 'leaf', Surf(leaf, (1.5, .5, (1, 0, 0)), eps=(1e-2, 1e-2)), .13, 3.16, 0, 1, 'linen', 'chest', nu=61, nv=12, th=2.2, mirror=True)
    z = np.linspace(1426, 1338, 32); y = face_y(bust, 0 * z, z) - np.interp(z, [1338, 1356, 1374], [-6, 1, 5]); y[:5] = np.minimum(y[:5], np.linspace(-47, y[4], 5)); c = np.stack([0 * z, y, z], -1)
    ribbon('Outfit', 'tie', c, slope(bust, c) * [0, 1, 1], np.interp(z, [1338, 1420], [36, 17]), 3, 'cloth_trim', 'chest', down=2, crown=1.5)
    k = np.linspace(0, 1, 9)[:, None]; c = np.array([0, y[0] - 3, 1437]) * (1 - k) + np.array([0, y[4] - 5, 1412]) * k
    sweep('Outfit', 'knot', c, np.interp(k[:, 0], [0, .2, 1], [10, 13, 8]), 7, (0, -1, .1), 'cloth_trim', 'chest', seg=18, power=.75)

    def lapel(u, v):                                                     # u = height, v = 0 at the opening
        x = V(u) - 1.5 + v * np.interp(u, [1340, 1356, 1409, 1417], [3, 11, 40, 34]); z = u + 5 * v
        return np.stack([x, face_y(jacket, x, z) - 1.2, z], -1)
    plate('Outfit', 'lapel', Surf(lapel, (1390, .5, (0, -1, 0)), eps=(.5, 1e-2)), 1342, 1414, 0, 1, 'cloth', 'chest', nu=41, nv=10, th=3, mirror=True)
    half = snap(jacket, spline([(50, -48, 1420), (62, -20, 1436), (68, 20, 1446), (56, 64, 1449), (0, 89, 1450)], 40), 2)
    half[:, 2] = np.maximum(half[:, 2], np.linspace(1420, 1448, 40)); c = np.vstack([half, half[-2::-1] * [-1, 1, 1]])
    nn = norm(slope(jacket, c) + norm((c - [0, 18, 0]) * [1, 1, 0]) * .8 + [0, 0, .2])
    ribbon('Outfit', 'collar', c, nn, 25, 3, 'cloth', 'chest', down=3)
    rivets('Outfit', 'button', [0, face_y(jacket, 0, 1346) - 1, 1346], (0, -1, 0), 6, 'cloth', 'chest', h=3, seg=18)


def kimono():
    f = lambda p: bust(p) - 3
    V = lambda z: np.interp(z, [1392, 1440, 1460], [0, 44, 56])
    implicit('Outfit', 'under', lambda p: np.maximum(np.maximum(bust(p), np.linalg.norm((p - [0, 10, 1430]) / [74, 90, 62], axis=-1) * 60 - 60), -np.maximum(np.minimum(wedge(p, lambda z: np.interp(z, [1424, 1442, 1460], [0, 32, 50])), hole(p, 48)), 1424 - p[..., 2])), *BOX, 2.5, 'linen', 'chest', smooth=5)
    implicit('Outfit', 'robe', lambda p: np.maximum(f(p), -np.minimum(wedge(p, V), hole(p, 54, 1400))), *BOX, 4, 'cloth', 'chest', smooth=3)
    for tag, mat, w, h, inset, off in (('inner', 'linen', 19, 2.5, 9, .3), ('outer', 'cloth_trim', 27, 4, -4, 3)):
        for s in (-1, 1):                                                # her left side (+) crosses over
            o = off + (2.5 if s > 0 else 0)
            c = spline([(0, 80 - inset, 1458), (s * (40 - inset * .5), 64 - inset, 1456), (s * (61 - inset), 20, 1448), (s * (52 - inset), -26, 1434), (s * (30 - inset), -60, 1412), (0 - s * inset, -80, 1392), (-s * 40, -95, 1358), (-s * 66, -95, 1332)], 70)
            q = snap(f, c, o); t = np.linspace(0, 1, 70); k = smoothstep(.40, .22, t); q = q * (1 - k)[:, None] + c * k[:, None]
            n = norm(slope(f, q) * (1 - .75 * k)[:, None] + norm((q - [0, 18, 0]) * [1, 1, 0]) * k[:, None])
            if s < 0:                                                    # the lower side ends under the crossing
                m = q[:, 0] < 3; q, n = q[m], n[m]
            ribbon('Outfit', f'{tag}_band{s}', q, n, w, h, mat, 'chest', down=2)


def cloak():
    def drape(p):
        q = p * 1.0; q[..., 0] = abs(q[..., 0]); a = np.arctan2(q[..., 0], 18 - q[..., 1]); z = q[..., 2]
        fold = 7 * np.cos(13 * a + 1.2 * np.sin(3 * a)) * smoothstep(1432, 1352, z)
        return smin(bust(p) - 13, capsule(q, (40, 14, 1380), (178, 40, 1366), 62, 58), 30) - fold
    gap = lambda p: wedge(p, lambda z: np.interp(z, [1330, 1410, 1440], [62, 34, 30]))
    implicit('Outfit', 'tunic', lambda p: np.maximum(np.maximum(bust(p), abs(p[..., 0]) - 100), -hole(p, 49)), *BOX, 4, 'cloth_trim', 'chest', smooth=3)
    q, _ = ring(51, 1436, 8); sweep('Outfit', 'tunic_rib', q, 8, 3.2, norm((q - [0, 18, 0]) * [1, 1, 0]), 'cloth_trim', 'chest', closed=True, seg=14)
    implicit('Outfit', 'mantle', lambda p: np.maximum(np.maximum(np.maximum(drape(p), -(drape(p) + 14)), -gap(p)), -hole(p, 60, 1300)), (-290, -150, 1330), (290, 165, 1470), 3.4, 'cloth', 'chest', smooth=4)
    t = np.linspace(-2.62, 2.62, 41); C = np.stack([(70 + 4 * np.cos(t)) * np.sin(t), 22 + 70 * np.cos(t), 1441 + 11 * np.cos(t)], -1); r = 17 + 7 * np.cos(t / 1.7)

    def cowl(p):
        d = np.full(p.shape[:-1], 1e3)
        for c, k in zip(C, r):
            d = np.minimum(d, np.linalg.norm((p - c) * [1, 1, .85], axis=-1) - k)
        a = np.arctan2(p[..., 0], p[..., 1] - 18)
        return np.maximum(smin(d, pouch(p, 88, 1444, 100, 44), 20) - 1.8 * np.cos(p[..., 2] / 4.2 + 3 * np.cos(a)), -(np.hypot(p[..., 0], p[..., 1] - 18) - 56))
    implicit('Outfit', 'cowl', cowl, (-115, -80, 1350), (115, 160, 1490), 3.5, 'cloth', 'chest', smooth=3)
    e = C[0] + [-4, -14, -4]; e = np.array([-abs(e[0]), e[1], e[2]])
    for s in (1, -1):
        c = e * [-s, 1, 1]; rivets('Outfit', f'brooch{s}', c, (s * .25, -1, .1), 12, 'brass', 'chest', h=5, seg=24); rivets('Outfit', f'gem{s}', c + [0, -4.5, 0], (s * .25, -1, .1), 6, 'cloth_trim', 'chest', h=4, seg=18)
    x = np.linspace(e[0], -e[0], 21); z = e[2] - 13 * (1 - (x / e[0]) ** 2); y = np.minimum(e[1] - 3, face_y(bust, x, z) - 3)
    for i in range(20):                                                   # chain
        a, b = (np.array([x[k], y[k], z[k]]) for k in (i, i + 1)); m = (a + b) / 2; d = norm(b - a); k = np.array([0, -1., 0]) if i % 2 else np.cross(d, [0, -1., 0]); h = np.linspace(0, 2 * np.pi, 13)[:-1]
        sweep('Outfit', f'link{i}', m + np.outer(np.cos(h) * 3.4, d) + np.outer(np.sin(h) * 2.1, k), .9, .9, np.cross(d, k), 'brass', 'chest', seg=6, closed=True)


def mail():
    """Plate armour: breastplate, gorget and pauldrons."""
    keel = lambda p: 7 * np.exp(-abs(p[..., 0]) / 15) * smoothstep(1436, 1380, p[..., 2]) * (p[..., 1] < 0)
    body = lambda p: np.maximum(armor.d_torso(p, 0), p[..., 2] - 1438) - 5 - keel(p)
    implicit('Outfit', 'padding', lambda p: np.maximum(bust(p) + 1, -hole(p, 50)), *BOX, 4, 'charcoal', 'chest', smooth=3)
    implicit('Outfit', 'breast', lambda p: np.maximum(np.maximum(body(p), -(hole(p, 60, 1300))), np.hypot(abs(p[..., 0]) - 184, p[..., 2] - 1392) * -1 + 50), (-200, -150, 1330), (200, 150, 1452), 3.5, 'plate', 'chest', smooth=4)
    for k, (r, z, tilt, h) in enumerate(((67, 1426, 13, 13), (64, 1441, 15, 13), (67, 1456, 17, 11))):       # open and flared, clear of the chin
        q, n = ring(r, z, tilt, 97, 4); n = norm(n + [0, 0, (.35, .05, -.45)[k]]); sweep('Outfit', f'gorget{k}', q, h, 2.6, n, 'plate', 'chest', closed=True, seg=16, power=.6)
        e, m = ring(r + (4.5 if k == 2 else -1.5), z + h * .92, tilt, 97, 4)
        if k == 2:
            sweep('Outfit', 'gorget_rim', e, 3, 3, m, 'brass', 'chest', closed=True, seg=12)
    A, O, F = armor.UP.d, armor.UP.o, armor.UP.f_; c0 = armor.SHO + [-9, -2, -3]
    dome = lambda t: 63 * np.sqrt(np.clip(1 - np.clip((14 - t) / 72, 0, 1) ** 2.2, .001, 1))
    for k, (a, b, lift, fan) in enumerate(((40, 66, 0, 96), (22, 48, 2.5, 100), (-57.5, 30, 5, 104))):
        f = lambda u, v, lift=lift: c0 + A * v[..., None] + (O * np.cos(u)[..., None] + F * np.sin(u)[..., None] * .96) * ((dome(v) + lift + .10 * np.maximum(v - 14, 0)))[..., None]
        plate('Outfit', f'pauldron{k}', Surf(f, (0., 10., O), eps=(1e-2, .5)), -fan * D, fan * D, a, b, 'plate', 'chest', nu=61, nv=18, th=3, trim=5.5, trim_mat='brass', trim_h=1.4, edges='t', mirror=True)
        u = np.array([-.8, .8]) * fan * D; v = np.array([b - 10.] * 2); S = Surf(f, (0., 10., O), eps=(1e-2, .5))
        rivets('Outfit', f'stud{k}', S(u, v), S.n(u, v), 4, 'brass', 'chest', h=2.6, mirror=True, seg=14)
