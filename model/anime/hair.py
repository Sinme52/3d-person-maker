"""Toon hair: a few big closed sheets with pointed hems, laid on smooth volumes round the head.

Edges are read off the drawing (reference/courier_head.png) as pixels of its front or side panel, or as (degrees round the head, pixel row);
all of them become (azimuth, height) on a volume, so that the outline in the drawn view stays the drawn one.
Azimuth 0 is the front, + her left, 180 the back.
"""
import numpy as np
import face as fc
import skeleton as sk
from scipy.ndimage import gaussian_filter1d
from shape import *

K, CX, CY = fc.K, fc.CX, fc.CY
Z = lambda py: fc.ZC + (fc.CHIN - np.asarray(py, float)) * K
CROWN = 103.                                                    # pixel row of the top


class Volume:
    """rows: pixel row, half width, front depth, back depth, y of the widest place; e: 2 round, below 2 pointed towards the front"""

    def __init__(self, rows, e=2.):
        t = table(rows); y = np.arange(CROWN, 726, .5); q = t(y).T; k = step(116, 150, y)[:, None]; q = q * (1 - k) + gaussian_filter1d(q, 26, axis=0, mode='nearest') * k; self.t, self.e = (lambda p: np.moveaxis(np.stack([np.interp(p, y, c) for c in q.T], -1), -1, 0)), e

    def __call__(self, az, py):
        az = np.asarray(az, float) * D; w, f, b, c = self.t(np.asarray(py, float)); s, k = np.sin(az), np.cos(az); e = np.where(k > 0, self.e, 2.); d = np.where(k > 0, f, b)
        r = (abs(s / w) ** e + abs(k / d) ** e) ** (-1 / e)
        return np.stack(np.broadcast_arrays(r * s, c - r * k, Z(py)), -1)

    def normal(self, az, py):
        a, b = self(az + .5, py) - self(az - .5, py), self(az, np.maximum(py - 2, CROWN + .3)) - self(az, py + 2); n = norm(np.cross(a, b)); P = self(az, py); o = P - np.stack([0 * P[..., 0], 0 * P[..., 0] + 5, P[..., 2] * 0 + 1430], -1)
        return n * np.where(np.sum(n * o, -1, keepdims=True) < 0, -1, 1)

    def find(self, v, py, axis):
        """Azimuth where the volume has x (axis 0) or y (axis 1) = v, on her left side or the front."""
        a = np.linspace(-90, 90, 721) if axis == 0 else np.linspace(0, 180, 721); q = self(a[None], np.asarray(py, float)[:, None])[..., axis]
        return np.array([np.interp(x, r[np.argmin(r):np.argmax(r) + 1], a[np.argmin(r):np.argmax(r) + 1]) for x, r in zip(v, q)])


_top = [(103, .3, .3, .3, -26), (103.6, 7, 11, 11, -26), (105.5, 13, 20, 20, -25), (110, 23, 34, 35, -23), (122, 39, 48, 52, -19), (140, 49, 65, 66, -13), (170, 65, 90, 77, -6), (200, 78, 110, 83, 0)]
FRINGE = Volume(_top + [(230, 90, 126, 88, 5), (260, 97, 134, 95, 5), (300, 104, 139, 100, 5), (350, 106, 142, 104, 5), (400, 107, 143, 108, 5), (480, 106, 141, 108, 5), (560, 104, 136, 108, 5)], 1.75)
SIDE = Volume(_top + [(230, 88, 106, 90, 5), (260, 93, 94, 95, 5), (300, 98, 82, 96, 5), (350, 99, 82, 96, 5), (400, 98, 86, 94, 5), (450, 96, 85, 92, 5), (500, 94, 84, 88, 5), (560, 91, 83, 84, 5), (620, 86, 83, 80, 5), (680, 79, 84, 74, 5), (725, 71, 84, 70, 5)], 2.3)
REAR = Volume(_top + [(230, 92, 116, 82, 8), (260, 98, 108, 86, 12), (300, 107, 94, 86, 20), (350, 116, 74, 81, 34), (400, 122, 57, 77, 45), (450, 125, 49, 77, 51), (500, 126, 46, 79, 52), (530, 126.5, 45, 78, 52), (560, 126, 45, 74, 51), (590, 123.5, 45, 67, 49), (620, 117, 45, 60, 43), (650, 108, 44, 55, 34), (680, 90, 42, 50, 24), (715, 70, 38, 44, 15)])


def _rows(p, n=34):
    """An edge gets enough points to stay the drawn curve on the volume; other outlines are left alone."""
    p = np.asarray(p, float)
    if len(p) < 4 or np.any(np.diff(p[:, 1]) <= 0): return p
    y = p[0, 1] + (p[-1, 1] - p[0, 1]) * np.linspace(0, 1, n) ** 1.7; return np.stack([PchipInterpolator(p[:, 1], p[:, 0])(y), y], -1)


def front(p, vol):
    p = _rows(p); return np.stack([vol.find((p[:, 0] - CX) * K, p[:, 1], 0), p[:, 1]], -1)


def side(p, vol):
    p = _rows(p); return np.stack([vol.find((p[:, 0] - CY) * K, p[:, 1], 1), p[:, 1]], -1)


ATLAS = 1024
def hair_uv(az, py):
    return np.stack([.5 + ((az + 180) % 360 - 180) / 360 * .98, np.clip((py - 90) / 660, .002, .998)], -1)


def sheet(P, name, vol, L, R, hem, out=0., thick=3.2, bulge=3., nt=14, nu=11, nh=6, grooves=(), shade=0., up=(106, 175), curl=0., bow=1.7):
    """One closed sheet. L, R: its edges from top to where the hem starts; hem: points from the end of L to the end of R (corners are kept).
    out: distance from the volume; up: rows between which it comes out of the cap; bulge: how far its middle stands higher; grooves: [(u, depth)] hollows that deepen towards the hem."""
    L, R, hem = (np.asarray(q, float) for q in (L, R, hem)); t = np.linspace(0, 1, nt) ** bow; l, r = (np.stack([PchipInterpolator(q[:, 1], q[:, 0])(q[0, 1] + (q[-1, 1] - q[0, 1]) * t), q[0, 1] + (q[-1, 1] - q[0, 1]) * t], -1) for q in (L, R))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.column_stack([hem[:, 0], hem[:, 1] * .3]), axis=0), axis=1))]; s /= s[-1]
    u = np.unique(np.r_[s, np.linspace(0, 1, nu)]); u = u[np.r_[True, np.diff(u) > 1e-3]]; H = np.stack([np.interp(u, s, hem[:, i]) for i in (0, 1)], -1)
    base = l[-1] + (r[-1] - l[-1]) * u[:, None]; rows = [l[i] + (r[i] - l[i]) * u[:, None] for i in range(nt)] + [base + (H - base) * k for k in np.linspace(0, 1, nh + 1)[1:]]
    Q = np.array(rows).transpose(1, 0, 2); n, m = Q.shape[:2]; k = np.minimum(np.arange(m) / (nt - 1), 1); tail = np.maximum(np.arange(m) - (nt - 1), 0) / nh      # u, row
    az, py = Q[..., 0], Q[..., 1]; W = bulge * (np.clip(1 - (2 * u - 1) ** 2, 0, 1) ** .5)[:, None] * (1 - .6 * tail)[None] + out; W = np.where(W > -9, -1.5 + (W + 1.5) * step(*up, py), W)
    for g, d in grooves: W = W - d * np.exp(-((u - g) / .035) ** 2)[:, None] * step(.3, 1, k)[None]
    W = W - curl * (tail ** 2)[None]
    C, N = vol(az, py), vol.normal(az, py); A = C + N * W[..., None]; B = C + N * (W - thick * (1 - .85 * tail)[None])[..., None]
    V = np.vstack([A.reshape(-1, 3), B.reshape(-1, 3)]); o = n * m; F = outward(V[:o], grid(n, m), N.reshape(-1, 3)); rim = np.r_[np.arange(n) * m, (n - 1) * m + np.arange(1, m), (np.arange(n - 1)[::-1]) * m + m - 1, np.arange(1, m - 1)[::-1]]
    r2 = np.roll(rim, -1); E = np.vstack([np.stack([rim, r2, r2 + o], 1), np.stack([rim, r2 + o, rim + o], 1)])
    own = {tuple(e) for f in F for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}; E = E if (int(rim[0]), int(r2[0])) not in own else E[:, ::-1]
    F = np.vstack([F, F[:, ::-1] + o, E]); G = welded(V, F); S = np.vstack([N.reshape(-1, 3), -N.reshape(-1, 3)]); edge = np.zeros(2 * o); edge[rim] = 1; edge[rim + o] = 1; w = np.where(edge > 0, .8, .35)[:, None]
    uv = hair_uv(az, py).reshape(-1, 2)
    if shade: uv = np.stack([uv[:, 0], np.full(len(uv), .9975)], -1)
    inner = np.stack([uv[:, 0], np.full(len(uv), .9975)], -1)
    p = P.add(name, V, F, 'hair', 'head', 'Hair', norm(S * (1 - w) + G * w), np.vstack([uv, inner])); p['spot'] = np.vstack([Q.reshape(-1, 2)] * 2); return p


# swaying bones: name: volume, azimuth, rows of root, middle and end; parts named after them hang on the set
SWAY = dict(fringe=(FRINGE, (-34, 0, 34), (290, 385, 475)), side=(SIDE, (-52, 52), (400, 560, 715)), back=(REAR, (95, 135, 180, 225, 265), (420, 560, 705)))
SETS = dict(fringe='fringe', hair_side='side', hair_cheek='side', hair_back='back', hair_lock='back', hair_nape='back', hair_loop='back')


def chains():
    """Hair bones; call before build."""
    out = []
    for n, (vol, azs, rows) in SWAY.items():
        for i, a in enumerate(azs): out.append(sk.chain(f'hair_{n}{i}', [vol(a, float(y)) for y in rows], 'head'))
    return out


def hang(p):
    """Weights of a part by where its points lie on the unrolled hair."""
    key = next((v for k, v in SETS.items() if p['name'].startswith(k)), None)
    if key is None: return
    _, azs, (a, b, c) = SWAY[key]; az, py = p['spot'].T; d = np.array([(az - x + 180) % 360 - 180 for x in azs]); g = np.exp(-(d / (13 if key == 'fringe' else 17)) ** 2) + 1e-9; g /= g.sum(0)
    on = step(a - 10, a + 45, py); low = step(b - 45, b + 45, py); p['bones'] = [('head', 1 - on)] + [(f'hair_{key}{i}_{j}', g[i] * on * (low if j else 1 - low)) for i in range(len(azs)) for j in (0, 1)]


def flip(p):
    return np.asarray(p, float) * [-1, 1]


# strands: volume, azimuth and row at root and tip, half width, distance from the volume at root and tip
WISPS = [(REAR, 87, 82, 585, 690, 2.4, -4, 5), (REAR, 107, 101, 600, 706, 2.2, -4, 5), (REAR, 129, 123, 610, 716, 2.2, -4, 5)]

# clip: the corners seen in both panels of the drawing (front x, side x, row)
CLIP = [(674, 360, 292.5), (745, 458, 274), (760, 467, 338.5), (690, 373, 356.5)]


def build(P):
    first = len(P); fr, sd = lambda p: front(p, FRINGE), lambda p: front(p, SIDE)
    # what lies under everything: a cap down to the hairline, darker hair round the nape
    ring = np.linspace(-180, 180, 49); hem = np.interp(abs(ring), [0, 35, 50, 62, 75, 100, 112, 180], [255, 262, 300, 390, 432, 440, 560, 600]); top = np.linspace(0, 1, 19)[:, None] ** 2.2
    vols = step(72, 96, abs(ring))[None, :, None]; fore = step(62, 38, abs(ring))[None, :, None]; rows = CROWN + .01 + (hem[None] - CROWN - .01) * top; q = FRINGE(ring[None], rows) * fore + SIDE(ring[None], rows) * (1 - vols - fore) + REAR(ring[None], rows) * vols; n = SIDE.normal(ring[None] + 0 * rows, rows)
    V = (q - n * (4.5 * step(200, 300, rows))[..., None]).reshape(-1, 3); az = np.broadcast_to(ring, rows.shape)
    P.add('hair_cap', V, outward(V, grid(19, 49), n.reshape(-1, 3)), 'hair', 'head', 'Hair', n.reshape(-1, 3), hair_uv(az, rows).reshape(-1, 2))
    P[-1]['uv'][:, 0] = (.5 + az / 360 * .98).ravel(); P[-1]['spot'] = np.stack([az.ravel(), rows.ravel()], -1)
    tips = lambda a, lo, hi, seed: np.array([(x, (lo if i % 2 else hi) + 9 * np.random.default_rng(seed + i).uniform(-1, 1)) for i, x in enumerate(a)])
    P_ = np.r_[78, np.linspace(92, 268, 17), 282]; sheet(P, 'hair_nape', REAR, [(78, 440), (78, 500), (78, 570)], [(282, 440), (282, 500), (282, 570)], tips(P_, 690, 655, 3), out=-22, thick=2, bulge=0, nt=6, nu=17, nh=3, shade=1); P[-1]['line'] = False
    # the big sheet round the back, from ear to ear
    a = side([(505, 130), (494, 200), (484, 290), (482, 360), (497, 415), (528, 450), (541, 500), (541, 545), (537, 598)], REAR); a = np.vstack([[(72, 112)], a[1:]])
    half = [(80, 628), (79, 664), (91, 638), (99, 660), (103, 692), (111, 652), (120, 672), (125, 703), (133, 650), (143, 676), (148, 707), (156, 652), (165, 680), (180, 714)]
    hem = np.array([tuple(a[-1])] + half + [(360 - x, y + 3 * (-1) ** i) for i, (x, y) in enumerate(half[:-1][::-1])] + [(360 - a[-1][0], a[-1][1])], float); b = np.stack([360 - a[:, 0], a[:, 1]], -1)
    sheet(P, 'hair_back', REAR, a, b, hem, bulge=0, nt=16, nu=39, nh=8, bow=1.35, thick=4, grooves=[(.13, 3), (.25, 4), (.37, 4), (.47, 3), (.58, 4), (.70, 4), (.83, 3)], curl=3)
    for i, (x0, x1, y0, y1, w, o) in enumerate([(100, 112, 150, 690, 9, 3.5), (150, 141, 135, 708, 11, 3), (205, 215, 135, 700, 12, 3), (258, 246, 150, 694, 9, 3.5), (172, 178, 300, 716, 8, 2.6)]):
        c = lambda y: x0 + (x1 - x0) * step(110, 600, np.asarray(y, float)); y = np.array([y0, 250, 400, 520, 600.]); g = np.array([.2, .75, 1, 1, .9]) * w; y[1] = max(y[1], y0 + 40)
        sheet(P, f'hair_lock{i}', REAR, np.stack([c(y) - g, y], -1), np.stack([c(y) + g, y], -1), [(c(600) - .9 * w, 600), (c(650) - .55 * w, 655), (c(700) + .3 * w, y1), (c(650) + .6 * w, 640), (c(600) + .9 * w, 600)], out=o, bulge=3, up=(y0, y0 + 120), nt=11, bow=1.3, nu=7, nh=5, curl=3)
    for s in (1, -1):                                             # short hair over the top of the ear
        q = lambda *p: np.array(p, float) * [s, 1]; sheet(P, 'hair_temple', SIDE, q((62, 300), (62, 350), (62, 405)), q((108, 300), (108, 350), (108, 405)), q((62, 405), (66, 452), (71, 428), (76, 470), (82, 436), (87, 462), (93, 440), (101, 486), (108, 405)), out=-5, bulge=0, up=(299, 300), nt=3, nu=9, nh=3, thick=2)
    # beside the face: a long lock in front of the ear, a shorter one on the cheek
    for s, nm in ((1, 'L'), (-1, 'R')):
        m = (lambda p: sd(p)) if s > 0 else (lambda p: flip(sd(p)))
        e = lambda *p: [(2 * CX - x, y) for x, y in p]          # read on her right, used for both
        A = m(e((497, 116), (440, 148), (398, 200), (372, 280), (364, 380), (361, 480), (366, 560), (372, 610))); B = side([(478, 114), (486, 150), (486, 200), (482, 270), (479, 350), (477, 430), (469, 510), (453, 590)], SIDE); B = B if s > 0 else flip(B)
        sheet(P, 'hair_side.' + nm, SIDE, B, A, np.vstack([B[-1:], B[-1:] * [.86, 0] + [0, 642], B[-1:] * [.66, 0] + [0, 690], m(e((404, 717), (388, 670), (372, 610)))]), out=2.5, bulge=4.5, nt=14, nu=9, nh=7)
        A, B = m(e((498, 118), (452, 160), (420, 220), (390, 290), (369, 360), (365, 420), (369, 470), (381, 512))), m(e((492, 117), (438, 150), (400, 205), (366, 280), (345, 350), (337, 420), (342, 480), (356, 528)))
        sheet(P, 'hair_cheek.' + nm, SIDE, B, A, m(e((356, 528), (376, 551), (403, 568), (391, 543), (381, 512))), out=4.6, bulge=3, up=(215, 310), nt=17, nu=8, nh=6)
        A = [(x, y) for x, y in ((284, 340), (263, 400), (246, 442), (233, 487), (228, 530), (233, 575), (249, 610), (290, 630))]; c = curve([((x - CX) * -K * s, yy, float(Z(y))) for (x, y), yy in zip(A, (34, 42, 50, 52, 52, 51, 49, 46))], 26); w = np.interp(np.linspace(0, 1, 26), [0, .15, .55, 1], [1, 3.6, 3.4, .2])
        V, F = tube(c, w * .62, w, [s, 0, 0], 8); u = np.tile(hair_uv(0., 450.), (len(V), 1)); p = P.add('hair_loop.' + nm, V, F, 'hair', 'head', 'Hair', None, u); p['spot'] = np.stack([np.full(len(V), 100. * s), (Z(0) - V[:, 2]) / K], -1)
    for i, (vol, a0, a1, y0, y1, w, o0, o1) in enumerate(WISPS):    # single thin strands that leave the hem
        for s, nm in ((1, 'L'), (-1, 'R')):
            t = np.linspace(0, 1, 9); y = y0 + (y1 - y0) * t; az = s * (a0 + (a1 - a0) * t ** 1.6); q = np.minimum(y, 724.); c = vol(az, q) + vol.normal(az, q) * (o0 + (o1 - o0) * t ** 1.5)[:, None]; k = np.interp(t, [0, .3, 1], [.8, 1, .06]) * w
            V, F = tube(c, k * .6, k, vol.normal(az[4:5], q[4:5])[0], 5); p = P.add(f'hair_{"side" if vol is SIDE else "lock"}_wisp{i}.{nm}', V, F, 'hair', 'head', 'Hair', None, np.tile(hair_uv(0., 450.), (len(V), 1))); p['spot'] = np.stack([np.r_[np.tile(az, 5), az[0], az[-1]], np.r_[np.tile(y, 5), y[0], y[-1]]], -1)
    for s, nm in ((1, 'L'), (-1, 'R')):                              # between fringe and cheek, seen from the side
        q = lambda *p: np.array(p, float) * [s, 1]; sheet(P, 'fringe_temple.' + nm, SIDE, q((22, 125), (24, 200), (27, 290), (28, 340)), q((50, 125), (50, 200), (51, 290), (52, 330)), q((28, 340), (33, 372), (39, 404), (41, 372), (44, 358), (48, 382), (52, 330)), out=5, bulge=3, up=(190, 270), nt=9, nu=7, nh=4)
    # fringe: outer locks first, the forked one in the middle on top
    B = [(512, 113), (470, 140), (424, 190), (392, 250), (372, 310), (367, 352)], [(518, 113), (500, 160), (478, 215), (463, 262), (455, 310), (441, 352)]
    sheet(P, 'fringe.R', FRINGE, fr(B[0]), fr(B[1]), fr([(367, 352), (372, 388), (383, 414), (405, 441), (409, 408), (415, 392), (424, 420), (433, 392), (441, 352)]), out=1, bulge=5, nt=14, nu=9, nh=6)
    B = [(546, 113), (570, 160), (590, 215), (604, 262), (610, 300), (622, 345)], [(552, 113), (604, 140), (646, 190), (677, 250), (695, 310), (699, 352)]
    sheet(P, 'fringe.L', FRINGE, fr(B[0]), fr(B[1]), fr([(622, 345), (640, 392), (664, 432), (662, 398), (668, 386), (684, 440), (692, 400), (699, 352)]), out=1, bulge=5, nt=14, nu=9, nh=6)
    B = [(520, 111), (497, 150), (476, 205), (462, 260), (459, 312), (470, 360)], [(543, 111), (566, 150), (590, 205), (605, 262), (608, 312), (599, 360)]
    sheet(P, 'fringe', FRINGE, fr(B[0]), fr(B[1]), fr([(470, 360), (486, 395), (498, 418), (508, 436), (503, 471), (518, 453), (531, 443), (542, 455), (556, 471), (546, 441), (558, 418), (571, 395), (599, 360)]), out=3.5, bulge=6, nt=15, nu=13, nh=7)
    B = [(528, 111), (505, 160), (487, 215), (478, 270), (480, 320), (485, 360)], [(531, 111), (516, 160), (503, 215), (497, 270), (500, 320), (503, 360)]
    sheet(P, 'fringe_a', FRINGE, fr(B[0]), fr(B[1]), fr([(485, 360), (488, 410), (493, 453), (500, 410), (503, 360)]), out=7.4, bulge=2, up=(170, 300), nt=13, nu=5, nh=4, thick=2.4)
    B = [(550, 113), (580, 160), (600, 210), (607, 262), (601, 310), (588, 350)], [(552, 113), (588, 160), (612, 210), (622, 262), (619, 310), (606, 350)]
    sheet(P, 'fringe_b', FRINGE, fr(B[0]), fr(B[1]), fr([(588, 350), (576, 400), (573, 447), (591, 400), (606, 350)]), out=7.6, bulge=2, up=(170, 300), nt=13, nu=5, nh=4, thick=2.4)
    # the curl on top
    c = curve([((x - CX) * K, -44 + (x - 529) * K * .9, float(Z(py))) for x, py in ((531, 130), (500, 110), (474, 84), (466, 56), (484, 36), (520, 28), (560, 36), (597, 62))], 30)      # drawn alike from the front and the side: it stands diagonally
    w = np.interp(np.linspace(0, 1, 30), [0, .15, .42, .7, 1], [1.2, 3.4, 5.6, 3.8, .15]); V, F = tube(c, w * .5, w, [.2, 0, 1.], 10); s = norm(np.gradient(c, axis=0)); across = norm([.9, -1., 0]); a = np.arange(10) * 2 * np.pi / 10
    ac = norm(np.cross(s, across)); V[:300] = (c[None] + ac[None] * (w[None, :, None] * np.cos(a)[:, None, None]) + across * (.5 * w[None, :, None] * np.sin(a)[:, None, None])).reshape(-1, 3)
    p = P.add('hair_curl', V, outward(V, F, V - np.vstack([np.tile(c, (10, 1)), c[:1], c[-1:]])), 'hair', 'head', 'Hair', None, np.tile([.5, .30], (len(V), 1))); p['spot'] = np.tile([0., 60.], (len(V), 1))
    # clip: an envelope
    q = np.array([((x - CX) * K, (y - CY) * K, float(Z(z))) for x, y, z in CLIP]); n = norm(np.cross(q[1] - q[0], q[3] - q[0])); n = n if n[0] > 0 else -n; m = q.mean(0); q = q + n * 10.5
    t = np.linspace(0, 1, 9); g = lambda e: np.array([[(q[0] * (1 - a) + q[1] * a) * (1 - b) + (q[3] * (1 - a) + q[2] * a) * b + n * e * 1. for b in t] for a in t]).reshape(-1, 3); far = np.abs(np.stack(np.meshgrid(t, t, indexing='ij'), -1).reshape(-1, 2) * 2 - 1).max(1)
    V = np.vstack([g(4.4) - n * 1.2 * step(.7, 1, far)[:, None], g(-1.5)]); F = outward(V[:81], grid(9, 9), np.tile(n, (81, 1))); rim = np.r_[np.arange(9) * 9, 72 + np.arange(1, 9), np.arange(8)[::-1] * 9 + 8, np.arange(1, 8)[::-1]]; r2 = np.roll(rim, -1); F = np.vstack([F, F[:, ::-1] + 81, outward(V, np.vstack([np.stack([rim, r2, r2 + 81], 1), np.stack([rim, r2 + 81, rim + 81], 1)]), V - m)])
    uv = np.stack(np.meshgrid(t, t, indexing='ij'), -1).reshape(-1, 2) * .96 + .02; P.add('clip', V, F, 'clip', 'head', 'Hair', norm(welded(V, F) + np.vstack([np.tile(n, (81, 1)), np.tile(-n, (81, 1))]) * .6), np.vstack([uv, uv * 0 + .06]))
    for p in P[first:]:
        if 'spot' in p: hang(p)
