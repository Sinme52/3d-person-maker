"""Face editing on a skeleton: bones move first, the skin hangs on them, flesh is shaped on top.

    bone  the field moves the skull (one bone group or all); every skin point follows the bone it lies on
    flesh the field moves the skin only, and may not sink it into the bone (see Skin.limit)
    all   the field moves skull, skin, hair and circlet together

Every slider is a displacement per unit, so a face is just {id: value} (face.json). editor_export.py writes the same
displacements for the browser editor, which therefore shows exactly what build.py makes.
Coordinates are the knight's before head.lengthen(): mm, x+ her left, y- front, z up.
"""
import json, os
import lids, muscles
from kit import *
from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
FACE = os.path.join(HERE, 'face.json')
CRANIUM, CHEEK, NASAL, UPPER, LOWER = range(5)
D = np.pi / 180


# the teeth go with a mouth that is moved or made narrower, or they would come through the lips; the lower row less, because the chin does not follow. J: 1 for the lower row
WITH = dict(mouth_z=lambda V, J: np.outer(.7 - .6 * J, [0, 0, 1]), mouth_y=lambda V, J: np.outer(.85 - .4 * J, [0, -1, 0]), mouth_w=lambda V, J: V * [.006, 0, 0], x_oor=lambda V, J: V * [-.0015, 0, 0] + [0, .008, 0],
            x_tuck=lambda V, J: np.outer(J, [0, .062, -.022]))      # the lower jaw slides back to make room for its lip


class Pts:
    """A set of points with everything the fields ask for."""

    def __init__(self, V, kind, N=None, R=None, G=None, U=None, T=None, brow=None, out=None, J=None):
        self.V = V; self.x, self.y, self.z = V.T; self.a = abs(self.x); self.s = np.tanh(self.x / 5)
        self.kind = kind; self.N = N; self.R = R; self.G = G; self.U = U; self.T = T; self.h = brow; self.out = out          # out: how far a point stands off the side of the head (ears)
        self.J = np.zeros(len(V)) if J is None else J                    # how far it goes with the lower jaw
        self.front = smoothstep(-18, -38, self.y)

    def is_(self, k):
        return (self.kind == k).astype(float)


def bump(c, a=None, y=None, z=None, p=2):
    """Round falloff: each of a, y, z is (centre, radius)."""
    q = sum(((v - k[0]) / k[1]) ** 2 for v, k in ((c.a, a), (c.y, y), (c.z, z)) if k)
    return np.exp(-q ** (p / 2))


def vec(c, x=0, y=0, z=0):
    return np.stack([np.broadcast_to(np.asarray(k, float), c.x.shape) for k in (x, y, z)], -1)


def turn(c, w, yc, zc):
    """One degree about the left-right axis: positive lifts what lies in front."""
    return vec(c, 0, (c.z - zc) * D * w, -(c.y - yc) * D * w)


# ---- masks
def eye(c):
    m = np.exp(-(((c.a - 34.5) / 27) ** 2 + ((c.z - 1567) / 15) ** 2) ** 2) * c.front
    return np.where(c.kind == 'eye', 1., m) * (c.kind != 'brow')


def orbit(c): return np.exp(-(((c.a - 35) / 31) ** 2 + ((c.z - 1567) / 23) ** 2) ** 2) * smoothstep(8, -20, c.y)
def nose(c): return smoothstep(-69, -80, c.y) * np.exp(-(c.a / 17) ** 6) * smoothstep(1519.5, 1525.5, c.z) * smoothstep(1570, 1548, c.z)
def tip(c, r=10): return np.exp(-((c.a / r) ** 2 + ((c.y + 95) / r) ** 2 + ((c.z - 1536) / r) ** 2) ** 1.5)
def ridge(c, z): return vec(c, y=-gauss(c.z, z, 4) * bump(c, a=(0, 9)) * smoothstep(-55, -68, c.y))      # a hump (or a dip) at one height of the bridge: bone and skin together, as skin that only follows the bone would smooth it away
def ala(c): return bump(c, (11, 6), (-86, 9), (1531, 7), 3)
def nostril(c): return np.exp(-(((c.a - 5.5) / 5.5) ** 2 + ((c.y + 89.5) / 7) ** 2 + ((c.z - 1528) / 5) ** 2) ** 1.5)
def mouth(c): return np.exp(-((c.a / 28) ** 2 + ((c.z - 1509) / 12) ** 2) ** 2) * smoothstep(-24, -42, c.y)
def ear(c): return 0 * c.x if c.out is None else smoothstep(1, 6, c.out) * smoothstep(10, 17, c.y) * smoothstep(64, 58, c.y) * smoothstep(1532, 1542, c.z)
def ear_seat(c):
    """The ear with the skin it sits on, fading out softly over the side of the head."""
    if c.out is None: return 0 * c.x
    return np.maximum(ear(c), smoothstep(2.0, 1.0, np.hypot((c.y - 32) / 24, (c.z - 1568) / 32)) * smoothstep(40, 52, c.a) * (c.kind == 'skin'))
def gonion(c): return gauss(c.y, 0, 23) * smoothstep(1562, 1514, c.z)
def chin(c): return smoothstep(2, -50, c.y) * smoothstep(1512, 1490, c.z)


def nares(c):
    if c.R is None:
        return vec(c)
    return c.R * [.77, .82, .72]


def brows(c, dx, dz):
    """Slide the eyebrows over the forehead."""
    b = c.is_('brow')
    if c.h is None or not b.any():
        return vec(c)
    i = np.flatnonzero(b); q = c.V[i]; d = np.stack([np.broadcast_to(k, c.x.shape)[i] for k in (dx, dz)], -1)
    y = c.h(q[:, [0, 2]] + 3 * d) - c.h(q[:, [0, 2]])
    out = vec(c); out[i] = np.stack([d[:, 0], np.nan_to_num(y) / 3, d[:, 1]], -1)
    return out


def groove(c):
    """Distance to the line from the side of the nose to the mouth corner."""
    p, q = np.array([15., 1531]), np.array([26., 1510]); w = np.stack([c.a, c.z], -1) - p; e = q - p
    t = np.clip(w @ e / (e @ e), 0, 1)
    return np.exp(-(np.linalg.norm(w - t[:, None] * e, axis=1) / 2.4) ** 2) * np.sin(np.pi * np.clip(.12 + .88 * t, 0, 1)) ** .5 * c.front


def neck(c):
    """Neck below the jaw, and the part of a garment that lies round it."""
    if (c.kind == 'cloth').any():
        return smoothstep(1402, 1434, c.z) * smoothstep(118, 66, np.hypot(c.x, c.y - 17)) * (c.kind == 'cloth')
    t = np.interp(c.y, [-40, -20, 20, 60], [1468, 1476, 1496, 1524])
    return smoothstep(t + 14, t - 26, c.z) * smoothstep(-52, -14, c.y) * (c.kind == 'skin')


def nod(c):
    """The head turned up about the joint on top of the spine, per degree. The neck takes it up below a plane from the throat to the nape."""
    t = np.pi / 180 * smoothstep(-48, 2, c.z - np.interp(c.y, [-60, 60], [1462, 1528])) * (c.kind != 'cloth')
    return vec(c, y=t * (c.z - 1540), z=-t * (c.y - 16))


def lash(c):
    """From each point of the lash lines to the nearest place on the edge of the lids."""
    out = vec(c); i = np.flatnonzero(c.kind == 'lash')
    if not len(i):
        return out
    import head
    rim = np.vstack([q + [0, dz] for q, dz in zip(head.eye_outline(400)[1:], (.3, -.2))])
    q = np.stack([c.a[i], c.z[i]], -1); d, k = cKDTree(rim).query(q); t = rim[k]
    near = d < 2.2                                                       # the lash's own points by the rim know its depth
    for s in (1, -1):
        m = near & (np.sign(c.x[i]) == s); y = c.y[i][m][cKDTree(q[m]).query(t, 4)[1]].mean(1)
        n = np.sign(c.x[i]) == s; out[i[n]] = np.stack([(t[n, 0] - q[n, 0]) * s, y[n] - c.y[i][n], t[n, 1] - q[n, 1]], -1)
    return out


PARTS_JA = [['look', 'キャラ'], ['expr', '表情'], ['muscle', '筋肉'], ['all', '全体'], ['head', '額・頭'], ['brow', '眉'], ['eye', '目'], ['lash', 'まつ毛・目元'], ['nose', '鼻'], ['cheek', '頬'], ['mouth', '口'], ['jaw', 'あご・エラ'], ['ear', '耳']]
B, M, A = 'bone', 'flesh', 'all'
LO, NOTLO = (LOWER,), (CRANIUM, CHEEK, NASAL, UPPER)
# id, part, label, low, high, unit, layer, field per unit, bone groups
P = [
    ('len', 'all', '顔の長さ', -10, 10, '%', A, lambda c: vec(c, z=.01 * np.where(c.z > 1474, np.minimum(c.z - 1545, 75 + .15 * (c.z - 1620)), -71 * smoothstep(1436, 1474, c.z)))),
    ('width', 'all', '顔の幅', -10, 10, '%', A, lambda c: vec(c, x=.01 * c.x * smoothstep(1440, 1485, c.z))),
    ('neck_w', 'all', '首の太さ', -25, 30, '%', A, lambda c: vec(c, x=.01 * c.x * neck(c), y=.01 * (c.y - 17) * neck(c))),
    ('shoulder', 'all', '肩幅', -20, 20, '%', A, lambda c: vec(c, x=.01 * c.x * smoothstep(45, 150, c.a) * (c.kind == 'cloth'))),
    ('nod', 'all', '顔の上下の向き', -12, 12, '°', A, nod),
    ('fat', 'all', '皮膚の厚み（全体の肉付き）', -40, 40, '%', M, lambda c: vec(c) if c.U is None else c.U * (.01 * c.T)[:, None]),
    ('head_w', 'head', '頭の幅', -8, 8, '%', A, lambda c: vec(c, x=.01 * c.x * smoothstep(1575, 1612, c.z))),
    ('forehead', 'head', '額の出っ張り', -8, 8, 'mm', B, lambda c: vec(c, y=-gauss(c.z, 1622, 24) * smoothstep(-5, -55, c.y)), NOTLO),
    ('browridge', 'head', '眉の上の骨の出っ張り', -5, 5, 'mm', B, lambda c: vec(c, y=-gauss(c.z, 1587, 8) * bump(c, a=(20, 26), p=4) * smoothstep(-20, -50, c.y)), NOTLO),
    ('temple', 'head', 'こめかみの肉', -5, 5, 'mm', M, lambda c: vec(c) if c.N is None else c.N * (bump(c, y=(-22, 20), z=(1592, 15)) * smoothstep(46, 58, c.a))[:, None]),
    ('orbit_x', 'eye', '目の骨の間隔', -4, 4, 'mm', B, lambda c: vec(c, x=c.s * orbit(c)), NOTLO),
    ('orbit_z', 'eye', '目の骨の高さ', -5, 5, 'mm', B, lambda c: vec(c, z=orbit(c)), NOTLO),
    ('orbit_s', 'eye', '目の骨の穴の大きさ', -15, 15, '%', B, lambda c: vec(c, x=.01 * (c.a - 35) * np.sign(c.x) * orbit(c), z=.01 * (c.z - 1567) * orbit(c)), NOTLO),
    ('orbit_y', 'eye', '目のくぼみの深さ', -4, 4, 'mm', B, lambda c: vec(c, y=orbit(c) * smoothstep(8, 20, c.a)), NOTLO),
    ('eye_s', 'eye', '目の大きさ', -20, 20, '%', M, lambda c: vec(c, x=.01 * (c.a - 34.5) * np.sign(c.x) * eye(c), z=.01 * (c.z - 1567) * eye(c))),
    ('eye_open', 'eye', '目の縦の開き', -35, 30, '%', M, lambda c: vec(c, z=.01 * (c.z - 1565.5) * eye(c))),
    ('eye_w', 'eye', '目の横幅', -12, 12, '%', M, lambda c: vec(c, x=.01 * (c.a - 34.5) * np.sign(c.x) * eye(c))),
    ('eye_tilt', 'eye', '目尻の角度', -10, 10, '°', M, lambda c: vec(c, x=-(c.z - 1567) * D * np.sign(c.x) * eye(c), z=(c.a - 34.5) * D * eye(c))),
    ('eye_x', 'eye', '目の間隔', -4, 4, 'mm', M, lambda c: vec(c, x=np.sign(c.x) * eye(c) * smoothstep(6, 14, c.a))),
    ('eye_z', 'eye', '目の位置（上下）', -4, 4, 'mm', M, lambda c: vec(c, z=eye(c) * smoothstep(6, 14, c.a))),
    ('iris', 'eye', '瞳の大きさ', -34, 18, '%', M, None),
    ('lash_s', 'lash', '線の太さ', -90, 30, '%', M, lambda c: -.01 * lash(c)),
    ('lid', 'eye', 'まぶたの厚み', -2, 2, 'mm', M, lambda c: vec(c, y=-gauss(c.z, 1579, 2.4) * bump(c, a=(37, 20), p=4) * c.front * c.is_('skin'))),
    ('bag', 'eye', '涙袋', 0, 2.5, 'mm', M, lambda c: vec(c, y=-gauss(c.z, 1555.5, 1.9) * bump(c, a=(34, 14), p=4) * c.front * c.is_('skin'))),
    ('brow_z', 'brow', '眉の高さ', -5, 5, 'mm', M, lambda c: brows(c, 0, 1)),
    ('brow_x', 'brow', '眉の間隔', -4, 4, 'mm', M, lambda c: brows(c, np.sign(c.x), 0)),
    ('brow_t', 'brow', '眉の角度', -12, 12, '°', M, lambda c: brows(c, -(c.z - 1587) * D * np.sign(c.x), (c.a - 34) * D)),
    ('brow_h', 'brow', '眉の太さ', -50, 60, '%', M, lambda c: brows(c, 0, .01 * (c.z - np.interp(c.a, [13.3, 18.5, 28.5, 38.2, 43, 48, 53, 58.5], [1579.8, 1582.8, 1587, 1591.2, 1592.9, 1593.3, 1592.2, 1589.8])))),
    ('brow_a', 'brow', '眉の山の高さ', -3, 3, 'mm', M, lambda c: brows(c, 0, gauss(c.a, 44, 9))),
    ('nasion', 'nose', '鼻の付け根の高さ', -5, 10, 'mm', B, lambda c: vec(c, y=-gauss(c.z, 1566, 8) * bump(c, a=(0, 11)) * smoothstep(-40, -58, c.y)), NOTLO),
    ('bridge', 'nose', '鼻筋の高さ', -5, 10, 'mm', B, lambda c: vec(c, y=-gauss(c.z, 1551, 7) * bump(c, a=(0, 10)) * smoothstep(-55, -68, c.y)), NOTLO),
    ('hump_u', 'nose', '鼻筋の盛り上がり（上）', -5, 8, 'mm', A, lambda c: ridge(c, 1559.5)),
    ('hump_m', 'nose', '鼻筋の盛り上がり（中央）', -5, 8, 'mm', A, lambda c: ridge(c, 1552.5)),
    ('hump_l', 'nose', '鼻筋の盛り上がり（下）', -5, 6, 'mm', A, lambda c: ridge(c, 1545.5)),
    ('nasal_w', 'nose', '鼻筋の幅', -3, 3, 'mm', B, lambda c: vec(c, x=c.s * gauss(c.a, 8, 5) * gauss(c.z, 1554, 11) * smoothstep(-52, -64, c.y)), NOTLO),
    ('nose_z', 'nose', '鼻の位置（上下）', -3.5, 4, 'mm', M, lambda c: vec(c, z=nose(c))),
    ('nose_y', 'nose', '鼻の高さ（前後）', -5, 7, 'mm', M, lambda c: vec(c, y=-nose(c) * smoothstep(1562, 1536, c.z) * smoothstep(-74, -92, c.y))),
    ('tip_z', 'nose', '鼻の頭の位置（上下）', -4, 4, 'mm', M, lambda c: vec(c, z=tip(c, 12))),
    ('tip_y', 'nose', '鼻の頭の出っ張り', -4, 4, 'mm', M, lambda c: vec(c, y=-tip(c, 11))),
    ('tip_t', 'nose', '鼻の頭の角度（上向き）', -14, 14, '°', M, lambda c: turn(c, nose(c) * smoothstep(1550, 1538, c.z) * smoothstep(-80, -88, c.y), -80, 1531)),
    ('tip_s', 'nose', '鼻の頭の大きさ', -35, 40, '%', M, lambda c: (c.V - [0, -90, 1536.5]) * [.01, .008, .01] * tip(c, 12)[:, None]),
    ('tip_p', 'nose', '鼻の頭のとがり', 0, 100, '%', M, lambda c: vec(c, x=-.0045 * c.x * tip(c, 11), y=-.022 * np.exp(-(c.a / 4) ** 2) * gauss(c.z, 1537, 4) * smoothstep(-86, -95, c.y))),
    ('tip_q', 'nose', '鼻の頭の四角さ', 0, 100, '%', M, lambda c: vec(c, x=c.s * .018 * gauss(c.a, 6, 3) * tip(c, 13), y=.016 * np.exp(-(c.a / 3.4) ** 2) * gauss(c.z, 1536.5, 5) * smoothstep(-88, -96, c.y))),
    ('tip_c', 'nose', '鼻の頭の割れ', 0, 2, 'mm', M, lambda c: vec(c, y=np.exp(-(c.a / 1.5) ** 2) * gauss(c.z, 1535, 4.5) * smoothstep(-88, -95, c.y))),
    ('ala_w', 'nose', '小鼻の広がり', -4, 4, 'mm', M, lambda c: vec(c, x=c.s * ala(c))),
    ('ala_z', 'nose', '小鼻の高さ', -3, 3, 'mm', M, lambda c: vec(c, z=ala(c))),
    ('ala_s', 'nose', '小鼻のふくらみ', -2.5, 2.5, 'mm', M, lambda c: vec(c) if c.N is None else c.N * ala(c)[:, None]),
    ('nos_s', 'nose', '鼻の穴の大きさ', -50, 80, '%', M, lambda c: vec(c, x=.01 * (c.a - 5.5) * np.sign(c.x) * nostril(c), y=.01 * (c.y + 89.5) * nostril(c))),
    ('nos_d', 'nose', '鼻の穴の深さ', 0, 70, '%', M, lambda c: .01 * nares(c)),
    ('col', 'nose', '鼻柱の下がり', -2.5, 2.5, 'mm', M, lambda c: vec(c, z=-np.exp(-(c.a / 3) ** 2) * gauss(c.z, 1528.5, 3) * gauss(c.y, -89, 4.5))),
    ('zyg_w', 'cheek', '頬骨の幅', -6, 6, 'mm', B, lambda c: vec(c, x=c.s * bump(c, y=(-12, 34), z=(1556, 18)) * smoothstep(20, 45, c.a)), NOTLO),
    ('zyg_y', 'cheek', '頬骨の前への張り', -5, 5, 'mm', B, lambda c: vec(c, y=-bump(c, a=(44, 20), z=(1546, 13)) * smoothstep(0, -30, c.y)), NOTLO),
    ('zyg_z', 'cheek', '頬骨の高さ', -5, 5, 'mm', B, lambda c: vec(c, z=bump(c, a=(52, 24), z=(1550, 16)) * smoothstep(18, -8, c.y)), NOTLO),
    ('cheek', 'cheek', '頬の肉（こけ・ふくらみ）', -6, 6, 'mm', M, lambda c: vec(c) if c.N is None else c.N * (bump(c, y=(-26, 26), z=(1524, 17)) * smoothstep(20, 38, c.a))[:, None]),
    ('apple', 'cheek', '頬の高い所の肉', -4, 4, 'mm', M, lambda c: vec(c) if c.N is None else c.N * (bump(c, a=(35, 15), z=(1543, 9)) * c.front)[:, None]),
    ('fold', 'cheek', 'ほうれい線', 0, 1.4, 'mm', M, lambda c: vec(c) if c.N is None else -c.N * groove(c)[:, None]),
    ('maxilla', 'mouth', '上あごの骨の出っ張り', -4, 4, 'mm', B, lambda c: vec(c, y=-gauss(c.z, 1519, 11) * bump(c, a=(0, 30), p=4) * smoothstep(-25, -50, c.y)), (UPPER,)),
    ('mouth_z', 'mouth', '口の位置（上下）', -4, 4, 'mm', M, lambda c: vec(c, z=mouth(c))),
    ('mouth_w', 'mouth', '口の幅', -25, 30, '%', M, lambda c: vec(c, x=.011 * c.x * mouth(c))),
    ('mouth_y', 'mouth', '口元の出っ張り', -4, 4, 'mm', M, lambda c: vec(c, y=-mouth(c))),
    ('lip_u', 'mouth', '上唇の厚み', -2.5, 3.5, 'mm', M, lambda c: vec(c, y=-.45 * gauss(c.z, 1512.5, 2.3) * np.exp(-(c.a / 17) ** 4) * c.front, z=smoothstep(1509, 1514, c.z) * smoothstep(1523, 1515, c.z) * np.exp(-(c.a / 17) ** 4) * c.front)),
    ('lip_l', 'mouth', '下唇の厚み', -2.5, 3.5, 'mm', M, lambda c: vec(c, y=-.45 * gauss(c.z, 1504.5, 2.6) * np.exp(-(c.a / 16) ** 4) * c.front, z=-smoothstep(1508.5, 1502, c.z) * smoothstep(1490, 1499, c.z) * np.exp(-(c.a / 16) ** 4) * c.front)),
    ('corner', 'mouth', '口角の上がり', -3, 3, 'mm', M, lambda c: vec(c, z=gauss(c.a, 22, 7) * gauss(c.z, 1510.5, 7) * c.front)),
    ('bow', 'mouth', '上唇の山', -1, 1.2, 'mm', M, lambda c: vec(c, z=(np.exp(-((c.a - 5) / 3) ** 2) - .8 * np.exp(-(c.a / 2.4) ** 2)) * gauss(c.z, 1513.5, 2.8) * c.front)),
    ('philtrum', 'mouth', '人中の深さ', 0, 1.2, 'mm', M, lambda c: vec(c, y=(np.exp(-(c.a / 2.2) ** 2) - .45 * np.exp(-((c.a - 4.6) / 1.9) ** 2)) * gauss(c.z, 1519, 3.2) * c.front)),
    ('jaw_w', 'jaw', '下あご全体の幅', -12, 12, '%', B, lambda c: vec(c, x=.01 * c.x * smoothstep(1570, 1520, c.z)), LO),
    ('gon_w', 'jaw', 'エラの張り', -8, 8, 'mm', B, lambda c: vec(c, x=c.s * gonion(c)), LO),
    ('gon_z', 'jaw', 'エラの高さ', -8, 8, 'mm', B, lambda c: vec(c, z=gonion(c)), LO),
    ('gon_y', 'jaw', 'エラの前後', -8, 8, 'mm', B, lambda c: vec(c, y=gonion(c)), LO),
    ('chin_y', 'jaw', 'あご先の出っ張り', -8, 8, 'mm', B, lambda c: vec(c, y=-chin(c)), LO),
    ('chin_z', 'jaw', 'あご先の長さ', -8, 8, 'mm', B, lambda c: vec(c, z=-chin(c)), LO),
    ('chin_w', 'jaw', 'あご先の幅', -7, 8, 'mm', B, lambda c: vec(c, x=c.s * smoothstep(0, 12, c.a) * smoothstep(42, 18, c.a) * smoothstep(-20, -46, c.y) * smoothstep(1508, 1490, c.z)), LO),
    ('pad', 'jaw', 'あご先の肉', -4, 4, 'mm', M, lambda c: vec(c) if c.N is None else c.N * (bump(c, a=(0, 15), z=(1486, 9)) * smoothstep(-40, -56, c.y))[:, None]),
    ('chin_c', 'jaw', 'あご先の割れ', 0, 2, 'mm', M, lambda c: vec(c, y=np.exp(-(c.a / 1.9) ** 2) * gauss(c.z, 1486, 4.5) * smoothstep(-55, -62, c.y))),
    ('jowl', 'jaw', 'フェイスラインのたるみ', 0, 4, 'mm', M, lambda c: vec(c) if c.N is None else (c.N * [.8, .6, .5] - [0, 0, .5]) * (bump(c, y=(-36, 17), z=(1494, 11)) * smoothstep(18, 28, c.a))[:, None]),
    ('under', 'jaw', 'あご下の肉', -5, 8, 'mm', M, lambda c: vec(c, z=-np.exp(-(c.a / 26) ** 2) * gauss(c.y, -30, 15) * smoothstep(1500, 1486, c.z) * smoothstep(1462, 1474, c.z))),
    ('ear_s', 'ear', '耳の大きさ', -25, 25, '%', M, lambda c: (c.V - np.stack([np.sign(c.x) * 69, 0 * c.x + 24, 0 * c.x + 1567], -1)) * .01 * ear_seat(c)[:, None]),
    ('ear_z', 'ear', '耳の位置（上下）', -6, 6, 'mm', M, lambda c: vec(c, z=ear_seat(c))),
    ('ear_y', 'ear', '耳の位置（前後）', -5, 6, 'mm', M, lambda c: vec(c, y=ear_seat(c))),
    ('ear_o', 'ear', '耳の立ち', -4, 10, 'mm', M, lambda c: vec(c, x=np.sign(c.x) * ear(c) * smoothstep(18, 44, c.y))),
    ('ear_t', 'ear', '耳の傾き', -12, 12, '°', M, lambda c: vec(c, y=(c.z - 1560) * D * ear_seat(c), z=-(c.y - 24) * D * ear_seat(c))),
    ('ear_p', 'ear', '耳のとがり', 0, 22, 'mm', M, lambda c: vec(c, y=(.45 + .03 * (36 - c.y)) * ear(c) * smoothstep(1572, 1599, c.z) ** 1.4, z=ear(c) * smoothstep(1572, 1599, c.z) ** 1.4)),
    ('lobe', 'ear', '耳たぶ', -3, 5, 'mm', M, lambda c: vec(c, z=-ear(c) * smoothstep(1558, 1546, c.z))),
]
P += lids.SHAPE + lids.DRAWN + muscles.GROW + muscles.SQUEEZE
P = [dict(zip(('id', 'part', 'label', 'lo', 'hi', 'unit', 'layer', 'f', 'g'), p + (None,) * (9 - len(p)))) for p in P]

# types of build: each moves many of the sliders above at once, per 100 %
MACROS = [
    dict(id='male', part='look', label='男性らしさ', lo=0, hi=120, unit='%', mix=dict(
        width=2, len=2, neck_w=22, shoulder=15, browridge=4, forehead=-2, nasion=1, bridge=2.2, nasal_w=1.2, nose_y=1, tip_s=10, tip_q=25, ala_w=1.3, nos_s=8, eye_s=-9, eye_open=-11, iris=-4, lash_s=-85, brow_z=-3.4,
        brow_h=38, brow_a=-1.6, brow_t=-3, zyg_w=1.5, cheek=-2, apple=-1.2, mouth_w=9, lip_u=-1.2, lip_l=-1, bow=-.4, jaw_w=8, gon_w=3.5, gon_z=-3.5, chin_w=5.5, chin_z=3.5, chin_y=2, ear_s=7)),
    dict(id='child', part='look', label='幼さ', lo=0, hi=120, unit='%', mix=dict(
        len=-8, width=4, head_w=2.5, neck_w=-15, shoulder=-30, brow_t=-4, forehead=4, browridge=-2.5, eye_s=16, eye_z=-1.5, iris=9, lash_s=-35, nasion=-2, bridge=-3.2, nose_y=-2.6, nose_z=1.2, tip_t=6, tip_s=-8, ala_w=-1.2, brow_h=-12, brow_a=-1,
        zyg_y=-1, cheek=3.6, apple=1.5, mouth_w=-13, jaw_w=-4, gon_w=-2, gon_z=2.5, chin_z=-4.5, chin_y=-1.5, chin_w=3, pad=1, ear_s=5)),
    dict(id='old', part='look', label='年齢', lo=0, hi=120, unit='%', mix=dict(
        fold=1.8, bag=2.6, temple=-4, cheek=-3.4, apple=-2, jowl=5, under=6, eye_open=-15, eye_tilt=-5, eye_s=-4, lash_s=-60, brow_z=-1, brow_t=-5, brow_h=-12, lip_u=-1.7, lip_l=-1.5, corner=-2.4, tip_z=-1.8, tip_s=12, nos_s=8, ear_s=10, lobe=3.5, orbit_y=2.2, neck_w=-5)),
]


def expand(values):
    """Slider values with the types of build worked in."""
    v = {k: x for k, x in values.items() if x}
    for m in MACROS:
        t = v.pop(m['id'], 0) / 100
        for k, x in m['mix'].items() if t else ():
            v[k] = v.get(k, 0) + t * x
    c = min(1, max(0, v.get('x_lid', 0) / 100))
    for k in ('eu_i', 'eu_m', 'eu_o') if c else ():                 # a shut lid follows the line of the lower one
        v[k] = (1 - c) * v.get(k, 0) + c * v.get(k.replace('u', 'l'), 0)
    if v.get('ec_ox', 0) < 0: v['ec_ox'] *= 1 - .8 * c             # and a corner drawn in for the open eye would leave a gap
    if 'lash_s' in v: v['lash_s'] = max(-88, v['lash_s'])             # several types of build together must not turn the lashes inside out
    return v


def character(d):
    """{values, look} from a saved face; older ones are the bare values."""
    return dict(values=d['values'], look=d.get('look') or {}) if 'values' in d else dict(values=d, look={})


PRESETS = [
    ['expr', '表情を選ぶ', muscles.EXPRESSIONS],
    ['muscle', '発達の型', [['標準', {}], ['鍛えた顔', {'m_mass': 70, 'm_temp': 45, 'm_scm': 80, 'm_corr': 35, 'm_ment': 30}], ['噛む力が強い', {'m_mass': 100, 'm_temp': 80}], ['笑いなれた顔', {'m_zyg': 80, 'm_ooc': 60, 'm_riso': 50}], ['衰えた顔', {'m_mass': -45, 'm_temp': -50, 'm_zyg': -50, 'm_oor': -45, 'm_scm': -30}]]],
    ['nose', '鼻筋の型', [['標準', {}], ['わし鼻', {'nasion': 2, 'hump_u': 3, 'hump_m': 5.5, 'hump_l': 2.5}], ['段鼻', {'nasion': 1, 'hump_u': 5, 'hump_m': 2.5}], ['高く通った', {'nasion': 6, 'hump_u': 3.5, 'hump_m': 2.5, 'hump_l': 1}],
                      ['ゆるい反り', {'hump_u': -.4, 'hump_m': -1.2, 'hump_l': -1}], ['強い反り', {'hump_u': -1, 'hump_m': -2.6, 'hump_l': -2.2}]]],
    ['nose', '鼻の頭の型', [['標準', {}], ['丸い', {'tip_s': 24, 'tip_q': 10}], ['細くとがった', {'tip_s': -18, 'tip_p': 85}], ['四角い', {'tip_s': 8, 'tip_q': 90}],
                          ['上向き', {'tip_t': 11, 'tip_z': 1, 'bridge': -1.5}], ['下向き', {'tip_t': -11, 'tip_z': -1.5, 'bridge': 2.5}], ['割れた', {'tip_s': 14, 'tip_q': 45, 'tip_c': 1.6}]]],
    ['nose', '小鼻と鼻の穴の型', [['標準', {}], ['小さい', {'ala_w': -2.2, 'nos_s': -30}], ['横に広い', {'ala_w': 3.2, 'ala_s': .8, 'nos_s': 45, 'nos_d': 60}], ['縦に高い', {'ala_w': -1, 'ala_z': 2, 'nos_s': 20, 'nos_d': 60}]]],
    ['eye', '目の形', [['標準', {}], ['丸い', {'eye_open': 24, 'eye_w': -5}], ['切れ長', {'eye_open': -18, 'eye_w': 8, 'eye_tilt': 3}], ['つり目', {'eye_tilt': 7}], ['たれ目', {'eye_tilt': -8, 'eye_open': 6}]]],
    ['eye', '目の縁の形', [['標準', {}], ['アーモンド', {'eu_o': -1, 'ec_oz': -.6, 'el_i': .4, 'ec_ox': 1}], ['ぱっちり', {'eu_m': 1.6, 'el_m': -.8}], ['猫目', {'eu_o': 1, 'ec_oz': 1.8, 'el_o': .8, 'ec_ox': 1.5}], ['ジト目', {'eu_i': -.8, 'eu_m': -3, 'eu_o': -2, 'el_m': .5}], ['伏し目がち', {'eu_i': -1, 'eu_m': -2, 'eu_o': -2.2, 'ec_oz': -1.5, 'hood': .8}], ['切れ長', {'eu_m': -1.2, 'el_m': .8, 'ec_ox': 3, 'ec_oz': .6, 'ec_ix': .8}]]],
    ['lash', '目元の化粧', [['なし', {}], ['ナチュラル', {'ln_w': .4, 'ln_s': 50, 'sh_k': 18, 'fd_k': 25}], ['くっきり', {'ln_w': 1, 'ln_x': 4, 'lk_w': .4, 'sh_k': 25, 'fd_k': 40, 'll_len': 20, 'll_n': 20}], ['スモーキー', {'ln_w': 1, 'ln_s': 80, 'lk_w': .5, 'sh_k': 75, 'sh_h': 10, 'sb_k': 55, 'fd_k': 30, 'll_n': 30}], ['猫目ライン', {'ln_w': 1.3, 'ln_x': 8, 'ln_a': 12, 'sh_k': 12, 'll_out': 60}]]],
    ['mouth', '口の形', [['標準', {}], ['薄い唇', {'lip_u': -1.4, 'lip_l': -1.6}], ['ふっくら', {'lip_u': 1.6, 'lip_l': 1.8, 'bow': .6}], ['小さい口', {'mouth_w': -20}], ['ほほえみ', {'corner': 2.4, 'mouth_w': 6}]]],
    ['cheek', '頬の型', [['標準', {}], ['ふっくら', {'cheek': 3.5, 'apple': 1.5}], ['すっきり', {'cheek': -2.2}], ['高い頬骨', {'zyg_w': 2.5, 'zyg_y': 2.5, 'cheek': -1.5}]]],
    ['jaw', 'あご先の型', [['標準', {}], ['細い', {'chin_w': -4.5, 'chin_z': 1.5}], ['丸い', {'chin_w': 2.5, 'chin_z': -1.5, 'pad': 1.5}], ['四角い', {'chin_w': 7, 'pad': -.5}], ['割れた', {'chin_w': 3, 'chin_c': 1.5}]]],
    ['ear', '耳の型', [['標準', {}], ['小さい', {'ear_s': -18}], ['立ち耳', {'ear_o': 7}], ['エルフ', {'ear_p': 20, 'ear_t': 4}]]],
]


def skull():
    d = np.load(os.path.join(HERE, 'skull.npz'))
    return d['V'].astype(float), d['F'], d['G']


class Skin:
    """Attaches points to the skull: weights over the bone they lie on, tissue depth and how far flesh may sink."""

    def __init__(self, V, B, BF, n=14000, k=170, wide=11.0):
        q = B[BF]; t = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
        rng = np.random.default_rng(3); f = np.searchsorted(np.cumsum(t) / t.sum(), (np.arange(n) + .5) / n).clip(max=len(t) - 1)
        u = np.sqrt(rng.random(n)); v = rng.random(n)
        self.tri, self.bary = BF[f], np.stack([1 - u, u * (1 - v), u * v], -1)      # evenly spread samples, whatever the mesh
        X = self.sample(B)
        d, self.i = cKDTree(X).query(V, k)
        w = np.exp(-((d ** 2 - d[:, :1] ** 2) / (2 * wide ** 2))) * smoothstep(d[:, -1:], .75 * d[:, -1:], d)
        self.w = w / w.sum(1, keepdims=True)
        self.hold = smoothstep(55, 28, d[:, 0]) * smoothstep(1444, 1472, V[:, 2])       # the neck lets go
        near = np.einsum('nk,nkc->nc', self.w, X[self.i])
        self.U = norm(V - near); self.T = np.linalg.norm(V - near, axis=1)
        free = (self.T > 24) | (self.hold < .5)
        self.limit = np.where(free, 999., .6 * self.T); self.free = free

    def sample(self, d):
        return np.einsum('nk,nkc->nc', self.bary, d[self.tri])

    def follow(self, d):
        return np.einsum('nk,nkc->nc', self.w, self.sample(d)[self.i]) * self.hold[:, None]


class Rig:
    """All points of the head, and the displacement of each per unit of each slider."""

    def __init__(self, parts, extra=None):
        """parts: kit parts of the head. extra: use this skull (V, F, G) instead of skull.npz."""
        self.B, self.BF, self.G = extra or skull()
        kind = {'face': 'skin'}
        K = [np.full(len(p['V']), p.get('kind') or ('skin' if p['name'] == 'face' else p['name'].split('.')[0].split('_')[0] if p['group'] == 'Head' else 'hair')) for p in parts]
        self.parts = parts; self.V = np.concatenate([p['V'] for p in parts]); self.kind = np.concatenate(K)
        self.at = np.cumsum([0] + [len(p['V']) for p in parts])
        self.on = np.flatnonzero(~np.isin(self.kind, ['hair', 'cloth'])); n = len(self.on); V = self.V[self.on]
        self.skin = Skin(V, self.B, self.BF); self.skin.limit[np.isin(self.kind[self.on], ['teeth', 'tongue'])] = 999.          # not flesh: no bone holds up the tongue, and a tooth moves whole
        N, R = np.zeros((n, 3)), np.zeros((n, 3)); o = 0
        for p, k in zip(parts, K):
            if k[0] == 'skin':
                N[o:o + len(k)] = normals(p['V'], p['F']); R[o:o + len(k)] = p['R0'] - p['R']
                f = p['V'][(abs(p['V'][:, 0]) < 72) & (p['V'][:, 1] < -10) & (p['V'][:, 2] > 1572) & (N[o:o + len(k), 1] < -.1)]
                h = LinearNDInterpolator(f[:, [0, 2]], f[:, 1])
            if k[0] not in ('hair', 'cloth'):
                o += len(k)
        c = Pts(V, self.kind[self.on])
        T = np.minimum(self.skin.T, 13) * smoothstep(14, -30, V[:, 1]) * smoothstep(1466, 1486, V[:, 2]) * smoothstep(1572, 1536, V[:, 2])
        T *= (1 - eye(c)) * (1 - .8 * mouth(c)) * (1 - bump(c, a=(0, 19), y=(-90, 26), z=(1538, 22), p=6)) * (c.kind == 'skin')
        # side of the head without the ears, as half width over (y, z)
        a, y, z = abs(V[:, 0]), V[:, 1], V[:, 2]
        k = (self.kind[self.on] == 'skin') & (N[:, 0] * np.sign(V[:, 0]) > .5) & (y > -30) & (y < 95) & (z > 1505) & (z < 1650) & ((y < 8) | (y > 66) | (z > 1612) | (z < 1524))
        q = np.flatnonzero(k); q = q[:: max(1, len(q) // 1500)]
        side = RBFInterpolator(np.stack([y, z], -1)[q], a[q], smoothing=20, neighbors=None)
        out = np.zeros(n); m = (self.kind[self.on] == 'skin') & (a > 45) & (y > 5) & (y < 70) & (z > 1525) & (z < 1612)
        out[m] = a[m] - side(np.stack([y, z], -1)[m])
        self.c = Pts(V, self.kind[self.on], N, R, U=self.skin.U, T=T, brow=h, out=out, J=np.concatenate([p.get('J', np.zeros(len(p['V']))) for p in parts])[self.on])
        self.c.low = np.concatenate([np.full(len(p['V']), p['name'].startswith('lash_low')) for p in parts])[self.on]
        self.isskin = np.flatnonzero(self.kind[self.on] == 'skin'); self.rider = np.flatnonzero(np.isin(self.kind[self.on], ['brow', 'lash']))
        d, i = cKDTree(V[self.isskin]).query(V[self.rider], 5); w = 1 / (d + .3); self.ride = w / w.sum(1, keepdims=True), i
        self.cb = Pts(self.B, np.full(len(self.B), 'bone'), G=self.G, J=(self.G == LOWER) * 1.)
        self.solid = [(p, slice(self.at[i], self.at[i + 1])) for i, p in enumerate(parts) if p['name'] in ('teeth', 'tongue')]; self.floor = np.flatnonzero((self.G == LOWER) & (abs(self.B[:, 0]) < 28) & (self.B[:, 1] < -30))
        off = self.kind == 'hair'
        self.ch = Pts(self.V[off], self.kind[off]); self.off = np.flatnonzero(off)
        on = self.kind == 'cloth'; self.cc = Pts(self.V[on], self.kind[on]) if on.any() else None; self.clad = np.flatnonzero(on)

    def delta(self, p):
        """Displacement per unit: bones, head points."""
        out = np.zeros_like(self.V); b = np.zeros_like(self.B)
        if p['f'] is None:
            return b, out
        if p['layer'] == B:
            b = p['f'](self.cb) * np.isin(self.G, p['g'])[:, None]
            out[self.on] = self.skin.follow(b)
            if p['id'] == 'forehead':
                out[self.off] = p['f'](self.ch)
        elif p['layer'] == A:
            b = p['f'](self.cb); out[self.on] = p['f'](self.c); out[self.off] = p['f'](self.ch)
            if self.cc and p['id'] in CLOTH:
                out[self.clad] = p['f'](self.cc)
        else:
            out[self.on] = p['f'](self.c)
            if p['part'] in ('muscle', 'expr'):      # brows and lashes ride on the skin; the lashes also know how lids close
                w, i = self.ride; d = np.einsum('nk,nkc->nc', w, out[self.on[self.isskin]][i]); k = self.kind[self.on[self.rider]]
                own = np.isin(k, ['lash']) & (p['id'] in ('x_lid', 'x_ooc', 'x_lift')); d[own] = out[self.on[self.rider]][own]; out[self.on[self.rider]] = d
        if p['layer'] != A:                          # teeth belong to the skull, the tongue to the lower jaw
            for q, s in self.solid:
                out[s] = b[q['bone']] if q['name'] == 'teeth' else b[self.floor].mean(0)
                if p['id'] in WITH: out[s] += WITH[p['id']](self.V[s], q['J'])
                if p['id'] in muscles.TONGUE and q['name'] == 'tongue': out[s] = p['f'](Pts(self.V[s], np.full(len(self.V[s]), 'tongue')))
        return b, out

    def apply(self, values):
        """Move the parts in place."""
        hard, soft = np.zeros_like(self.V), np.zeros_like(self.V)
        for p in P:
            v = values.get(p['id'], 0)
            if v:
                d = self.delta(p)[1] * v
                if p['layer'] == M:
                    soft += d
                else:
                    hard += d
        t = np.sum(soft[self.on] * self.skin.U, 1)
        soft[self.on] += self.skin.U * np.maximum(0, -self.skin.limit - t)[:, None]
        V = self.V + hard + soft
        for i, q in enumerate(self.parts):
            q['V'] = V[self.at[i]:self.at[i + 1]]
            if q['mat'] == 'eye':
                q['uv'] = eye_uv(q['uv'], values, q['name'].endswith('.L'))
        for q in self.parts:
            if q['name'].split('.')[0] in ('brow', 'lash', 'lash_low') and values:
                self.lift(q, V)

    def lift(self, q, V):
        """Keep brows and lashes as far in front of the skin as they were."""
        import basehead
        if not hasattr(self, 'casts'):
            f = next(i for i, p in enumerate(self.parts) if p['name'] == 'face'); F = self.parts[f]['F']; a, b = self.at[f], self.at[f + 1]
            self.casts = basehead.Cast(self.V[a:b], F), basehead.Cast(V[a:b], F)
        i = next(k for k, p in enumerate(self.parts) if p is q); old, new = self.V[self.at[i]:self.at[i + 1]], q['V'].copy()
        for k in range(len(new)):
            gap = self.casts[0].front(old[k, 0], old[k, 2])[1] - old[k, 1]; y = self.casts[1].front(new[k, 0], new[k, 2])[1]
            if 0 < gap < 3 and y - new[k, 1] < gap and new[k, 1] - y < 4:
                new[k, 1] = max(y - gap, new[k, 1] - 1.5)
        q['V'] = new


CLOTH = ('neck_w', 'shoulder')                 # the sliders that clothes follow


def cloth(V, values):
    """Displacement of a garment's points."""
    c = Pts(V, np.full(len(V), 'cloth'))
    return sum((p['f'](c) * values.get(p['id'], 0) for p in P if p['id'] in CLOTH), np.zeros_like(V))


def eye_uv(uv, values, left):
    """Picture of the eye after changes of opening, width and iris size."""
    c = np.array(iris_centre(left)); m = np.array([(1 if left else -1) * -.5 / 56 * .5, -1.5 / 42]) + c      # the lids scale about (34.5, 1565.5)
    uv = m + (uv - m) * [1 + values.get('eye_w', 0) / 100, 1 + values.get('eye_open', 0) / 100]
    return c + (uv - c) / (1 + values.get('iris', 0) / 100) - [(1 if left else -1) * values.get('iris_x', 0) / 112, values.get('iris_z', 0) / 42]


def iris_centre(left):
    u = (35 - 10) / 56
    return (u * .5, 27 / 42) if left else ((1 - u) * .5 + .5, 27 / 42)


def normals(V, F):
    n = np.zeros_like(V)
    for k in (3, 4):
        f = np.array([q for q in F if len(q) == k])
        if len(f):
            m = np.cross(V[f[:, 2]] - V[f[:, 0]], V[f[:, -1]] - V[f[:, 1]]) if k == 4 else np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
            np.add.at(n, f.ravel(), np.repeat(m, k, 0))
    return norm(n)


def load():
    """The knight's chosen face: face.json, or the one fitted to the turnaround."""
    import looks
    return check(json.load(open(FACE)) if os.path.exists(FACE) else dict(values=looks.STARTERS[0][1], look={}))


def check(d):
    d = character(d); v = d['values']; known = {p['id']: p for p in P + MACROS}
    bad = [k for k in v if k not in known]
    if bad:
        raise SystemExit(f'face.json: unknown sliders {bad}')
    return dict(d, values={k: float(np.clip(x, known[k]['lo'], known[k]['hi'])) for k, x in v.items()})
