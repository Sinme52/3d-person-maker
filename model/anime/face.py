"""An anime head: a smooth shell from rings, eye openings with lashes laid over them, a slit mouth, ears.

Everything the drawing decides is given in its own pixels (reference/courier_head.png: three 1024 px panels) and turned into mm by px().
Features are drawn on the front as flat (x, z) shapes and laid on the shell, so every expression is a flat warp that is laid on again (Face.lay).
"""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator, RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from shape import *

K, CX, CY, CHIN = .444, 531.5, 500, 690                       # mm per pixel, middle of the front panel, depth 0 in the side panel, chin
ZC = 1322.                                                    # height of the chin


def px(p):
    """Front panel pixels -> (x, z)"""
    p = np.asarray(p, float)
    return np.stack([(p[..., 0] - CX) * K, ZC + (CHIN - p[..., 1]) * K], -1)


# front (z, y) | side (z, half width) | back (z, y) | y of the side | how fast the front turns away | how round the front is seen from ahead (2 round, 1 a wedge)
RINGS = np.array([
    (1567.5, -4, 1567.5, 1.5, 1567.5, 10, 4, .8, 2), (1561, -36, 1561, 32, 1558, 34, 4, .8, 2), (1548, -66, 1547, 55, 1541, 58, 4, .8, 2),
    (1522, -93, 1520, 71, 1512, 74, 4, .8, 2), (1496, -106, 1493, 77, 1486, 80, 3, .8, 2), (1472, -112, 1468, 80, 1460, 82, 2, .72, 2),
    (1450, -112.5, 1445, 78.5, 1434, 80, 1, .66, 2), (1430, -108.5, 1428, 76.5, 1412, 75, 0, .58, 2), (1412, -104.6, 1413, 74.5, 1396, 67, -1, .54, 2),
    (1394, -105.5, 1399, 73, 1383, 60, -2, .58, 1.95), (1378, -106.5, 1388, 71.5, 1374, 52, -4, .66, 1.9), (1364, -106.5, 1379, 70, 1368, 46, -6, .8, 1.8),
    (1350, -104.2, 1373, 68.5, 1364, 41, -8, 1.05, 1.7), (1337, -101.4, 1369, 67, 1360, 37, -9, 1.35, 1.62), (1327, -99.2, 1366.5, 65.5, 1356, 33.5, -10, 1.7, 1.58),
    (1321.5, -90.2, 1364, 63, 1352, 31, -10, 2.1, 1.55), (1323, -77, 1359, 56, 1347, 28.5, -9, 1.9, 1.6),
    # neck and shoulders: round the fitted skeleton (bones.py). It leans forward as the vertebrae do, its back runs down over their spines, its sides over the trapezius to the shoulder blades, its front into the hollow between the collarbones
    (1328.5, -60, 1350, 46, 1343, 27, -8, 1.5, 1.7), (1328.5, -49.5, 1338, 37.5, 1336, 26.5, -8, 1.0, 1.8), (1312, -46.5, 1322, 33.5, 1324, 27.5, -7, 1.0, 1.9), (1297, -44, 1309, 33.5, 1310, 31.5, -4, 1.0, 2), (1283, -44.5, 1298, 39, 1297, 37.5, 0, 1.0, 2),
    (1271, -48, 1288, 52, 1284, 44, 5, 1.0, 2), (1261, -56, 1277, 68, 1270, 49.5, 8, 1.0, 2), (1251, -68.5, 1264, 86, 1256, 54, 9, .95, 2), (1238, -82, 1249, 105, 1238, 58.5, 8, .85, 2), (1214, -103, 1222, 116, 1212, 61, 6, .8, 2)], float)
T_ = np.r_[0, np.cumsum(np.maximum.reduce([np.hypot(np.diff(RINGS[:, 0]), np.diff(RINGS[:, 1])), np.hypot(np.diff(RINGS[:, 2]), np.diff(RINGS[:, 3])), np.full(len(RINGS) - 1, 6.)]))]
_ring = PchipInterpolator(T_, RINGS, axis=0)
T_JAW = T_[15]                                                # the ring under the edge of the jaw: neck and underside begin

# ---- features, in front panel pixels (her left eye)
EYE_UP = [(589.5, 464), (596, 454), (603, 447.5), (611, 442.5), (620, 439), (632, 437.5), (647, 439), (660, 443.5), (671, 450.5), (679, 458.5), (683, 466)]
EYE_LO = [(683, 466), (678.5, 477), (672, 486), (663, 494.5), (652, 500.5), (640, 504), (628, 505), (615, 502.5), (604, 495), (596, 484), (591, 473), (589.5, 464)]
LASH = [(588, 447.5), (594, 443), (600, 439), (606, 436), (612, 433.5), (618, 432), (625, 431), (632, 430.2), (640, 430), (646, 430.4), (652, 431), (660, 432.8), (666, 435), (672, 437.8), (676, 440.5), (680, 443.8), (685, 448.8), (690, 454),
        (695, 459), (701, 461.5), (694, 464.5), (688, 469.5), (683, 476), (678, 480.5), (673, 485.5), (676.5, 477), (679, 469), (679.5, 463.5), (675.5, 457), (668, 450.5), (658, 445.4), (647, 442), (640, 440.7), (632, 440.2), (620, 441.7), (611, 445),
        (603, 450), (596, 456), (587, 463.5), (591, 457), (594, 449.5), (599, 442)]
SPIKES = [([(660, 434), (667, 430.5), (673, 429.5)], (2.6, 1.6, .2)), ([(672, 440), (682, 441.3), (692, 440.3)], (2.4, 1.6, .2))]
LID = [(586, 438), (594, 430.5), (605, 426), (620, 423.4), (635, 423), (648, 424), (657, 425.8)]
LOW = [(610, 500.5), (618, 503.6), (630, 505.2), (642, 504.8), (651, 502)]
BROW = [(572, 395), (590, 385.5), (610, 380), (630, 379), (650, 381.5), (670, 388), (690, 397.5)]
IRIS = (630, 471.5), (27.6, 33.2)                              # centre, half width and height
MOUTH_Z, MOUTH_W = 603.3, 33.5
# what looks.py changes besides the drawing above: mm the mouth and the jaw lie higher; how full the lips are; half widths (mm) of the drawable front and of where lashes stop bending; ears; sockets; place of the eye picture and of the brow (px); thickness of the brow and of the fold; how far closing lids and the iris lie behind the curve of the eye; how far the white stays behind the skin round it; whether the back of the head is kept free of the blush; how marked the corners of the jaw are; how far down the neck they reach (mm); how far the chin lies back (mm)
FORM = dict(mouth=0., jaw=0., lips=1., front=70.5, lash=62, sides=0., ear=1., point=0., socket=(38, 1420, 23, 18), eye_box=(560, 420, 150, 100), brow_at=(630, 381), brow=1., crease=1., lid=1.4, ball=1.6, tuck=None, bare=False, corner=1., under=34., recede=0.)
IRIS_TURN, IRIS_IN = .4, 1.2                                     # the iris is flat and upright: mm it goes back per mm outwards; how far its middle lies behind the rim of the eye (mm)


def eye_at(p):
    """Where a spot near her left eye is once looks.py has moved the eye (px)."""
    return p


# Edge of the jaw from the chin (0) past the corner (about 66) to the ear and the nape (180), degrees: mm it hangs below the even curve of the rings. The corner of a real jawbone lies only a fifth of the way up from the chin to the ear; from there the edge climbs steeply.
JAW_DROP = PchipInterpolator([0, 15, 30, 45, 58, 66, 74, 84, 100, 130, 180], [0, 2.4, 6.6, 10.6, 13.2, 13.2, 7.6, 0, -4, -1.5, 0])
JAW_IN = PchipInterpolator([0, 15, 30, 45, 58, 66, 74, 84, 180], [0, 2.7, 7.6, 10.8, 12.3, 11.7, 5.8, 0, 0])      # and how much further in it lies, so that the face keeps its outline from ahead. Corners more marked than plain (over 1) show from there too


def shell(th, t):
    """Point of the head without nose and lips; th 0 front, + her left (radians)."""
    k = np.moveaxis(_ring(t), -1, 0); c, s = np.cos(th), np.sin(th); f = c > 0; q = abs(c)
    x = k[3] * power(s, np.where(f, 1.0, .92))
    y = np.where(f, k[6] + (k[1] - k[6]) * q ** k[7], k[6] + (k[5] - k[6]) * q ** .95)
    z = np.where(f, k[0] + (k[2] - k[0]) * abs(s) ** k[8], k[2] + (k[4] - k[2]) * q ** 1.6)
    a = np.degrees(abs((np.asarray(th) + np.pi) % (2 * np.pi) - np.pi)); m = FORM['corner']; w = np.where(t < T_JAW, step(T_JAW - 52, T_JAW - 2, t), step(T_JAW + FORM['under'], T_JAW + 4, t))
    x = x - np.sign(s) * w * np.minimum(JAW_IN(a) * m * np.clip(1 - 2.6 * (m - 1), 0, 1), .5 * abs(x))
    return np.stack(np.broadcast_arrays(x, y, z - m * JAW_DROP(a) * w), -1)


NOSE_UP = 0.                                                   # mm the nose lies higher
NOSE = table([(1358, 0.2), (1368, 0.8), (1374, 2.6), (1379, 5.4), (1384, 11.1), (1388.5, 16), (1392.5, 20), (1396, 18.7), (1400, 13), (1405, 7.9), (1411, 3.7), (1417, 0.8), (1424, 0), (1432, 0)])
NOSE_W = table([(1358, 5), (1376, 6), (1390, 8), (1398, 7.6), (1408, 6.6), (1418, 6), (1440, 8)])


# Lips and the hollow under them, seen from the side: mm they stand out, height, how far they reach up and down
UPPER, LOWER, GAP, DENT, MUZZLE = (4.1, 1364.8, 4.0), (3.4, 1351.9, 3.0), (1.1, 1358.6, 0.9), (0.2, 1344.5, 3.8), (8.4, 1375.6, 11.2)


def relief(x, z):
    """What nose, lips, chin and eye sockets add to the depth of the front (minus is forward)."""
    a = abs(x); w = NOSE_W(z)[0]; m, lip = FORM['mouth'], FORM['lips']; ex, ez, ew, eh = FORM['socket']; at = lambda q, up: q[0] * gauss(z - up, q[1], q[2])
    d = -NOSE(z)[0] * np.exp(-(a / w) ** 1.6) - 1.2 * gauss(z - NOSE_UP, 1389, 5) * gauss(a, 6, 3.4)
    d = d - lip * at(UPPER, m) * np.exp(-(a / 13) ** 2) - lip * at(LOWER, m) * np.exp(-(a / 11) ** 2) + at(GAP, m) * np.exp(-(a / 13) ** 4)
    d = d - at(MUZZLE, m * .5) * np.exp(-(a / 27) ** 2)               # the teeth carry the skin under the nose and round the mouth forward
    return d + at(DENT, (m + FORM['jaw']) / 2) * np.exp(-(a / 13) ** 2) + 5.0 * np.exp(-(((a - ex) / ew) ** 2 + ((z - ez) / eh) ** 2) ** 2)


def surface(th, t, plain=False):
    P = shell(th, t)
    if not plain:
        w = step(.02, .35, np.cos(th)) * step(T_JAW, T_JAW - 14, t); P[..., 1] += w * relief(P[..., 0], P[..., 2])
    return P


class Face:
    """The front as a height field over (x, z), and the way back to (th, t)."""

    def __init__(self):
        th, t = np.meshgrid(np.linspace(-86, 86, 345) * D, np.linspace(T_[1], T_JAW, 420), indexing='ij'); P = surface(th, t)
        q = P.reshape(-1, 3); self.back = LinearNDInterpolator(q[:, [0, 2]], np.stack([th.ravel(), t.ravel()], -1))
        gx, gz = np.arange(-84, 84.1, .75), np.arange(1318, 1560, .75); X, Z = np.meshgrid(gx, gz, indexing='ij')
        Y = LinearNDInterpolator(q[:, [0, 2]], q[:, 1])(X, Z); bad = ~np.isfinite(Y)
        from scipy.interpolate import NearestNDInterpolator
        Y[bad] = NearestNDInterpolator(np.stack([X[~bad], Z[~bad]], -1), Y[~bad])(X[bad], Z[bad])
        self.y = RegularGridInterpolator((gx, gz), Y, bounds_error=False, fill_value=None)
        soft = gaussian_filter(Y, 9); self.ny = [RegularGridInterpolator((gx, gz), np.gradient(soft, .75, axis=i), bounds_error=False, fill_value=None) for i in (0, 1)]
        self.soft = RegularGridInterpolator((gx, gz), soft, bounds_error=False, fill_value=None)
        out = px(np.vstack([EYE_UP, EYE_LO[1:-1]])); self._eye = px([IRIS[0]])[0], np.array(IRIS[1]) * K; self._mid = out.mean(0); self._bowl = np.linalg.lstsq(self._terms(out), self.y(out), rcond=None)[0]

    def _terms(self, q):
        """Bent round the head, straight up and down: an eye that is hardly open says nothing about how it bends that way."""
        x, z = (abs(q[:, 0]) - self._mid[0]) / 20, q[:, 1] - self._mid[1]; return np.stack([np.ones(len(q)), x, x ** 2, x ** 3, z], -1)

    def bowl(self, q):
        """Depth of the even curve through the rim of the eye; the white lies a little behind it."""
        return self._terms(np.asarray(q, float)) @ self._bowl

    def iris(self, q):
        """Depth of the plane the iris lies in, and how far from its middle a spot is (1 at its edge)."""
        q = np.asarray(q, float); (cx, cz), r = self._eye; x = abs(q[:, 0]); return self.bowl(np.array([[cx, cz]]))[0] + IRIS_IN + IRIS_TURN * (x - cx), np.hypot((x - cx) / r[0], (q[:, 1] - cz) / r[1])

    def lay(self, q, out=0., flat=None):
        """Flat points -> on the skin, out mm in front of it."""
        q = np.asarray(q, float); y = self.y(q); x = abs(q[:, 0]); w = step(-.5, 1.5, np.minimum(UP(x) - q[:, 1], q[:, 1] - LO(x))) * step(EX0 - 1, EX0 + 1.5, x) * step(EX1 + 1, EX1 - 1.5, x)
        y = y * (1 - w) + np.minimum(y, self.bowl(q) + FORM['lid']) * w           # a closing lid stays in front of the eyeball
        if flat:                                                 # past x = flat go straight on instead of bending round the side of the head
            e = np.sign(q[:, 0]) * np.minimum(abs(q[:, 0]), flat); a = np.stack([e, q[:, 1]], -1); b = np.stack([e - np.sign(e) * 2, q[:, 1]], -1); y = np.where(abs(q[:, 0]) > flat, self.y(a) + (self.y(a) - self.y(b)) / 2 * (abs(q[:, 0]) - flat), y)
        n = norm(np.stack([self.ny[0](q), -np.ones(len(q)), self.ny[1](q)], -1))
        return np.stack([q[:, 0], y, q[:, 1]], -1) + n * np.broadcast_to(np.asarray(out, float), (len(q),))[:, None]


# ---------------------------------------------------------------- expressions: flat warps of the front
def _line(p):
    p = px(p); i = np.argsort(p[:, 0]); f = PchipInterpolator(p[i, 0], p[i, 1]); lo, hi = p[i[0], 0], p[i[-1], 0]
    return lambda x: f(np.clip(x, lo, hi))


MEET = [(583, 470), (596, 482), (612, 491), (632, 494.5), (652, 491), (670, 482), (684, 472)]               # where the lids meet: sleepy, calm
BEAM = [(583, 487), (596, 474), (612, 464.5), (632, 461), (652, 464.5), (670, 474), (684, 487)]             # and in a broad smile
CORNERS = [(589.5, 464), (683, 466)]
UP, LO, SHUT, SMILE = (_line(p) for p in (EYE_UP, EYE_LO, MEET, BEAM)); EX0, EX1 = px(CORNERS)[:, 0]


def lids(q, line, up=1., low=1., thin=1., lash=False, slant=0.):
    """Move the lids of her left eye towards line: up, low = how far each goes (1 meets). thin: how thick the lashes stay. slant: the upper lid goes further at the outer end (minus: at the nose)."""
    x, z = q.T; u, l, m = UP(x), LO(x), (SMILE if line == 'smile' else SHUT)(x); up = up * (1 + slant * np.clip((x - (EX0 + EX1) / 2) / (EX1 - EX0) * 2, -1, 1))
    side = step(EX0 - 16, EX0 + 3, x) * step(EX1 + 22, EX1 - 1, x)
    du, dl = (m - u) * up, (m - l) * low; mid = (u + l) / 2
    above = z >= mid
    far = np.maximum(z - u, 0); d = np.where(above, du * (step(40, 0, far) if not lash else 1), dl * step(17, 0, l - z))
    if lash:
        d = d + np.where(above, (thin - 1) * np.clip(z - u, -9, 9) * side, 0)
    return np.stack([0 * x, d * side], -1)


def mouth(q, w=0., up=0., low=0., corner=0., drop=.42, jaw=True, bias=None):
    """Open the mouth: w how much wider each half gets (mm), up / low how far the lips part at the middle, corner lifts its ends.
    bias: 1 upper lip, -1 lower lip for the points on the line itself."""
    x, z = q.T; c = px([(CX, MOUTH_Z)])[0, 1]; W = MOUTH_W * K; dz = z - c; s = np.sign(dz) if bias is None else np.where(bias == 0, np.sign(dz), bias)
    near = np.exp(-(dz / 17) ** 2); sx = np.clip(abs(x) / W, 0, 1); wide = np.exp(-np.maximum(abs(x) - W, 0) ** 2 / 120)
    dx = np.sign(x) * w * np.where(abs(x) < W, sx, wide) * near
    arch = (1 - sx ** 2.4) ** .75
    d = np.where(s > 0, up * arch * step(15, 0, dz), -low * arch * (drop + (1 - drop) * step(30, 0, -dz)))
    d = d + corner * np.minimum(sx, 1) ** 2 * wide * near
    if jaw: d = d - low * drop * (1 - arch) * step(3, -22, dz) * step(62, 24, abs(x))
    return np.stack([dx, d], -1)


def brow(q, dz=0., tilt=0., pinch=0., flat=0.):
    """Her left brow: raise, turn (+ lifts the inner end), pull towards the nose, take mm out of its arch."""
    x, z = q.T; c = px([FORM['brow_at']])[0]
    return np.stack([-pinch + 0 * x, dz - (x - c[0]) * np.tan(tilt * D) + flat * ((x - c[0]) / 26) ** 2], -1)


# name: brow, lids, mouth
FACES = {
    'happy': dict(brow=dict(dz=1.6), lids=dict(line='smile'), mouth=dict(w=1.5, up=1.5, low=8.5, corner=2.6)),
    'angry': dict(brow=dict(dz=-7.5, tilt=-23, pinch=4, flat=4.5), lids=dict(line='shut', up=.36, low=.2, slant=-.9), mouth=dict(w=-2.5, corner=-4.4)),
    'sad': dict(brow=dict(dz=-2.5, tilt=22, pinch=2, flat=3), lids=dict(line='shut', up=.36, low=.06, slant=.9), mouth=dict(w=-4, corner=-3.4, up=.8, low=1.6)),
    'relaxed': dict(brow=dict(dz=1), lids=dict(line='shut', up=.5, low=.1), mouth=dict(w=1, corner=1.7)),
    'surprised': dict(brow=dict(dz=6), lids=dict(line='shut', up=-.09, low=-.1), mouth=dict(w=-7, up=2.5, low=8)),
    'aa': dict(mouth=dict(w=-1, up=2.6, low=13)), 'ih': dict(mouth=dict(w=2.2, up=1.8, low=4.2)), 'ou': dict(mouth=dict(w=-8.5, up=1.8, low=3.8)),
    'ee': dict(mouth=dict(w=.5, up=2.4, low=7.5)), 'oh': dict(mouth=dict(w=-6, up=3, low=10)),
    'lookUp': dict(lids=dict(line='shut', up=-.03, low=.16)), 'lookDown': dict(lids=dict(line='shut', up=.13, low=0.)),      # the lids go along with the eyes; together with a blink they still meet
    'blink': dict(lids=dict(line='shut')), 'blinkLeft': dict(lids=dict(line='shut'), one=True)}


def warp(name, q, kind='skin', bias=None):
    """Flat displacement of points q for an expression. kind: skin, lash, brow."""
    e = FACES[name]; d = np.zeros_like(q); m = np.array([-1., 1])
    if 'mouth' in e and kind == 'skin': d += mouth(q, bias=bias, **e['mouth'])
    for s in ((1,) if e.get('one') else (1, -1)):
        on = (q[:, 0] * s > 0)[:, None]; p = q if s > 0 else q * m; r = 0
        if kind == 'brow': r = brow(p, **e['brow']) if 'brow' in e else 0
        elif 'lids' in e:
            k = dict(e['lids']); r = lids(p, thin=.72 if k.get('up', 1) > .9 else 1, lash=kind == 'lash', **k)
        d = d + np.where(on, r if s > 0 else r * m, 0)
    return d


# ---------------------------------------------------------------- building
ATLAS = 2048
FX, FZ, FS = -84., 1564., 8.                                    # the front lies in the picture at 8 px per mm from this corner
NECK_AT, EAR_AT, PLAIN = (1400, 40, 600, 700), (1400, 800, 420, 700), (1700, 1900)      # left, top, width, height; a spot of bare skin


def front_uv(q):
    q = np.asarray(q, float); return np.stack([(q[:, 0] - FX) * FS / ATLAS, (FZ - q[:, 1]) * FS / ATLAS], -1)


def ear_uv(y, z):
    a, b, w, h = EAR_AT; return np.stack([(a + (y + 16) / 40 * w) / ATLAS, (b + (1442 - z) / 68 * h) / ATLAS], -1)


def plain_uv(n):
    return np.tile(np.array(PLAIN) / ATLAS, (n, 1))


def _ring_of(q, c, k):
    return (q - c) * k + c


def head_mesh(face):
    """Points of the shell in (th, t) with loops round the eyes and the mouth -> V, triangles, flat (x, z), side of the mouth line, eye rims"""
    H = 70.
    to = lambda q: face.back(np.stack([q[:, 0].clip(-FORM['front'], FORM['front']), q[:, 1]], -1)) * [H, 1]
    eye = px(even(np.vstack([even(curve(EYE_UP, 200), 34), even(curve(EYE_LO, 200), 30)[1:-1]]), 61)[:-1]); ec = eye.mean(0)
    loops = [eye] + [_ring_of(eye, ec, k) for k in (1.10, 1.24, 1.42)]
    c = px([(CX, MOUTH_Z)])[0]; W = MOUTH_W * K; n = 29
    slit = np.stack([np.linspace(-W, W, n), np.full(n, c[1])], -1); a = np.linspace(0, 2 * np.pi, 41)[:-1]
    mouths = [np.stack([(W + r) * np.cos(a), c[1] + r * np.sin(a) * 1.05], -1) for r in (1.6, 3.8, 7)]
    fixed = [to(l) for l in loops] + [to(l * [-1, 1]) for l in loops] + [to(slit)] + [to(m) for m in mouths]
    edge = np.arange(-180, 180.1, 3) * D * H; fixed.append(np.stack([edge, np.full(len(edge), T_JAW)], -1)); keep = np.vstack(fixed)
    # free points: close together on the front of the face, wide apart under the hair
    rng = np.random.default_rng(1); u, v = [], []; t = T_[0] + 1
    rows = []
    while t < T_[-1]:
        h = np.interp(t, [0, 60, 130, T_JAW - 4, T_JAW + 20, T_[-3], T_[-1]], [16, 13, 5.2, 4.4, 6.5, 9, 14]); rows.append((t, h)); t += h * .86
    rows.append((T_[-1], 10))
    free = []
    for i, (t, h) in enumerate(rows):
        x = 0. if i % 2 == 0 else h / 2
        xs = []
        while x < 180 * D * H:
            xs.append(x); x += h * (np.interp(x, [0, 70 * D * H, 110 * D * H, 180 * D * H], [1, 1, 2.2, 2.6]) if t < T_JAW else 1)
        xs = np.array(xs); free += [(x, t) for x in xs] + [(-x, t) for x in xs if x > 0] + [(180 * D * H, t), (-180 * D * H, t)]
    mx, mz = np.meshgrid(np.arange(-14, 14.1, 2), np.arange(1344, 1424, 2.2)); mid = to(np.stack([mx.ravel(), mz.ravel()], -1)); mid = mid[(cKDTree(np.vstack([slit] + mouths)).query(np.stack([mx.ravel(), mz.ravel()], -1))[0] > 2) & ~Path(mouths[-1]).contains_points(np.stack([mx.ravel(), mz.ravel()], -1))]      # the nose needs more points
    keep = np.vstack([keep, mid]); free = np.array(free); d, _ = cKDTree(keep).query(free); h = np.interp(free[:, 1], [r[0] for r in rows], [r[1] for r in rows])
    ins = lambda l, q: Path(to(l)).contains_points(q)
    ok = d > np.minimum(.62 * h, 2.9); ok &= ~(ins(loops[-1], free) | ins(loops[-1] * [-1, 1], free) | ins(mouths[-1], free)) | (d > 99)
    ok |= abs(abs(free[:, 0]) - 180 * D * H) < 1e-6
    pts = np.vstack([keep, free[ok]]); jit = pts + rng.normal(0, 1e-6, pts.shape); T = Delaunay(jit).simplices
    cen = pts[T].mean(1); hole = ins(eye, cen) | ins(eye * [-1, 1], cen); T = T[~hole]
    e = pts[T]; ar = (e[:, 1, 0] - e[:, 0, 0]) * (e[:, 2, 1] - e[:, 0, 1]) - (e[:, 2, 0] - e[:, 0, 0]) * (e[:, 1, 1] - e[:, 0, 1]); T = T[abs(ar) > 1e-4]
    V = surface(pts[:, 0] / H, pts[:, 1]); flat = np.stack([V[:, 0], V[:, 2]], -1); side = np.zeros(len(V))
    # double the points of the mouth line: one row for each lip
    at = sum(len(f) for f in fixed[:8]); s = np.arange(at, at + n)
    more = np.arange(len(V), len(V) + n - 2); V = np.vstack([V, V[s[1:-1]]]); flat = np.vstack([flat, flat[s[1:-1]]]); side = np.r_[side, -np.ones(n - 2)]; side[s[1:-1]] = 1; pts = np.vstack([pts, pts[s[1:-1]]])
    lk = {int(k): int(m) for k, m in zip(s[1:-1], more)}; cen = pts[T].mean(1); sel = np.isin(T, s[1:-1]).any(1) & (cen[:, 1] > np.interp(cen[:, 0], pts[s, 0], pts[s, 1]))
    T = T.copy(); T[sel] = np.vectorize(lambda i: lk.get(int(i), int(i)))(T[sel])
    # neck and underside of the jaw have their own place in the picture: double the points of the jaw ring
    below = pts[T].mean(1)[:, 1] > T_JAW; ring = np.flatnonzero(abs(pts[:, 1] - T_JAW) < 1e-6); m2 = {int(k): len(V) + i for i, k in enumerate(ring)}
    V = np.vstack([V, V[ring]]); flat = np.vstack([flat, flat[ring]]); side = np.r_[side, 0 * ring]; pts = np.vstack([pts, pts[ring]])
    T[below] = np.vectorize(lambda i: m2.get(int(i), int(i)))(T[below]); under = np.zeros(len(V), bool); under[np.unique(T[below])] = True
    T = outward(V, T, V - [0, 0, 0] - np.stack([0 * V[:, 0], 0 * V[:, 0] - 8, V[:, 2]], -1))
    back = step(0, -.4, np.cos(pts[:, 0] / H)) if FORM['bare'] else 0; uv = front_uv(np.stack([flat[:, 0], flat[:, 1] + (1520 - flat[:, 1]) * back], -1)); a, b, w, hh = NECK_AT
    uv[under] = np.stack([(a + 3 + (w - 6) * (.5 + pts[under, 0] / (360 * D * H))) / ATLAS, (b + hh * (pts[under, 1] - T_JAW) / (T_[-1] - T_JAW)) / ATLAS], -1)
    rims = np.arange(len(eye)), np.arange(len(eye)) + 4 * len(eye)
    return dict(V=V, F=T, flat=flat, side=side, uv=uv, dom=pts / [H, 1], rims=rims, upper=np.r_[s[0], s[1:-1], s[-1]], lower=np.r_[s[0], more, s[-1]], under=under)


def smooth_normals(face, V, dom):
    """Shading of an anime face: that of the plain shell, without nose, lips or sockets, turned a little towards an even curve."""
    e = 1e-2; n = np.cross(surface(dom[:, 0] + e, dom[:, 1], True) - surface(dom[:, 0] - e, dom[:, 1], True), surface(dom[:, 0], dom[:, 1] + .5, True) - surface(dom[:, 0], dom[:, 1] - .5, True))
    n = norm(n); c = np.stack([0 * V[:, 0], 0 * V[:, 0] - 5, np.clip(V[:, 2], 1330, 1490)], -1); c[:, 2] += (V[:, 2] - 34 - c[:, 2]) * step(T_[18], T_[21], dom[:, 1]); s = np.sign(np.sum(n * (V - c), -1, keepdims=True)); n = n * np.where(s == 0, 1, s)
    ball = norm((V - [0, 10, 1425]) / [1, 1.05, 1.35]); w = (.6 * step(T_JAW, T_JAW - 12, dom[:, 1]))[:, None]
    return norm(n * (1 - w) + ball * w)


def build(P):
    """Add the head to the parts."""
    face = Face(); h = head_mesh(face); V, flat, side = h['V'], h['flat'], h['side']; names = list(FACES) + ['blinkRight']
    front = (np.cos(h['dom'][:, 0]) > .12) & (h['dom'][:, 1] < T_JAW + 1e-3)
    chin = step(26, 60, 1387 - V[:, 2]) * step(-10, -62, V[:, 1])                       # what the jaw takes along: under the mouth and under the chin

    def moved(name, q, out=0., kind='skin', bias=None, mask=None):
        """Displacement in space of points laid on the skin."""
        if name == 'blinkRight':
            d = moved('blinkLeft', q * [-1, 1], out, kind, bias, mask); return d * [-1, 1, 1]
        f = warp(name, q, kind, bias); fl = FORM['lash'] if kind == 'lash' else None; d = face.lay(q + f, out, fl) - face.lay(q, out, fl)
        return d if mask is None else d * mask[:, None]

    def jaw(name, V, w):
        m = FACES.get(name, {}).get('mouth'); k = (m or {}).get('low', 0) * (m or {}).get('drop', .42)
        return np.stack([0 * w, .10 * k * w, -k * w], -1)
    morphs = {}
    for k in names:
        d = np.zeros_like(V); d[front] = moved(k, flat[front], 0., 'skin', side[front]); low = V[:, 2] < px([(0, MOUTH_Z)])[0, 1]
        w = step(1348, 1336, V[:, 2] - FORM['jaw']) * step(-2, -50, V[:, 1]) * step(1300, 1322, V[:, 2])
        d = d * (1 - np.where(low, w, 0))[:, None] + jaw(k, V, w); morphs[k] = d
    skin = lambda V: _head_bones(V)
    P.add('face', V, h['F'], 'skin', skin(V), 'Face', smooth_normals(face, V, h['dom']), h['uv'], morphs, flat=flat)
    # rims of the eye openings and of the mouth, drawn inwards
    for r, s in zip(h['rims'], (1, -1)):
        r = np.r_[r, r[0]]; q = np.vstack([V[r], V[r] + [0, 9, 0], V[r] + [0, 20, 0]]); F = grid(3, len(r)); c = V[r].mean(0)
        P.add(f'socket{s}', q, outward(q, F, (c - q) * [1, 0, 1]), 'eye', 'head', 'Face', np.tile([0, -1, 0], (len(q), 1)), np.tile([.75, .75], (len(q), 1)), {k: np.tile(m[r], (3, 1)) for k, m in morphs.items()}, line=False)
    for nm, r, s in (('upper', h['upper'], -1), ('lower', h['lower'], 1)):
        q = np.vstack([V[r], V[r] + [0, 6, 0], V[r] + [0, 13, 0]]); P.add(f'gum_{nm}', q, outward(q, grid(3, len(r)), np.tile([0, 0, s], (len(q), 1))), 'mouth', 'head', 'Face', None, np.tile([.25, .25], (len(q), 1)), {k: np.tile(m[r], (3, 1)) for k, m in morphs.items()}, line=False)
    c = px([(CX, MOUTH_Z)])[0]; low = lambda k: jaw(k, None, np.ones(1))[0]
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 25), np.linspace(0, np.pi / 2, 7), indexing='ij'); q = np.stack([22 * np.cos(a) * np.sin(b), -92 + 1.3 * max(FORM['recede'], 0) + 22 * np.cos(b), c[1] - 6 + 19 * np.sin(a) * np.sin(b)], -1).reshape(-1, 3)
    P.add('throat', q, outward(q, grid(25, 7), np.tile([0, -1, 0], (len(q), 1))), 'mouth', 'head', 'Face', np.tile([0, -1, 0], (len(q), 1)), np.tile([.25, .25], (len(q), 1)), {k: jaw(k, q, step(c[1], c[1] - 12, q[:, 2])) for k in names if np.any(low(k))}, line=False)
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 21), np.linspace(0, np.pi / 2, 6), indexing='ij'); q = np.stack([10.5 * np.cos(a) * np.sin(b), -87 + .6 * max(FORM['recede'], 0) - 12 * np.sin(a) * np.sin(b) * .9, c[1] - 9.5 + 5 * np.cos(b)], -1).reshape(-1, 3)
    P.add('tongue', q, outward(q, grid(21, 6), np.tile([0, -.3, 1], (len(q), 1))), 'mouth', 'head', 'Face', np.tile(norm([0, -.6, 1]), (len(q), 1)), np.tile([.75, .25], (len(q), 1)), {k: np.tile(low(k), (len(q), 1)) for k in names if np.any(low(k))}, line=False)
    x = np.linspace(-11.5, 11.5, 15); y = face.y(np.stack([x, 0 * x + c[1]], -1)) + 4.5; q = np.vstack([np.stack([x, y, 0 * x + c[1] + 7], -1), np.stack([x, y + .4, c[1] + .6 + .7 * (x / 11.5) ** 2], -1)])
    P.add('teeth', q, outward(q, grid(2, 15), np.tile([0, -1, 0], (30, 1))), 'mouth', 'head', 'Face', np.tile([0, -1, 0], (30, 1)), np.tile([.25, .75], (30, 1)), {}, line=False)
    # everything drawn on the skin
    def drawn(name, q, F, mat, uv, out, kind='skin', bias=None, both=True):
        for s in ((1, -1) if both else (1,)):
            p = q * [s, 1]; W = face.lay(p, out, FORM['lash'] if kind == 'lash' else None); G = F if s > 0 else F[:, ::-1]
            G = outward(W, G, np.tile([0, -1, 0], (len(W), 1)))
            P.add(name + ('.R' if s < 0 else '.L' if both else ''), W, G, mat, 'head', 'Face', np.tile([0, -1, 0], (len(W), 1)), np.tile(uv, (len(W), 1)), {k: moved(k, p, out, kind, bias) for k in names}, line=False)

    def line(name, pts, width, mat, uv, out, kind, n=24, both=True, bias=None, flat=None):
        C, m, w = stroke(px(pts) if flat is None else flat, np.array(width) * K, n); q = np.vstack([C + m * w, C, C - m * w])
        drawn(name, q, grid(3, n), mat, uv, out, kind, None if bias is None else np.full(len(q), bias), both)
    ink, brown = [.25, .25], [.75, .25]
    q, F = fill(even(px(LASH + LASH[:1]), 190)[:-1], 1.3); drawn('lash', q, F, 'ink', ink, 1.0, 'lash')
    for i, (p, w) in enumerate(SPIKES): line(f'spike{i}', p, w, 'ink', ink, .9, 'lash', 8)
    line('lid', LID, np.array((.3, 1.5, 1.5, 1.3, .3)) * FORM['crease'], 'ink', brown, .35, 'skin'); line('low', LOW, (.3, 2.2, 2.4, 1.8, .3), 'ink', ink, .4, 'skin', 16)
    line('brow', BROW, np.array((1, 4.2, 5, 4.8, 4, .4)) * FORM['brow'], 'ink', [.25, .75], .8, 'brow')
    W = MOUTH_W * K; x = np.linspace(-W, W, 31); lip = np.stack([x, 0 * x + c[1]], -1); w = np.interp(abs(x) / W, [0, .2, .45, .9, 1], [.12, .28, .62, .95, .25])
    for nm, b in (('lip_up', 1), ('lip_low', -1)):
        q = np.vstack([lip + np.stack([0 * x, .5 * w], -1), lip - np.stack([0 * x, .5 * w], -1)])
        d = {k: np.tile(moved(k, lip, .35, 'skin', np.full(31, b)), (2, 1)) for k in names}; q3 = np.vstack([face.lay(lip, .35)] * 2); q3[:, 2] = q[:, 1]
        P.add(nm, q3, outward(q3, grid(2, 31), np.tile([0, -1, 0], (62, 1))), 'ink', 'head', 'Face', np.tile([0, -1, 0], (62, 1)), np.tile(brown, (62, 1)), d, line=False)
    eyes(P, face); ears(P); collarbones(P)
    return face


GAZE = {'lookUp': (0, 1), 'lookDown': (0, -1), 'lookLeft': (1, 0), 'lookRight': (-1, 0)}      # which way the irises go (her left, up)


def reach():
    """How far (mm) the middle of an iris goes to the side and up or down: as much as the opening leaves free round it."""
    x = np.linspace(EX0, EX1, 40); return .7 * ((EX1 - EX0) / 2 - IRIS[1][0] * K), .16 * float((UP(x) - LO(x)).max())


def eyes(P, face):
    """White: follows the rim of the eye a little deeper, behind every place the iris goes to. Iris: a flat, upright disc close to the front, so that from the side it is a narrow upright oval as it is drawn; it dips behind the lids where they cover it.
    A gaze is a shape of its own (GAZE): the disc glides along the curve of the eye, turns with it and dips behind the lids where they are then."""
    out = px(np.vstack([EYE_UP, EYE_LO[1:-1]])); c = out.mean(0); far = reach()
    (ix, iy), (rx, ry) = IRIS; ic = px([(ix, iy)])[0]; a = np.linspace(0, 2 * np.pi, 49)[:-1]; ring = np.stack([rx * K * np.cos(a), ry * K * np.sin(a)], -1)
    rows = (1, .96, .92, .87, .81, .74, .62, .4); m = len(rows); disc_ = np.vstack([ring * r for r in rows] + [np.zeros((1, 2))]); n = 48; F0 = np.vstack([np.vstack([[i * n + j, i * n + (j + 1) % n, (i + 1) * n + j], [i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j]]) for i in range(m - 1) for j in range(n)] + [[[(m - 1) * n + j, (m - 1) * n + (j + 1) % n, m * n]] for j in range(n)])

    def flat(size=1., side=0., up=0.):
        """The iris of her left eye, gone side (outwards) and up (-1 .. 1): even, before it makes room for the lids; and how far back (mm) each spot has to lie, where skin covers it."""
        d = np.array([side * far[0], up * far[1]]); t = IRIS_TURN + d[0] / 32; q = disc_ * size * [np.sqrt((1 + IRIS_TURN ** 2) / (1 + t ** 2)), 1]; at = ic + d; y = face.bowl(at[None])[0] + IRIS_IN + t * q[:, 0] + d[1] / 32 * q[:, 1]; q = q + at; x = q[:, 0]
        k = FACES['lookUp' if up > 0 else 'lookDown']['lids']; u, l = UP(x) + (SHUT(x) - UP(x)) * k['up'] * abs(up), LO(x) + (SHUT(x) - LO(x)) * k['low'] * abs(up); return np.stack([x, y, q[:, 1]], -1), np.where(np.minimum(u - q[:, 1], q[:, 1] - l) < .3, face.y(q) + 1, -1e3)
    # The iris bends back evenly as a whole (a curved sheet of second degree), as little as will keep it behind the lids: at rest, at the four gazes and where two of them add up.
    x, z = (disc_ / [rx * K, ry * K]).T; bend = np.stack([1 + 0 * x, x, z, x * x, x * z, z * z], -1); sides = {'': (0, 0), 'out': (1, 0), 'in': (-1, 0), 'up': (0, 1), 'down': (0, -1)}; even_ = {k: flat(side=a, up=b)[0] for k, (a, b) in sides.items()}; A, B, C, E = [], [], [], []
    for a in (-1, -.5, 0, .5, 1):
        for b in (-1, -.5, 0, .5, 1):
            w = dict(zip(sides, (1, max(a, 0), max(-a, 0), max(b, 0), max(-b, 0)))); y = even_[''][:, 1] + sum(w[k] * (even_[k] - even_[''])[:, 1] for k in sides if k); A.append(np.hstack([bend * w[k] for k in sides])); B.append(np.maximum(flat(side=a, up=b)[1] - y, 0))
    # lids that come down in a look (angry, sad, calm) push the iris back by as much as it needs at rest: wherever it has gone, it has to lie as deep under them
    r = even_['']; under = lambda q: face.bowl(q[:, [0, 2]])
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            if a or b: w = dict(zip(sides, (0, max(a, 0), max(-a, 0), max(b, 0), max(-b, 0)))); q = r + sum(w[k] * (even_[k] - r) for k in sides); k = q[:, 2] > UP(q[:, 0]) + .3 * (SHUT(q[:, 0]) - UP(q[:, 0])); C.append(np.hstack([bend * w[i] for i in sides])[k]); E.append((under(q) - under(r) - (q - r)[:, 1] + 2.5 * max(-b, 0))[k])      # two movements of a lid add up to one that cuts its curve short
    cost = sum(M.sum(0) for M in A) / len(A); fit = linprog(cost, -np.vstack(A + C), -np.concatenate(B + E), bounds=(None, None), method='highs').x.reshape(5, 6); bent = {k: even_[k] + (bend @ (fit[0] + (fit[i] if k else 0)))[:, None] * [0, 1, 0] for i, k in enumerate(sides)}
    # everywhere the iris can be, mm it needs behind it
    seen = np.vstack([bent[''] + a * (bent[h] - bent['']) + b * (bent[v] - bent['']) for h in ('out', 'in') for v in ('up', 'down') for a in (0, .5, 1) for b in (0, .5, 1)]); tree = cKDTree(seen[:, [0, 2]])
    q = (even(np.vstack([out, out[:1]]), 60)[:-1] - c) * 1.22 + c; q, F = fill(q, 4); y = np.maximum(face.bowl(q) + 4.5, face.y(q) + 1.5); near = tree.query_ball_point(q, 4.5); W = np.stack([q[:, 0], [max(v, seen[k, 1].max() + 1.4) if k else v for v, k in zip(y, near)], q[:, 1]], -1)
    if FORM['tuck']: W[:, 1] = np.where(Path(out).contains_points(q), W[:, 1], np.maximum(W[:, 1], face.y(q) + FORM['tuck']))      # on a narrow head the skin turns back sooner than the white
    bx, by, bw, bh = FORM['eye_box']; wuv = np.stack([.5 + .5 * (q[:, 0] / K + CX - bx) / bw, ((CHIN - (q[:, 1] - ZC) / K) - by) / bh], -1)
    for s, nm in ((1, 'left'), (-1, 'right')):
        shut = {k: 2. if f['lids'].get('up', 1) == 1 else min(f['lids'].get('up', 1) / .36, 1.) for k, f in FACES.items() if f.get('lids', {}).get('up', 1) > 0 and 'lids' in f and k not in GAZE and (s > 0 or not f.get('one'))}      # twice as far where they meet, so that there is room halfway too
        P.add('white.' + nm, W * [s, 1, 1], F if s > 0 else F[:, ::-1], 'eye', 'head', 'Face', np.tile([0, -1, 0], (len(W), 1)), wuv, {k: np.tile([0, 7., 0], (len(W), 1)) for k, f in shut.items() if f > 1}, line=False); P[-1]['F'] = outward(P[-1]['V'], P[-1]['F'], P[-1]['N'])
        u = np.stack([.25 + .235 * s * disc_[:, 0] / (rx * K), (.25 if s > 0 else .75) - .235 * disc_[:, 1] / (ry * K)], -1); own = bent['']; V = own * [s, 1, 1]
        deep = np.maximum(face.bowl(own[:, [0, 2]]) + 2.5 - V[:, 1], 0)[:, None] * [0, 1, 0]; morphs = {k: deep * f for k, f in shut.items()}      # it makes room for lids that close
        small = flat(.84)[0]; morphs['surprised'] = (small + (own - even_['']) * [0, 1, 0]) * [s, 1, 1] - V
        for k, (to, up) in GAZE.items(): morphs[k] = (bent['up' if up > 0 else 'down' if up < 0 else 'out' if to * s > 0 else 'in'] - own) * [s, 1, 1]
        P.add('iris.' + nm, V, F0, 'eye', nm + 'Eye', 'Face', np.tile([0, -1, 0], (len(V), 1)), u, morphs, line=False); P[-1]['F'] = outward(V, F0, P[-1]['N'])


EAR = [(481, 456), (486, 446), (494, 437), (504, 431.5), (514, 430), (525, 434), (534, 445), (540, 462), (542, 482), (539, 500), (531, 518), (520, 534), (508, 549), (497, 558), (486, 561), (477, 559), (474, 548), (476, 530), (479, 505), (480, 480)]


def brows_over(P, face, hair='fringe'):
    """Anime brows show through the fringe: the part of each brow that hair covers is drawn once more, on the hair."""
    S = [(p['V'], p['F']) for p in P if p['name'].startswith(hair)]; gx, gz = np.arange(-72, 72.1, .5), np.arange(1405, 1500, .5); Y = np.full((len(gx), len(gz)), np.inf)
    for V, F in S:                                               # the foremost hair, seen from ahead
        for a, b, c in V[F]:
            i = np.flatnonzero((gx >= min(a[0], b[0], c[0])) & (gx <= max(a[0], b[0], c[0]))); j = np.flatnonzero((gz >= min(a[2], b[2], c[2])) & (gz <= max(a[2], b[2], c[2]))); det = (b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2])
            if not len(i) or not len(j) or abs(det) < 1e-9: continue
            X, Z = np.meshgrid(gx[i], gz[j], indexing='ij'); u = ((X - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (Z - a[2])) / det; v = ((b[0] - a[0]) * (Z - a[2]) - (X - a[0]) * (b[2] - a[2])) / det; ok = (u >= 0) & (v >= 0) & (u + v <= 1)
            y = a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]); w = Y[np.ix_(i, j)]; Y[np.ix_(i, j)] = np.where(ok, np.minimum(w, y), w)
    from scipy.ndimage import distance_transform_edt, minimum_filter
    hit = np.isfinite(Y)
    if not hit.any(): return []                                  # no hair in front of the brows
    near = distance_transform_edt(~hit, return_indices=True)[1]; full = gaussian_filter(minimum_filter(Y[tuple(near)], 5), 1.5); depth = RegularGridInterpolator((gx, gz), full, bounds_error=False, fill_value=None); cover = RegularGridInterpolator((gx, gz), gaussian_filter(hit.astype(float), .8), bounds_error=False, fill_value=0)
    n = 56; C, m, w = stroke(px(BROW), np.array((1, 3.4, 4, 3.8, 3, .4)) * K * FORM['brow'], n); m0 = len(P)
    for s, nm in ((1, 'L'), (-1, 'R')):
        if cover(C * [s, 1]).max() <= .5: continue             # this brow is all in the open
        def at(d):
            c, e = C * [s, 1] + d[n:2 * n], np.vstack([C + m * w, C, C - m * w]) * [s, 1] + d; on = np.tile(np.clip(cover(c) * 2 - 1, 0, 1), 3)[:, None]; q = np.tile(c, (3, 1)) * (1 - on) + e * on
            return np.stack([q[:, 0], np.tile(depth(c), 3) - .9, q[:, 1]], -1)
        rest = np.vstack([C + m * w, C, C - m * w]) * [s, 1]; V = at(0 * rest); az = np.degrees(np.arctan2(V[:, 0], -V[:, 1]))
        P.add('fringe_brow.' + nm, V, outward(V, grid(3, n), np.tile([0, -1, 0], (3 * n, 1))), 'ink', 'head', 'Brows', np.tile([0, -1, 0], (3 * n, 1)), np.tile([.75, .75], (3 * n, 1)), {k: at(warp(k, rest, 'brow')) - V for k in FACES if 'brow' in FACES[k]}, line=False); P[-1]['spot'] = np.stack([az, CHIN - (V[:, 2] - ZC) / K], -1)
    return P[m0:]


# The hollow of the ear (px of the side view): in front the bump of cartilage before the ear canal, above it the root of the rim, behind the inner ridge.
BOWL = [(484, 532), (483.5, 521), (490, 509), (489, 497), (486, 485), (489, 476), (500, 477), (511, 484), (517, 495), (517.5, 507), (514, 517), (500, 524)]
GROOVE = [(491, 466), (495, 457), (503, 449), (513, 444.5), (521, 446), (527, 455), (531.5, 468), (533.5, 482), (526, 474), (516, 467), (505, 469)]      # and the one between the rim and that ridge
EAR_OUT = 15.                                                    # mm its back edge stands off the side of the head


def ears(P):
    """A shell that leaves the head along its front edge and opens backwards, with a rolled rim, a hollow and a back side."""
    flat = lambda q: np.stack([(np.array(q, float)[:, 0] - CY) * K, ZC + (CHIN + 6 - np.array(q, float)[:, 1]) * K], -1)
    e = flat(EAR); e = even(curve(np.vstack([e, e[:1]]), 200), 61)[:-1]; c = np.array([3.5, 1410.])
    th, t = np.meshgrid(np.linspace(55, 125, 60) * D, np.linspace(T_[4], T_JAW + 6, 90), indexing='ij'); S = shell(th, t).reshape(-1, 3); side = LinearNDInterpolator(S[:, 1:], S[:, 0]); g, k = FORM['ear'], FORM['point']; root = np.array([-7., 1404.])
    from matplotlib.path import Path as Line
    y, z = np.arange(-20, 28, .5), np.arange(1370, 1450, .5); G = np.stack(np.meshgrid(y, z, indexing='ij'), -1); inside = lambda q: gaussian_filter(Line(flat(q)).contains_points(G.reshape(-1, 2)).reshape(G.shape[:2]).astype(float), 3.2)
    dent = RegularGridInterpolator((y, z), -5.5 * inside(BOWL) - 2. * inside(GROOVE), bounds_error=False, fill_value=0)
    # share of the way from the middle to the outline, mm it stands off the plane of the ear; None: under the skin
    rows = [(.62, None), (.80, -3.6), (.95, -2.8), (1.0, -1.2), (1.0, .6), (.96, 1.7), (.90, 1.5), (.84, .8), *((q, 0) for q in (.77, .7, .63, .56, .49, .42, .35, .28, .2, .1, .001))]; V, uv = [], []
    for r, o in rows:
        q = (e - c) * r + c; u = np.clip((q[:, 0] + 9.5) / 28, 0, 1.1); off = -2.6 + 3.8 * step(0, .13, u) + (EAR_OUT - 1.2) * u * (1 - .25 * step(1396, 1380, q[:, 1]))      # the lobe lies closer
        w = q + np.stack([14 * k * (x := np.clip((q[:, 1] - 1410) / 28, 0, 1.2) ** 2 * np.clip(1 - abs(q[:, 0] - 6) / 22, 0, 1)), 26 * k * x], -1); w = root + (w - root) * g      # bigger or smaller round the place where it grows; pointed ones are drawn out up and back
        skin = side(np.clip(w[:, 0], -14, 22), np.clip(w[:, 1], 1376, 1448)); x = skin - 3 if o is None else skin + off * g + 8 * k * x + o * step(-10, -2, q[:, 0])
        if o is not None and o >= 0 and r < .97: x = np.maximum(x + dent(q), np.minimum(x, skin + .5))
        V.append(np.stack([x, w[:, 0], w[:, 1]], -1)); uv.append(ear_uv(q[:, 0], q[:, 1]))
    V = np.array(V).transpose(1, 0, 2); n = V.shape[1]; V = V.reshape(-1, 3); uv = np.array(uv).transpose(1, 0, 2).reshape(-1, 2)
    p = P.add('ear.L', V, outward(V, grid(len(e), n, True), np.tile([1., -.3, 0], (len(V), 1))), 'skin', 'head', 'Face', None, uv)
    plain = np.tile(np.arange(n) >= 5, len(e))[:, None]; p['N'] = np.where(plain, norm(p['N'] + [1.2, -.8, 0]), p['N']); P.mirror(p, 'ear.R')      # the open side stays in the light; the rim keeps its own direction, so that its outline shows from the side


def _head_bones(V):
    """The head turns on the atlas, the neck on the last neck vertebra: everything above the jaw's lower edge and the nape goes with the head, below the hollow of the throat and the seventh spine nothing moves."""
    z = V[:, 2] - .36 * (V[:, 1] + 10); b = step(-10, 30, V[:, 1]); n = step(1340 + 6 * b, 1300 - 10 * b, z); c = step(1300 + 8 * b, 1266 - 26 * b, z)      # softer at the nape, which folds when the head goes back
    import body; more = np.clip((body.NECK - 1) / .5, 0, 1); c = np.maximum(c, more * step(.97, 1.14, np.hypot(V[:, 0] / (34.5 * body.NECK), (V[:, 1] + 7) / (37 + 18 * (body.NECK - 1)))) * step(1345, 1322, z))      # the slope of a thick neck stays with the shoulders
    return [('head', 1 - n), ('neck', n * (1 - c)), ('upperChest', n * c)]


def collarbones(P):
    """The upper edge of the collarbones, drawn on the skin where the fitted bones lie."""
    th, t = np.meshgrid(np.linspace(-80, 80, 161) * D, np.linspace(T_[20], T_[-1], 160), indexing='ij'); q = shell(th, t).reshape(-1, 3); at = LinearNDInterpolator(q[:, [0, 2]], q[:, 1])
    for s in (1, -1):
        C, m, w = stroke(np.array([(10, 1258.5), (15, 1262.5), (23, 1266), (36, 1267.5), (52, 1269)]) * [s, 1], (.2, 1.2, 1.3, .9, .1), 16); G = np.stack([C + m * w, C - m * w]); V = np.stack([G[..., 0], at(G) - .4, G[..., 1]], -1).reshape(-1, 3)
        P.add('collarbone', V, outward(V, grid(2, 16), np.tile([0, -1, .3], (32, 1))), 'ink', _head_bones(V), uv=np.tile([.75, .25], (32, 1)), line=False)
