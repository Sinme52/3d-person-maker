"""Face relief taken from a real head sculpt and fitted to the knight's proportions.

basehead.npz holds the head of "GEO-body_female_realistic" (multires level 2) from Blender Studio's
Human Base Meshes bundle 1.4.1, public domain (CC0): https://download.blender.org/demo/asset-bundles/human-base-meshes/
The mesh is warped with a thin-plate spline between landmarks on the sculpt and where the knight has them.
"""
import os
from kit import *
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.interpolate import RBFInterpolator

DY = 52.0                                   # the sculpt sits this much further forward than the knight's head


# midline, forehead to chin: height on the sculpt -> depth and height traced from the turnaround's side view
PROFILE = ((1557, -90.6, 1592), (1551, -89.8, 1581), (1547, -86.4, 1575.5), (1542, -82.2, 1566), (1534, -83.2, 1559.5), (1527, -87, 1553),
           (1519, -90.6, 1547.5), (1512, -95, 1543), (1504, -99.3, 1536.5), (1498, -97.8, 1532), (1494, -94.5, 1529), (1491.5, -89.5, 1527),
           (1486, -84.4, 1523.5), (1482, -83.9, 1519), (1475, -85, 1514), (1470, -83.5, 1510.8), (1467, -79.5, 1508.7), (1460, -79.2, 1504.5),
           (1456, -77.3, 1500.5), (1452, -73, 1496), (1446, -70, 1492), (1440, -69, 1486.5), (1433, -68.3, 1481.5), (1426, -64.5, 1477))



def jaw(y):
    """Height of the jaw's lower and rear border at depth y, from the chin round the angle to the ear lobe."""
    return np.interp(y, [-60, -45, -30, -20, -10, 0, 5, 11, 14, 17], [1474, 1478, 1485, 1490, 1496.5, 1504.5, 1510.5, 1520.5, 1532, 1539])


class Cast:
    """Height field queries on a mesh."""

    def __init__(self, V, F):
        self.t = BVHTree.FromPolygons(V.tolist(), [tuple(f) for f in F])

    def hit(self, o, d):
        h = self.t.ray_cast(Vector(o), Vector(d))[0]
        return np.array(h) if h is not None else np.full(3, np.nan)

    def front(self, x, z):
        return self.hit((x, -900, z), (0, 1, 0))

    def side(self, y, z):
        return self.hit((400, y, z), (-1, 0, 0))

    def back(self, z):
        return self.hit((0, 900, z), (0, -1, 0))


def lid_curves(c, n):
    """Upper and lower rim of the sculpt's left eye opening, inner to outer corner, n points each."""
    xs = np.linspace(20, 47, 109)
    up, lo = [], []
    for x in xs:
        zs = np.arange(1524, 1546, .2)
        y = np.array([c.front(x, z)[1] for z in zs])
        deep = np.flatnonzero(y > np.nanmin(y) + 9)
        if len(deep) > 1:
            up.append((x, zs[deep[-1]] + .2)); lo.append((x, zs[deep[0]] - .2))
    up, lo = np.array(up), np.array(lo)
    a, b = (up[0] + lo[0]) / 2 - [.5, 0], (up[-1] + lo[-1]) / 2 + [.5, 0]
    f = lambda q: spline(np.vstack([[a], q[4:-4:8], [b]]), 200)[np.linspace(0, 199, n).astype(int)]
    return f(up), f(lo)


def fitted(up, lo):
    """up, lo: the knight's lid curves, inner to outer corner. Returns warped V, F, the sculpt's own coordinates and those with softened nostrils."""
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'basehead.npz'))
    R, F = d['V'].astype(float), d['F']
    # soften the nostrils: narrowed to the knight's nose they would turn into sharp notches
    w = gauss(abs(R[:, 0]), 8, 7) * gauss(R[:, 2], 1496, 5) * smoothstep(-128, -140, R[:, 1])
    T3 = np.vstack([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
    S = R
    for _ in range(60):
        S = S + np.minimum(1.6 * w, 1)[:, None] * (laplace(S, T3, .6) - S)
    R0, R = R, S
    c = Cast(R, F)
    src, dst = [], []

    def fr(x, z, q):
        src.append(c.front(x, z)); dst.append(q)

    def sd(y, z, q):
        src.append(c.side(y, z)); dst.append(q)

    # off the midline: depths follow the side view too (brow, eyes and mouth corner sit well behind the bridge)
    for x, z, q in ((15.5, 1498, (11.5, -87, 1530.5)), (12, 1530, (10, -73, 1562)), (24, 1467, (20.5, -65, 1511)), (12, 1474.5, (9.5, -81.5, 1512.8)),
                    (12, 1459, (9.5, -76, 1502.5)), (20, 1555, (20, -85, 1589)), (35, 1557, (38, -73, 1593)), (50, 1551, (55, -54, 1589)),
                    (33, 1517, (38, -65.5, 1545)), (33, 1524, (38, -65, 1551)), (46, 1508, (49, -57.5, 1540)), (44, 1480, (44.5, -55.5, 1518)),
                    (24, 1490, (22, -70, 1523)), (20, 1434, (13.8, -62, 1483)), (34, 1450, (28, -52, 1494)), (40, 1590, (42, -70, 1629))):
        fr(x, z, q)
    for z, z2 in ((1620, 1665), (1590, 1630)):
        p = c.front(0, z); src.append(p); dst.append([0, p[1] + DY, z2])
    for z, y2, z2 in PROFILE:
        src.append(c.front(0, z)); dst.append([0, y2, z2])
    for y, y2, z2 in ((-126, -57, 1474.8), (-110, -47, 1477.5), (-97, -36, 1480.5)):         # under the chin
        src.append(c.hit((0, y, 1300), (0, 0, 1))); dst.append([0, y2, z2])
    for y, z, q in ((-60, 1552, (73, 8, 1610)), (-20, 1552, (76, 48, 1612)), (-100, 1500, (62.5, -33, 1537)), (-70, 1500, (65, 0, 1546)), (-75, 1470, (57.8, -8, 1517)),
                    (-40, 1410, (39, 14, 1464)), (-20, 1390, (43, 30, 1441)), (-60, 1600, (66, -4, 1643)), (0, 1600, (62, 52, 1643)), (0, 1530, (66, 62, 1588))):
        sd(y, z, q)
    # jaw: fuller lower cheek, the border from the front of the ear lobe round the angle to the chin, and the step in to the neck
    for y, z, q in ((-88, 1460, (53, -27, 1509.5)), (-105, 1455, (43.5, -40, 1504)), (-88, 1480, (59, -27, 1523)), (-105, 1478, (54, -42, 1521)),
                    (-61, 1477, (61, 14, 1533)), (-62, 1468, (59.8, 11, 1521)), (-66, 1459, (56.3, 5, 1511.5)), (-72, 1452, (51, -3, 1503.5)),
                    (-80, 1446, (44, -14, 1495.5)), (-90, 1441, (35.5, -26, 1489)), (-102, 1435, (25, -41, 1482)),
                    (-48, 1470, (49, 24, 1526)), (-59, 1446, (41, 9, 1499)), (-68, 1438, (36.5, -4, 1491)), (-78, 1432, (30, -16, 1486)), (-90, 1427, (24, -29, 1482))):
        sd(y, z, q)
    # ear: always behind the jaw's rear border, lobe starting where that border ends
    for y, z, y2, z2 in ((-58, 1486, 17, 1545), (-52, 1484, 22, 1543), (-40, 1490, 32, 1549), (-54, 1497, 20, 1556), (-53, 1508, 20, 1566.5),
                         (-27, 1515, 43, 1575), (-31, 1525, 39.5, 1587), (-40, 1532, 31, 1595), (-49, 1526, 21, 1588)):
        p = c.side(y, z); src.append(p); dst.append([p[0] - .5, y2, z2])
    for z, y2, z2 in ((1400, -21, 1456), (1380, -24, 1430)):
        src.append(c.front(0, z)); dst.append([0, y2, z2])
    for z, y2, z2 in ((1390, 62, 1442), (1420, 58, 1470), (1450, 60, 1499), (1500, 84, 1540), (1550, 101, 1586), (1600, 92, 1638)):
        src.append(c.back(z)); dst.append([0, y2, z2])
    src.append(np.array([0, -55, 1641.4])); dst.append([0, -1, 1688.5])
    n = 9
    for s, t, w in zip(lid_curves(c, n), (up, lo), (1, 0)):
        t = np.asarray(t)[np.linspace(0, len(t) - 1, n).astype(int)]
        for i in range(n):
            if w or 0 < i < n - 1:
                p, q = s[i], t[i]
                o = [0, .8 if w else -.8]                       # sample the skin just outside the rim
                y = c.front(p[0], p[1] + o[1])[1]
                src.append(np.array([p[0], y, p[1]])); dst.append([q[0], y + DY + np.interp(q[0], [17.5, 34, 51.5], [6, 10, 19]) + (0 if w else 1), q[1]])
    S, T = np.array(src), np.array(dst, float)
    side = S[:, 0] > 1
    m = np.array([-1., 1, 1])
    S, T = np.vstack([S, S[side] * m]), np.vstack([T, T[side] * m])
    ok = np.isfinite(S).all(1)
    V = R + RBFInterpolator(S[ok], (T - S)[ok], kernel='thin_plate_spline', smoothing=.5)(R)
    # round the cheek: evens out the creases the landmarks leave between the mouth corner and the jaw
    a = abs(V[:, 0])
    w = smoothstep(26, 36, a) * smoothstep(6, -14, V[:, 1]) * smoothstep(3, 14, V[:, 2] - jaw(V[:, 1])) * smoothstep(1550, 1538, V[:, 2])
    w = np.maximum(w, smoothstep(13, 22, a) * smoothstep(8, -8, V[:, 1]) * smoothstep(1534, 1544, V[:, 2]) * smoothstep(1557.5, 1554, V[:, 2]))   # under the eyes
    V0 = V
    for _ in range(150):
        V = V + w[:, None] * (laplace(V, T3, .6) - V)
    G = V0 - V                                   # and give back the volume the smoothing took
    for _ in range(150):
        G = laplace(G, T3, .6)
    V = V + 1.25 * G * w[:, None] ** .5
    # light pass along the jaw border, leaving the ear alone
    d = V[:, 2] - jaw(V[:, 1])
    w = smoothstep(16, 24, a) * smoothstep(-16, -9, d) * smoothstep(24, 14, d) * smoothstep(20, 13, V[:, 1]) * smoothstep(1541, 1534, V[:, 2])
    V0 = V
    for _ in range(22):
        V = V + w[:, None] * (laplace(V, T3, .6) - V)
    G = V0 - V
    for _ in range(14):
        G = laplace(G, T3, .6)
    V = V + 1.3 * G * w[:, None] ** .5
    # the bottom of the neck disappears inside the collar
    k = smoothstep(1462, 1440, V[:, 2])
    q = np.hypot(V[:, 0] / 45, (V[:, 1] - 18) / 46)
    f = 1 + k * (np.minimum(q, 1) / np.maximum(q, 1e-6) - 1)
    V[:, 0] *= f; V[:, 1] = 18 + (V[:, 1] - 18) * f
    return V, F, R0, R
