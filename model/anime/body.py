"""Neck to feet of the courier: jacket, sailor collar, neckerchief, pleated skirt, tights, boots, hands. Sizes are read off the turnaround (reference/courier_body.png)."""
import numpy as np
import skeleton as sk
from skeleton import SHO, ELB, WRI, HIP, KNEE, ANK, HAND, PALM, FORE, FINGERS
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from shape import *

X, Y, UPZ = np.eye(3)
# height | half width, front y, back y
TORSO = table([(1304, 40, -34, 42), (1290, 50, -40, 46), (1276, 70, -50, 50), (1264, 90, -60, 54), (1252, 108, -72, 58), (1240, 121, -84, 63), (1212, 122, -108, 65), (1185, 120, -122, 65), (1160, 118, -129, 64), (1120, 116, -131, 60), (1080, 112, -127, 55), (1040, 109, -122, 53), (1010, 109, -119, 55), (978, 112, -119, 60), (950, 112, -119, 64)])


NECK = 1.                                                       # how much thicker the neck is (looks.py)


def torso(az, z, out=0.):
    """Point of the trunk; az degrees, 0 front, + her left."""
    w, f, b = TORSO(z); s, c = np.sin(az * D), np.cos(az * D); m = (f + b) / 2 * .5; d = np.where(c > 0, m - f, b - m); e = 2.25
    r = (abs(s / (w + out)) ** e + abs(c / (d + out)) ** e) ** (-1 / e); return np.stack(np.broadcast_arrays(r * s, m - r * c, z), -1)


def trunk(z, soft=26):
    """Weights of the spine by height."""
    a, b, c = step(965 - soft, 965 + soft, z), step(1058 - soft, 1058 + soft, z), step(1140 - soft, 1140 + soft, z)
    return [('hips', 1 - a), ('spine', a * (1 - b)), ('chest', a * b * (1 - c)), ('upperChest', a * b * c)]


def shell(P, name, G, mat, bones, uv, thick=2.5, closed=False, inside=None, line=True, hollow=None, seam=None, **k):
    """A grid of points G (u, v, 3) as a thin solid. bones: function of the points. inside: uv of the back. seam: the picture's own width, when it goes round a closed grid."""
    n, m = G.shape[:2]; V = G.reshape(-1, 3); F = grid(n, m, closed); N = welded(V, F); c = V - (V.mean(0) if hollow is None else hollow(V)); 
    if np.sum(N * c) < 0: F = F[:, ::-1]; N = -N
    o = n * m; B = V - N * np.broadcast_to(np.asarray(thick, float), (n, m)).reshape(-1, 1) if np.ndim(thick) else V - N * thick
    if closed: rims = [np.arange(n) * m, np.arange(n) * m + m - 1]
    else: rims = [np.r_[np.arange(n) * m, (n - 1) * m + np.arange(1, m), np.arange(n - 1)[::-1] * m + m - 1, np.arange(1, m - 1)[::-1]]]
    own = {(int(a), int(b)) for f in F for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}; E = []
    for r in rims:
        r2 = np.roll(r, -1); e = np.vstack([np.stack([r, r2, r2 + o], 1), np.stack([r, r2 + o, r + o], 1)]); E.append(e[:, ::-1] if (int(r[0]), int(r2[0])) in own else e)
    W = np.vstack([V, B]); F = np.vstack([F, F[:, ::-1] + o] + E); uv = np.asarray(uv, float).reshape(-1, 2); w = [(b, np.r_[q, q]) for b, q in bones(V)]; uv = np.vstack([uv, uv if inside is None else np.tile(inside, (o, 1))])
    if seam:                                                     # the last strip ends on points of its own, one picture width further on
        t = (F < o).all(1) & (F >= o - m).any(1) & (F < m).any(1); F[t] = np.where(F[t] < m, F[t] + 2 * o, F[t]); W = np.vstack([W, V[:m]]); w = [(b, np.r_[q, q[:m]]) for b, q in w]; uv = np.vstack([uv, uv[:m] + [seam, 0]])
    p = P.add(name, W, F, mat, w, uv=uv, line=line, **k); p['outside'] = ~((np.arange(len(W)) >= o) & (np.arange(len(W)) < 2 * o)); return p


def limb(rows, seg=20):
    """Tube through rows of (centre, half width across, half depth, front, up...) with even rings -> grid (seg, n, 3)"""
    C = np.array([r[0] for r in rows], float); a = np.arange(seg) * 2 * np.pi / seg; T = norm(np.gradient(C, axis=0)); out = []
    for (c, rx, ry, *f), t in zip(rows, T):
        y = norm((f[0] if f else -Y) - t * ((f[0] if f else -Y) @ t)); x = np.cross(y, t); out.append(np.asarray(c)[None] + x * rx * np.cos(a)[:, None] + y * ry * np.sin(a)[:, None])
    return np.array(out).transpose(1, 0, 2)


def smooth_rows(keys, n):
    """keys: (t, values...) -> n even rows"""
    k = np.array(keys, float); return PchipInterpolator(k[:, 0], k[:, 1:], axis=0)(np.linspace(k[0, 0], k[-1, 0], n))


def around(n, m):
    return np.stack(np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing='ij'), -1)


def mirrored(P, p): P.mirror(p, p['name'][:-2] + '.R')


# ---------------------------------------------------------------- clothes
def jacket(P):
    az = np.unique(np.r_[np.linspace(-180, 180, 57), -6, 0, 6]); a = abs(az); top = np.interp(a, [0, 14, 28, 45, 70, 110, 180], [1160, 1176, 1205, 1234, 1268, 1279, 1284]); low = 985 + 26 * np.clip(1 - a / 6, 0, 1) - 3 * np.cos(az * D); t = np.linspace(0, 1, 15)
    z = top[:, None] + (low - top)[:, None] * t; G = torso(az[:, None], z, 2.5 + 3 * step(1015, 984, z)); uv = np.stack([.5 + az[:, None] / 360 * .99 + 0 * z, (1300 - z) / 330], -1)
    p = shell(P, 'jacket', G, 'jacket', lambda V: trunk(V[:, 2]), uv, 3, hollow=lambda V: V * [0, 0, 1])
    # the insert behind the neckline; the bare chest over it belongs to the head and neck (face.py)
    az = np.linspace(-58, 58, 17); tp = 1259 + 5 * (abs(az) / 58) ** 2; z = tp[:, None] + (1150 - tp)[:, None] * np.linspace(0, 1, 6); G = torso(az[:, None], z, .4)
    shell(P, 'insert', G, 'navy', lambda V: trunk(V[:, 2]), np.stack([.02 + .05 * around(17, 6)[..., 0], .52 + (tp[:, None] - z) / 100 * .4], -1), 1.5, hollow=lambda V: V * [0, 0, 1])


def fc_plain(n):
    import face; return face.plain_uv(n)


def arm_bones(V):
    """Her left arm: how the sleeve follows shoulder, upper and lower arm, hand."""
    u, l = norm(ELB - SHO), norm(WRI - ELB); a = (V - SHO) @ u; b = (V - ELB) @ norm(u + l); c = (V - WRI) @ norm(l + HAND)
    s, e, h = step(-34, 34, a), step(-30, 30, b), step(-14, 12, c); return [('upperChest', (1 - s) * .45), ('leftShoulder', (1 - s) * .55), ('leftUpperArm', s * (1 - e)), ('leftLowerArm', e * (1 - h)), ('leftHand', e * h)]


def sleeve(P):
    S0 = SHO + [-46, -6, 8]; path = np.vstack([S0, SHO + [-6, 0, 3], SHO + (ELB - SHO) * .33 + [3, 0, 5], SHO + (ELB - SHO) * .7 + [2, 1, 2], ELB, ELB + (WRI - ELB) * .35, ELB + (WRI - ELB) * .68, WRI - norm(WRI - ELB) * 46]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; L /= L[-1]
    n = 19; C = CubicSpline(L, path)(np.linspace(0, 1, n)); R = PchipInterpolator(L, [(36, 36), (52, 53), (44, 46), (38, 41), (36, 39), (36.5, 38), (35.5, 37), (33.5, 34)])(np.linspace(0, 1, n))
    G = limb([(c, *r) for c, r in zip(C, R)], 20); uv = around(21, n)[:-1] * [.98, .96] + [.01, .02]
    p = shell(P, 'sleeve.L', G, 'sleeve', arm_bones, uv, 2, True, seam=.98, hollow=lambda V: np.repeat(C[None], 20, 0).reshape(-1, 3)); mirrored(P, p)
    d = norm(WRI - ELB); q = WRI + (HAND - d) * 0; C = np.array([q + d * t for t in (-72, -70, -50, -28, -20)]) + 0; G = limb([(c, r, r * 1.03) for c, r in zip(C, (38, 40.5, 40.5, 41, 40.5))], 22); s = around(22, 5) * [0, 1] + [.5, 0]; s[..., 1] = np.array([.04, .06, .45, .93, .97]); s = s * [1, .2] + [.55, .52]
    p = shell(P, 'cuff.L', G, 'navy', arm_bones, s, 3.5, True, hollow=lambda V: np.repeat(C[None], 22, 0).reshape(-1, 3)); mirrored(P, p)


COLLAR = [((0, -127, 1184), (0, -135, 1168)), ((17, -114, 1208), (44, -131, 1181)), ((30, -91, 1236), (85, -112, 1207)), ((41, -64, 1262), (116, -74, 1239)), ((48, -32, 1282), (130, -21, 1262)), ((51, 2, 1296), (133, 22, 1265)), ((45, 32, 1302), (131, 53, 1244)), ((34, 45, 1303), (123, 71, 1200)),
          ((25, 50, 1303), (113, 78, 1152)), ((20, 51, 1303), (104, 75, 1147)), ((10, 52, 1303), (56, 77, 1146)), ((0, 53, 1303), (0, 78, 1146))]


def collar(P):
    k = np.array(COLLAR, float); a, b = k[:, 0], k[:, 1]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff((a + 2 * b) / 3, axis=0), axis=1))]; s /= s[-1]; q = np.unique(np.r_[np.linspace(0, 1, 28), s[8], s[9]]); t = np.array([0, .12, .3, .5, .68, .84, .95, 1])
    f = lambda K: PchipInterpolator(s, K, axis=0)(q); A, B = f(a), f(b); G = A[:, None] * (1 - t)[None, :, None] + B[:, None] * t[None, :, None]; n = np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)); n = norm(n); n = n * np.sign(np.sum(n * (G - [0, -10, 1180]), -1, keepdims=True)); n = norm(gaussian_filter1d(n, 1.6, axis=0, mode='nearest'))
    G = G + n * (np.sin(np.pi * t) * 5)[None, :, None] * step(0, .2, q)[:, None, None] + n * 2.5; G[0, :, 0] = 0; G[-1, :, 0] = 0
    uv = np.stack(np.broadcast_arrays(.02 + .5 * q[:, None], .02 + .44 * t[None]), -1); w = lambda V: [('upperChest', 1 - .55 * step(70, 150, abs(V[:, 0])) * step(1160, 1240, V[:, 2])), ('leftShoulder', .55 * step(70, 150, abs(V[:, 0])) * step(1160, 1240, V[:, 2]))]
    p = shell(P, 'collar.L', G, 'navy', w, uv, 3, hollow=lambda V: np.tile([0, -10, 1180], (len(V), 1))); mirrored(P, p)


def strip(P, name, C, w, up, mat, bones, thick=5., nu=7, uv=None, fold=0.):
    """A soft band: centre line, half width, facing direction."""
    C = np.asarray(C, float); T = norm(np.gradient(C, axis=0)); up = norm(np.broadcast_to(np.asarray(up, float), C.shape)); x = norm(np.cross(T, up)); up = np.cross(x, T); u = np.linspace(-1, 1, nu); b = (1 - u ** 2) ** .5 * thick + fold * np.cos(2.5 * np.pi * u) * (1 - u ** 2)
    G = C[None] + x[None] * (u[:, None] * np.asarray(w)[None])[..., None] + up[None] * (b[:, None] * np.minimum(1, np.asarray(w)[None] / 10))[..., None]
    return shell(P, name, G, mat, bones, around(nu, len(C)) if uv is None else uv, 2.4, hollow=lambda V: (C[None] - up[None] * 40 + 0 * G).reshape(-1, 3))


def neckerchief(P):
    ch = lambda V: [('upperChest', np.ones(len(V)))]; hang = lambda n: lambda V: [('upperChest', 1 - step(1150, 1128, V[:, 2])), (f'scarf{n}_0', step(1150, 1128, V[:, 2]) * (1 - step(1110, 1075, V[:, 2]))), (f'scarf{n}_1', step(1110, 1075, V[:, 2]))]; knot = np.array([0, -146, 1160.])
    for s, n in ((1, 'L'), (-1, 'R')):
        C = curve([np.array(p) * [s, 1, 1] for p in ((80, -86, 1230), (64, -119, 1194), (38, -137, 1170), (8, -146, 1161))], 14); strip(P, 'scarf_band.' + n, C, np.interp(np.linspace(0, 1, 14), [0, .45, 1], [3, 13, 8]), [s * .5, -1, .25], 'scarf', ch, 3)
    for n, pts, w in (('L', ((4, -147, 1154), (12, -155, 1118), (20, -163, 1070), (25, -164, 1022)), (6, 14, 17, 15, .6)), ('R', ((-4, -146, 1154), (-13, -152, 1118), (-24, -160, 1068), (-30, -162, 1020)), (6, 17, 22, 17, .6))):
        C = curve(pts, 16); strip(P, 'scarf_tail.' + n, C, np.interp(np.linspace(0, 1, 16), [0, .3, .62, .85, 1], w), [.12 if n == 'L' else -.1, -1, .05], 'scarf', hang(n), 3.5, 9, fold=1.6)
    a, b = np.meshgrid(np.linspace(-np.pi, np.pi, 17), np.linspace(-np.pi / 2, np.pi / 2, 9), indexing='ij'); e = .55; V = np.stack([17 * power(np.cos(b), e) * power(np.sin(a), e), -9 * power(np.cos(b), e) * power(np.cos(a), e), 14 * power(np.sin(b), e) * (1 + .12 * np.cos(a))], -1).reshape(-1, 3)
    P.add('scarf_knot', V + knot, outward(V, grid(17, 9), V), 'scarf', 'upperChest', uv=np.tile([.5, .02], (len(V), 1)))
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 13), np.linspace(0, np.pi / 2, 4), indexing='ij'); V = np.stack([6 * np.cos(a) * np.sin(b), -2.5 * np.cos(b), 6 * np.sin(a) * np.sin(b)], -1).reshape(-1, 3); P.add('button', V + torso(-1.5, 1036., 3), outward(V, grid(13, 4), V - [0, 2, 0]), 'jacket', trunk(np.full(len(V), 1036.)), uv=np.tile([.02, .985], (len(V), 1)))


PLEATS, HEM, WAIST = 18, 606., 986.
SKIRT = table([(990, 105, 91, -30), (968, 107, 93, -30), (900, 131, 109, -28), (753, 174, 137, -22), (606, 208, 158, -17)])     # height | half width, half depth, middle


def skirt_at(a, z, out=0.):
    w, d, c = SKIRT(z); return np.stack(np.broadcast_arrays((w + out) * np.sin(a), c - (d + out) * np.cos(a), z), -1)


SWAY = 8                                                        # chains round the skirt


def skirt_bones(V):
    a = np.arctan2(V[:, 0], -(V[:, 1] + 22)); k = np.clip((940 - V[:, 2]) / (940 - HEM), 0, 1); x = (a / (2 * np.pi) * SWAY - .5) % SWAY; i = np.floor(x).astype(int) % SWAY; f = x - np.floor(x); f = f * f * (3 - 2 * f); leg = .5 * step(.02, .42, k); l = step(-62, 62, V[:, 0]); out = {'hips': (1 - step(0, .14, k)) * (1 - leg), 'leftUpperLeg': leg * l, 'rightUpperLeg': leg * (1 - l)}      # half goes with the thighs, half with swaying bones that hang on the thighs
    r = step(0, .14, k) * (1 - leg); lo = r * (1 - step(.38, .62, k)); hi = r - lo
    for j in range(SWAY):
        m = (i == j) * (1 - f) + ((i + 1) % SWAY == j) * f; out[f'skirt{j}_0'] = m * lo; out[f'skirt{j}_1'] = m * hi
    return list(out.items())


def skirt(P):
    # one pleat: out over its face, then folded back under the next
    q = np.array([(0, 0), (.02, 1), (.36, 1.12), (.72, 1.04), (.955, .86), (.99, .06)]); a = np.concatenate([(i + q[:, 0]) for i in range(PLEATS)]) / PLEATS * 2 * np.pi - np.pi / PLEATS; h = np.tile(q[:, 1], PLEATS)
    z = np.r_[964, 940, 900, 840, 760, 690, 632, 622, HEM]; dep = np.interp(z, [HEM, 800, 964], [15, 10, 3]); G = np.stack([skirt_at(a, zz + 0 * a, h * d - d * .7) for zz, d in zip(z, dep)], 1); G[..., 2] += (4 * np.cos(a) * 0)[:, None]
    u = np.tile(q[:, 0], PLEATS); uv = np.stack(np.broadcast_arrays((.02 + .46 * u)[:, None], ((WAIST - z) / (WAIST - HEM) * .98 + .01)[None]), -1)
    shell(P, 'skirt', G, 'skirt', skirt_bones, uv, 3, True, hollow=lambda V: V * [0, 0, 1] + [0, -20, 0], inside=(.75, .5))
    a = np.linspace(0, 2 * np.pi, 41)[:-1]; G = np.stack([skirt_at(a, zz + 0 * a, o) for zz, o in ((990, -3), (988, 1), (968, 3.5), (958, 2))], 1); shell(P, 'waistband', G, 'skirt', lambda V: [('hips', np.ones(len(V)))], np.tile([.60, .02], (160, 1)), 3, True, hollow=lambda V: V * [0, 0, 1] + [0, -20, 0])


def leg_bones(V):
    h, k, a = step(905, 815, V[:, 2] - .25 * abs(V[:, 0] - 72)), step(KNEE[2] + 42, KNEE[2] - 42, V[:, 2]), step(ANK[2] + 24, ANK[2] - 20, V[:, 2] - .15 * V[:, 1]); return [('hips', 1 - h), ('leftUpperLeg', h * (1 - k)), ('leftLowerLeg', h * k * (1 - a)), ('leftFoot', h * k * a)]


def legs(P):
    k = smooth_rows([(-880, 62, -16, 60, 78), (-850, 70, -17, 68, 80), (-780, 75, -20, 62, 74), (-700, 80, -26, 53, 65), (-610, 85, -30, 45, 56), (-560, 90, -28, 41, 52), (-510, 97, -20, 39, 49.5), (-475, 103, -10, 41.5, 49), (-440, 109, 1, 44, 50), (-370, 116, 13, 44, 49), (-290, 119, 15, 36, 40), (-215, 122, 15, 28, 30.5), (-170, 124, 15, 27, 30)], 25); z = np.linspace(880, 170, 25)
    G = limb([((x, y, zz), rx, ry) for (x, y, rx, ry), zz in zip(k, z)], 22); V = G.reshape(-1, 3); p = P.add('leg.L', V, outward(V, grid(22, 25, True), V - np.repeat(np.column_stack([k[:, 0], k[:, 1], z])[None], 22, 0).reshape(-1, 3)), 'tights', leg_bones(V), uv=around(22, 25)); mirrored(P, p)
    a = np.linspace(0, 2 * np.pi, 33)[:-1]; z = np.array([975, 950, 920, 890, 860, 838, 822, 815]); G = np.stack([np.stack([w * np.sin(a), -14 - d * np.cos(a), zz + 0 * a + 30 * np.clip(abs(np.sin(a)) - .45, 0, 1) * step(900, 830, zz)], -1) for zz, w, d in zip(z, (94, 98, 108, 118, 122, 104, 60, 2), (76, 78, 82, 86, 86, 76, 50, 2))], 1); V = G.reshape(-1, 3)
    P.add('hips', V, outward(V, grid(32, 8, True), V - [0, -14, 900]), 'tights', 'hips', uv=around(32, 8), line=False)


BOOT = table([(204, 36.5, -31, 63, 0), (198, 37.5, -32, 64.5, 0), (160, 36.5, -33, 58, .5), (138, 37.5, -38, 58, 1.5), (120, 39.5, -45, 60, 3), (104, 42.5, -57, 62.5, 5), (88, 45.5, -79, 66, 8), (76, 47.5, -112, 68, 10), (66, 48.8, -138, 69.5, 11), (56, 49.5, -151, 70.5, 11), (44, 50, -157, 71, 11), (32, 50, -157, 71, 11)])     # height | half width, toe, heel, lean outwards


def boot_at(a, z, out=0.):
    w, f, b, x = BOOT(z); m = np.minimum(18., b - 30); s, c = np.sin(a), np.cos(a); d = np.where(c > 0, m - f, b - m); r = (abs(s / (w + out)) ** 2.3 + abs(c / (d + out)) ** 2.3) ** (-1 / 2.3); y = m - r * c
    return np.stack([125 + x * np.clip(-(y - 20) / 100, -.3, 1.6) + r * s * (1 - .10 * step(-20, 25, y) * step(120, 60, z)), y, np.broadcast_to(z, y.shape)], -1)


def foot_bones(V):
    a = step(ANK[2] + 40, ANK[2] - 6, V[:, 2] + .1 * V[:, 1]); t = step(-66, -100, V[:, 1]) * step(110, 80, V[:, 2]); return [('leftLowerLeg', 1 - a), ('leftFoot', a * (1 - t)), ('leftToes', a * t)]


def boots(P):
    a = np.linspace(-np.pi, np.pi, 33); z = np.r_[204, 199, 165, 140, 122, 108, 96, 86, 77, 69, 59, 46, 32]; G = np.stack([boot_at(a, zz + 0 * a, 0) for zz in z], 1); uv = np.stack(np.broadcast_arrays((a / (2 * np.pi) + .5)[:, None], ((210 - z) / 180)[None]), -1)
    p = shell(P, 'boot.L', G, 'boot', foot_bones, uv, 3, hollow=lambda V: np.column_stack([np.full(len(V), 128), np.clip(V[:, 1], -120, 25), V[:, 2]])); mirrored(P, p)
    a = np.linspace(-np.pi, np.pi, 49); b = boot_at(a, 46. + 0 * a, 5.0); y = b[:, 1]; bottom = 13 * step(-28, -16, y) * step(12, 3, y); inner = boot_at(a, 46. + 0 * a, -8)
    G = np.stack([np.column_stack([inner[:, :2], 0 * y + 37]), np.column_stack([b[:, :2], 0 * y + 36.5]), np.column_stack([b[:, :2], 0 * y + 34]), np.column_stack([b[:, :2], bottom + 3]), np.column_stack([boot_at(a, 46. + 0 * a, 3.5)[:, :2], bottom]), np.column_stack([[132, -40] + (b[:, :2] - [132, -40]) * [.02, .8], bottom])], 1); V = G.reshape(-1, 3)
    p = P.add('sole.L', V, outward(V, grid(49, 6), V - [132, -40, 20]), 'boot', foot_bones(V), uv=np.tile([.02, .985], (len(V), 1))); mirrored(P, p)


def hands(P):
    """Palm as a flat loft, fingers as tapering tubes that start inside it."""
    at = lambda l, f, o: WRI + HAND * l + FORE * f + PALM * o; rows = [(-34, 0, 0, 16, 13), (-22, 0, 0, 20.5, 17), (-10, 0, 0, 21, 16.5), (10, 1, 0, 24, 15.5), (28, 2, 0, 30, 15.5), (48, 2, .5, 32.5, 14.5), (66, 1.5, 1, 32, 12.5), (80, .5, .5, 29, 10), (90, 0, 0, 24, 6)]
    G = limb([(at(l, f, o), a, b, PALM) for l, f, o, a, b in rows], 18); V = G.reshape(-1, 3); C = np.repeat(np.array([at(l, f, o) for l, f, o, *_ in rows])[None], 18, 0).reshape(-1, 3); F = outward(V, grid(18, 9, True), V - C); n = len(V); V = np.vstack([V, at(92, 0, 0)]); F = np.vstack([F, [(i * 9 + 8, ((i + 1) % 18) * 9 + 8, n) for i in range(18)]])
    w = step(-16, 8, (V - WRI) @ HAND); import face; p = P.add('palm.L', V, F, 'skin', [('leftLowerArm', 1 - w), ('leftHand', w)], uv=face.plain_uv(len(V))); p['F'] = np.vstack([p['F'][:-18], outward(V, p['F'][-18:], np.tile(HAND, (len(V), 1)))]); p['N'] = welded(p['V'], p['F']); mirrored(P, p)
    for f, J in FINGERS.items():
        J = np.array(J); r0 = dict(Thumb=11, Index=8.6, Middle=8.8, Ring=8.3, Little=7.2)[f]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(J, axis=0), axis=1))]; back = J[0] - norm(J[1] - J[0]) * (10 if f != 'Thumb' else 6); s = np.r_[np.linspace(0, L[-1], 13), L[-1] + np.array([.4, .75, .95, 1.0]) * r0 * .8]; C = np.stack([np.interp(s, L, J[:, i]) for i in range(3)], -1); C[13:] = J[3] + norm(J[3] - J[2]) * (s[13:] - L[-1])[:, None]
        C = np.vstack([back, C]); s = np.r_[-10, s]; r = r0 * np.interp(s / L[-1], [-.2, 0, .5, 1], [1.02, 1, .92, .76]); r[-4:] *= [.93, .70, .36, .03]; V, F = tube(C, r, r * .92, np.tile(FORE if f == 'Thumb' else PALM, (len(C), 1)), 10, False)
        b = ('Metacarpal', 'Proximal', 'Distal') if f == 'Thumb' else ('Proximal', 'Intermediate', 'Distal'); q = np.tile(s, 10); w0, w1, w2 = step(-7, 5, q), step(L[1] - 6, L[1] + 6, q), step(L[2] - 5, L[2] + 5, q)
        mirrored(P, P.add(f'{f.lower()}.L', V, F, 'skin', [('leftHand', 1 - w0), (f'left{f}{b[0]}', w0 * (1 - w1)), (f'left{f}{b[1]}', w0 * w1 * (1 - w2)), (f'left{f}{b[2]}', w0 * w1 * w2)], uv=face.plain_uv(len(V))))


def chains():
    """Skirt bones; call before anything is weighted to them."""
    out = []
    for j in range(SWAY): out.append(sk.chain(f'skirt{j}', [skirt_at(np.array(2 * np.pi * (j + .5) / SWAY), np.array(z)) for z in (935., 775., HEM)], ('left' if j < SWAY // 2 else 'right') + 'UpperLeg'))
    for s, n in ((1, 'L'), (-1, 'R')): out.append(sk.chain('scarf' + n, [(s * 5, -147, 1150), (s * 15, -157, 1094), (s * 26, -163, 1022)], 'upperChest'))
    return out


def colliders():
    m = lambda p: np.array(p, float) * [-1, 1, 1]; out = [dict(name='head', bone='head', a=(0, 0, 1475), b=(0, -8, 1420), r=72), dict(name='neck', bone='neck', a=(0, -10, 1326), b=(0, -4, 1288), r=33 * NECK), dict(name='chest', bone='upperChest', a=(-55, -30, 1215), b=(55, -30, 1215), r=66), dict(name='chest', bone='chest', a=(0, -60, 1150), b=(0, -60, 1040), r=66)]
    for s, f in (('left', np.array), ('right', m)): out += [dict(name='legs', bone=s + 'UpperLeg', a=f(HIP + [0, 0, 10]), b=f(KNEE), r=62), dict(name='legs', bone=s + 'LowerLeg', a=f(KNEE), b=f(ANK), r=44), dict(name='shoulders', bone=s + 'UpperArm', a=f(SHO), b=f(ELB), r=42)]
    return out


def build(P):
    jacket(P); sleeve(P); collar(P); neckerchief(P); skirt(P); legs(P); boots(P); hands(P)
