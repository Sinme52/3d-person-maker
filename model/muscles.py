"""Muscles between skull and skin. Each one runs from its origin on the bone to where it holds the skin.

    m_<id>  development: the muscle gets thicker and lifts the skin over it
    x_<id>  contraction: the skin at the far end is pulled along the fibres towards the origin, the belly swells and the
            skin folds across the pull. An expression is therefore a set of contractions (EXPRESSIONS).

The courses follow textbook anatomy and are laid out on this head; python muscles.py writes them to muscles.npz.
Coordinates are the knight's before head.lengthen(): mm, x+ her left, y- front, z up. All fields are mirrored.
"""
import os
from kit import *
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
F, SIDE = 'front', 'side'
# id: name, course (front: x, z / side: y, z), half width along it, thickness, how deep it lies at both ends (0 skin … 1 bone), mm the skin rises when fully developed
STRAPS = {
    'front': ('前頭筋（おでこ）', [(F, 25, 1650), (F, 25, 1622), (F, 25, 1594)], [19, 21, 21], 2.2, (.85, .35), 2.0),
    'corr': ('皺眉筋（眉間）', [(F, 6, 1580), (F, 19, 1587), (F, 35, 1594)], [3.5, 5, 4], 3, (.95, .3), 3.0),
    'temp': ('側頭筋（こめかみ）', [(SIDE, 24, 1636), (SIDE, 6, 1606), (SIDE, -14, 1572)], [30, 26, 11], 5, (.8, .7), 6.0),
    'mass': ('咬筋（エラ・噛む筋肉）', [(SIDE, -16, 1548), (SIDE, -8, 1530), (SIDE, 1, 1510)], [13, 14, 11], 8, (.75, .8), 7.0),
    'zyg': ('大頬骨筋（頬から口角）', [(F, 57, 1551), (F, 42, 1531), (F, 26, 1512)], [4.5, 6, 4], 4.5, (.9, .3), 3.5),
    'lev': ('上唇挙筋（鼻の横から上唇）', [(F, 26, 1554), (F, 21, 1536), (F, 14, 1518)], [9, 7, 5], 3, (.9, .3), 2.2),
    'nas': ('鼻筋（小鼻）', [(F, 7, 1548), (F, 11, 1540), (F, 14, 1531)], [3.5, 4, 3], 1.6, (.8, .3), 1.2),
    'riso': ('笑筋・頬筋（頬の横）', [(SIDE, -8, 1518), (F, 42, 1512), (F, 26, 1509)], [6, 5, 3.5], 3, (.6, .3), 2.5),
    'dao': ('口角下制筋（口角の下）', [(F, 30, 1484), (F, 28, 1495), (F, 25, 1507)], [9, 6, 3.5], 2.6, (.8, .3), 2.0),
    'dli': ('下唇下制筋（下唇の下）', [(F, 19, 1481), (F, 14, 1490), (F, 9, 1499)], [7, 6.5, 5.5], 2.2, (.85, .3), 1.6),
    'ment': ('オトガイ筋（あご先）', [(F, 5, 1495), (F, 7, 1489), (F, 9, 1481)], [4.5, 6, 6], 4, (.9, .3), 3.0),
    'scm': ('胸鎖乳突筋（首）', [(SIDE, 40, 1535), (SIDE, 26, 1492), (SIDE, 2, 1452), (F, 14, 1424)], [9, 9, 8, 5], 8, (.35, .25), 6.0),
}
RINGS = {'ooc': ('眼輪筋（目のまわり）', (35, 1567.5), (26, 19), 8.5, 2.2, .35, 1.8), 'oor': ('口輪筋（口のまわり）', (0, 1508.5), (24, 11.5), 6.5, 3.5, .4, 2.4)}
ORDER = ['front', 'corr', 'temp', 'ooc', 'nas', 'lev', 'zyg', 'riso', 'mass', 'oor', 'dao', 'dli', 'ment', 'scm']
NAME = {k: (STRAPS.get(k) or RINGS[k])[0] for k in ORDER}; RISE = {k: (STRAPS.get(k) or RINGS[k])[-1] for k in ORDER}
NS, NW, NR = 28, 9, 60


def store():
    global _S
    try:
        return _S
    except NameError:
        _S = dict(np.load(os.path.join(HERE, 'muscles.npz'))); return _S


# ---- where a skin point lies on a muscle
def along(c, k):
    """Place along the fibres (0 origin … 1 end), distance over half width, direction of the pull, distance in mm."""
    c.memo = getattr(c, 'memo', {})
    if k not in c.memo:
        P, w = store()[k + '_line'], store()[k + '_w']; u = np.linspace(0, 1, len(P)); v = np.linspace(0, 1, 600); P = np.stack([np.interp(v, u, x) for x in P.T], -1); w = np.interp(v, u, w)
        for _ in range(60): P[1:-1] = (P[:-2] + P[1:-1] + P[2:]) / 3
        q = np.stack([c.a, c.y, c.z], -1)
        d, i = cKDTree(P).query(q)
        t = -norm(np.gradient(P, axis=0))[i]; t = np.stack([t[:, 0] * c.s, t[:, 1], t[:, 2]], -1)
        c.memo[k] = i / (len(P) - 1), d / w[i], t, d
    return c.memo[k]


def ring(c, k):
    _, (x0, z0), (rx, rz), w, *_ = RINGS[k]
    r = np.hypot((c.a - x0) / rx, (c.z - z0) / rz) if x0 else np.hypot(c.a / rx, (c.z - z0) / rz)
    m = np.where(r > 1e-6, np.hypot(c.a - x0, c.z - z0) / np.maximum(r, 1e-6), min(rx, rz))         # radius in this direction
    return (r - 1) * m / w


def out(c):
    return np.zeros_like(c.V) if c.N is None else c.N


def grow(k):
    """Development: skin over the belly rises by RISE mm per 100 %."""
    def f(c):
        if k in RINGS:
            h = np.exp(-np.abs(ring(c, k)) ** 2.4) * smoothstep(-15, -38, c.y) * (1 - smoothstep(0, 1, inside(c)) if k == 'ooc' else .55 + .45 * smoothstep(8, 13, abs(c.z - 1508.5)))
        else:
            s, d, _, _ = along(c, k)
            h = np.exp(-(d / 1.12) ** 2) * (.3 + .7 * np.sin(np.pi * np.clip(s, 0, 1)) ** .8)
            if k in ('zyg', 'lev', 'corr', 'front'): h = h * (1 - inside(c))
            if k in ('mass', 'temp'): h = h * smoothstep(26, 4, c.y) if k == 'mass' else h * (1 - earish(c))
        return out(c) * (.01 * RISE[k] * h)[:, None]
    return f


def earish(c): return smoothstep(1.35, 1.0, np.hypot((c.y - 34) / 22, (c.z - 1568) / 34)) * smoothstep(50, 60, c.a)


def pull(k, mm, belly=0, reach=1.5, start=.15, end=9, cross=1.):
    """Contraction: the far end travels mm towards the origin; belly: swelling in mm."""
    def f(c):
        s, d, t, far = along(c, k)
        side = far / np.maximum(d, 1e-6) * reach; r = np.where(d > 1e-6, side, 1); r = r + (end - r) * smoothstep(.6, 1, s)          # the hold widens smoothly towards the end
        w = np.exp(-(far / r) ** 2) * smoothstep(start, 1, s) ** .8
        h = np.exp(-(d / 1.2) ** 2) * np.sin(np.pi * np.clip(s, 0, 1)) ** 1.2
        return t * (.01 * mm * w)[:, None] + out(c) * (.01 * belly * h)[:, None]
    return f


def add(*fs): return lambda c: sum(f(c) for f in fs)
def field(f): return lambda c: f(c) * .01                      # mm at full contraction → per %
def v3(c, x=0, y=0, z=0): return np.stack([np.broadcast_to(np.asarray(k, float), c.x.shape) for k in (x, y, z)], -1)
def g(v, m, r): return np.exp(-((v - m) / r) ** 2)


# ---- eyelids
def lids(a):
    import head
    q = np.clip(a, 17.6, 51.4); return np.interp(q, *head_rim()[0]), np.interp(q, *head_rim()[1])


def head_rim():
    import head
    global _R
    try:
        return _R
    except NameError:
        _, u, l = head.eye_outline(); _R = [(q[np.argsort(q[:, 0]), 0], q[np.argsort(q[:, 0]), 1]) for q in (u, l)]; return _R


def inside(c):
    """1 on the lids next to the eye, 0 from the crease outwards."""
    up, lo = lids(c.a); m = (up + lo) / 2; h = (up - lo) / 2 + 1.2
    return smoothstep(4.5, .5, np.maximum(abs(c.z - m) - h, 1.2 * np.maximum(abs(c.a - 34.5) - 17.5, 0))) * c.front


def ball(a, z):
    """Front of the eye itself (y) at a place of the picture plane."""
    S = store(); form = lambda a, z: np.stack([u ** i * v ** j for u, v in [((a - 38) / 26, (z - 1562) / 22)] for i in range(5) for j in range(5 - i)], -1)
    if 'fit' not in S:
        S['fit'] = np.linalg.lstsq(form(S['ball'][:, 0], S['ball'][:, 2]), S['ball'][:, 1], rcond=None)[0]       # smooth, so that lids stay smooth
    return form(np.clip(a, 12, 64), np.clip(z, 1541, 1584)) @ S['fit']


def ride(c, d, lift=0.):
    """Push a displacement forward where it would take the skin into the eyeball."""
    m = c.front * (c.kind != 'eye') * smoothstep(12, 16, c.a) * smoothstep(66, 60, c.a) * smoothstep(1540, 1545, c.z) * smoothstep(1586, 1582, c.z)
    q = c.V + d; gap = np.minimum(ball(c.a, c.z) - c.y, 1.6); gap = gap + lift * smoothstep(-1.2, .3, gap) * (1.6 - gap)      # the inside of a lid stays behind its outside
    return d + v3(c, 0, np.minimum(0, ball(abs(q[:, 0]), q[:, 2]) - gap - q[:, 1]) * m, 0)


def lid(share, top=1.):
    """Upper and lower lid meet; share: part of the way done by the lower one. The lids ride over the eyeball."""
    def f(c):
        up, lo = lids(c.a); gap = up - lo; goal = lo + share * gap; mid = (up + lo) / 2
        lash = c.kind == 'lash'; low = lash & c.low
        upper = np.where(lash, ~low, c.z > mid); on = c.front * (c.kind != 'eye') * (c.kind != 'brow') * smoothstep(14.5, 18.5, c.a) * smoothstep(56, 50.5, np.where(lash, np.minimum(c.a, 51), c.a))
        fall = np.where(lash, 1, np.where(upper, smoothstep(up + 13, up + .3, c.z), smoothstep(lo - 9, lo - .3, c.z)))
        dz = np.where(upper, (goal - up) * top, goal - lo) * fall * on
        flick = lash & ~low & (c.a > 46)
        if flick.any():                                       # the drawn-out end of the lashes droops with them
            u, l = lids(np.full(1, 46.)); dz = np.where(flick, (share - 1) * (u - l) * top * (1 - .7 * smoothstep(46, 61, c.a)), dz)
        if top == 1 and low.any():                            # shut: the lower lashes lie just under the upper ones
            u, l = lids(np.full(1, 46.)); line = np.where(c.a > 46, up + (share - 1) * (u - l) * (1 - .7 * smoothstep(46, 61, c.a)), goal); dz = np.where(low, .9 * (line - .6 - c.z), dz)
        d = ride(c, v3(c, 0, 0, dz), np.where(upper, top, 1) * fall * on * (gap > 1)); return np.where(flick[:, None], v3(c, 0, d[:, 1] * smoothstep(56, 46, c.a), dz), d)
    return f


def wide(c):
    """Upper lid drawn up and back under its fold."""
    up, lo = lids(c.a); gap = smoothstep(0, 8, up - lo); lash = c.kind == 'lash'; low = lash & c.low
    w = np.where(lash, ~low, smoothstep(up + 9, up + .5, c.z) * (c.z > (up + lo) / 2)) * gap * c.front * (c.kind != 'eye') * (c.kind != 'brow')
    d = np.where(low | ((c.z <= (up + lo) / 2) & ~lash), -.9 * smoothstep(lo - 6, lo, c.z) * gap * c.front * (c.kind != 'eye') * (c.kind != 'brow'), 3.2 * w)
    return v3(c, 0, .5 * w, d)


# ---- skin folds, across the pull
def lines(c, z0, step, n, deep, half):
    """Level lines on the forehead; they sag a little in the middle and end at the temples."""
    z = c.z - 3 * g(c.a, 26, 16); h = sum(g(z, z0 + i * step, 1.7) - .55 * g(z, z0 + (i + .5) * step, 2.6) for i in range(n))
    return -out(c) * (deep * h * np.exp(-(c.a / half) ** 4) * c.front)[:, None]


def frown(c): return -out(c) * ((1.5 * g(c.a, 7.5, 1.9) - .8 * np.exp(-(c.a / 4) ** 2)) * g(c.z, 1586, 8) * c.front)[:, None]


def crow(c):
    u, v = c.a - 49, c.z - 1569; r = np.hypot(u, v); t = np.arctan2(v, u)
    return -out(c) * (1.0 * sum(g(t, k, .13) for k in (-.45, 0, .45)) * smoothstep(4, 8, r) * smoothstep(19, 12, r) * (u > 0) * c.front)[:, None]


def nasolabial(deep):
    def f(c):
        import facekit
        return -out(c) * (deep * facekit.groove(c))[:, None]
    return f


def lips(c): return np.exp(-((c.a / 25) ** 2 + ((c.z - 1508) / 11) ** 2) ** 2) * smoothstep(-24, -42, c.y)


def pucker(c):
    w = np.exp(-((c.a / 34) ** 2 + ((c.z - 1508) / 17) ** 2) ** 1.5) * smoothstep(-24, -42, c.y)
    return v3(c, -.34 * c.x * w, -6.5 * np.exp(-((c.a / 17) ** 2 + ((c.z - 1508) / 11) ** 2)) * c.front, .16 * (c.z - 1507) * lips(c))


def upper_lip(c):
    w = (1 - smoothstep(.3, .7, c.J)) * smoothstep(1505, 1508, c.z) * smoothstep(1534, 1519, c.z) * np.exp(-(c.a / 21) ** 4) * smoothstep(-40, -55, c.y)
    return v3(c, 0, -.5 * w, 4.2 * w * (.8 + .2 * g(c.a, 12, 8)))


def wings(c): return v3(c, c.s * 1.9 * g(c.a, 13, 5) * g(c.z, 1531, 6) * smoothstep(-66, -76, c.y), 0, .7 * g(c.a, 13, 5) * g(c.z, 1531, 6) * smoothstep(-66, -76, c.y))


def lower_lip(c):
    w = smoothstep(.3, .7, c.J) * smoothstep(1484, 1494, c.z) * np.exp(-(c.a / 20) ** 4) * smoothstep(-36, -50, c.y)
    return v3(c, 0, -1.1 * w, -3.0 * w)


def jaw(c):
    import mouth
    return mouth.turn(c.V, c.J) + .0045 * upper_lip(c) * (c.kind != 'bone')[:, None]          # the upper lip draws up a little, so that the upper teeth show


def chin_up(c):
    w = np.exp(-((c.a / 17) ** 2 + ((c.z - 1488) / 11) ** 2) ** 1.3) * smoothstep(-30, -50, c.y); l = smoothstep(1511, 1506, c.z) * smoothstep(1492, 1501, c.z) * np.exp(-(c.a / 17) ** 4) * smoothstep(-40, -55, c.y)
    return v3(c, 0, -1.6 * l, 3.4 * w + 1.8 * l) + out(c) * (1.2 * w - 1.5 * g(c.z, 1494.5, 2.6) * np.exp(-(c.a / 15) ** 4) * c.front)[:, None]


def press(c):
    """Both lips roll in over the teeth, as for M, B and P."""
    w = np.exp(-(c.a / 21) ** 4) * smoothstep(-40, -55, c.y); u = (1 - smoothstep(.3, .7, c.J)) * g(c.z, 1510.5, 3.6); l = smoothstep(.3, .7, c.J) * g(c.z, 1502, 4.2)
    return v3(c, 0, 1.9 * (u + l) * w, (-.5 * u + .7 * l) * w)


def cover(c):
    """The upper lip comes down over its teeth, which leaves a small round opening together with the pucker, as for OO."""
    w = (1 - smoothstep(.3, .7, c.J)) * smoothstep(1505, 1508, c.z) * smoothstep(1526, 1512, c.z) * np.exp(-(c.a / 20) ** 4) * smoothstep(-40, -55, c.y)
    in_ = np.exp(-((c.a / 32) ** 2 + ((c.z - 1507) / 15) ** 2) ** 1.5) * smoothstep(-24, -42, c.y); side = g(c.a, 22, 6) * g(c.z, 1508, 5) * smoothstep(-36, -50, c.y) * (1 - w)
    return v3(c, -.15 * c.x * in_, -.8 * w, -4.2 * w - 2.4 * side)


def tuck(c):
    """The lower lip goes up and back under the edge of the upper teeth, as for F and V."""
    w = smoothstep(.3, .7, c.J) * np.exp(-(c.a / 19) ** 4) * smoothstep(-40, -55, c.y); l = smoothstep(1490, 1501, c.z) * w; u = (1 - smoothstep(.3, .7, c.J)) * smoothstep(1505, 1508, c.z) * smoothstep(1530, 1516, c.z) * np.exp(-(c.a / 19) ** 4) * smoothstep(-40, -55, c.y)
    return v3(c, 0, 2.0 * l - .4 * u, 3.8 * l * smoothstep(1492, 1503, c.z) + 1.8 * u)


# ---- the tongue: these move nothing else
def tongue(f): return lambda c: f(c) * (c.kind == 'tongue')[:, None] * .01


def tip_up(c):
    """The tip rises behind the upper front teeth, as for L, T, D and N."""
    w = smoothstep(-40, -61, c.y); return v3(c, 0, -4 * w, 13.5 * w ** 1.3)


def tongue_out(c):
    """The tip comes flat between the teeth, as for TH."""
    w = smoothstep(-20, -56, c.y); return v3(c, -.12 * c.x * w, -21 * w, (9.5 - .5 * (c.z - 1500)) * w)


def tongue_back(c):
    """The back rises to the palate, as for K, G and NG."""
    w = np.exp(-((c.y + 30) / 15) ** 2); return v3(c, 0, 5 * smoothstep(-35, -60, c.y), 11 * w - 1.5 * smoothstep(-45, -60, c.y))


def cheeks_up(c):
    w = np.exp(-(((c.a - 36) / 19) ** 2 + ((c.z - 1549) / 9) ** 2)) * c.front
    return ride(c, v3(c, 0, -1.3 * w, 2.6 * w))


def part(f, lo, hi, a, b):
    """Only the inner or outer part of a muscle."""
    return lambda c: f(c) * np.interp(c.a, [a, b], [lo, hi])[:, None]


frontal = add(pull('front', 7.5, 0, 1.7, .05, 26), lambda c: .01 * lines(c, 1611, 9.5, 3, 1.1, 46))
# id, name, field per %, muscle it belongs to
MOVES = [
    ('front_in', '前頭筋・内側（眉頭を上げる）', part(frontal, 1, 0, 18, 38), 'front'),
    ('front_out', '前頭筋・外側（眉尻を上げる）', part(frontal, 0, 1, 18, 38), 'front'),
    ('corr', '皺眉筋（眉を寄せて下げる）', add(pull('corr', 5.5, 1.0, 3.2, -.6, 19), field(lambda c: v3(c, 0, 0, -3.4 * np.exp(-(((c.a - 14) / 19) ** 2 + ((c.z - 1586) / 10) ** 2)) * c.front * (1 - inside(c)))), field(frown)), 'corr'),
    ('lift', '上眼瞼挙筋（目を見開く）', field(wide), None),
    ('lid', '眼輪筋・まぶた（目を閉じる）', field(lid(.22)), 'ooc'),
    ('ooc', '眼輪筋・外側（目を細める）', add(field(lid(.62, .25)), field(cheeks_up), field(crow)), 'ooc'),
    ('nas', '鼻筋（小鼻を広げる）', field(wings), 'nas'),
    ('lev', '上唇挙筋（上唇と小鼻を上げる）', add(field(upper_lip), pull('lev', 3, 1.4, 1.2, .1, 6), field(nasolabial(.9))), 'lev'),
    ('zyg', '大頬骨筋（口角を引き上げる）', add(pull('zyg', 9.5, 2.4, 2.4, .05, 16), field(cheeks_up), field(nasolabial(.45))), 'zyg'),
    ('riso', '笑筋・頬筋（口角を横に引く）', add(pull('riso', 7, 0, 2.2, .1, 16), field(nasolabial(.3))), 'riso'),
    ('oor', '口輪筋（口をすぼめる）', field(pucker), 'oor'),
    ('jaw', '外側翼突筋・顎二腹筋（口を開ける）', jaw, None),
    ('dao', '口角下制筋（口角を下げる）', pull('dao', 8, 1, 1.6, .1, 11), 'dao'),
    ('dli', '下唇下制筋（下唇を下げる）', field(lower_lip), 'dli'),
    ('ment', 'オトガイ筋（あごに力を入れる）', field(chin_up), 'ment'),
    ('press', '口輪筋・内側（唇を巻き込んで閉じる）', field(press), 'oor'),
    ('cover', '口輪筋・上唇（上唇を下げて歯を隠す）', field(cover), 'oor'),
    ('tuck', '口輪筋・下唇（下唇を上の前歯に当てる）', field(tuck), 'oor'),
    ('tip', '上縦舌筋（舌先を上げる）', tongue(tip_up), None),
    ('tout', 'オトガイ舌筋（舌を前に出す）', tongue(tongue_out), None),
    ('tback', '茎突舌筋（舌の奥を上げる）', tongue(tongue_back), None),
    ('mass', '咬筋・側頭筋（噛みしめる）', add(pull('mass', 0, 4.2), pull('temp', 0, 2.2)), 'mass'),
    ('scm', '胸鎖乳突筋（首に力を入れる）', pull('scm', 0, 5), 'scm'),
]
GROW = [('m_' + k, 'muscle', NAME[k] + 'の発達', -60, 100, '%', 'flesh', grow(k)) for k in ORDER]
SQUEEZE = [('x_' + k, 'expr', n, 0, 100, '%', 'all' if k == 'jaw' else 'flesh', f) for k, n, f, _ in MOVES]
OWNER = {**{'m_' + k: k for k in ORDER}, **{'x_' + k: m for k, _, _, m in MOVES}}
TONGUE = ('x_tip', 'x_tout', 'x_tback')
EXPRESSIONS = [
    ['真顔', {}], ['ほほえみ', {'x_zyg': 40, 'x_ooc': 15}], ['笑顔', {'x_zyg': 85, 'x_ooc': 50, 'x_riso': 30, 'x_lev': 10}], ['大笑い', {'x_zyg': 95, 'x_ooc': 75, 'x_riso': 35, 'x_lev': 45, 'x_jaw': 55, 'x_front_out': 25}], ['怒り', {'x_corr': 95, 'x_lift': 30, 'x_ooc': 20, 'x_nas': 60, 'x_mass': 80, 'x_dao': 30, 'x_ment': 25}],
    ['悲しみ', {'x_front_in': 100, 'x_corr': 22, 'x_dao': 80, 'x_ment': 45, 'x_lid': 18}], ['驚き', {'x_front_in': 95, 'x_front_out': 95, 'x_lift': 100, 'x_jaw': 60, 'x_oor': 25}], ['嫌悪', {'x_lev': 95, 'x_nas': 45, 'x_corr': 50, 'x_ooc': 35, 'x_ment': 30}],
    ['恐れ', {'x_front_in': 90, 'x_front_out': 50, 'x_corr': 55, 'x_lift': 85, 'x_riso': 70, 'x_dao': 20, 'x_scm': 60, 'x_jaw': 25}], ['叫ぶ', {'x_corr': 90, 'x_ooc': 55, 'x_lev': 70, 'x_nas': 60, 'x_riso': 45, 'x_dli': 60, 'x_jaw': 85, 'x_scm': 70}], ['得意げ', {'x_front_out': 45, 'x_zyg': 45, 'x_lid': 22, 'x_riso': 25}], ['目を閉じる', {'x_lid': 100}], ['くちづけ', {'x_oor': 100, 'x_lid': 85}],
]


# ---- the muscles as meshes
def meshes():
    """[(id, V, faces, colour)] for both sides."""
    S = store(); return [(k, S[k + '_V'], S[k + '_F'], S[k + '_C']) for k in ORDER]


def own(p, V, k, S=None):
    """What a slider does to its own muscle's mesh, per unit: thicker, or shorter and thicker. V as in meshes()."""
    S = store(); U, s, h, T = S[k + '_U'], S[k + '_s'], S[k + '_h'], S[k + '_T']; th = (STRAPS[k][3] if k in STRAPS else RINGS[k][4])
    if p['id'].startswith('m_'):
        return U * (.01 * h * .55 * max(th, RISE[k]))[:, None]
    mm = {'front': 7, 'corr': 5, 'zyg': 9, 'lev': 4, 'riso': 7, 'dao': 6}.get(k, 0)
    return T * (.01 * mm * s ** 1.2)[:, None] + U * (.01 * h * .5 * th * np.sin(np.pi * np.clip(s, .05, .95)))[:, None]


def build():
    import kit, head, facekit as fk
    kit.PARTS.clear(); head.head(); face = next(p for p in kit.PARTS if p['name'] == 'face'); V = face['V']; N = fk.normals(V, face['F']); B_, BF, _ = fk.skull()
    eye = next(p for p in kit.PARTS if p['name'] == 'eye.L')['V']; S = dict(ball=eye); keep = (N[:, 1] < .2) | (V[:, 1] > -20); tree = cKDTree(V[keep]); VK, NK = V[keep], N[keep]; bones = cKDTree(B_)

    def place(q):
        if q[0] == F:
            m = np.flatnonzero((np.hypot(V[:, 0] - q[1], V[:, 2] - q[2]) < 2.6) & (N[:, 1] < -.05)); return np.r_[q[1], V[m, 1].min() if len(m) else -30, q[2]]
        m = np.flatnonzero((np.hypot(V[:, 1] - q[1], V[:, 2] - q[2]) < 3.2) & (V[:, 0] > 0)); return np.r_[V[m, 0].max(), q[1], q[2]]

    def snap(q, n=10):
        d, i = tree.query(q, n); w = 1 / (d + .6); w /= w.sum(-1, keepdims=True); return (VK[i] * w[..., None]).sum(-2), norm((NK[i] * w[..., None]).sum(-2))

    for k in ORDER:
        if k in STRAPS:
            _, path, wide_, th, deep, _ = STRAPS[k]; line = spline(np.array([place(q) for q in path]), NS)
            for _ in range(3):
                line = snap(line)[0]; line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
            s = np.linspace(0, 1, NS); w = np.interp(s, np.linspace(0, 1, len(wide_)), wide_); n = snap(line)[1]; L = norm(np.cross(np.gradient(line, axis=0), n)); closed = False
            S[k + '_line'], S[k + '_w'] = line, w; thick = th * np.interp(s, [0, .15, .5, .85, 1], [.35, .8, 1, .7, .3]); depth = np.interp(s, [0, 1], deep); pullto = -norm(np.gradient(line, axis=0))
        else:
            _, (x0, z0), (rx, rz), ww, th, dep, _ = RINGS[k]; t = np.linspace(0, 2 * np.pi, NR, endpoint=False); line = snap(np.array([place((F, x0 + rx * np.cos(q), z0 + rz * np.sin(q))) for q in t]))[0]
            n = snap(line)[1]; s = t / (2 * np.pi); w = np.full(NR, ww); L = norm(np.stack([np.cos(t), 0 * t, np.sin(t)], -1)); closed = True; thick = np.full(NR, th * 1.); depth = np.full(NR, dep); pullto = 0 * line
        o = np.linspace(-1, 1, NW); q = line[:, None] + L[:, None] * (o[None, :, None] * w[:, None, None]); p, n = snap(q.reshape(-1, 3), 14); d, i = bones.query(p, 4); T = np.clip(d[:, 0], 2.5, 26)
        prof = np.sqrt(np.clip(1 - np.abs(np.tile(o, len(line))) ** 2.6, 0, 1)); h = np.repeat(thick, NW) * prof; dd = np.maximum(np.minimum(np.repeat(depth, NW) * T, T - .5 - h / 2), .7 + h / 2)
        top, bot = p - n * (dd - h / 2)[:, None], p - n * (dd + h / 2)[:, None]; m = len(p); X = np.vstack([top, bot]); f = []
        for a in range(len(line) - (not closed)):
            b = (a + 1) % len(line)
            for j in range(NW - 1):
                e = [a * NW + j, a * NW + j + 1, b * NW + j + 1, b * NW + j]; f += [e, [m + x for x in e[::-1]]]
        f = np.array(f); fn = np.cross(X[f[:, 2]] - X[f[:, 0]], X[f[:, 3]] - X[f[:, 1]])
        if (np.sum(fn[::2] * n[f[::2, 0]], 1) < 0).mean() > .5: f = f[:, ::-1]
        ss = np.repeat(s, NW); ten = 0 if closed else np.maximum(smoothstep(.16, 0, ss), smoothstep(.86, 1, ss)) * .75; fib = .80 + .20 * np.tile(np.cos(np.arange(NW) * np.pi), len(line))
        col = (np.array([.46, .055, .04]) * fib[:, None]) * (1 - np.reshape(ten, (-1, 1))) + np.array([.70, .52, .42]) * np.reshape(ten, (-1, 1)); col = np.vstack([col, col])
        U_ = np.vstack([n, n * .15]); s2, h2, T2 = np.r_[ss, ss], np.r_[prof, prof], np.repeat(pullto, NW, 0); T2 = np.vstack([T2, T2]); dep2 = np.r_[1 - np.clip((dd - h / 2) / T, 0, 1), 1 - np.clip((dd + h / 2) / T, 0, 1)]
        both = not (closed and x0 == 0)
        if both:
            mir = np.array([-1, 1, 1]); f = np.vstack([f, f[:, ::-1] + len(X)]); X, U_, T2, col = np.vstack([X, X * mir]), np.vstack([U_, U_ * mir]), np.vstack([T2, T2 * mir]), np.vstack([col, col]); s2, h2, dep2 = [np.r_[z, z] for z in (s2, h2, dep2)]
        for a, b in (('V', X), ('F', f), ('C', col), ('U', U_), ('T', T2), ('s', s2), ('h', h2), ('t', dep2)): S[f'{k}_{a}'] = b.astype(np.int32 if a == 'F' else np.float32)
    np.savez_compressed(os.path.join(HERE, 'muscles.npz'), **S); print('muscles', {k: len(S[k + '_V']) for k in ORDER})


if __name__ == '__main__':
    import bpy
    build()
