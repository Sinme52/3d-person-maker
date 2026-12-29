"""The eye in detail: the lines of the lids at eight places, the crease above them, and everything drawn along them.

Eyeliner, eyeshadow and lashes are not baked into the model. Every point of the skin near the eye knows where it lies along the lids ("lid"
in face.glb) and the roots of the lashes are places on the skin ("root"), so all of it goes wherever the sliders and expressions take the lids.
"""
import numpy as np
from muscles import lids, ball, v3

IN, OUT = 17.6, 51.4                 # corners of the eye (distance from the middle, mm)
KNOTS = np.array([0, .24, .52, .8, 1.])
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
along = lambda a: (a - IN) / (OUT - IN)
CREASE = 4.6                         # height of the crease above the edge of the upper lid


def share(a):
    """How much each of the five places along the lid has to say here; sums to 1."""
    t = np.clip(along(a), 0, 1); w = np.exp(-((t[:, None] - KNOTS) / .2) ** 2); return w / w.sum(1, keepdims=True)


def reach(c):
    """1 on the upper / lower lid, fading towards the brow, the cheek, the nose and the temple."""
    up, lo = lids(c.a); mid = (up + lo) / 2; lash = c.kind == 'lash'; on = c.front * (c.kind != 'eye') * (c.kind != 'brow')
    side = np.where(lash, 1, ss(8.5, 16.5, c.a) * ss(66, 53, c.a)) * on; upper = np.where(lash, ~c.low, c.z > mid)
    return np.where(upper, np.where(lash, 1, ss(up + 11, up + .4, c.z)), 0) * side, np.where(upper, 0, np.where(lash, 1, ss(lo - 9, lo - .4, c.z))) * side


def slide(c, dx, dz):
    """Along the front of the eyeball."""
    e = .5; y = (ball(c.a + e * dx, c.z + e * dz) - ball(c.a - e * dx, c.z - e * dz)) * (abs(dx) + abs(dz) > 0)
    return v3(c, dx * np.sign(c.x), y, dz)


def height(place, upper=None):
    """Raise the edge of a lid at one of the five places; corners take both lids along."""
    def f(c):
        u, l = reach(c); return slide(c, 0 * c.a, (u + l if upper is None else u if upper else l) * share(c.a)[:, place])
    return f


def corner(place):
    """Draw a corner of the eye outwards (away from the pupil)."""
    def f(c):
        u, l = reach(c); return slide(c, (u + l) * share(c.a)[:, place] * (1 if place else -1), 0 * c.a)
    return f


def crease(c):
    up, _ = lids(c.a); return c.front * (c.kind == 'skin') * ss(15, 22, c.a) * ss(60, 50, c.a), c.z - up - CREASE - .8 * np.sin(np.pi * np.clip(along(c.a), 0, 1))


def crease_z(c):
    m, d = crease(c); return v3(c, 0, 0, m * np.exp(-(d / 2.6) ** 2 / 1.0) * 1.0)


def crease_d(c):
    m, d = crease(c); q = m * (np.exp(-(d / .75) ** 2) - .45 * np.exp(-((d - 1.9) / 1.3) ** 2)); return v3(c) if c.N is None else -.7 * c.N * q[:, None]


def hood(c):
    """Flesh of the upper lid that hangs over the crease, most at the outer end."""
    m, d = crease(c); q = m * np.exp(-((d - 1.2) / 2.4) ** 2) * ss(.1, .85, along(c.a)); return v3(c, 0, -.55 * q, -.9 * q)


M = 'flesh'
SHAPE = [
    ('eu_i', 'eye', '上まぶたの線：目頭側', -3, 3, 'mm', M, height(1, True)),
    ('eu_m', 'eye', '上まぶたの線：中央', -3, 3, 'mm', M, height(2, True)),
    ('eu_o', 'eye', '上まぶたの線：目尻側', -3, 3, 'mm', M, height(3, True)),
    ('el_i', 'eye', '下まぶたの線：目頭側', -3, 3, 'mm', M, height(1, False)),
    ('el_m', 'eye', '下まぶたの線：中央', -3, 3, 'mm', M, height(2, False)),
    ('el_o', 'eye', '下まぶたの線：目尻側', -3, 3, 'mm', M, height(3, False)),
    ('ec_iz', 'eye', '目頭の高さ', -3, 3, 'mm', M, height(0)),
    ('ec_ix', 'eye', '目頭の切れ込み', -4, 4, 'mm', M, corner(0)),
    ('ec_oz', 'eye', '目尻の高さ', -4, 4, 'mm', M, height(4)),
    ('ec_ox', 'eye', '目尻の長さ', -7, 5, 'mm', M, corner(4)),
    ('fold_d', 'eye', '二重の線の深さ', -.5, 1, 'mm', M, crease_d),
    ('fold_z', 'eye', '二重の幅', -2, 2, 'mm', M, crease_z),
    ('hood', 'eye', '目尻にかぶさるまぶた', 0, 3, 'mm', M, hood),
    ('iris_x', 'eye', '瞳の位置（内・外）', -4, 4, 'mm', M, None),
    ('iris_z', 'eye', '瞳の位置（上下）', -4, 4, 'mm', M, None),
    ('pupil', 'eye', '瞳孔の大きさ', -50, 60, '%', M, None),
]
# drawn along the lids by the editor (editor/index.html, "makeup"); 0 is the neutral setting of each
DRAWN = [(i, 'lash', *q, M, None) for i, *q in (
    ('ll_len', '上まつ毛の長さ', -100, 100, '%'), ('ll_n', '上まつ毛の量', -100, 100, '%'), ('ll_curl', '上まつ毛のカール', -100, 100, '%'), ('ll_fan', '上まつ毛の広がり', -100, 100, '%'), ('ll_out', '目尻側を長く', -100, 100, '%'),
    ('lb_len', '下まつ毛の長さ', -100, 100, '%'), ('lb_n', '下まつ毛の量', -100, 100, '%'), ('lb_c', '下まつ毛の薄さ', 0, 100, '%'), ('ll_w', '毛の太さ', -60, 100, '%'),
    ('ln_w', '上アイラインの太さ', 0, 4, 'mm'), ('ln_x', '跳ね上げの長さ', 0, 10, 'mm'), ('ln_a', '跳ね上げの角度', -30, 50, '°'), ('lk_w', '下アイラインの太さ', 0, 2.5, 'mm'), ('ln_s', 'アイラインのぼかし', 0, 100, '%'),
    ('sh_k', 'アイシャドウの濃さ', 0, 100, '%'), ('sh_h', 'アイシャドウの高さ', -60, 100, '%'), ('sh_o', '目尻側への広がり', -100, 100, '%'), ('sb_k', '下まぶたの影の濃さ', 0, 100, '%'), ('fd_k', '二重の線の濃さ', 0, 100, '%'))]


def place(V, y_front):
    """For the skin: (along the lid 0…1, mm above the upper edge, mm below the lower edge); 3 along the lid for whatever is not in front."""
    a = abs(V[:, 0]); up, lo = lids(a); t = along(a); t = np.where(V[:, 1] < y_front, t, 3)
    return np.clip(np.stack([t, V[:, 2] - up, lo - V[:, 2]], -1), -99, 99)      # no jumps between neighbours: the colours are worked out between them


def roots(V, F, n=40):
    """Places on the skin along both lids of both eyes, as three points and their weights: right upper, right lower, left upper, left lower."""
    F = np.asarray(F); I, W = [], []; lo, hi = V[F][..., [0, 2]].min(1), V[F][..., [0, 2]].max(1); f = F[(V[F][..., 1] < -15).all(1) & (hi[:, 1] > 1545) & (lo[:, 1] < 1595)]; A = V[f][..., [0, 2]]
    for s in (-1, 1):
        for upper in (True, False):
            t = np.linspace(.03, .985, n) if upper else np.linspace(.12, .97, n); a = IN + t * (OUT - IN); z = lids(a)[0] + .35 if upper else lids(a)[1] - .3
            for x, h in zip(a * s, z):
                p = np.array([x, h]); u, v, w = A[:, 1] - A[:, 0], A[:, 2] - A[:, 0], p - A[:, 0]; d = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]; d = np.where(abs(d) < 1e-9, 1e-9, d)
                b, c = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / d, (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / d; k = np.flatnonzero((b >= -1e-6) & (c >= -1e-6) & (b + c <= 1 + 1e-6))
                y = (V[f[k]][..., 1] * np.stack([1 - b[k] - c[k], b[k], c[k]], -1)).sum(1); k = k[y.argmin()]; I.append(f[k]); W.append([1 - b[k] - c[k], b[k], c[k]])
    return np.array(I), np.clip(W, 0, 1)
