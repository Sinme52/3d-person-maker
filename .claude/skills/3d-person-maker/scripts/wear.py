"""Clothes out of the pictures: python wear.py face.json surface.json dummy.png  ->  wear.glb  (called by "face.mjs wear")

The picture shows the clothes on the dummy of this very head from four sides, so a pixel is a place on the model and no camera has to be
found. What is neither background nor the loud colour of the dummy is cloth. The directions of the surface (views.predict) are summed up
to a depth map for every side, tied to the outlines of the other sides; the four maps are merged into one body, the inside of the collar is
opened, and the pictures are laid on it.
Millimetres of the editor: x = the character's left, y = up, z = forwards.
"""
import argparse, gzip, io, json, os, struct, time
import numpy as np
from PIL import Image
from scipy.ndimage import binary_propagation, binary_closing, binary_dilation, binary_erosion, binary_opening, distance_transform_edt as edt, gaussian_filter as gf, label, map_coordinates, median_filter
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import ground, paint, views
from paint import ss
from hair import lab, normals, spread, look, norm

SIDES = ('front', 'left', 'back', 'right')
W, H, PX = 1248, 832, 500 / 1248              # one panel of dummy.png, and millimetres per pixel
ABOVE = 100                                   # millimetres above the eyes at the upper edge
AXES = dict(front=((1, 0), (0, -1)), left=((0, -1), (-1, 0)), back=((-1, 0), (0, 1)), right=((0, 1), (1, 0)))      # (x, z) of picture-right, and of "away from the viewer"
G = PX * 2                                    # millimetres per point of the working grid


def panels(im):
    a = np.asarray(im.convert('RGB').resize((2 * W, 2 * H), Image.LANCZOS) if im.size != (2 * W, 2 * H) else im.convert('RGB'), float) / 255
    return {s: a[i // 2 * H:i // 2 * H + H, i % 2 * W:i % 2 * W + W] for i, s in enumerate(SIDES)}


def fill(c, w):
    h, k = c.shape[:2]; n = lambda q: -q % 256; return paint.fill(np.pad(c, ((0, n(h)), (0, n(k)), (0, 0))), np.pad(w, ((0, n(h)), (0, n(k)))))[:h, :k]


def loud(a): return np.minimum(a[..., 0], a[..., 2]) - a[..., 1]


def dummy(a):
    """the magenta skin, in the shade too: what is weakly magenta counts only where it joins the plain magenta"""
    q = loud(a); return binary_propagation(q > .3, mask=(q > .07) & (q > .5 * a.max(-1)) & (gf(q, 2) > .07))


def settle(a, d):
    """slide and scale a drawn panel until its dummy lies on the dummy of the guide"""
    m, g = loud(a) > .3, loud(d) > .3; low = np.flatnonzero(m.any(1)).max(); far = edt(~g) - edt(g); y, x = np.nonzero(m ^ binary_erosion(m)); k = np.hypot(*np.gradient(gf(a.sum(-1), 2)))
    open_ = binary_dilation(np.abs(a - np.median(a[:30, :30].reshape(-1, 3), 0)).max(-1) < .06, iterations=6); ok = open_[y, x]; y, x = y[ok].astype(float), x[ok].astype(float); best = (9e9,)
    for step, base in ((8, (1., 0, 0)), (3, None), (1, None), (.4, None)):
        s0, u0, v0 = base or best[1:]
        for s in s0 + np.arange(-3, 4) * step * .0015:
            for u in u0 + np.arange(-3, 4) * step:
                for v in v0 + np.arange(-3, 4) * step:
                    q = np.minimum(np.abs(map_coordinates(far, [y[::5] * s + v, x[::5] * s + u], order=1, mode='nearest')), 12).mean()
                    if q < best[0]: best = (q, s, u, v)
    q, s, u, v = best; yy, xx = np.mgrid[:H, :W]; at = [(yy - v) / s, (xx - u) / s]; return np.stack([map_coordinates(a[..., c], at, order=1, mode='nearest') for c in range(3)], -1), (q * PX, s, u * PX, v * PX)


def clothes(a):
    """share of every pixel that is cloth, the picture without the glow of the dummy, and the solid mask"""
    sky = np.median(a[:30, :60].reshape(-1, 3), 0); d = np.sqrt(((lab(a) - lab(sky)) ** 2).sum(-1)); pink = loud(a); solid = (d > 11) & (pink < .16) & ~dummy(a); solid = binary_opening(solid, iterations=2); n, _ = label(solid); size = np.bincount(n.ravel()); solid = (n > 0) & (size[n] > .02 * size[1:].max())
    n, _ = label(~solid); size = np.bincount(n.ravel()); open_ = np.zeros(len(size), bool); open_[np.r_[n[0], n[:H // 2, 0], n[:H // 2, -1]]] = True; open_[(np.bincount(n.ravel(), (pink > .3).ravel()) > 400)] = True; solid |= ~open_[n]      # a light spot on the clothes is no background
    solid = binary_closing(np.pad(solid, 8, mode='edge'), iterations=3)[8:-8, 8:-8]; solid = binary_opening(np.pad(solid, 8, mode='edge'), iterations=4)[8:-8, 8:-8]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]; tint = ss(0, .05, r / g.clip(.02) - 1.04) * ss(.9, 1.02, b / g.clip(.02)); tint = np.maximum(tint, ss(.02, .1, pink)); dull = g + .25 * (np.minimum(r, b) - g).clip(0); k = gf((1 - tint) * solid, 18); q = np.stack([gf(a[..., i] * (1 - tint) * solid, 18) for i in range(3)], -1); k = ss(.02, .15, k)[..., None]; q = (q / q[..., 1:2].clip(1e-4)).clip(.7, 1.4) * k + np.array([.99, 1, 1.02]) * (1 - k); c = a * (1 - tint[..., None]) + dull[..., None] * q * tint[..., None]      # tinted edges take the hue of the cloth next to them
    # the light that the dummy throws on fur or cloth beside it: leather is red without blue, this light is both, so what is more magenta than the clothes further away is taken back
    e = edt(~dummy(a)); q = np.log(np.stack([gf(c[..., i], 4) for i in range(3)], -1).clip(.02)); q = q[..., 0] + q[..., 2] - 2 * q[..., 1]; ring = solid & (e > 170) & (e < 420)
    if ring.sum() > 500: cap = max(.93, float(np.median(c[..., 2][ring] / c[..., 1][ring].clip(.02)))); x = (q - max(.05, np.percentile(q[ring], 65))).clip(0) * ss(230, 120, e); g = c[..., 1]; c = np.stack([np.maximum(c[..., 0] * np.exp(-.85 * x), np.minimum(c[..., 0], 1.15 * g)), g, np.where(x > .02, np.minimum(c[..., 2] * np.exp(-.2 * x), cap * g), c[..., 2])], -1)
    return ss(.8, 3.2, edt(solid)), fill(np.clip(c, 0, 1), (edt(solid) > 2.4).astype(float)), solid


def directions(P):
    """surface normals for every panel: two squares side by side go through the network"""
    ask = {(s, k): Image.fromarray(np.uint8(np.clip(a, 0, 1) * 255)).crop((x, 0, x + H, H)) for s, a in P.items() for k, x in ((0, 0), (1, W - H))}; got = views.predict(ask); out = {}; h, w = H // 2, W // 2
    ramp = ss((w - h) + 12, h - 12, np.arange(w, dtype=float))
    for s in SIDES:
        q = []
        for k in (0, 1): n = got[s, k][1]; n = np.stack([np.asarray(Image.fromarray(c.astype('f4')).resize((h, h), Image.BILINEAR)) for c in n]); q.append(np.pad(n, ((0, 0), (0, 0), (0, w - h) if k == 0 else (w - h, 0)), mode='edge'))
        n = q[0] * (1 - ramp) + q[1] * ramp; out[s] = n / np.linalg.norm(n, axis=0)
    return out


class Relief:
    """the depth map of one side: its slopes follow the normals, except where one thing stands in front of another"""
    def __init__(s, side, normal, mask, near, picture, guess):
        s.side, s.mask, s.near = side, mask, near; s.idx = -np.ones(mask.shape, int); s.n = int(mask.sum()); s.idx[mask] = np.arange(s.n); z = np.maximum(normal[2], .16); sx, sy = normal[0] / z * G, -normal[1] / z * G
        e = np.stack([gf(picture[..., c], 1) for c in range(3)], -1); g = sum(np.hypot(*np.gradient(e[..., c] * 255)) for c in range(3)) / 3; hold = np.clip(np.exp(-np.maximum(g - 4, 0) / 5), .004, 1); E = []
        for ax, k in ((1, sx), (0, sy)):
            a, b = ((slice(None), slice(None, -1)), (slice(None), slice(1, None))) if ax else ((slice(None, -1), slice(None)), (slice(1, None), slice(None))); m = mask[a] & mask[b]
            E.append((s.idx[a][m], s.idx[b][m], ((k[a] + k[b]) / 2)[m], (np.clip(np.minimum(normal[2][a], normal[2][b]), .05, 1) ** 2 * np.minimum(hold[a], hold[b]))[m], np.minimum(hold[a], hold[b])[m]))
        s.i, s.j, s.g, s.w, s.hold = [np.concatenate(q) for q in zip(*E)]; s.rows = np.flatnonzero(mask.any(1) & np.isfinite(near)); s.d = np.broadcast_to(np.where(np.isfinite(near), near, np.nanmedian(near))[:, None], mask.shape)[mask] + 25.; s.slope = normal[0] / z; i = edt(np.isnan(guess), return_distances=False, return_indices=True); reach = np.where(np.isfinite(near), near, np.nanmedian(near)); guess = np.where(np.isnan(guess), guess[i[0], i[1]] + reach[:, None] - reach[i[0]], guess); guess = np.maximum(guess, np.where(np.isfinite(near), near, -1e9)[:, None]); s.guess, s.firm = guess, 4e-4; s.d = np.where(np.isfinite(guess[mask]), guess[mask], s.d); s.full = np.full(mask.shape, np.nan)

    def solve(s, rounds, known, soft=8.):
        m = len(s.i); r, c = np.r_[np.arange(m), np.arange(m)], np.r_[s.j, s.i]; d = s.d; ahead = np.broadcast_to(np.where(np.isfinite(s.near), s.near, -1e9)[:, None], s.mask.shape)[s.mask]
        for k in range(rounds):
            e = np.abs(d[s.j] - d[s.i] - s.g) / G; w = s.w / (1 + (e / (2.5 + 40 * s.hold ** 2)) ** 2); A = coo_matrix((np.r_[w ** .5, -w ** .5], (r, c)), (m, s.n)).tocsr(); dia = np.full(s.n, 1e-6); b = A.T @ (w ** .5 * s.g) + 1e-6 * d
            def pin(at, value, weight): np.add.at(dia, at, weight); np.add.at(b, at, weight * value)
            f = np.full(s.mask.shape, np.inf); f[s.mask] = d; col = f[s.rows].argmin(1); pin(s.idx[s.rows, col], s.near[s.rows], np.full(len(s.rows), .2)); out = np.flatnonzero(d < ahead - .3); pin(out, ahead[out], .05)
            for value, weight in [*known, (s.guess, np.full(s.mask.shape, s.firm))]:
                v = value[s.mask]; q = np.flatnonzero(np.isfinite(v)); e = np.abs(v[q] - d[q]); pin(q, v[q], weight[s.mask][q] / (1 + (e / (soft if k else 4 * soft)) ** 2))
            d = splu((A.T @ A + coo_matrix((dia, (np.arange(s.n),) * 2), (s.n, s.n))).tocsc(), permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True), diag_pivot_thresh=0.).solve(b)
        s.d = d; s.full[s.mask] = d; return s


def place(side, d, rows, cols):
    """grid place and depth -> (x, y, z)"""
    r, a = AXES[side]; u = (cols + .5) * G - W * PX / 2; return np.stack([u * r[0] + d * a[0], ABOVE - (rows + .5) * G, u * r[1] + d * a[1]], -1)


def carry(a, b, S, weight):
    """what side a sees of the surface that also faces side b, as depths for b"""
    f = S[a].full; g = np.gradient(f, axis=1) / G; even = np.abs(np.arctan(g) - np.arctan(S[a].slope)) < .2; yy, xx = np.nonzero(S[a].mask & binary_erosion(even & np.isfinite(g), iterations=1) & (np.abs(g) > .3) & (np.abs(g) < 4)); (r, _), (R, Away) = AXES[a], AXES[b]; P = place(a, f[yy, xx], yy, xx); g = g[yy, xx]
    col, D = np.rint(((P[:, 0] * R[0] + P[:, 2] * R[1]) + W * PX / 2) / G - .5).astype(int), P[:, 0] * Away[0] + P[:, 2] * Away[1]; ok = (g * (-r[0] * Away[0] - r[1] * Away[1]) > 0) & (col >= 0) & (col < W // 2); o = np.flatnonzero(ok)[np.argsort(-D[ok])]
    value, trust = np.full(f.shape, np.nan), np.zeros(f.shape); value[yy[o], col[o]] = D[o]; trust[yy[o], col[o]] = weight * np.minimum(1, g[o] ** 2); return value, trust


def bounds(masks):
    px = lambda i: (i + .5) * G - W * PX / 2; lo, hi = {}, {}
    for s in SIDES: m = masks[s]; a = m.any(1); lo[s], hi[s] = np.where(a, px(m.argmax(1)), np.nan), np.where(a, px(m.shape[1] - 1 - m[:, ::-1].argmax(1)), np.nan)
    both = lambda a, b: np.where(np.isnan(a), b, np.where(np.isnan(b), a, (a + b) / 2))
    near = dict(front=both(lo['left'], -hi['right']), back=both(-hi['left'], lo['right']), left=both(-hi['front'], lo['back']), right=both(lo['front'], -hi['back']))
    print('Outlines of opposite sides differ by, mm:', *(f'{a}/{b} {np.nanmean(np.abs(np.array(p) - q)):.1f}' for a, b, p, q in (('front', 'back', hi['front'], -lo['back']), ('left', 'right', lo['left'], -hi['right']))))
    return near


def reliefs(n, masks, C, body, near):
    S = {s: Relief(s, n[s], masks[s], near[s], C[s][::2, ::2], body[s]).solve(3, []) for s in SIDES}; return rounds(S, 3)


def rounds(S, times, trust=.02):
    ring = dict(front=('left', 'right'), back=('left', 'right'), left=('front', 'back'), right=('front', 'back'))
    for _ in range(times):
        for s in SIDES: S[s].solve(2, [carry(o, s, S, trust) for o in ring[s]])
    return S


def again(S, P, T):
    """the merged body tells every side where the others see the surface"""
    for s in SIDES: d = raster(P, T, s, 2)[2]; d = np.where(np.isinf(d), np.nan, d); S[s].guess = np.where(np.isnan(d), S[s].full, d); S[s].firm = 6e-3
    return rounds(S, 1, .005)


# ---------------------------------------------------------------- one body

def merge(S, solid, pink, head, vox=2.):
    """the four depth maps -> one closed body. solid, pink: masks of the pictures; head: depth of the bare head at every pixel of a side"""
    X, Y, Z = np.arange(-W * PX / 2 + 4, W * PX / 2 - 4, vox), np.arange(ABOVE - H * PX - 6, 40, vox), np.arange(-170, 150, vox); x, y, z = X[:, None, None], Y[None, :, None], Z[None, None, :]; num = den = 0.; hull = np.full((len(X), len(Y), len(Z)), 99., 'f4'); T = 6.; at = {}; low = Y < ABOVE - H * PX + 2
    for s in SIDES:
        r, a = AXES[s]; u = ((x * r[0] + z * r[1]) + W * PX / 2) / PX - .5; row = (ABOVE - y) / PX - .5; at[s] = [np.broadcast_to(row, hull.shape), np.broadcast_to(u, hull.shape)]
    away = lambda s: x * AXES[s][1][0] + z * AXES[s][1][1]; far = lambda m: gf((edt(m) - edt(~m)).clip(-20, 20), 1) * PX
    get = lambda q, s, k=1, o=1: map_coordinates(q, [(p + .5) / k - .5 for p in at[s]], order=o, mode='nearest', output='f4')
    for s in SIDES:
        D = S[s].full; m = ~np.isnan(D); i = edt(~m, return_distances=False, return_indices=True); f = D[i[0], i[1]]; f = gf(f, .6); gy, gx = np.gradient(gf(f, 1.)); q = away(s) - get(f, s, 2); on = get(solid[s].astype(float), s)
        w = ((get(1 / np.sqrt(1 + (gx ** 2 + gy ** 2) / G ** 2), s, 2) - .15) / .85).clip(0, 1) ** 2 * (on > .5); w = w * np.where(q > T, (1 - (q - T) / 12).clip(0, 1), 1) + 1e-7; num, den = num + w * q.clip(-T, T), den + w
    for a, b in (('front', 'back'), ('left', 'right')):      # empty where both pictures of a pair show nothing
        e, bare = [], []
        for s in (a, b): e.append(get(far(solid[s]), s)); bare.append(get((binary_dilation(pink[s], iterations=6) & ~solid[s]).astype(float), s) > .5); hull = np.where((get(pink[s].astype(float), s) > .95) & (away(s) < get(head[s], s, 1, 0) - 1), -T, hull)
        e = np.where(bare[0] & ~bare[1], e[1], np.where(bare[1] & ~bare[0], e[0], (e[0] + e[1]) / 2)); hull = np.minimum(hull, np.where(e > 5, 99, e))      # what the head covers in one picture, the other one decides
    F = np.minimum(np.where(den < 1e-4, T, num / den), hull); F[:, low] = -T; F = gf(F, .7); return F, (X, Y, Z)


def crest(solid):
    """height of a thick collar behind the neck, from the outlines at both sides and at the back: a function of the place (x, z)"""
    def top(m):
        a = binary_opening(m, iterations=5); q = np.where(a.any(0), ABOVE - (a.argmax(0) + .5) * PX, -260.); return gf(median_filter(q, 25), 6)
    l, r, b = (top(solid[s]) for s in ('left', 'right', 'back')); at = lambda q, u: np.interp(u, (np.arange(W) + .5) * PX - W * PX / 2, q); side = lambda x, z: at(r, z) + (at(l, -z) - at(r, z)) * ss(-25, 25, x); u = np.linspace(-20, 20, 21); z = np.linspace(-130, -70, 31)
    off = np.median(at(b, u)) - np.percentile(side(0 * z, z), 80); print(f'Thick collar: the back view draws it {off:.0f} mm higher than the side views'); return lambda x, z: -6 * np.logaddexp(-side(x, z) / 6, -(at(b, -x) - off) / 6)


def packed(F, grid, vox, neck, rim, h, out, high):
    """a collar of fur or folded cloth: behind the ears it is solid from the neck to its outside, with the top the outlines show"""
    middle = lambda q, i, j: median_filter(np.r_[q[-20:], q, q[:20]], (i, j), mode='nearest')[20:-20]
    over = lambda q: q[-np.arange(180) % 180]      # the other shoulder: where one side came out hollow, the other one tells how thick it is
    X, Y, Z = grid; th = np.linspace(-np.pi, np.pi, 181)[:-1]; R = np.arange(30, 156, 1.5); x, z = np.outer(np.sin(th), R), np.outer(np.cos(th), R) - 17; q = [np.repeat(((p - g[0]) / vox)[:, :, None], len(Y), 2) for p, g in ((x, X), (z, Z))]; V = map_coordinates(F, [q[0], np.broadcast_to(np.arange(len(Y)), q[0].shape), q[1]], order=1, mode='nearest') > 0
    w = ss(.85, 1.45, np.abs(th)); inner = neck - 1; top = np.where(V.any(2), Y[len(Y) - 1 - V[..., ::-1].argmax(2)], -260.); top = middle(top, 15, 13); top = np.minimum(high(x, z), np.maximum(top, over(top) - 3) + 8); top = gf(top, (3, 2), mode=('wrap', 'nearest'))
    far = np.stack([np.where(V[:, :, j].any(1), R[len(R) - 1 - V[:, ::-1, j].argmax(1)], 0) for j in range(len(Y))], 1); far = middle(far, 13, 5); far = np.maximum(far, (.95 * ss(-100, -82, Y)) * over(far)); far = gf(far, (3, 1), mode=('wrap', 'nearest'))
    lip = np.array([np.interp(inner[i] + 4, R, top[i]) for i in range(len(th))]); mix = lambda a, b: a * (1 - w) + b * w; rim, h = mix(rim, inner), gf(mix(h, lip), 3, mode='wrap'); out = out * (1 - w[:, None]) + inner[:, None] * w[:, None]
    gx, gz = np.meshgrid(X, Z, indexing='ij'); a, rho = np.arctan2(gx, gz + 17), np.hypot(gx, gz + 17); i = ((a + np.pi) / (2 * np.pi) * 180) % 180; pad = lambda q: np.concatenate([q, q[:1]]); t = map_coordinates(pad(top), [i, (rho - R[0]) / 1.5], order=1, mode='nearest')[..., None]; f = map_coordinates(pad(far), [np.repeat(i[..., None], len(Y), 2), np.broadcast_to(np.arange(len(Y)), i.shape + (len(Y),))], order=1); k = np.interp(i, np.arange(181), pad(w))[..., None]; n = np.interp(i, np.arange(181), pad(rim))[..., None]
    full = np.minimum(np.minimum(np.minimum(rho[..., None] - n + 3, f - rho[..., None]), np.minimum(t - Y, Y - (t - 60))), (k - .25) * 60); F = np.maximum(F, full.transpose(0, 2, 1)); lid = np.minimum(t + 1 - Y, f + 2 - rho[..., None]) + 60 * (1 - ss(0, .6, k)) + 40 * ss(-78, -98, Y) + 60 * ss(125, 140, rho)[..., None]; return np.minimum(F, np.where(Y > -98, lid, 99).transpose(0, 2, 1)), rim, h, out, w


def descending(th, h):
    """a standing collar goes down towards its front corners without a dip on the way: where the side and front pictures meet, a wave is a misreading"""
    h = h.copy()
    for s in (1, -1):
        i = np.flatnonzero((s * th > .24) & (s * th < 1.6)); i = i[np.argsort(s * th[i])]; q = h[i]
        if q[-9:].mean() - q[:9].mean() < 6: continue      # not such a collar
        up, down = np.maximum.accumulate(q), np.minimum.accumulate(q[::-1])[::-1]; h[i] = gf((up + down) / 2, 2, mode='nearest')
    return h


def collar(F, grid, vox, face, line, high=None):
    """opens the neck of the clothes: round the neck, everything inside the rim is taken away down to a floor"""
    X, Y, Z = grid; c = np.array([0, -17.]); th = np.linspace(-np.pi, np.pi, 181)[:-1]; R = np.arange(30, 112, 1.5); x, z = c[0] + np.outer(np.sin(th), R), c[1] + np.outer(np.cos(th), R); q = [np.repeat(((p - g[0]) / vox)[:, :, None], len(Y), 2) for p, g in ((x, X), (z, Z))]; V = map_coordinates(F, [q[0], np.broadcast_to(np.arange(len(Y)), q[0].shape), q[1]], order=1) > 0
    top = np.where(V.any(2), Y[len(Y) - 1 - V[..., ::-1].argmax(2)], -999); ring = lambda a, s: gf(a, s, mode='wrap')
    q = face[(face[:, 1] < -110) & (face[:, 1] > -136)] - [c[0], 0, c[1]]; a = np.arctan2(q[:, 0], q[:, 2]); neck = ring(np.array([np.percentile(np.hypot(q[:, 0], q[:, 2])[np.abs((a - t + np.pi) % (2 * np.pi) - np.pi) < .2], 90) for t in th]), 3) + 4; free = R[None] > neck[:, None]      # the rim stands outside the neck
    h = np.array([np.sort(top[i][free[i] & (R < neck[i] + 34)])[-3] for i in range(len(th))])
    rim = np.array([R[(top[i] > h[i] - 5) & free[i] & (R < neck[i] + 40)].max(initial=neck[i] + 2) for i in range(len(th))]); rim, h = ring(median_filter(rim, 21, mode='wrap'), 5), median_filter(h, 5, mode='wrap')
    seen_, firm = line(th, rim); rough = ring(median_filter(h, 41, mode='wrap'), 4); good = np.isfinite(seen_) & (np.abs(seen_ - rough) < np.where(firm, 60, 24));      # where the collar lies close to the neck, the solid is too low, and the picture is right
    h = np.where(good, seen_, rough if good.mean() > .5 else h); front = np.exp(-(th / .3) ** 2); h = ring(median_filter(h, 5, mode='wrap'), .8) * front + ring(median_filter(h, 11, mode='wrap'), 4) * (1 - front); h = h if high else descending(th, h); print(f'Rim of the collar: {100 * good.mean():.0f}% read from the pictures')
    out = np.stack([np.where(V[:, :, j].any(1), R[0] + 1.5 * (len(R) - 1 - V[:, ::-1, j].argmax(1)), 0) for j in range(len(Y))], 1); out = np.minimum(out, rim[:, None] + 1); out = np.where(out > 40, out, rim[:, None]); out = gf(median_filter(out, (13, 1), mode='wrap'), (4, 2), mode=('wrap', 'nearest'))
    back = np.zeros(len(th))
    if high: F, rim, h, out, back = packed(F, grid, vox, neck, rim, h, out, high)
    gx, gz = np.meshgrid(X, Z, indexing='ij'); a, r = np.arctan2(gx - c[0], gz - c[1]), np.hypot(gx - c[0], gz - c[1]); i = ((a + np.pi) / (2 * np.pi) * 180) % 180; pad = lambda q: np.concatenate([q, q[:1]]); o = map_coordinates(pad(out), [np.repeat(i[..., None], len(Y), 2), np.broadcast_to(np.arange(len(Y)), i.shape + (len(Y),))], order=1); hh = np.interp(i, np.arange(181), pad(h))
    floor = np.minimum(hh - 34, h.min() - 4); cut = np.minimum((o - 3.6) - r[..., None], Y - floor[..., None]); wall = np.minimum(np.minimum(r[..., None] - (o - 3.6), o - r[..., None]), np.minimum(hh[..., None] - Y, Y - floor[..., None])); above = np.minimum(o + 5 - r[..., None], Y - hh[..., None]); return np.maximum(np.minimum(F, -np.maximum(cut, above).transpose(0, 2, 1)), wall.transpose(0, 2, 1)), (th, np.array([np.interp(h[i], Y, out[i]) for i in range(len(th))]), h, np.where(Y > h[:, None] - 42, np.where(Y < h[:, None] + 3, out, 0), 0).max(1), back)      # and the rim itself is made whole


def rim_line(solid, pink):
    """height of the rim round the neck, read from the pictures: a function of the direction (radians, 0 = front) and of the distance from the axis -> (height, where nothing else can be meant)"""
    y = lambda row: ABOVE - (row + .5) * PX; first = lambda m: np.where(m.any(0), y(m.argmax(0)), np.nan); at = lambda q, u: np.interp(u, (np.arange(W) + .5) * PX - W * PX / 2, q)
    l, r_, b = (first(solid[s]) for s in ('left', 'right', 'back')); low = np.where(pink['front'].any(0), H - pink['front'][::-1].argmax(0), 0); f = np.where(low > 0, y(low + 2.), np.nan)      # in front: where the neck ends
    def bare(s):      # the dummy begins right above the topmost cloth: that edge is the rim and nothing else
        t = solid[s].argmax(0); i = np.arange(W); return (solid[s].any(0) & np.any([pink[s][(t - k).clip(0), i] for k in (3, 6, 9)], 0)).astype(float)
    sure = {s: bare(s) for s in ('left', 'right', 'back')}
    # the side views and the back view all show the collar behind the neck; where they draw it at different heights, the middle is taken
    u = np.linspace(-30, 30, 25); z = np.linspace(-72, -52, 21); q = [float(np.nanmedian(at(l, -z))), float(np.nanmedian(at(r_, z))), float(np.nanmedian(at(b, u)))]; lift = q[2] - (q[0] + q[1]) / 2; lift = lift if abs(lift) < 40 else 0.
    if max(q) - min(q) > 14: print('Note: the pictures disagree about the collar behind the neck: its edge is %.0f mm below the eyes from the left, %.0f from the right and %.0f from behind. The clothes take a height in between; if the collar looks wrong there, draw the picture again with one height in all panels.' % tuple(-v for v in np.array(q)))
    def line(th, rho):
        x, z = rho * np.sin(th), rho * np.cos(th) - 17; side = np.where(x > 0, at(l, -z), at(r_, z)); side = np.where(np.isnan(side), at(l, -z), side); front, back = at(f, x), at(b, -x); c = np.cos(th); k = ss(.72, .86, c) * np.isfinite(front) * (np.abs(x) < 40); j = ss(.6, .8, -c) * np.isfinite(back)
        side, back = side + lift / 2 * ss(0, .6, -c), back - lift / 2; firm = (c < 0) & (np.where(x > 0, at(sure['left'], -z), at(sure['right'], z)) * (1 - j) + at(sure['back'], -x) * j > .5)
        return (side * (1 - k) + np.nan_to_num(front) * k) * (1 - j) + np.nan_to_num(back) * j, firm
    return line


def shell(F, grid, vox):
    from skimage.measure import marching_cubes
    n, _ = label(F > 0); F = np.where((n == np.bincount(n.ravel())[1:].argmax() + 1) | (F <= 0), F, -1); P, T, _, _ = marching_cubes(np.pad(F, 1, constant_values=-6), 0); P = np.stack([g[0] + (P[:, i] - 1) * vox for i, g in enumerate(grid)], 1); a, b, c = P[T].transpose(1, 0, 2); T = T if (a * np.cross(b, c)).sum() > 0 else T[:, ::-1]
    smooth = spread(T, len(P))
    for _ in range(3): P = smooth(P, 1, .35); P = smooth(P, 1, 1.38)
    return P, T, smooth


def refine(P, T, n, solid, held, rounds=4, tie=1.2e-3):
    """turns every triangle into the direction the pictures show for it and lets the body follow; tie: how firmly points keep their place"""
    inner = {s: gf(binary_erosion(solid[s], iterations=4).astype(float), 1.5) for s in SIDES}; tie = np.maximum(tie, held)
    for _ in range(rounds):
        a, b, c = P[T].transpose(1, 0, 2); m = np.cross(b - a, c - a); M = norm(m); mid = (a + b + c) / 3; aim, total = 0, 0
        for s in SIDES:
            Z = raster(P, T, s, 2)[2]; (r, w), p = AXES[s], seen(mid, s)[0]; d = seen(mid, s)[1]; q = (p + .5) / 2 - .5; i = np.rint(q).astype(int); z = np.where(np.isinf(Z), 1e3, Z)[i[:, 1].clip(0, H // 2 - 1), i[:, 0].clip(0, W // 2 - 1)]; v = norm(look(n[s].transpose(1, 2, 0), q))
            g = v[:, :1] * [r[0], 0, r[1]] + v[:, 1:2] * [0, 1, 0] - v[:, 2:] * [w[0], 0, w[1]]; k = (d < z + 4) * look(inner[s], p) * ss(.1, .5, v[:, 2]) * v[:, 2].clip(0) ** 2 * ss(0, .3, facing(M, s)); aim, total = aim + k[:, None] * g, total + k
        k = ss(.02, .25, total)[:, None]; aim = norm(aim / total[:, None].clip(1e-6) * k + M * (1 - k)); x = np.cross(M, aim); si = np.linalg.norm(x, axis=1); t = np.minimum(np.arctan2(si, (M * aim).sum(1)), .9)[:, None]; x = x / si[:, None].clip(1e-9); turn = lambda e: e * np.cos(t) + np.cross(x, e) * np.sin(t) + x * (x * e).sum(1)[:, None] * (1 - np.cos(t))
        A = b_ = 0; rows, cols, vals = [], [], []; B = np.zeros_like(P)
        for i, j, o in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            u, v = P[T[:, i]] - P[T[:, o]], P[T[:, j]] - P[T[:, o]]; w = ((u * v).sum(1) / np.linalg.norm(np.cross(u, v), axis=1).clip(1e-6)).clip(.05, 3) / 2; e = turn(P[T[:, i]] - P[T[:, j]]) * w[:, None]
            for h in range(3): np.add.at(B[:, h], T[:, i], e[:, h]); np.add.at(B[:, h], T[:, j], -e[:, h])
            rows += [T[:, i], T[:, j], T[:, i], T[:, j]]; cols += [T[:, i], T[:, j], T[:, j], T[:, i]]; vals += [w, w, -w, -w]
        A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (len(P),) * 2) + coo_matrix((tie, (np.arange(len(P)),) * 2), (len(P),) * 2); P = splu(A.tocsc(), permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True), diag_pivot_thresh=0.).solve(B + tie[:, None] * P)
    return P


# ---------------------------------------------------------------- the pictures on the body

def seen(P, s): r, a = AXES[s]; return np.stack([(P[..., 0] * r[0] + P[..., 2] * r[1] + W * PX / 2) / PX - .5, (ABOVE - P[..., 1]) / PX - .5], -1), P[..., 0] * a[0] + P[..., 2] * a[1]


def facing(N, s): a = AXES[s][1]; return -(N[..., 0] * a[0] + N[..., 2] * a[1])


def raster(P, T, s, k=1):
    """nearest triangle at every k-th pixel of a side: its number, place in it, distance"""
    h, w = H // k, W // k; uv, d = seen(P, s); uv = (uv + .5) / k - .5; front = np.flatnonzero(facing(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), s) > 0); T = T[front]; m = int(np.ceil(np.abs(uv[T[:, [0, 1, 2]]] - uv[T[:, [1, 2, 0]]]).max(initial=1) * 1.3)); m = min(m, 14); q = np.array([(i, j, m - i - j) for i in range(m + 1) for j in range(m + 1 - i)]) / m; tri, bar, dep = np.full((h, w), -1), np.zeros((h, w, 3), 'f4'), np.full((h, w), np.inf)
    t = np.repeat(np.arange(len(T)), len(q)); b = np.tile(q, (len(T), 1)); p = (uv[T[t]] * b[..., None]).sum(1); z = (d[T[t]] * b).sum(1); x, y = np.rint(p).astype(int).T; ok = (x >= 0) & (x < w) & (y >= 0) & (y < h); o = np.flatnonzero(ok); o = o[np.argsort(-z[o], kind='stable')]
    tri[y[o], x[o]], bar[y[o], x[o]], dep[y[o], x[o]] = front[t[o]], b[o], z[o]; return tri, bar, dep


def shares(P, N, solid, Z, smooth, n):
    """how much every side has to say at the points of the body: (narrow, wide), and how well a point is seen at all"""
    clear, face = [], []
    for s in SIDES:
        p, d = seen(P, s); c = facing(N, s); i = np.rint(p).astype(int); j = i[:, 1].clip(0, H - 1), i[:, 0].clip(0, W - 1); z = np.where(np.isinf(Z[s]), 1e3, Z[s])[j]; clear.append((1 - ss(2, 5, d - z)) * ss(.05, .22, c) * look(solid[s], p)); face.append(.4 * c + .6 * look(gf(n[s][2], 2), (p + .5) / 2 - .5) * ss(0, .25, c))
    clear, face = np.stack(clear, 1), np.stack(face, 1); top = np.where(clear > .3, face, -1).max(1)[:, None]; one = lambda a: a / a.sum(1)[:, None].clip(1e-9)
    w = one(clear * (1 - ss(.15, .4, top - face)) * face.clip(.05) ** 3 + 1e-7); near = one(smooth(w, 10, .3) ** 4 + 1e-9) * (.02 + clear); near = one(near); return near, one(smooth(near, 160, .3) + 1e-6), clear.max(1)


def picture(P, T, N, C, solid, smooth, n, steely):
    """one tile for every side; alpha says how much a place is metal"""
    R = {s: raster(P, T, s) for s in SIDES}; turn = norm(smooth(N, 6)); near, far, sure = shares(P, turn, solid, {s: R[s][2] for s in SIDES}, smooth, n); wide = {s: gf(C[s], (14, 14, 0)) for s in SIDES}; fine = {s: C[s] - wide[s] for s in SIDES}
    def colour(S, a, b):
        at = [seen(S, s)[0] for s in SIDES]; return sum(a[:, i, None] * look(fine[s], at[i]) + b[:, i, None] * look(wide[s], at[i]) for i, s in enumerate(SIDES))
    # places that no picture shows take the tone around them, darker the deeper they lie
    k = ss(.1, .4, sure); c = colour(P, near, far); tone = smooth(np.c_[c * k[:, None], k], 60, .3); tone = tone[:, :3] / tone[:, 3:].clip(1e-4); lost = 1 - ss(.02, .3, smooth(k, 3)); i = cKDTree(P[k > .5]).query(P)[1]; tone = np.where((smooth(k, 60, .3) > .02)[:, None], tone, c[k > .5][i]); rho = np.hypot(P[:, 0], P[:, 2] + 17); depth = lost * (rho < 80) * ss(-88, -118, P[:, 1]); tone = tone * (.62 - .42 * depth)[:, None]
    side = np.stack([smooth(facing(turn, s) + .4 * near[:, i], 6) for i, s in enumerate(SIDES)]); own = side[:, T].mean(2).argmax(0); tiles, boxes = [], []
    for i, s in enumerate(SIDES):
        tri, bar, _ = R[s]; hit = tri >= 0; on = lambda x: (x[T[tri[hit]]] * bar[hit][..., None]).sum(1); q = np.zeros(tri.shape + (3,)); L = on(np.c_[lost, lost])[:, :1]; q[hit] = colour(on(P), on(near), on(far)) * (1 - L) + on(tone) * L; q = fill(q.clip(0, 1), hit.astype(float))
        l = lab(gf(q, (1.2, 1.2, 0)).clip(0, 1)); chroma = np.hypot(l[..., 1], l[..., 2]); steel = 1 - ss(5, 11, chroma); brass = ss(3, 7, l[..., 1]) * 0 + ss(12, 18, l[..., 2]) * (1 - ss(9, 14, l[..., 1])) * ss(35, 50, l[..., 0]); metal = gf(np.maximum(steel, .8 * brass), 1.2); metal[hit] *= 1 - L[:, 0]; metal *= steely
        p, _ = seen(P[np.unique(T[own == i])], s); a, b = np.floor(p.min(0)).astype(int) - 6, np.ceil(p.max(0)).astype(int) + 7; a, b = a.clip(0, [W, H]), b.clip(0, [W, H]); tiles.append(np.dstack([q, metal])[a[1]:b[1], a[0]:b[0]]); boxes.append(a)
    h, w = [q.shape[0] for q in tiles], [q.shape[1] for q in tiles]; h0 = max(h[0], h[1]); atlas = np.zeros((h0 + max(h[2], h[3]), max(w[0] + w[1], w[2] + w[3]), 4)); put = [(0, 0), (w[0], 0), (0, h0), (w[2], h0)]
    for q, (x, y) in zip(tiles, put): atlas[y:y + q.shape[0], x:x + q.shape[1]] = q
    atlas = np.r_[atlas, np.full((12, atlas.shape[1], 4), [.05, .05, .05, 0])]; cap = (P[T][:, :, 1] < ABOVE - H * PX + 7).all(1) & (norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]))[:, 1] < -.6); own = np.where(cap, 4, own)      # where the body is cut off below, it is dark
    uv = np.stack([*((seen(P, s)[0] - boxes[i] + put[i] + .5) / atlas.shape[1::-1] for i, s in enumerate(SIDES)), np.full((len(P), 2), [.5, 1 - 6 / len(atlas)])]); key, inv = np.unique(T * 5 + own[:, None], return_inverse=True); return atlas, key // 5, inv.reshape(-1, 3), uv[key % 5, key // 5]


def hem(rim, A, C, solid, pink, atlas, P, F, U, steely):
    """a thin roll along the rim, in the colour the edge of the clothes has where the neck comes out"""
    px = np.concatenate([np.concatenate([C[s], loud(A[s])[..., None]], -1)[(e := edt(solid[s])) * 0 + (e > 2) * (e < 6) * (edt(~pink[s]) < 9) > 0] for s in SIDES]); px = px[px[:, 3] < .05, :3]
    if len(px) < 50: return atlas, P, F, U
    l = px @ [.3, .6, .1]; tone = np.median(px[(l > np.percentile(l, 35)) & (l < np.percentile(l, 75))], 0); q = lab(tone); metal = 1 - ss(5, 11, np.hypot(q[1], q[2])) * (1 - .8 * ss(12, 18, q[2]) * (1 - ss(9, 14, q[1]))); th, o, h, _, back = rim; n, m, w = len(th), 8, atlas.shape[1]
    row = np.random.default_rng(2).normal(size=w); row = gf(row, 14, mode='wrap'); strip = np.empty((8, w, 4)); strip[..., :3] = (tone * (1 - .3 * metal * steely) * (1 + .1 * row / row.std())[:, None]).clip(0, 1); strip[..., 3] = min(1, 1.6 * metal) * steely; atlas = np.r_[atlas, strip]; U = U * [1, (len(atlas) - 8) / len(atlas)]
    c = np.stack([(o - 1.6) * np.sin(th), h - .4, (o - 1.6) * np.cos(th) - 17], 1); c = gf(c, (.7, 0), mode='wrap'); t = norm(np.roll(c, -1, 0) - np.roll(c, 1, 0)); a = norm(np.cross(t, [0, 1, 0])); b = np.cross(t, a); k = np.arange(m) * 2 * np.pi / m; ring = c[:, None] + (np.cos(k)[None, :, None] * a[:, None] * 2.8 + np.sin(k)[None, :, None] * b[:, None] * 2.1) * (1 - .97 * ss(.1, .7, back))[:, None, None]; ring = np.r_[ring, ring[:1]]
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing='ij'); v = lambda i, j: len(P) + i * m + j % m; f = np.concatenate([np.stack([v(i, j), v(i + 1, j), v(i, j + 1)], -1).reshape(-1, 3), np.stack([v(i, j + 1), v(i + 1, j), v(i + 1, j + 1)], -1).reshape(-1, 3)]); R = ring.reshape(-1, 3)
    out = np.cross(R[f[:, 1] - len(P)] - R[f[:, 0] - len(P)], R[f[:, 2] - len(P)] - R[f[:, 0] - len(P)]); f = f if (out * (R[f[:, 0] - len(P)] - np.r_[c, c[:1]][(f[:, 0] - len(P)) // m])).sum() > 0 else f[:, ::-1]
    return atlas, np.r_[P, R], np.r_[F, f], np.r_[U, np.stack([np.repeat(np.linspace(.02, .98, n + 1), m), np.full((n + 1) * m, 1 - 4 / len(atlas))], 1)]


def save(out, P, F, U, atlas, S):
    """stored relative to the untouched head, with the points of the plain shirt it goes with"""
    now, base = np.array(S['bust']['now']).reshape(-1, 3), np.array(S['bust']['base']).reshape(-1, 3); d, i = cKDTree(now).query(P, k=8); w = 1 / (d + 3) ** 2; q = np.rint(w / w.sum(1)[:, None] * 255).astype('u1'); w = q / q.sum(1)[:, None].astype(float); rest = P - ((now - base)[i] * w[..., None]).sum(1)
    im = io.BytesIO(); Image.fromarray((atlas.clip(0, 1) * 255 + .5).astype('u1'), 'RGBA').save(im, 'WEBP', quality=90, method=6, exact=True); lo, hi = rest.min(0), rest.max(0); blob = {'pos': np.rint((rest - lo) / (hi - lo) * 65535).astype('<u2'), 'uv': np.rint(U.clip(0, 1) * 65535).astype('<u2'), 'tri': F.astype('<u4'), 'on': i.astype('<u4' if len(now) > 65535 else '<u2'), 'w': q}
    head, data = {}, b''
    for k, v in blob.items(): v = np.ascontiguousarray(v).ravel(); head[k] = [len(data), v.dtype.str[1:], v.size]; data += v.tobytes(); data += b'\0' * (-len(data) % 4)
    z = gzip.compress(data, 9, mtime=0); pic = im.getvalue(); j = json.dumps({'asset': {'version': '2.0'}, 'extras': {'kind': 'wear', 'lo': lo.tolist(), 'hi': hi.tolist(), 'arrays': head, 'gzip': len(z), 'image': len(pic), 'bust': len(now)}}).encode(); j += b' ' * (-len(j) % 4); b = z + pic; b += b'\0' * (-len(b) % 4)
    open(out, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(b)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(b), b'BIN\0') + b); print(f'Written: {out} ({os.path.getsize(out) // 1024} KB, {len(F)} triangles, picture {atlas.shape[1]} x {atlas.shape[0]})')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('project'); ap.add_argument('surface'); ap.add_argument('dummy'); ap.add_argument('--voxel', type=float, default=2.2); ap.add_argument('--keep'); a = ap.parse_args(); t0 = time.time(); root = os.path.dirname(os.path.abspath(a.project)); d = json.load(open(a.project, encoding='utf8')); J = json.load(open(a.surface))
    im = Image.open(os.path.join(root, d['wear']['image']))
    if abs(im.width / im.height - W / H) > .02: views.die(f'{d["wear"]["image"]} is {im.width} x {im.height}; it has to keep the 2 x 2 panels of the guide ({2 * W} x {2 * H})')
    A, D = panels(im), panels(Image.open(a.dummy)); worst = 0
    for s in SIDES: A[s], q = settle(A[s], D[s]); worst = max(worst, q[0]); print(f'{s}: the drawn dummy lies {q[0]:.1f} mm off the guide after scaling by {q[1]:.3f} and moving {q[2]:.1f}, {q[3]:.1f} mm')
    if worst > 4: print('Note: the dummy was drawn differently from the guide. Look at the result, and draw the picture again if the clothes sit wrong.')
    F_ = {s: ground.figure(A[s]) for s in SIDES}
    if max(ground.close(A[s], m) for s, (m, _) in F_.items()) > .015 or any(p.any() for _, p in F_.values()):
        new = ground.choose(np.vstack([A[s][ground.inside(m)][::50] for s, (m, _) in F_.items()])); A = {s: ground.paint(A[s], m, new) for s, (m, _) in F_.items()}; print(f'The clothes have places in nearly the colour of the background (a white zip, white cloth): the background is taken as {new} from here on.')
    K = {s: clothes(A[s]) for s in SIDES}; C, solid, soft = {s: K[s][1] for s in SIDES}, {s: K[s][2] for s in SIDES}, {s: K[s][0] for s in SIDES}; pink = {s: dummy(A[s]) & ~solid[s] for s in SIDES}
    if min(solid[s].sum() for s in SIDES) < 20000: views.die('one of the four panels shows no clothes')
    steely = float(d['wear'].get('metal', True)); n = directions(A); arr = lambda k, i=3: np.array(k).reshape(-1, i); face, Tf, B, Bt = arr(J['face']), arr(J['tri']), arr(J['bust']['now']), arr(J['bust']['tri']); no = lambda q, v: np.where(np.isinf(q), v, q); head = {s: no(raster(face, Tf, s)[2], 999) for s in SIDES}; body = {s: no(raster(B, Bt, s, 2)[2], np.nan) - 9 for s in SIDES}; m = {s: solid[s][::2, ::2] for s in SIDES}
    S = reliefs(n, m, C, body, bounds(m)); F, g = merge(S, solid, pink, head, 3.); P, T, _ = shell(F, g, 3.); S = again(S, P, T); F, g = merge(S, solid, pink, head, a.voxel); F, rim = collar(F, g, a.voxel, face, rim_line(solid, pink), crest(solid) if d['wear'].get('collar') == 'thick' else None); P, T, smooth = shell(F, g, a.voxel)
    th = np.arctan2(P[:, 0], P[:, 2] + 17); near = lambda q: np.interp(th, rim[0], q, period=2 * np.pi); up = near(rim[2]) - P[:, 1]; held = np.where((np.hypot(P[:, 0], P[:, 2] + 17) < near(rim[3]) + 3) & (up < 40), .3 + 3.7 * (1 - ss(8, 16, up)), 0) + 4 * (P[:, 1] < ABOVE - H * PX + 4) + .012 * near(rim[4]) * (P[:, 1] > -125); Q = P; P = refine(P, T, n, solid, held); print(f'Surface turned to the pictures: moved by {np.linalg.norm(P - Q, axis=1).mean():.1f} mm on average'); N = normals(P, T)
    atlas, vi, F, U = picture(P, T, N, C, soft, smooth, n, steely); atlas, Q, F, U = hem(rim, A, C, solid, pink, atlas, P[vi], F, U, steely); save(os.path.join(root, 'wear.glb'), Q, F, U, atlas, J); print(f'Clothes done ({time.time() - t0:.0f} s)')
    if a.keep: import pickle; pickle.dump(dict(P=P, T=T, D={s: S[s].full for s in SIDES}, n=n, m=m, rim=rim, atlas=atlas, solid=solid, pink=pink, C=C, soft=soft, head=head, body=body, face=face, A=A), open(a.keep, 'wb'))


if __name__ == '__main__':
    main()
