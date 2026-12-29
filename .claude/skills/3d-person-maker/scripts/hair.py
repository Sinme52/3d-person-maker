"""Hair out of the pictures: python hair.py face.json surface.json  ->  hair.glb  (called by "face.mjs hair")

The difference between the three views with and without hair cuts the hair out, loose strands included. The depth maps of the views with
hair, merged into one body, give its shape; the pictures give its colours. Single strands that leave the body are traced and become thin
tubes, and fine hairs are combed over it along the strands of the pictures. Everything is stored relative to the untouched head, with the
points of the skin it hangs on, so the hair follows the sliders of the editor.
"""
import argparse, contextlib, gzip, io, json, os, struct, time
import numpy as np
from PIL import Image
from scipy.ndimage import grey_opening, grey_closing, binary_closing, binary_dilation, binary_erosion, binary_fill_holes, binary_opening, convolve, distance_transform_edt as edt, gaussian_filter as gf, find_objects, label, grey_erosion, map_coordinates, maximum_filter1d
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
import paint, views
from paint import ss
from views import AXES, MID, MM, SIZE, VIEWS, YAW

SIDES = [('front', False), ('back', False), ('left', False), ('left', True)]        # the picture of one side also serves, mirrored, for the other
TOP = ('top', False)               # no picture shows the crown: it gets a tile of its own, and strands drawn along those around it
EYE = SIZE * .44
norm = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-9)


def lab(a):
    a = np.where(a > .04045, ((a + .055) / 1.055) ** 2.4, a / 12.92) @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / [.9505, 1, 1.089]
    q = np.cbrt(a + 1e-4); return np.stack([116 * q[..., 1] - 16, 500 * (q[..., 0] - q[..., 1]), 200 * (q[..., 1] - q[..., 2])], -1)


def lifted(root, bald, m, v, depth, skin):
    """millimetres between the depth map with hair and the one of the bald head, at twice the grid"""
    get = lambda f: (lambda q: np.where(q == 0, np.nan, q / 100 - 300))(np.asarray(Image.open(os.path.join(f, v + '.png')), float)); D, E, b = get(depth), get(os.path.join(root, 'depth')), bald['views'][v]
    y, x = np.mgrid[:SIZE, :SIZE].astype(float); x, y = (x * m['scale'] + m['offset'][0] - b['offset'][0]) / b['scale'], (y * m['scale'] + m['offset'][1] - b['offset'][1]) / b['scale']; e = map_coordinates(np.where(np.isnan(E), 999, E), [y, x], order=1, mode='nearest', cval=999) - D
    e = np.where(np.abs(e) < 90, e, 99); on = skin[::2, ::2] & (np.abs(e) < 25); e = e - (np.median(e[on]) if on.sum() > 200 else 0); return np.repeat(np.repeat(gf(e, 1.5), 2, 0), 2, 1)


def bandless(I, rows, side):
    """A picture without the thin metal band of a circlet: the model wears its own, and over hair the drawn one would end wherever two pictures meet."""
    L = lab(I); C = np.hypot(L[..., 1], L[..., 2]); sky = np.sqrt(((L - np.median(L[:20].reshape(-1, 3), 0)) ** 2).sum(-1)) < 9; n, _ = label(binary_opening(sky, iterations=3)); out = binary_dilation(np.isin(n, np.unique(n[:4])) & (n > 0), iterations=4)
    grey = (gf(C, .8) < 13) & ~out; grey[rows:] = 0; grey = binary_closing(grey, iterations=2); knob = binary_opening(grey, iterations=4); grey &= ~binary_dilation(binary_opening(grey, iterations=8), iterations=3); band = np.zeros(grey.shape, bool); x = np.arange(grey.shape[1])
    for up in range(0, 46, 9):      # it rises towards the back of the head; shine lies along the strands, which fall
        t = np.arange(-12, 13); line = np.zeros((25, 25), bool); line[np.rint(12 - t * np.sin(np.radians(up))).astype(int), np.rint(12 + t * np.cos(np.radians(up))).astype(int)] = 1
        for q, here in ((line, x > MID * 2 - 30 if not side else x > -1), (line[:, ::-1], x < MID * 2 + 30 if not side else x < -1)): band |= binary_opening(grey, q) & here
    n, _ = label(binary_dilation(band, iterations=4)); long = np.array([0] + [q[1].stop - q[1].start for q in find_objects(n)]); band &= (long > 90)[n]; n, _ = label(knob); size = np.bincount(n.ravel()); size[0] = 9999; ends = np.unique(n[binary_dilation(band, iterations=9)]); band |= np.isin(n, ends[size[ends] < 700]); band = binary_dilation(band, iterations=5); band[6:] |= band[:-6].copy(); band &= ~out      # and the shadow under it
    # the strands go on across it: every pixel lies on a line along their direction, between the two ends of that line outside the band
    keep = (~band).astype(float); F = paint.fill(I, keep); gy, gx = np.gradient(gf(lab(F)[..., 0], 1)); w = keep * (edt(~band) > 3); t = .5 * np.arctan2(gf(2 * gx * gy * w, 7), gf((gx ** 2 - gy ** 2) * w, 7)) + np.pi / 2; y, x = np.nonzero(band)
    if not len(y): return I
    u = np.stack([np.sin(t[y, x]), np.cos(t[y, x])]); ends = []
    for sign in (1, -1):
        q = np.stack([y, x]).astype(float); far = np.zeros(len(y)); go = np.ones(len(y), bool)
        for _ in range(60): q[:, go] += sign * u[:, go]; far[go] += 1; i, j = np.rint(q).astype(int).clip(0, len(I) - 1); go &= band[i, j]
        ends.append((np.stack([map_coordinates(I[..., c], q, order=1, mode='nearest') for c in range(3)], -1), far, ~go))
    (a, m, p), (b, n, q) = ends; k = (m / (m + n))[:, None]; mix = np.where((p & q)[:, None], a * (1 - k) + b * k, F[y, x]); out = F.copy(); out[y, x] = mix; soft = gf(out, (.6, .6, 0)); out[y, x] = soft[y, x]; return out


def cut(root, d, J, depth):
    """for every view, at twice the grid: colours of the hair, how much of a pixel is hair, and the depth map"""
    W, pic = {}, {v['sheet']: v for v in d['views'] if v.get('sheet')}; f = os.path.join(root, 'depth', 'depth.json'); bald = json.load(open(f)) if os.path.exists(f) else None
    for v in VIEWS:
        m = J['views'][v]; g = lambda f: np.asarray(views.warp(Image.open(os.path.join(root, f)), m['scale'], *m['offset']), float) / 255
        I, N = g(pic[v]['image']), g(pic[v]['nohair']); I, N = (bandless(q, int(2 * EYE - 50), v == 'left') for q in (I, N)) if d.get('look', {}).get('circlet') else (I, N); L, B = lab(I), lab(N); d_ = np.sqrt((((L - B) * [.6, 1, 1]) ** 2).sum(-1)); low = int(2 * J['chin_row'])
        rows = (d_ > 20).sum(1) > 20
        if not rows.any(): views.die(f'the {v} picture is the same with and without hair')
        top = int(rows.argmax()); seed = binary_erosion(d_ > 24, iterations=5); seed[int(top + .45 * (low - top)):] = 0
        # greying hair is dark and light strand by strand: its darkest strands alone would pass for the whole, so it is judged by what an area looks like
        near = gf(d_, 4); wide = binary_opening(near > 9, iterations=6); wide[int(top + .45 * (low - top)):] = 0; mixed = seed.sum() < .12 * wide.sum()
        if mixed: seed = binary_erosion(wide & (near > 12), iterations=5)
        # light hair is close to the colour of the skin, so a smaller difference has to do
        light = ss(-25, -8, np.median(L[..., 0][seed]) - np.median(B[..., 0][seed])) if seed.any() else 0; lim = 9 if mixed else 16 - 9 * light; K = gf(L, (4, 4, 0)) if mixed else L
        n, k = label(binary_opening((near if mixed else d_) > lim, iterations=3)); solid = np.isin(n, np.unique(n[seed & (n > 0)])) & (n > 0); H = paint.fill(K, (gf(solid.astype(float), 1) > .95).astype(float))
        tone = np.sqrt((((K - H) * [.25, 1, 1]) ** 2).sum(-1)); part = (((L - B) * (H - B) * [.36, 1, 1]).sum(-1) / ((H - B) ** 2 * [.36, 1, 1]).sum(-1).clip(60)).clip(0, 1); sky = np.median(L[:20].reshape(-1, 3), 0); bare = np.sqrt(((B - sky) ** 2).sum(-1)) < 9; bare |= (B[..., 1] > 5) & (B[..., 2] > 5) & (B[..., 2] < 40); bare = binary_opening(binary_closing(bare, iterations=3), iterations=2)      # skin or background, not clothes
        solid &= (gf(tone, 2) < 17) & (gf(part, 2) > .72) & (bare | (gf(tone, 2) < 8)); n, k = label(~solid); size = np.bincount(n.ravel(), minlength=k + 1); glow = np.bincount(n.ravel(), d_.ravel(), k + 1) / size.clip(1); h_ = np.median(L[seed], 0); gap = gf(((L[..., 1] - h_[1] / max(h_[2], 1) * L[..., 2] > 3.5) & (np.hypot(L[..., 1], L[..., 2]) > 8) & (L[..., 0] < h_[0] - 18)).astype(float), 1) > .4; solid |= (n > 0) & ((size[n] < 150) | (size[n] < 9000) & (glow[n] > 8)) & ~gap; shine = (L[..., 0] > h_[0] + 12) & (np.sqrt(((L - np.median(L[:20].reshape(-1, 3), 0)) ** 2).sum(-1)) > 15) & (d_ > lim); solid |= shine & (gf(solid.astype(float), 12) > .45); solid = binary_opening(solid, iterations=2)      # shine is hair too
        # an ear or neck that the two pictures draw in different places differs as much as hair does, but has the colour of skin
        head = bare & (np.sqrt(((B - sky) ** 2).sum(-1)) > 12); h_ = np.median(L[seed], 0)[1:]; own = np.median(B[head], 0)[1:] if v == 'front' else own; s_ = own - h_; far = (s_ ** 2).sum(); flesh = gf(((L[..., 1:] - h_) * s_).sum(-1) / max(far, 1), 2) if far > 100 else np.zeros(d_.shape)
        flesh = binary_dilation(binary_opening(flesh > .62, iterations=4), iterations=6) & (flesh > .3) & ~binary_dilation(shine, iterations=3); solid &= ~flesh
        a_ = 1 - gf(flesh.astype(float), 1); figure = binary_opening(np.sqrt(((B - sky) ** 2).sum(-1)) > 12, iterations=2)
        wool = figure & (gf(((B[..., 1:] - h_) * s_).sum(-1) / far, 4) < .72 if far > 100 else ~bare) & (np.arange(len(B)) > low - 190)[:, None]      # clothes, also those of the colour of skin
        a = part * binary_dilation(solid, iterations=60); a[low + 90:] = 0; a = ss(.22, .85, a) * a_ * (1 - gf(gap.astype(float), 1))
        body = binary_closing(solid, iterations=2) & ~gap; a = np.where(body, np.maximum(a, ss(0, 3, edt(body))), a * (1 - ss(9, 15, tone)) * bare) * np.where(bare, 1, 1 - ss(8, 13, gf(tone, 1)))
        cloth = binary_opening(~bare & ~body, iterations=3); a = np.where(cloth.any() & (gf(part, 2) < .93), a * ss(3, 40, edt(~cloth)), a)      # the shade on the neck does not end at the collar
        q = binary_erosion(a > .5, iterations=9); a = a * np.where((edt(~cloth) < 40) & (np.arange(len(a)) > low - 160)[:, None], ss(14, 9, edt(~binary_dilation(q, iterations=9))), 1)      # nor is the edge of a fur or cloth collar, drawn a little higher, a wisp of hair
        # the shade of the hair on the face is no hair: skin that is only darker, and passes smoothly into the lit skin
        lin = lambda q: gf(np.where(q > .04045, ((q + .055) / 1.055) ** 2.4, q / 12.92), (1.5, 1.5, 0)) + .004
        k = lin(I) / lin(N); flesh = (B[..., 1] > 5) & (B[..., 2] > 5) & (B[..., 2] < 40); gy, gx = np.gradient(gf(L[..., 0], 1.5)); even = (k.max(-1) / k.min(-1) < 1.75) & (k.max(-1) < .97) & flesh & (np.hypot(gx, gy) < 1.6)
        if bald: even &= lifted(root, bald, m, v, depth, bright := flesh & (d_ < 9)) < 2.5      # hair stands off the bald head, shade does not
        else: even[:] = False; bright = even
        n, _ = label(even | bright); touch = np.bincount(n.ravel(), bright.ravel()) > 4000; touch[0] = False; shade = binary_opening(touch[n] & even, iterations=3);  a = a * (1 - gf(shade.astype(float), 1.5)); body = body & ~shade; part = part * ~binary_dilation(shade, iterations=14)
        n, k = label(a > .25, np.ones((3, 3))); size = np.bincount(n.ravel(), minlength=k + 1); a = a * (gf(((np.isin(n, np.unique(n[solid])) | (size[n] > 60)) & (n > 0)).astype(float), 1) > .05)
        D = np.asarray(Image.open(os.path.join(depth, v + '.png')), float); D = np.where(D == 0, np.nan, D / 100 - 300); s_ = (H - sky) * [1, .5, .5]; air = ss(.75, .45, ((L - sky) * [1, .5, .5] * s_).sum(-1) / (s_ ** 2).sum(-1).clip(1)) * (np.abs(s_[..., 0]) > 30) * ss(70, 40, edt(gf(a, 1) > .3)); air = gf(np.where(binary_opening(air > .3), 1., air), 1.5)      # the light background between the tips is no colour of hair
        C = paint.fill(I, ((a > .92) & (gf(a, 1) > .85) & (air < .1)).astype(float)); w = (ss(.82, 1, a) * (1 - ss(.05, .35, air)))[..., None]
        W[v] = dict(a=a, D=D, bare=behind_collar(D, wool, a), solid=body, C=I * w + C * (1 - w), top=top / 2, L=L[..., 0], part=np.where(bare & (d_ > 6), part, 0), skin=binary_fill_holes(np.sqrt(((B - sky) ** 2).sum(-1)) > 12), low=low, by=maximum_filter1d(ss(16, 7, edt(a < .4)), 25, axis=0, origin=12), cloth=wool, line=np.abs(edt(flesh) - edt(~flesh)) if flesh.any() else np.full(a.shape, 1e3))
    # drawn like a sculpture or a cartoon, with clean outlines, or hair by hair?
    for w in W.values(): n, _ = label(w['a'] > .5); size = np.bincount(n.ravel()); size[0] = 0; m = n == size.argmax(); w['clean'] = 1 - ss(.22, .4, (m ^ (gf(m.astype(float), 2) > .5)).sum() / max(1, (m & ~binary_erosion(m)).sum()))
    # the picture in two parts: light and shade, and the strands in it
    for w in W.values():
        rim = ss(2, 9, edt((w['a'] > .6) | w['skin'])); b = (w['a'] > .6) * rim + 1e-3;      # the very rim has caught the background
        w['rim'] = rim; near = gf(w['C'] * b[..., None], (16, 16, 0)) / gf(b, 16)[..., None]; edge = (1 - ss(2, 14, edt(w['a'] > .8)))[..., None]; close = gf(w['C'] * b[..., None], (4, 4, 0)) / gf(b, 4)[..., None].clip(1e-6); w['fine'] = (w['C'] - near * (1 - edge) - close * edge) * rim[..., None]
        deep = b * ss(2, 14, edt(w['a'] > .8)) + 1e-5; w['wide'] = gf(w['C'] * deep[..., None], (16, 16, 0)) / gf(deep, 16)[..., None]      # thin hair over skin is pale: the tone comes from deeper in
    return W


def behind_collar(D, wool, a):
    """A collar that stands before the ends of the hair, or beside them, says nothing about the shape of the hair: column by column, what is just above it goes on."""
    hide = binary_dilation(binary_opening(wool & (a < .3), iterations=2)[::2, ::2], iterations=4) & (a[::2, ::2] < .9); rows = np.arange(len(D))[:, None]
    above = np.maximum.accumulate(np.where(hide, -1, rows), axis=0); y = np.where(hide & (above >= 0), above, rows); D = np.take_along_axis(D, y, 0); return np.where(hide & (above < 0), np.nan, D)


def merge(W, chin, vox):
    """the depth maps -> one closed body, in the millimetres of the depth maps: x = the character's left, y = backwards, z = up from the eyes"""
    from skimage.measure import marching_cubes
    X, Y, R = np.arange(-130, 130, vox), np.arange(-145, 160, vox), np.arange(min(w['top'] for w in W.values()) - 12, chin + 60 / MM, vox / MM); x, y = np.meshgrid(X, Y, indexing='ij'); num = den = 0; hull = np.full((len(R), len(X), len(Y)), 99.); T = 6.
    for v, flip in SIDES:
        D = W[v]['bare']; r, a = AXES[v]; u = ((-x if flip else x) * r[0] + y * r[1]) / MM + MID; away = (-x if flip else x) * a[0] + y * a[1]; f = gf(np.where(np.isnan(D), np.nanmax(D), D), 1); gy, gx = np.gradient(f)
        at = lambda q: map_coordinates(q, [np.broadcast_to(R[:, None, None], hull.shape), np.broadcast_to(u, hull.shape)], order=1, mode='nearest')
        s = away[None] - at(f); h = (at(gf((~np.isnan(D)).astype(float), 1)) - .5) * 2.4 * MM; w = ((at(1 / np.sqrt(1 + (gx ** 2 + gy ** 2) / MM ** 2)) - .2) / .8).clip(0, 1) ** 2
        if v == 'front': ahead = ss(.12, .4, w) * (np.abs(s) < 14)
        if flip: w = w * (1 - .93 * ahead)      # a head of hair is seldom the same on both sides: what the front picture sees, it decides
        w = w * np.where(s > T, (1 - (s - T) / 10).clip(0, 1), 1) * (h > 0) + 1e-6; num, den = num + w * s.clip(-T, T), den + w; hull = np.minimum(hull, np.where(h >= 1.19 * MM, 99, h * 2))
    F = gf(np.minimum(np.where(den < 1e-4, T, num / den), hull), .8); m = F > 0; g = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3)); m &= ~binary_opening(m, (g ** 2).sum(0) <= 7.5); F = np.where(binary_dilation(m, iterations=1), np.minimum(F, -.8), F); F = gf(F, .5); n, _ = label(F > 0); F = np.where((n == np.bincount(n.ravel())[1:].argmax() + 1) | (F <= 0), F, -1)
    P, T_, _, _ = marching_cubes(np.pad(F, 1, constant_values=-T), 0); P -= 1; P = np.c_[X[0] + P[:, 1] * vox, Y[0] + P[:, 2] * vox, (EYE - R[0]) * MM - P[:, 0] * vox]; a, b, c = P[T_].transpose(1, 0, 2)
    return P, T_ if (a * np.cross(b, c)).sum() > 0 else T_[:, ::-1]


def normals(P, T):
    f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); n = np.zeros_like(P)
    for k in range(3): np.add.at(n, T[:, k], f)
    return norm(n)


def spread(T, n):
    e = np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]; A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); A.data[:] = 1; d = np.asarray(A.sum(1)).ravel().clip(1)
    return lambda x, times=1, keep=.4: x if not times else spread_(A, d, x, times, keep)


def spread_(A, d, x, times, keep):
    k = d if x.ndim == 1 else d[:, None]
    for _ in range(times): x = keep * x + (1 - keep) * (A @ x) / k
    return x


# where a point lies in the picture of a side (px at twice the grid) and how far away it is
def seen(P, side):
    if side == TOP: return np.stack([(P[..., 0] / MM + MID) * 2 + .5, (P[..., 1] / MM + MID) * 2 + .5], -1), -P[..., 2]
    v, flip = side; r, a = AXES[v]; x = -P[..., 0] if flip else P[..., 0]; return np.stack([((x * r[0] + P[..., 1] * r[1]) / MM + MID) * 2 + .5, (EYE - P[..., 2] / MM) * 2 + .5], -1), x * a[0] + P[..., 1] * a[1]


def facing(N, side):
    if side == TOP: return N[..., 2]
    v, flip = side; a = AXES[v][1]; return -((-N[..., 0] if flip else N[..., 0]) * a[0] + N[..., 1] * a[1])


def raster(P, T, side):
    """nearest triangle at every pixel of a side: its number, place in it, distance"""
    n = 2 * SIZE; uv, d = seen(P, side); front = np.flatnonzero(facing(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), side) > 0); T = T[front]; q = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6; tri, bar, dep = np.full((n, n), -1), np.zeros((n, n, 3), 'f4'), np.full((n, n), np.inf)
    t = np.repeat(np.arange(len(T)), len(q)); b = np.tile(q, (len(T), 1)); p = (uv[T[t]] * b[..., None]).sum(1); z = (d[T[t]] * b).sum(1); x, y = np.rint(p).astype(int).T; ok = (x >= 0) & (x < n) & (y >= 0) & (y < n); o = np.flatnonzero(ok); o = o[np.argsort(-z[o], kind='stable')]
    tri[y[o], x[o]], bar[y[o], x[o]], dep[y[o], x[o]] = front[t[o]], b[o], z[o]; return tri, bar, dep


def look(im, p):
    f = lambda q: map_coordinates(q, [p[..., 1], p[..., 0]], order=1, mode='nearest'); return np.stack([f(im[..., k]) for k in range(3)], -1) if im.ndim == 3 else f(im)


def shares(P, N, W, Z, smooth):
    """how much every side has to say at the points of the body: (narrow, wide) shares, and how well the point is seen at all.
    They live on the body, not in the pictures, so two neighbouring tiles agree and no edge follows the triangles."""
    clear, face = [], []; shown = {v: grey_erosion(np.where(np.isnan(w['D']), 1e3, w['D']), 7) for v, w in W.items()}
    for i, side in enumerate(SIDES):
        p, d = seen(P, side); c = facing(N, side); z = map_coordinates(np.where(np.isinf(Z[i]), 1e3, Z[i]), [np.rint(p[..., 1]), np.rint(p[..., 0])], order=0, mode='constant', cval=1e3); there = map_coordinates(shown[side[0]], [(p[..., 1] - .5) / 2, (p[..., 0] - .5) / 2], order=0, mode='nearest'); clear.append((1 - ss(1.5, 4, d - z)) * ss(.05, .2, c) * (1 - ss(10, 18, there - d))); face.append(c + (.12 if i == 0 else 0))
    top = np.maximum.reduce([np.where(s > .3, c, -1) for s, c in zip(clear, face)]); raw = []
    for i in range(len(SIDES)):
        good = clear[i] * np.maximum(1 - ss(.2, .45, top - face[i]), (ss(.32, .55, face[0] - .25 * ss(.6, .85, face[3]) * (P[..., 2] < 14)) if i == 0 else 0))
        raw.append(good * (face[i] - (.45 * ss(.25, .5, face[0]) if i == 3 else 0)).clip(.05) ** 3)      # the mirrored side gives way to the front picture
    one = lambda a: a / a.sum(1)[:, None].clip(1e-9); w = one(np.stack(raw, 1) + 1e-7); narrow = one(smooth(w, 30, .3) ** 5 + 1e-9); return narrow, one(smooth(narrow, 260, .3) + 1e-6), np.stack(clear, 1), np.stack(face, 1)


def blend(S, near, far, clear, face, W):
    """colour and share of hair at points of the body: the strands from the side that sees them best, light and shade mixed over a wide band"""
    at = [seen(S, side)[0] for side in SIDES]; h = [look(W[s[0]]['a'], p) for s, p in zip(SIDES, at)]; ear = ss(-42, -26, S[..., 1]) * (1 - ss(4, 14, S[..., 2])) * (S[..., 2] > -65)
    h[0] = h[0] * (1 - ear + ear * np.maximum(1 - np.maximum(*[clear[..., i] * ss(.2, .5, face[..., i]) for i in (2, 3)]), ss(.1, .5, np.maximum(h[2] * (face[..., 2] > .1), h[3] * (face[..., 3] > .1)))))      # an ear may cover what the front picture shows behind it
    num = den = low = al = 0
    for i, side in enumerate(SIDES):
        w = W[side[0]]; al = np.maximum(al, h[i] * ss(.08, .3, near[..., i]))      # hair in one picture is hair, even if the other one shows skin there
        k = near[..., i] * (.02 + h[i]) ** 2; num, den = num + k[..., None] * look(w['fine'], at[i]), den + k; low = low + far[..., i, None] * look(w['wide'], at[i])
    al = np.maximum(al, h[0] * clear[..., 0] * ss(.12, .3, face[..., 0]) * ss(0, 15, S[..., 2]))      # the temples: the two pictures draw the hairline in slightly different places, and hair in the front picture is hair there as well
    behind = ss(45, 55, np.abs(S[..., 0])) * ss(-5, 5, S[..., 1]) * ss(60, 50, S[..., 1]) * ss(0, -8, S[..., 2]) * ss(-80, -70, S[..., 2]); al = al * (1 - behind) + np.where(S[..., 0] > 0, h[2], h[3]) * behind      # the hairline behind an ear: only the side picture looks at it squarely
    low_ = ss(20, 10, S[..., 2]) * ss(-85, -75, S[..., 2]); al = np.maximum(al, look(W['back']['a'], at[1]) * low_ * np.maximum(ss(30, 36, S[..., 1]) * ss(55, 65, np.abs(S[..., 0])), look(W['front']['a'], at[0]) * ss(86, 92, np.abs(S[..., 0])) * ss(23, 29, S[..., 1])))      # but behind the ear, and further out than the ear, what is hair from behind is hair
    span = np.maximum(look(W['front']['by'], at[0]), look(W['back']['by'], at[1])); span = np.maximum(span, ss(-26, -16, S[..., 2]))      # below the ears: what a side picture shows as hair lies no further out than the hair in front or behind, or it is the collar
    span = np.maximum(span, behind * ss(-50, -42, S[..., 2]))      # but an ear hides that hair from both
    return low, num / den[..., None].clip(1e-9), al * span


def flow(P, N, W, near, clear, face, smooth):
    """at every point of the body: the way the strands run (as a tensor, so that opposite directions agree), the broad colour, and how much
    of the detail has to be drawn because no picture shows it. Both spread over the body from where the pictures see the hair well."""
    M = np.zeros((len(P), 6)); C = np.zeros((len(P), 3)); m = 0; q = 0; X = (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)
    for i, side in enumerate(SIDES):
        w = W[side[0]]; r, a = AXES[side[0]]; f = np.array([-1 if side[1] else 1, 1, 1]); at = seen(P, side)[0]; c, s = grain(w); t = .5 * np.arctan2(look(s, at), look(c, at)); g = (np.cos(t)[:, None] * [r[0], r[1], 0] + np.sin(t)[:, None] * [0, 0, -1]) * f; away = np.array([a[0], a[1], 0]) * f
        n = N @ away; g = norm(g - (g * N).sum(1)[:, None] / np.where(np.abs(n) < .15, -.15, n)[:, None] * away); h = look(w['a'], at) * look(w['rim'], at); k = near[:, i] * clear[:, i] * ss(.25, .55, face[:, i]) * ss(.6, .95, h); q = q + k
        M += k[:, None] * g[:, X[0]] * g[:, X[1]]; C += k[:, None] * look(w['wide'], at); m = m + k
    A = smooth(np.c_[M, C, m], 12); near = A / A[:, -1:].clip(1e-9); draw = 1 - ss(.2, .6, smooth(q, 4)); sure = np.flatnonzero(A[:, -1] > .5)
    if len(sure) < 50: sure = np.argsort(-A[:, -1])[:50]
    # over the crown: from all round, the nearest counting most, and with a pull to the back that settles it where the sides disagree
    sure = np.random.default_rng(1).permutation(sure)[:1500]; far = near.copy(); i = np.flatnonzero(draw > .01)
    for k in np.array_split(i, len(i) // 4000 + 1): d = np.sqrt(((P[k][:, None] - P[sure][None]) ** 2).sum(-1)); w = 1 / (d + 6) ** 3.5; far[k] = w @ near[sure] / w.sum(1)[:, None]
    g = np.c_[P[:, 0] / 60, np.ones(len(P)), np.zeros(len(P))]; g = norm(g - (g * N).sum(1)[:, None] * N); far[:, :6] += .3 * g[:, X[0]] * g[:, X[1]]
    k = ss(0, .35, draw)[:, None]; out = near * (1 - k) + far * k; return smooth(out[:, :6], 4), smooth(out[:, 6:9], 12), draw


def strands(M, todo, side, rng):
    """noise drawn out along the strands: the picture of hair where there is none. M: the tensor at every pixel of the tile"""
    e, f = (np.array([1, 0, 0.]), np.array([0, 1., 0])) if side == TOP else (np.array([*AXES[side[0]][0], 0.]) * [-1 if side[1] else 1, 1, 1], np.array([0, 0, -1.])); X = (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2); two = np.array([1, 1, 1, 2, 2, 2]) / 2
    pair = lambda a, b: (M * two * (a[list(X[0])] * b[list(X[1])] + a[list(X[1])] * b[list(X[0])])).sum(-1); t = .5 * np.arctan2(2 * pair(e, f), pair(e, e) - pair(f, f)); c2, s2 = np.cos(2 * t), np.sin(2 * t)
    unit = lambda a: (a - a.mean()) / a.std(); noise = unit(gf(rng.normal(size=t.shape), .75)) + .45 * unit(gf(rng.normal(size=t.shape), 1.8)); y, x = np.nonzero(todo); acc = look(noise, np.c_[x, y].astype(float))
    for sign in (1, -1):
        p = np.c_[x, y].astype(float); d = np.c_[np.cos(t[y, x]), np.sin(t[y, x])] * sign
        for _ in range(34): a = .5 * np.arctan2(look(s2, p), look(c2, p)); g = np.c_[np.cos(a), np.sin(a)]; d = norm(.5 * d + .5 * g * np.where((g * d).sum(1) < 0, -1, 1)[:, None]); p = p + d; acc += look(noise, p)
    out = np.zeros(t.shape); out[y, x] = unit(acc) if len(y) > 50 else 0; return out


def camera(c, J, W, face, T):
    """depth-map millimetres -> millimetres of the model, by the camera that "fit" found for the front view"""
    u, w, f = paint.axes(c); m = J['views']['front']; s, (ox, oy) = m['scale'], m['offset']; k = c['s'] * MM / s; at = lambda p: np.c_[(c['s'] * p @ u + c['tx'] - ox) / s, (c['s'] * p @ w + c['ty'] - oy) / s]
    q, away = at(face), -k * (face @ f); n = normals(face, T) @ f; i = np.rint(q).astype(int).clip(0, SIZE - 1); Z = np.full((SIZE, SIZE), 1e9); np.minimum.at(Z, (i[:, 1], i[:, 0]), away); bald = gf(W['front']['a'], 3)[::2, ::2] < .02
    ok = (n > .6) & (away < Z[i[:, 1], i[:, 0]] + 1) & bald[i[:, 1], i[:, 0]] & (q[:, 1] < J['chin_row'] - 8) & (q[:, 1] > EYE - 60); e = (W['front']['D'][i[:, 1], i[:, 0]] - away)[ok]; e = e[np.isfinite(e)]; o = np.median(e)
    print(f'Face of the model against the depth map: {np.median(np.abs(e - o)):.1f} mm')
    return lambda P: (((P[:, 0] / MM + MID) * s + ox - c['tx']) / c['s'])[:, None] * u + (((EYE - P[:, 2] / MM) * s + oy - c['ty']) / c['s'])[:, None] * w + ((o - P[:, 1]) / k)[:, None] * f, k


def tuck(P, T, hair, s, smooth):
    """millimetres to draw the ends of short hair in to the neck: hair that lies close to the head goes on doing so where the neck runs in below it. Hair that hangs or is tied up stands off further up too, and stays."""
    e = np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]; e = e[(hair[e[:, 0]] > .5) & (hair[e[:, 1]] <= .5)]; q = P[e[:, 1]] - P[e[:, 0]]; out = np.zeros(len(P)); on = (hair > .5) & (s > 0) & (s < 60)
    low = np.unique(e[q[:, 1] < -.5 * np.hypot(q[:, 0], q[:, 2]), 0]); low = low[on[low] & (P[low, 2] < -20) & (P[low, 1] < 0)]; i = np.flatnonzero(on)
    if len(low) < 20: return out
    d, j = cKDTree(P[i]).query(P[low] + [0, 32, 0], k=40); above = np.median(s[i[j]], 1); close = (1 - ss(18, 25, above)) * (1 - ss(18, 23, np.percentile(above, 90))); i = np.flatnonzero((s > 0) & (s < 60)); d, j = cKDTree(P[low]).query(P[i], k=12); w = 1 / (d + 3) ** 2; k = (close[j] * w).sum(1) / w.sum(1)
    out[i] = (s[i] - 1.5 - .5 * d[:, 0] * ss(.1, .7, hair[i])).clip(0) * k * (1 - ss(30, 45, d[:, 0])); return smooth(out, 6)


def ear_back(base, face, Tf):
    """on the back of an ear? Hair grows behind it, never on it. The ears are found on the untouched head, whose points always lie in the same place."""
    x, y, z = np.abs(base[:, 0]), base[:, 1], base[:, 2]; ear = (x > 75) & (z > -52) & (z < -12) & (y > -22) & (y < 46); n = normals(base, Tf); deep = cKDTree(base[~ear]).query(base)[0]; back = ear & (n[:, 2] < -.2) & (deep > 7); tree = cKDTree(face)
    return lambda p, near=3.: (lambda d, i: back[i] & (d < near))(*tree.query(p))


def settle(P, T, hair, face, Tf, smooth):
    """hair lies on the head: nothing sinks into the skin, and the thin edge of the hair closes up with it"""
    q = np.r_[face, face[Tf].mean(1)]; n = normals(face, Tf); n = np.r_[n, norm(n[Tf].sum(1))]; d, i = cKDTree(q).query(P, k=6); w = 1 / (d + .5) ** 2; w /= w.sum(1)[:, None]; m = norm((n[i] * w[..., None]).sum(1)); off = lambda: (((P[:, None] - q[i]) * n[i]).sum(-1) * w).sum(1); s = off(); P = P - norm(smooth(m, 20)) * tuck(P, T, hair, s, smooth)[:, None]; s = off()
    inside = smooth(hair, 6); want = .35 + 1.9 * ss(.55, .98, inside); push = np.where((s < want) & (s > -14), want - s, 0); pull = np.where((s > want) & (s < 12), (want - s) * (1 - ss(.35, .85, inside)), 0); return P + m * smooth(push + pull, 4)[:, None]


def press(P, T, hair, band, smooth):
    """The band of the circlet lies on the hair and holds it down. Where a lock covers it by more than a finger's breadth, the lock hangs over it."""
    turn = np.arctan2(band[:, 0], band[:, 2] + 15); c = np.stack([band[np.abs(turn - t) < .05].mean(0) for t in np.arange(turn.min(), turn.max(), .03) if (np.abs(turn - t) < .05).any()]); u = c * [1, 0, 1] + [0, 0, 15]; u = norm(u); high = np.full(len(c), np.nan)
    for i in range(len(c)):
        d = P - c[i]; o = d @ u[i]; near = (np.linalg.norm(d - o[:, None] * u[i], axis=1) < 5) & (np.abs(o) < 40) & (hair > .5)
        if near.any(): high[i] = o[near].max()
    on = np.isfinite(high)
    if not on.any(): return P
    high = np.interp(np.arange(len(c)), np.flatnonzero(on), high[on]); k = gf((high < 11).astype(float), 1.5); high = gf(high, 2); d, i = cKDTree(c).query(P); o = ((P - c[i]) * u[i]).sum(1); side = np.sqrt((d ** 2 - o ** 2).clip(0)); by = (high[i] + .6).clip(0) * k[i] * (1 - ss(3, 34, side)) * (o > -12) * (o < 14); P = P - u[i] * smooth(by, 8)[:, None]
    for _ in range(2): d, i = cKDTree(c).query(P); o = ((P - c[i]) * u[i]).sum(1); side = np.sqrt((d ** 2 - o ** 2).clip(0)); over = (o + .5).clip(0) * (k[i] > .5) * (side < 5) * (o < 11); P = P - u[i] * np.maximum(smooth(over, 1), over * (side < 3))[:, None]
    return P


# ---------------------------------------------------------------- single hairs

def stray(b, F):
    """does a strand hang before the bare face, where the front picture shows none?"""
    p, d = seen(b, SIDES[0]); D = np.where(np.isnan(F['D']), 1e3, F['D']); g = np.rint(p).astype(int).clip(0, 2 * SIZE - 1); h = (g // 2).clip(0, SIZE - 1)
    hides = (d < D[h[:, 1], h[:, 0]] - 3) & (F['a'][g[:, 1], g[:, 0]] > .9); bare = (d < D[h[:, 1], h[:, 0]] + 4) & F['skin'][g[:, 1], g[:, 0]] & (F['a'][g[:, 1], g[:, 0]] < .3)
    return hides.mean() > .3 or bare.mean() > .12 or (hides | bare).mean() > .2      # or before hair that the front picture shows plainly


def grain(W):
    """direction of the strands in a picture, as a doubled angle (so that opposite directions agree)"""
    L = gf(W['L'], .8); gy, gx = np.gradient(L); s = gf(gx * gx - gy * gy, 2.5) , gf(2 * gx * gy, 2.5); c, d = -s[0], -s[1]; m = np.hypot(c, d) + 1e-6; return c / m, d / m


def comb(P, T, N, W, Z, tri_hair, count, rng):
    """fine hairs that start on the body and follow the strands of the pictures, rising a little towards the tip"""
    area = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1) * tri_hair; out = []; pick = rng.choice(len(T), count, p=area / area.sum()); S, M = P[T[pick]].mean(1), N[T[pick]].mean(1); face_ = np.stack([facing(M, s) for s in SIDES]); best = np.where(face_.max(0) > .35, face_.argmax(0), -1)
    for k, side in enumerate(SIDES):
        i = np.flatnonzero(best == k)
        if not len(i): continue
        c2, s2 = grain(W[side[0]]); z = np.where(np.isinf(Z[k]), np.nan, Z[k]); a = W[side[0]]['a']; p, _ = seen(S[i], side); n = len(i); long = rng.uniform(18, 60, n); steps = 16; h = (long / steps) * 2 / MM; old = None; path = [p]; turn = rng.normal(0, .10, n)
        for _ in range(steps):
            t = .5 * np.arctan2(look(s2, p), look(c2, p)); g = np.c_[np.cos(t), np.sin(t)]; g = g * np.where((g @ [0, 1] if old is None else (g * old).sum(1)) < 0, -1, 1)[:, None]; g = g if old is None else norm(.55 * g + .45 * old); old = g; co, si = np.cos(turn / 3), np.sin(turn / 3); g = np.c_[g[:, 0] * co - g[:, 1] * si, g[:, 0] * si + g[:, 1] * co]; p = p + g * h[:, None]; path.append(p)
        Q = np.stack(path, 1); d = map_coordinates(z, [np.rint(Q[..., 1]), np.rint(Q[..., 0])], order=0, mode='constant', cval=np.nan); v, flip = side; r, aw = AXES[v]
        for j in range(n):
            on = np.isfinite(d[j]) & (look(a, Q[j]) > .5); m = len(on) if on.all() else int((~on).argmax())
            if m < 6: continue
            dj = gf(d[j, :m], 1.2); q = Q[j, :m]
            if np.abs(np.diff(dj)).max() > 5: continue
            x = ((q[:, 0] - .5) / 2 - MID) * MM; b = np.stack([(x * r[0] + dj * aw[0]) * (-1 if flip else 1), x * r[1] + dj * aw[1], (EYE - (q[:, 1] - .5) / 2) * MM], -1); t = np.linspace(0, 1, m); rise = rng.gamma(1.6, .7) * (t ** 1.6) + .15 + .35 * np.sin(np.pi * t); near = M[i[j]]
            b = b + near * rise[:, None]
            if np.linalg.norm(b[-1] - b[0]) > .85 * np.linalg.norm(np.diff(b, axis=0), axis=1).sum() and not stray(b, W['front']): out.append((b, .08 + .05 * rng.random(), None))
    return out


def trace(w, core):
    """middle lines of the strands outside the core: from the clearest ridges on, hair by hair, along their own direction"""
    I = gf(np.where(core, np.maximum(w['part'], w['a']), w['part']), .7); L = gf(I, .8); gy, gx = np.gradient(L); yy, yx = np.gradient(gy); xy, xx = np.gradient(gx); m, h = (xx + yy) / 2, np.hypot((xx - yy) / 2, xy); ridge = h - m
    co, si = gf((xx - yy) * ridge.clip(0), 1), gf(2 * xy * ridge.clip(0), 1); lim = ~binary_erosion(core, iterations=3) & (I > .16) & (ridge > .015); lim[w['low'] + 90:] = 0; lim[:3] = 0; used, deep, H, n = np.zeros(I.shape, bool), edt(core), ridge, I.shape[0]; out = []
    ys, xs = np.nonzero(lim); o = np.argsort(-H[ys, xs]); val = lambda q, x, y: (lambda i, j, a, b: (q[j, i] * (1 - a) + q[j, i + 1] * a) * (1 - b) + (q[j + 1, i] * (1 - a) + q[j + 1, i + 1] * a) * b)(int(x), int(y), x % 1, y % 1)
    for k in o:
        x0, y0 = float(xs[k]), float(ys[k])
        if used[ys[k], xs[k]]: continue
        halves = []
        for sign in (1, -1):
            x, y, d, gap, p = x0, y0, None, 0, []
            for step in range(420):
                t = .5 * np.arctan2(val(si, x, y), val(co, x, y)); u = np.array([np.cos(t), np.sin(t)])
                if d is None: d = u * sign
                else:
                    c = u @ d; u = u * (1 if c > 0 else -1); weak = val(I, x, y) < .13
                    if not weak and abs(c) > .75: d = norm(d * .6 + u * .4)
                x, y = x + d[0], y + d[1]
                if not (4 < x < n - 5 and 4 < y < n - 5): break
                nx, ny = -d[1], d[0]; a, b, c = val(I, x - nx, y - ny), val(I, x, y), val(I, x + nx, y + ny); q = a + c - 2 * b
                if q < -.02: e = np.clip((a - c) / (2 * q), -.35, .35); x, y = x + nx * e, y + ny * e
                gap = gap + 1 if b < .11 else 0; p.append((x, y))
                if gap > 7 or deep[int(y), int(x)] > 5: break
            halves.append(p[:len(p) - gap] if gap else p)
        q = np.array(halves[1][::-1] + [(x0, y0)] + halves[0]); i, j = np.rint(q).astype(int).T; new = ~used[j, i]; free = ~core[j, i]
        for a in (-1, 0, 1):
            for b in (-1, 0, 1): used[j + a, i + b] = True
        if len(q) > 26 and new.mean() > .55 and free.sum() > 18: out.append(q)
    return out


def brow_marks(v, m):
    """The eyebrows of a view, as points along them on the doubled grid."""
    p = v.get('points') or {}; out = []
    for s in '_l', '_r':
        q = np.array([p[k + s] for k in ('brow_in', 'brow_top', 'brow_out') if k + s in p], float)
        if len(q) > 1: t = np.linspace(0, len(q) - 1, 40); out += list((np.stack([np.interp(t, range(len(q)), q[:, k]) for k in (0, 1)], -1) - m['offset']) * 2 / m['scale'] + .5)
    return out


def loose(W, P, N, hair, rng, brows={}):
    """strands of the front and side picture that run outside the body or over the skin"""
    out = []
    for side in (('front', False), ('left', False)):
        w = W[side[0]]; core = binary_opening(w['a'] > .5, np.ones((3, 3)), iterations=5); r, aw = AXES[side[0]]; edt_core, near_core = edt(~core, return_indices=True); wide = edt(w['part'] > .13); broad, sure = edt(w['part'] > .5), edt(gf(w['a'], 1) > .5); edt_wool = edt(~w['cloth']) if w['cloth'].any() else np.full(w['a'].shape, 1e3)
        for q in trace(w, core):
            e = [edt_core[int(p[1]), int(p[0])] for p in (q[0], q[-1])]
            if min(e) > 14: continue
            if any(np.hypot(*(q - m).T).min() < 9 for m in brows.get(side[0], [])): continue      # a hair of the eyebrow
            if (edt_wool[np.rint(q[:, 1]).astype(int), np.rint(q[:, 0]).astype(int)] < 30).mean() > .3: continue      # a hair of a fur collar
            if q[:, 1].mean() > 2 * EYE - 20 and (look(w['line'], q) < 9).mean() > .4: continue      # the outline of an ear
            if np.percentile(look(broad, q), 80) > 7 or np.median(look(broad, q)) > max(3, 2 * np.median(look(sure, q))): continue      # a lock or a shadow, broad or soft: no single hair
            over = w['skin'][np.rint(q[:, 1]).astype(int), np.rint(q[:, 0]).astype(int)].mean() > .5
            if over and (look(gf(w['part'], .6), q).mean() < .3 or np.percentile(look(edt_core, q), 80) < 9): continue      # a wrinkle, a shadow, or just the edge of the hair
            hangs = q[:, 1].mean() > 2 * EYE - 60 and abs(q[0, 1] - q[-1, 1]) > 16; q = q if (q[0, 1] < q[-1, 1] if hangs else e[0] <= e[1]) else q[::-1]; root = near_core[:, int(q[0][1]), int(q[0][0])][::-1]; away = np.hypot(*(root - q[0]))
            if over and side[0] == 'front' and look(gf(w['part'], .6), q[len(q) // 2:]).mean() < .3: continue      # it runs out on the bare cheek
            if over and away > 8 and (q[0] - root) @ (q[min(12, len(q) - 1)] - q[0]) < 0: continue      # a mark on the skin: it doesn't come from the hair
            if 2 < away < (60 if hangs else 30) and (q[0] - root) @ (q[min(12, len(q) - 1)] - q[0]) > 0: q = np.r_[np.linspace(root, q[0], int(away), endpoint=False), q]
            s = np.stack([gf(q[:, 0], 5, mode='nearest'), gf(q[:, 1], 5, mode='nearest')], -1); s = s[np.unique(np.linspace(0, len(s) - 1, max(5, len(s) // 6)).astype(int))]; x, z = ((s[:, 0] - .5) / 2 - MID) * MM, (EYE - (s[:, 1] - .5) / 2) * MM
            # how far away: where it leaves the hair, then hanging straight
            tree = cKDTree(np.c_[(P * [r[0], r[1], 0]).sum(1), P[:, 2]][hair]); e = []
            for end in (0, -1): d, i = tree.query([x[end], z[end]], k=12); e.append((d.min(), np.median((P[hair][i] * [aw[0], aw[1], 0]).sum(1))))
            dep = np.full(len(s), e[0][1])
            if over: D = w['D']; own = map_coordinates(np.where(np.isnan(D), 1e3, D), [(s[:, 1] - .5) / 2, (s[:, 0] - .5) / 2], order=0); ok = own < 900; dep = gf(np.where(ok, own - 1, np.median(own[ok])), 2, mode='nearest') if ok.any() else dep
            if not over: t = np.linspace(0, 1, len(s)); dep = dep + rng.normal(0, 9) * t ** 1.5 + rng.normal(0, 2.5) * np.sin(np.pi * t * rng.uniform(1, 2.5))      # seen from the other side it is no straight line either
            b = np.stack([x * r[0] + dep * aw[0], x * r[1] + dep * aw[1], z], -1); fat = float(np.median(wide[np.rint(q[:, 1]).astype(int), np.rint(q[:, 0]).astype(int)])) * MM / 2
            step = np.diff(b, axis=0); bow = norm(step)
            if z.mean() > 62 or np.linalg.norm(b[-1] - b[0]) < (.85 if z.mean() > 50 else .5) * np.linalg.norm(step, axis=1).sum() or (bow[1:] * bow[:-1]).sum(1).min() < .7: continue      # knots and kinks
            for c in (b, b * [-1, 1, 1])[:1 if side[0] == 'front' else 2]:
                if side[0] == 'left' and stray(c, W['front']): continue
                out.append((c, np.clip(fat * .5, .05, .055 + .0013 * np.linalg.norm(step, axis=1).sum()), 'loose'))      # a short hair is a fine one
    return out


def tubes(strands, uv_at):
    P, F, U, n = [], [], [], 0
    for b, r, kind in strands:
        t = norm(np.gradient(b, axis=0)); a = norm(np.cross(t, [.3, .2, .93])); c = np.cross(t, a); m = len(b); s = np.linspace(0, 1, m); w = r * (1 - .75 * ss(.45, 1, s)) * (ss(-.05, .12, s) * .6 + .4)
        ring = np.stack([b + (a * np.cos(q) + c * np.sin(q)) * w[:, None] for q in (0, 2.094, 4.189)], 1).reshape(-1, 3); i = (np.arange(m - 1)[:, None] * 3 + np.arange(3)).ravel() + n; j = (np.arange(m - 1)[:, None] * 3 + (np.arange(3) + 1) % 3).ravel() + n
        P.append(ring); F.append(np.c_[i, j, i + 3]); F.append(np.c_[j, j + 3, i + 3]); U.append(np.repeat(uv_at(b, kind), 3, 0)); n += m * 3
    return (np.concatenate(P), np.concatenate(F), np.concatenate(U)) if P else (np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 2)))


# ----------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('project'); ap.add_argument('surface'); ap.add_argument('--strands', type=int, default=2600); ap.add_argument('--voxel', type=float, default=1.6); ap.add_argument('--maps'); ap.add_argument('--noloose', action='store_true'); a = ap.parse_args(); t0 = time.time()
    root = os.path.dirname(os.path.abspath(a.project)); d = json.load(open(a.project, encoding='utf8')); by = {v.get('sheet'): v for v in d['views']}
    if [v for v in VIEWS if v not in by]: views.die('the hair needs all three views (run views.py split first)')
    if [v for v in VIEWS if not by[v].get('nohair')]: views.die('the hair is cut out by comparing the views with and without it: draw the hair-free sheet first (views.py nohair)')
    if not by['front'].get('camera'): views.die('the front view has no camera yet: run "face.mjs fit" first')
    maps = a.maps or os.path.join(root, 'depth_hair')
    if not os.path.exists(os.path.join(maps, 'depth.json')):
        p = os.path.join(root, '.hair.json'); json.dump({'views': [{k: v for k, v in w.items() if k != 'nohair'} for w in d['views']]}, open(p, 'w'))
        try:
            with contextlib.redirect_stdout(io.StringIO()): got = views.measure(p); im, depth, grid, chin, off, over, skin, wide, jaw = got; views.write(p, maps, *got[:6], skin, wide, jaw)
        finally: os.remove(p)
        print(f'Depth maps with the hair: {maps} (look at check.jpg)')
    J = json.load(open(os.path.join(maps, 'depth.json'))); W = cut(root, d, J, maps); P, T = merge(W, J['chin_row'], a.voxel); smooth = spread(T, len(P))
    for _ in range(3): P = smooth(P, 1, .35); P = smooth(P, 1, 1.38)              # takes the steps out without shrinking
    # which side decides is settled by the broad shape (turn), not by every crease
    up = ss(.55, .8, normals(P, T)[:, 2])[:, None]; P = P * (1 - up) + smooth(P, 25, .3) * up; N = normals(P, T); R = [raster(P, T, s) for s in SIDES]; Z = [r[2] for r in R]; turn = norm(smooth(N, 14)); near_, far_, clear, face_ = shares(P, turn, W, Z, smooth); al, sure = blend(P, near_, far_, clear, face_, W)[2], clear.max(1); known = sure > .25; al = np.where(known, al, 0); near = cKDTree(P[known]).query(P)[1]; stand = np.flatnonzero(known)[near]; al = np.where(known, al, al[stand])
    # the far side of a lock that stands off the head: no picture shows it, so it gets what the front or the back picture shows of the same lock, seen through it
    through = np.zeros((2, len(P)), bool); share = np.zeros((2, len(P)))
    for i in (0, 1): p, d_ = seen(P, SIDES[i]); z = map_coordinates(np.where(np.isinf(Z[i]), -1e3, Z[i]), [np.rint(p[:, 1]), np.rint(p[:, 0])], order=0, mode='nearest'); share[i] = look(W[SIDES[i][0]]['a'], p); through[i] = (share[i] > .5) & (d_ - z < 40)
    for i in (1, 0): al = np.where(~known & through[i], share[i], al)
    # a small gap with hair all round it is hair that no picture shows well
    gap = al < .8; e = np.r_[T[:, [0, 1]], T[:, [1, 2]]]; e = e[gap[e].all(1)]; from scipy.sparse.csgraph import connected_components
    lab_ = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(P),) * 2), directed=False)[1]; size = np.bincount(lab_); high = np.bincount(lab_, P[:, 2]) / size; wide = smooth((al > .7).astype(float), 14) > .22; close = (smooth((~wide).astype(float), 14) < .22) & (P[:, 2] > 6); plug = smooth(((gap & (size[lab_] < np.where(high[lab_] > 22, 1200, 500)) & (high[lab_] > 6)) | gap & close).astype(float), 2, .4); plug = ss(.1, .5, plug); al = np.maximum(al, plug)
    # wisps far from the bulk of the hair would lie on the skin as torn scraps; the strands traced below take their place
    bulk = (smooth((al > .7).astype(float), 10) > .6) & (al > .7); near_bulk = 1 - ss(3, 8, cKDTree(P[bulk]).query(P)[0]) if bulk.any() else np.ones(len(P)); al = al * near_bulk
    way, tone, draw = flow(P, N, W, near_, clear, face_, smooth)
    # the part of the body that is hair
    wide = al.copy(); np.maximum.at(wide, T.ravel(), np.repeat(al[T].max(1), 3)); keep = (wide[T] > .03).all(1); n = np.arange(len(P)); e = T[keep]
    g = np.r_[e[:, [0, 1]], e[:, [1, 2]]]; k, lab_ = connected_components(coo_matrix((np.ones(len(g)), (g[:, 0], g[:, 1])), (len(P),) * 2), directed=False); size = np.bincount(lab_, minlength=k); keep &= size[lab_[T[:, 0]]] > .03 * size.max()
    w = W['front']; q = (w['a'] > .97) & (w['rim'] > .9); f = w['fine'].mean(-1); f = (f - gf(f, 3))[q] / w['wide'].mean(-1)[q].clip(.03); depth_ = min(.3, 2.2 * np.median(np.abs(f)))      # how strongly the strands stand out
    # colours: one tile for every side, each pixel mixed from all sides that see it
    side = np.stack([facing(turn, s) * np.where(clear[:, i] > .3, 1, .3) for i, s in enumerate(SIDES)]); side[0] *= 1.35; side[3] -= .3 * ss(.25, .5, side[0]); side = np.stack([smooth(s, 8) for s in side]); own = side[:, stand[T]].mean(2).argmax(0); tR = raster(P, T, TOP); R.append(tR)
    p, d_ = seen(P, TOP); z = map_coordinates(np.where(np.isinf(tR[2]), 1e3, tR[2]), [np.rint(p[:, 1]), np.rint(p[:, 0])], order=0, mode='nearest'); up = smooth(ss(.35, .6, turn[:, 2]) * ss(.02, .3, draw) * (d_ - z < 3), 2); crown = (up[T] > .05).all(1); own[crown] = 4; ghost = np.zeros(len(T), bool)
    for i in (1, 0): q = (~known[T] & through[i][T]).any(1) & through[i][T].all(1) & ~crown; own[q] = i; ghost |= q
    loose_ends = 1 - np.mean([w['clean'] for w in W.values()]); tiles, boxes = [], []; pad = 6; rng = np.random.default_rng(3); every = SIDES + [TOP]
    for i, s in enumerate(every):
        tri, bar, _ = R[i]; hit = tri >= 0; on = lambda x: (x[T[tri[hit]]] * bar[hit][..., None]).sum(1); c, h = np.zeros(tri.shape + (3,)), np.zeros(tri.shape); low, thin, h[hit] = blend(on(P), on(near_), on(far_), on(clear), on(face_), W); h[hit] = np.maximum(h[hit], on(np.c_[plug, plug])[:, 0]) * on(np.c_[near_bulk, near_bulk])[:, 0]
        k = on(np.c_[draw, draw])[:, :1]; M = np.zeros(tri.shape + (6,)); M[hit] = on(way); h[hit] = np.maximum(h[hit], on(np.c_[al, al])[:, 0] * k[:, 0]); todo = hit.copy(); todo[hit] = (k[:, 0] > .02) & (own[tri[hit]] == i); todo = binary_dilation(todo, iterations=3) & hit; new = strands(M, todo, s, rng)[hit][:, None]; low = low * (1 - k) + on(tone) * k; c[hit] = low + thin * (1 - k) + low * new * k * depth_
        h = gf(grey_opening(grey_closing(h, 6), 5), .8) * hit; wide_ = gf(h, 2.6); band = hit & (wide_ > .06) & (wide_ < .94) & (edt(hit) > 9); fringe = strands(M, band, s, rng) if band.any() and s != TOP else None
        if fringe is not None: k_ = gf(band.astype(float), 1.5); lash_ = fringe / max(1e-6, np.std(fringe[band])); h = h * (1 - k_) + ss(.22, .78, wide_ - .04 + .2 * loose_ends * lash_.clip(-2, 2)) * k_ * hit      # the hairline ends in single hairs, not in a cut
        # no pinholes and no torn scraps along the hairline; the strands on top are its fringe
        p, _ = seen(P[np.unique(T[keep & (own == i)])], s) if (keep & (own == i)).any() else (np.array([[500, 500.]]), 0)
        l, t = np.floor(p.min(0)).astype(int) - pad; r, b = np.ceil(p.max(0)).astype(int) + pad; l, t, r, b = max(l, 0), max(t, 0), min(r, 2 * SIZE), min(b, 2 * SIZE); c = paint.fill(c, hit.astype(float)); off, (iy, ix) = edt(~hit, return_indices=True); h = np.where(off < 5, h[iy, ix], 0);      # a little beyond the rim, or the seams would show cracks
        tiles.append(np.dstack([c, h])[t:b, l:r]); boxes.append((l, t))
    H = [q.shape[0] for q in tiles]; w = max(tiles[0].shape[1] + tiles[1].shape[1], tiles[2].shape[1] + tiles[3].shape[1], tiles[4].shape[1]); h0 = max(H[0], H[1]); h1 = h0 + max(H[2], H[3]); atlas = np.zeros((h1 + H[4], w, 4)); put = [(0, 0), (tiles[0].shape[1], 0), (0, h0), (tiles[2].shape[1], h0), (0, h1)]
    for q, (x, y) in zip(tiles, put): atlas[y:y + q.shape[0], x:x + q.shape[1]] = q
    ah, aw = atlas.shape[:2]; uv = np.stack([(seen(P, s)[0] - boxes[i] + put[i] + .5) / [aw, ah] for i, s in enumerate(every)])
    # corners get one place in the atlas for every tile they are used in
    f = T[keep]; o = own[keep]; key = f * 8 + (o + 5 * ghost[keep])[:, None]; k, inv = np.unique(key, return_inverse=True); vi, vs = k // 8, k % 8; UV = uv[np.where(vs > 4, vs - 5, vs), np.where(vs >= 4, vi, stand[vi])]; F = inv.reshape(-1, 3)
    mass = (al[T].min(1) > .9) & keep; fine = comb(P, T, N, W, Z, mass, int(a.strands * (.15 + .85 * loose_ends)), rng); free = [] if a.noloose else loose(W, P, N, al > .6, rng, {v: brow_marks(by[v], J['views'][v]) for v in ('front', 'left')}); full = np.flatnonzero(known & (al > .95)); tree = cKDTree(P[full]); best = side[:, full].argmax(0)
    def where(b, kind):
        if kind:      # a strand off the body catches more light than the shade it comes from
            i = tree.query(b[0], k=min(900, len(full)))[1]; i = np.full(len(b), i[np.argsort(tone[full[i]].sum(1))[int(.92 * len(i))]])
        else: i = tree.query(b)[1]
        k = best[i] if kind else np.full(len(b), np.bincount(best[i], minlength=4).argmax()); return uv[k, full[i]]
    Q, G, V = tubes(fine + free, where); print(f'Hair: {len(F)} triangles, {len(fine)} fine hairs, {len(free)} loose strands ({time.time() - t0:.0f} s)')
    # onto the model
    S = json.load(open(a.surface)); face, base = np.array(S['face']).reshape(-1, 3), np.array(S['base']).reshape(-1, 3); Tf = np.array(S['tri']).reshape(-1, 3); move, k = camera(by['front']['camera'], J, W, face, Tf)
    B = move(P); C = settle(B, T, al, face, Tf, smooth); C = press(C, T, al, np.array(S['circlet']).reshape(-1, 3), smooth) if S.get('circlet') else C; shift = C - B; body = C[vi]; st = move(Q); lies = ear_back(base, face, Tf)
    if len(Q):
        far, i = cKDTree(P).query(Q, k=80); far = 1 / (far + 3) ** 2; go = (shift[i] * far[..., None]).sum(1) / far.sum(1)[:, None]; n = 0
        for b, _, kind in fine + free: m = 3 * len(b); go[n:n + m] = np.repeat(gf(go[n:n + m:3], (len(b) / (2 if kind else 6), 0), mode='nearest'), 3, 0); n += m      # evenly along a strand, or it would kink
        st += go; q = np.r_[face, face[Tf].mean(1)]; nq = normals(face, Tf); nq = np.r_[nq, norm(nq[Tf].sum(1))]; n = 0; line = st.reshape(-1, 3, 3).mean(1); i = cKDTree(q).query(line)[1]; low_ = ((line - q[i]) * nq[i]).sum(1); push = np.where((low_ < .7) & (low_ > -20), .7 - low_, 0)[:, None] * nq[i]
        for b, _, kind in fine + free:      # and never under the skin
            m = len(b)
            if kind:
                p = push[n:n + m]; size = np.linalg.norm(p, axis=1)
                if size.max() > 0: wide = maximum_filter1d(size, 3); way_ = norm(gf(p, (1.5, 0), mode='nearest')); push[n:n + m] = way_ * gf(wide, 1, mode='nearest')[:, None]
            else: push[n:n + m] = 0
            n += m
        st += np.repeat(push, 3, 0); bad = lies(st.reshape(-1, 3, 3).mean(1), 4.); n = np.cumsum([0] + [len(b) for b, _, _ in fine + free]); hit = np.r_[0, np.cumsum(bad)]; row = np.repeat(hit[n[1:]] == hit[n[:-1]], np.diff(n)); G = G[row[G[:, 0] // 3]]
    allP = np.r_[body, st]; allF = np.r_[F, G + len(body)]; allU = np.r_[UV, V]
    # what it hangs on: points of the skin around it, so that it follows the sliders
    pick = np.unique(np.linspace(0, len(face) - 1, 9000).astype(int)); up = face[:, 1] > np.percentile(face[:, 1], 30); pick = pick[up[pick]]; dist, i = cKDTree(face[pick]).query(allP, k=8); w = 1 / (dist + 3) ** 2; w /= w.sum(1)[:, None]; q = np.rint(w * 255).astype('u1'); w = q / q.sum(1)[:, None].astype(float); rest = allP - ((face - base)[pick[i]] * w[..., None]).sum(1)
    im = io.BytesIO(); Image.fromarray((atlas.clip(0, 1) * 255 + .5).astype('u1'), 'RGBA').save(im, 'WEBP', quality=90, method=6, exact=True); lo, hi = rest.min(0), rest.max(0); blob = {'pos': np.rint((rest - lo) / (hi - lo) * 65535).astype('<u2'), 'uv': np.rint(allU.clip(0, 1) * 65535).astype('<u2'), 'tri': allF.astype('<u4'), 'on': pick[i].astype('<u4' if len(face) > 65535 else '<u2'), 'w': q}
    head, data = {}, b''
    for k_, v in blob.items(): v = np.ascontiguousarray(v).ravel(); head[k_] = [len(data), v.dtype.str[1:], v.size]; data += v.tobytes(); data += b'\0' * (-len(data) % 4)
    z = gzip.compress(data, 9, mtime=0); pic = im.getvalue(); mean = (atlas[..., :3][atlas[..., 3] > .95]); mean = np.where(mean > .04045, ((mean + .055) / 1.055) ** 2.4, mean / 12.92).mean(0)
    j = json.dumps({'asset': {'version': '2.0'}, 'extras': {'kind': 'hair', 'lo': lo.tolist(), 'hi': hi.tolist(), 'arrays': head, 'gzip': len(z), 'image': len(pic), 'split': [len(body), int(F.size)], 'skin': len(face), 'tone': mean.round(4).tolist()}}).encode(); j += b' ' * (-len(j) % 4); b = z + pic; b += b'\0' * (-len(b) % 4)
    out = os.path.join(root, 'hair.glb'); open(out, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(b)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(b), b'BIN\0') + b); print(f'Written: {out} ({os.path.getsize(out) // 1024} KB, picture {aw} x {ah})')
    return dict(P=allP, F=allF, U=allU, atlas=atlas, face=face, Tf=Tf, nb=F.shape[0])


if __name__ == '__main__':
    main()
