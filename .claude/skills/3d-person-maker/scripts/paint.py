"""Paint a picture of the skin from the views of a face project: python paint.py face.json [--size 2048]  ->  skin.jpg

The front and side pictures (the hair-free ones if there are any) are thrown onto the fitted face, bent so that eyes, nose and mouth of the
picture land on those of the model, blended, and written on the flat map of the skin that the editor's face.glb carries.
Needs the result of "face.mjs surface face.json" (called by "face.mjs paint").
"""
import argparse, gzip, json, os, struct, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as gf, map_coordinates, binary_opening, binary_erosion, binary_fill_holes, label, distance_transform_edt as edt

EYE, RATIO = 1024, 42 / 112      # the eyeballs' picture is made this many px square and stands for 112 x 42 mm
HERE = os.path.dirname(os.path.abspath(__file__)); RAD = np.pi / 180
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
blur = lambda a, s: np.stack([gf(a[..., k], s) for k in range(a.shape[2])], -1) if a.ndim == 3 else gf(a, s)
half = lambda a: (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4


def twice(a):
    return blur(a.repeat(2, 0).repeat(2, 1), 1)


def editor():
    for d in ('../assets/editor', '../../../../editor'):
        if os.path.exists(p := os.path.join(HERE, d, 'face.glb')): return p
    sys.exit('the editor files are missing')


def mesh():
    b = open(editor(), 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; x = json.loads(b[20:20 + n])['extras']; blob = gzip.decompress(b[28 + n:28 + n + x['gzip']])
    get = lambda k: np.frombuffer(blob, x['arrays'][k][0], x['arrays'][k][2], x['arrays'][k][1]); f = x['segs'][1]; T = get('tri')[f['f'][0]:sum(f['f'])].reshape(-1, 3).astype(int) - f['v'][0]
    return T[(get('cover')[T] > 0).all(1)], get('map').reshape(-1, 2) / 65535


def axes(c):
    a, e, r = -c['yaw'] * RAD, -c['pitch'] * RAD, c['roll'] * RAD; ca, sa, ce, se, cr, sr = np.cos(a), np.sin(a), np.cos(e), np.sin(e), np.cos(r), np.sin(r)
    x, y = np.array([ca, 0, -sa]), np.array([-sa * se, ce, -ca * se]); return cr * x + sr * y, sr * x - cr * y, np.array([sa * ce, se, ca * ce])


def raster(T, uv, N):
    """For every pixel of the map: its triangle and its place in it."""
    tri = np.full((N, N), -1); bar = np.zeros((N, N, 3), 'f4')
    for t, (a, b, c) in enumerate(np.stack([uv[:, 0] * N, (1 - uv[:, 1]) * N], -1)[T]):
        (x0, y0), (x1, y1) = np.floor(np.minimum(np.minimum(a, b), c)).astype(int), np.ceil(np.maximum(np.maximum(a, b), c)).astype(int); D = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(D) < 1e-9: continue
        gx, gy = np.arange(max(x0, 0), min(x1, N))[None] + .5, np.arange(max(y0, 0), min(y1, N))[:, None] + .5; w1 = ((gx - a[0]) * (c[1] - a[1]) - (gy - a[1]) * (c[0] - a[0])) / D; w2 = ((b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0])) / D; w0 = 1 - w1 - w2
        i, j = np.nonzero((w0 > -1e-3) & (w1 > -1e-3) & (w2 > -1e-3)); y, x = i + max(y0, 0), j + max(x0, 0); tri[y, x] = t; bar[y, x] = np.stack([w0[i, j], w1[i, j], w2[i, j]], -1)
    return tri, bar


def bend(src, dst, size, lam=2.):
    """A smooth shift of the picture plane that takes the points src to dst (thin plate), read from a coarse grid."""
    U = lambda r: r * np.log(r + 1e-9) / 2; n = len(src); K = U(((src[:, None] - src[None]) ** 2).sum(-1)) + lam * n * np.eye(n); Q = np.c_[np.ones(n), src]
    w = np.linalg.solve(np.block([[K, Q], [Q.T, np.zeros((3, 3))]]), np.r_[dst - src, np.zeros((3, 2))]); g = np.arange(0, size + 16, 8.); G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    D = (U(((G[:, None] - src[None]) ** 2).sum(-1)) @ w[:-3] + np.c_[np.ones(len(G)), G] @ w[-3:]).reshape(len(g), len(g), 2)
    return lambda p: np.stack([map_coordinates(D[..., k], [p[:, 1] / 8, p[:, 0] / 8], order=1, mode='nearest') for k in (0, 1)], -1)


def skin_of(im, inside):
    """Where the picture shows the head's skin: skin-coloured, in one piece with the middle of the face, holes (eyes, brows) filled."""
    ref = np.median(im[inside[1] - 12:inside[1] + 13, inside[0] - 12:inside[0] + 13].reshape(-1, 3), 0); chroma = lambda c: c / c.sum(-1, keepdims=True).clip(.05)
    m = (abs(chroma(im) - chroma(ref)).sum(-1) < .11) & (im.max(-1) > .3 * ref.max()) & (im[..., 0] - im[..., 2] > .3 * (ref[0] - ref[2])); m = binary_opening(m, iterations=4); l, _ = label(m); k = l[inside[1], inside[0]]
    return binary_erosion(binary_fill_holes(l == (k or np.bincount(l.ravel())[1:].argmax() + 1)), iterations=6)


def fill(c, w):
    """Carry the colours smoothly into the gaps."""
    L = [(c * w[..., None], w)]
    while L[-1][0].shape[0] > 4: L.append(tuple(half(a) for a in L[-1]))
    o = L[-1][0] / L[-1][1][..., None].clip(1e-6)
    for a, b in L[-2::-1]: b = b[..., None]; k = (b * 4).clip(0, 1); o = np.where(b > 1e-6, a / b.clip(1e-6), 0) * k + twice(o) * (1 - k)
    return o


def tan(im, hairy, body, size):
    """The hair-free picture with the tone of the skin that shows in the picture with hair; size: px per mm. A drawn bald head is grey where the hair was shaved."""
    d = gf(np.sqrt(((im - hairy) ** 2).sum(-1)), 1.5); hid = binary_opening(d > .1, iterations=3); n, k = label(hid); hid = np.isin(n, 1 + np.flatnonzero(np.bincount(n.ravel(), minlength=k + 1)[1:] > (25 * size) ** 2)); hid = binary_fill_holes(hid); far = edt(~hid)      # only what the bulk of the hair covers
    if (hid & body).sum() < 500: return im
    lum = im @ [.3, .59, .11]; bare = body & (far > 5 * size) & (lum > .75 * np.median(lum[body & ~hid])); hue = im / lum[..., None].clip(.02); ref = np.median(hue[bare], 0); own = low(hue, body.astype(float) + 1e-4, 4 * size)
    near = low(hue, bare.astype(float) + 1e-4, 9 * size); goal = near + (ref - near) * ss(8 * size, 30 * size, edt(~bare))[..., None]; k = (1 - ss(0, 6 * size, far))[..., None] * body[..., None]; return (im * ((goal / own.clip(.1)) ** k)).clip(0, 1)


def low(c, w, s):
    """Colours blurred over s pixels, counting only the pixels with weight; wide blurs work on a smaller picture."""
    if s > 6: return twice(low(half(c * w[..., None]) / half(w)[..., None].clip(1e-6), half(w), s / 2))
    return blur(c * w[..., None], s) / gf(w, s)[..., None].clip(1e-6)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('project'); ap.add_argument('surface'); ap.add_argument('--size', type=int, default=2048); a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(a.project)); d = json.load(open(a.project, encoding='utf8')); J = json.load(open(a.surface)); P = np.array(J['face']).reshape(-1, 3); N = a.size; T, uv = mesh()
    tri, bar = raster(T, uv, N); ok = tri >= 0; V, B = T[tri[ok]], bar[ok][..., None]; n = np.zeros_like(P); f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    for k in range(3): np.add.at(n, T[:, k], f)
    n /= np.linalg.norm(n, axis=1)[:, None].clip(1e-9); S, D = (P[V] * B).sum(1), (n[V] * B).sum(1); D /= np.linalg.norm(D, axis=1)[:, None].clip(1e-9)
    eyes = []

    def eye(im, at, s, f, shift):
        """The eyeballs' picture (both eyes side by side, as in the editor): what shows between the lids comes from the picture, the rest of the iris goes on in rings and the white in its own colour."""
        Q, uv2, T2 = np.array(J['eye']).reshape(-1, 3), np.array(J['eyeuv']).reshape(-1, 2), np.array(J['eyetri']).reshape(-1, 3); t, b = raster(T2, uv2, EYE); hit = t >= 0; q = (Q[T2[t[hit]]] * b[hit][..., None]).sum(1); p = at(q); g = p + shift(p); c_ = np.stack([map_coordinates(im[..., k], [g[:, 1], g[:, 0]], order=1, mode='nearest') for k in range(3)], -1)
        cell = lambda p: (p / (s * .7)).astype(int).clip(0, 2999); Z = np.full((3000, 3000), -1e9); k = cell(at(S)); np.maximum.at(Z, (k[:, 0], k[:, 1]), S @ f); k = cell(p); free = np.zeros((EYE, EYE), bool); free[hit] = Z[k[:, 0], k[:, 1]] < q @ f + .1
        col = np.zeros((EYE, EYE, 3)); col[hit] = c_; GX, GY = np.zeros((EYE, EYE)), np.zeros((EYE, EYE)); GX[hit], GY[hit] = (g / s).T; v, u = (np.indices((EYE, EYE)) + .5) / EYE; out = np.zeros_like(col)
        for n, (cu, cv) in enumerate(J['iris']):
            half_ = (u < .5) == (cu < .5); see = free & half_; see = binary_fill_holes(binary_opening(see, iterations=2))
            if see.sum() < 400: return None
            fit = np.argmin(np.hypot(*(np.indices((EYE, EYE)) + .5 - np.array([(1 - cv) * EYE, cu * EYE])[:, None, None]) + 1e6 * (GX == 0))); L_ = col.max(-1); low_ = col.min(-1); sat = 1 - low_ / L_.clip(.02)
            st = [abs(np.median(np.diff(GY, axis=0)[hit.reshape(EYE, EYE)[1:] & see[1:]])), abs(np.median(np.diff(GX, axis=1)[hit.reshape(EYE, EYE)[:, 1:] & see[:, 1:]]))]      # mm to a pixel, down and across
            under = (np.arange(EYE)[:, None] - np.where(see.any(0), see.argmax(0), 0)) * st[0]; w = ss(.1, .8, edt(see, sampling=st)) * ss(.5, 1.5, under) * see; w = gf(w, (6, 4)) * w * ss(.25, .9, gf(see.astype(float), (10, 6)))      # away from the lids and the lashes
            on = np.nonzero((w > .4) & (L_ < .97)); on = tuple(a[::max(1, len(on[0]) // 2500)] for a in on); px, py, dark = GX[on], GY[on], low_[on]; x0, y0 = GX.flat[fit], GY.flat[fit]; best = (-1, x0, y0, 6.)      # the iris: the circle with white outside and dark inside
            for step, reach in ((.8, 4.8), (.25, .8)):
                _, bx, by, br = best
                for ax in np.arange(bx - reach, bx + reach + .01, step):
                    for ay in np.arange(by - reach, by + reach + .01, step):
                        q_ = np.hypot(px - ax, py - ay)
                        for rr in np.arange(4.5, 9, .4) if step > .5 else np.arange(br - .4, br + .41, .1):
                            o_, i_ = (q_ > rr + .2) & (q_ < rr + 1.3), (q_ < rr - .1) & (q_ > rr - 1.2)
                            sides = [(o_ & h, i_ & h) for h in (px < ax - .6 * rr, px > ax + .6 * rr)]      # on both sides, so that no corner passes for an iris
                            if min(m_.sum() for h in sides for m_ in h) > 12: best = max(best, (min(dark[a_].mean() - dark[b_].mean() for a_, b_ in sides) - .01 * np.hypot(ax - x0, ay - y0), ax, ay, rr))
            _, bx, by, R = best; r = np.where(GX == 0, 99, np.hypot(GX - bx, GY - by))
            ring = lambda x, k: (lambda b, n: gf(np.bincount(b, (x * k).ravel(), n), 1.2) / gf(np.bincount(b, k.ravel(), n), 1.2).clip(1e-3))((r / .15).astype(int).ravel(), int(r.max() / .15) + 1)
            white = w * ss(R + .8, R + 1.2, r) * (sat < .3) * (L_ > .75 * np.percentile(L_[(w > .5) & (r > R + .5)], 80)) if ((w > .5) & (r > R + .5)).sum() > 50 else w * 0
            w = w * np.maximum(1 - ss(R, R + .6, r), ss(.45, .7, L_ / max(.05, np.percentile(L_[white > .3], 60) if (white > .3).any() else .5))); w = gf(w, 2) * (w > 0); tone = np.array([np.percentile(col[..., k][white > .5], 65) for k in range(3)]) if (white > .5).sum() > 50 else np.array([.78, .74, .72])
            edge = w * ss(R + .6, R + 1, r) * ss(.35, .55, L_ / tone.max()); ball = fill(col, edge) if edge.sum() > 50 else tone + col * 0; near = np.exp(-(edt(edge < .3, sampling=st) / 3.5) ** 2)[..., None]      # the corners keep the colours of the picture's corners; ball = tone + (ball - tone) * near
            spot = binary_opening(see & (r < R * .9) & (low_ > .55), iterations=2); lab_, k_ = label(spot); spot = lab_ == np.bincount(lab_.ravel())[1:].argmax() + 1 if k_ else spot; glint = None      # the light in the eye; the lid must not cut it
            if spot.sum() > 30: glint = (GX[spot].mean(), GY[spot].mean(), max(np.ptp(GX[spot]) / 2, .5), max(np.ptp(GY[spot]) / 2, .5), np.percentile(col[spot], 80, axis=0)); w = w * ss(.3, 1., edt(~spot, sampling=st))
            dim = w * ~((L_ > .7) & (r < R * .85)); iris = np.stack([ring(col[..., k], dim)[(r / .15).astype(int)] for k in range(3)], -1); a = 1 - ss(R - .35, R + .35, r); ball = ball * (1 - a[..., None]) + iris * a[..., None]
            cols = np.flatnonzero(see.any(0)); top = np.interp(np.arange(EYE), cols, gf(see.argmax(0)[cols].astype(float), 12)); lum = ball.max(-1); ball = ball * np.where(r > R, np.maximum(1, .86 * tone.max() / lum.clip(.12)), 1)[..., None]      # lashes and lids darken the corners in the picture; the white itself goes on to the lids
            ball = ball * (.74 + .26 * ss(-1.5, 2.2, (np.arange(EYE)[:, None] - top) * st[0]))[..., None]      # the shade of the upper lid
            new = col * w[..., None] + ball * (1 - w[..., None])
            if glint: x_, y_, a_, b_, c_ = glint; g_ = (1 - ss(.75, 1.2, np.hypot((GX - x_) / a_, (GY - y_) / b_)))[..., None] * (GX != 0)[..., None]; new = new * (1 - g_) + c_ * g_
            out = np.where(half_[..., None], new, out)
        return out
    grid = lambda x: (lambda o: (o.__setitem__(ok, x), o)[1])(np.zeros((N, N) + x.shape[1:], 'f4'))

    def look(v, flip=False):
        c = v['camera']; u, w, f = axes(c); m = np.array([-1, 1, 1]) if flip else 1; s, nn = S * m, D * m; at = lambda p: np.c_[c['s'] * p @ u + c['tx'], c['s'] * p @ w + c['ty']]; p, dep = at(s), s @ f
        im = np.asarray(Image.open(os.path.join(root, v.get('nohair', v['image']))).convert('RGB'), 'f4') / 255; names = [k for k in v['points'] if k in J['marks']]; src, dst = at(np.array([J['marks'][k] for k in names])), np.array([v['points'][k] for k in names], float)
        for k in (J.get('lids', {}) if abs(c['yaw']) < 55 else ()):      # the edges of the lids: straight up or down in the picture
            r = at(np.array(J['lids'][k])); r = r[np.argsort(r[:, 0])]
            for x, y in v['points'].get(k, []): src, dst = np.r_[src, [[x, np.interp(x, r[:, 0], r[:, 1])]]], np.r_[dst, [[x, y]]]
        # the outline of the head stays where it is
        t = np.linspace(0, 2 * np.pi, 16, endpoint=False); e = np.c_[np.cos(t), np.sin(t)]; mid = p.mean(0); pins = mid + (np.percentile((p - mid) @ e.T, 99.9, axis=0) + 22 * c['s'])[:, None] * e; shift = bend(np.r_[src, pins], np.r_[dst, pins], max(im.shape[:2])); g = p + shift(p)
        if not eyes: eyes.append(eye(im, at, c['s'], f, shift))
        q = (p / c['s']).astype(int); q -= q.min(0); Z = np.full(q.max(0) + 1, -1e9); np.maximum.at(Z, (q[:, 0], q[:, 1]), dep); face = nn @ f; seen = dep > Z[q[:, 0], q[:, 1]] - 3 - 1.5 * np.sqrt(1 / np.clip(face ** 2, .06, 1) - 1)
        nose = [i for i, k in enumerate(names) if k.startswith('nose_side')]      # skin is picked up beside the nose; without the mark, where the fitted model has it
        if nose: side = dst[nose[-1]]
        else: q = at(np.array([J['marks']['nose_side_r' if c['yaw'] < 0 else 'nose_side_l']])); side = (q + shift(q))[0]; flip or print(f"Note: {v['image']} has no nose_side mark; the place on the model is taken. Set it if the skin colour of that side is off.")
        body = skin_of(im, np.round(side + [0, 12 * c['s']]).astype(int))
        if v.get('nohair'): im = tan(im, np.asarray(Image.open(os.path.join(root, v['image'])).convert('RGB').resize(im.shape[1::-1]), 'f4') / 255, binary_opening(body, iterations=2), c['s'])
        shot = [map_coordinates(x, [g[:, 1], g[:, 0]], order=1, mode='nearest') for x in (im[..., 0], im[..., 1], im[..., 2], gf(body.astype('f4'), 1.5))]
        return grid(np.stack(shot[:3], -1)), grid(np.clip(face, 0, 1)), ss(.5, .97, gf(grid(seen * ss(.6, 1, shot[3])), 5))
    views = {v.get('sheet'): v for v in d['views'] if v.get('camera')}; front = views.get('front') or next(iter(views.values())); looks = [(look(front), .42, .78)]
    for k in ('left', 'right'):
        if k in views: looks.append((look(views[k]), .12, .5))
    if len(views) == 2: looks.append((look(views.get('left') or views.get('right'), True), .12, .5))
    W, C = [ss(p, q, g) * w for (_, g, w), p, q in looks], [c for (c, _, _), _, _ in looks]; both = [np.minimum(W[0], w) for w in W]
    for i in range(1, len(W)):                 # the side pictures take over the overall colour of the front one
        w = both[i] * (both[i] > .15); c = half(half(half(np.log(low(C[0], w, 30).clip(.02)) - np.log(low(C[i], w, 30).clip(.02))))); g = blur(fill(c, np.clip(half(half(half(blur(w, 12)))) * 8, 0, 1)), 10)
        for _ in range(3): g = twice(g)
        C[i] = C[i] * np.exp(.9 * g)
    W = [W[0] * 3] + [w * (1 - .97 * W[0]) for w in W[1:]]; top = np.maximum.reduce(W); out = 0
    for s0, s1, soft in ((0, 3, 2), (3, 12, 8), (12, 0, 20)):       # detail changes over quickly, overall colour slowly
        num = den = 0
        for w, c in zip(W, C):
            m = (w > 1e-4).astype('f4'); k = blur(((w >= top - 1e-9) & (w > 0)).astype('f4'), soft) * m; band = (low(c, m, s0) if s0 else c) - (low(c, m, s1) if s1 else 0); num = num + band * k[..., None]; den = den + k
        out = out + num / den.clip(1e-6)[..., None]
    have = np.minimum(np.clip(sum(W) * 4, 0, 1), ss(0, 18, edt(sum(W) > .02))); lum = out.max(-1); tip = J['marks']['nose_tip'][1]; upper = grid(ss(tip, tip + 12, S[:, 1])); plain = have * np.maximum(1 - upper, ss(.78, .92, lum / low(lum[..., None], have, 60)[..., 0].clip(.05)))      # the lids' folds take the colour of plain skin, not of lashes and brows
    out = np.clip(out * have[..., None] + fill(out, plain) * (1 - have[..., None]), 0, 1); skin = os.path.join(root, 'skin.jpg')
    if eyes[0] is not None: k, h = N * 5 // 32, N * 5 // 12; out[:h, N - k:] = np.asarray(Image.fromarray((eyes[0].clip(0, 1) * 255).astype('u1')).transpose(Image.ROTATE_90).resize((k, h), Image.LANCZOS)) / 255      # a free corner of the map, standing on end
    else: print('Note: the eyes hardly show in the picture; the painted ones stay')
    Image.fromarray((out * 255 + .5).astype('u1')).save(skin, quality=90); print(f'Skin: {skin} ({os.path.getsize(skin) // 1024} KB, {(have[ok] > .5).mean():.0%} of the skin from the pictures, the rest filled in)')


if __name__ == '__main__':
    main()
