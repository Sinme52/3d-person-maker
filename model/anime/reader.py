"""Read a drawn face: which settings of looks.py give it?

  python reader.py drawing.png face.json [--side side.png] [--check compare.jpg] [--into characters/x.json]

The drawing should show the face from the front (turned by up to about 20 degrees), eyes open, mouth closed. The same instrument (28 points found by a
network, then widths of lines, irises and outlines, and colours) measures the drawing and a picture of the model; the settings change until both read alike,
so what the instrument itself gets wrong cancels out. How each reading follows each setting is in reader.npz (python reader.py --learn makes it again).
"""
import argparse, json, sys, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import lsq_linear
import build, face as fc, landmarks, looks, paint, shot, skeleton as sk, strands
from sim import Body
from shape import Parts, grid, outward

HERE = Path(__file__).parent
# what a front view shows; the rest (how far the nose stands out, its width, lips, ears) stays as it is unless a side view helps
READ = [(p, k) for p, ks in dict(head='width cheek jaw chin length neck', eyes='width height tilt apart up iris lash crease', brows='up tilt thick width arch', nose='up', mouth='width up').items() for k in ks.split()]
LOW, HIGH, PLAIN = (np.array([looks.LIMITS[p][k][i] for p, k in READ], float) for i in range(3)); HIGH[READ.index(('head', 'neck'))] = 1.45; UNIT = (HIGH - LOW) / 2      # the neck once more, and thicker ones: throat()
M, WIDE, TALL, MIDZ = 4., 200, 250, 1400.                        # pixels per mm, mm across and mm high of the picture that is measured, height of its middle
to_px = lambda q: np.stack([(q[..., 0] + WIDE / 2) * M, (MIDZ + TALL / 2 - q[..., 1]) * M], -1)
SIDE_AT = 62.                                                   # mm from the middle of the head to the middle of a side view
JAW_AT = (-.45, -.2, .15, .4, .6, .75, .87, .95)                 # where the outline is read: 0 at the mouth, 1 at the chin


# ---------------------------------------------------------------- the model as a picture
_hair = {}


def locks(style='short'):
    """Hair on the courier's head, once; it is only there so that the head looks like one."""
    if style not in _hair:
        st = strands.grade(json.load(open(HERE / 'styles' / f'{style}.json')), 'light'); th, t = np.meshgrid(np.linspace(-np.pi, np.pi, 181)[:-1], np.linspace(0, fc.T_[-1], 150), indexing='ij'); V = fc.shell(th, t).reshape(-1, 3)
        F = outward(V, grid(180, 150, True), V - np.tile(fc.shell(np.zeros(150), np.linspace(0, fc.T_[-1], 150)) * [0, 0, 1], (180, 1))); keep = dict(sk.BONES)
        L = strands.settle(st, Body.of([(V, F)], 4.)); q = Parts(); strands.cap(q, st); strands.mesh(q, L, st); sk.BONES.clear(); sk.BONES.update(keep)
        im = strands.picture(L, st, dict(paint.HAIR, **st.get('colours', {})), (900, 900)); _hair[style] = q, st, im, L
    return _hair[style]


def model(settings, style='short', brow=('#4b3338', '#6f6884'), hair=None):
    """Head with these settings -> parts, mats, images for shot.picture."""
    q, st, im, L = locks(style) if style else (Parts(), None, None, None)
    with looks.worn(settings):
        P = Parts(); head = fc.build(P); s = paint.skin(); images = dict(skin=s, skin_dusk=paint.dusk(s, paint.SHADOW), eye=paint.eyes(), ink=paint.card(['#0d0a10', *brow, brow[1]]), mouth=paint.card(['#8c3a40', '#e88a86', '#fbf6f4', '#e88a86']))
        if style:
            if hair: im = strands.picture(L, st, dict(paint.HAIR, **hair), (900, 900))
            R = Parts(q); fc.brows_over(R, P, tuple(f"hair_{g['name']}" for g in st['groups'] if g['name'].startswith('fringe'))); P = Parts([*P, *R]); images.update(hair=im, hair_dusk=paint.dusk(im, (hair or {}).get('dark') or st.get('colours', paint.HAIR)['dark'], .1))
    return P, build.MATS, images


def view(m, yaw=0., pitch=0., **k):
    """Picture in which M pixels are a mm, straight or turned."""
    return shot.picture(*m, size=(int(WIDE * M), int(TALL * M)), at=(0, MIDZ), scale=M, yaw=yaw, pitch=pitch, fine=2, **k)


# ---------------------------------------------------------------- the instrument
MIRROR = np.arange(28)
for _a, _b in landmarks.PAIRS: MIRROR[_a], MIRROR[_b] = _b, _a


def find(im):
    """28 points (px, how sure) of the clearest large face of a drawing."""
    im = im.convert('RGB'); best = None
    for pad in (0, .35, .8):                                     # a face that fills the picture is only found with some room round it
        e = int(max(im.size) * pad); q = im if not e else Image.new('RGB', (im.width + 2 * e, im.height + 2 * e), im.getpixel((2, 2)))
        if e: q.paste(im, (e, e))
        for b in landmarks.faces(q, .2)[:4]:
            p = landmarks.points(q, b); score = p[:, 2].clip(0, 1).mean() * max(np.ptp(p[:, :2], axis=0)) ** .25
            if np.median(p[:, 2]) > .6 and (best is None or score > best[0] * 1.03): best = score, p - [e, e, 0]
        if best: return best[1]
    raise ValueError('No face found that looks to the front. Try a larger or plainer picture.')


def _colour(a, q, r=1):
    x, y = np.round(np.asarray(q)).astype(int).T; h, w = a.shape[:2]; return np.median([a[(y + j).clip(0, h - 1), (x + i).clip(0, w - 1)] for i in range(-r, r + 1) for j in range(-r, r + 1)], 0)


far = lambda a, b: np.sqrt((((a - b) * [.9, 1.2, .7]) ** 2).sum(-1)) / 255
luma = lambda a: a @ [.299, .587, .114]


def measure(im, p):
    """im: picture at M px per mm; p: its 28 points in mm (across, height) -> widths in mm (nan where hidden) and colours."""
    a = np.asarray(im.convert('RGB'), float); H, W = a.shape[:2]; at = lambda q: a[np.round(to_px(np.asarray(q))[..., 1]).astype(int).clip(0, H - 1), np.round(to_px(np.asarray(q))[..., 0]).astype(int).clip(0, W - 1)]; out, col = {}, {}
    mx = p[[24, 26], 0].mean(); mz = p[[24, 26], 1].mean(); chin = p[2]; nose = p[23]; eyes = p[11:23, 1].mean(); mid = (p[[13, 17], 0].mean() + mx) / 2
    # skin: the most common colour between the eyes, the cheeks and the mouth
    g = np.stack(np.meshgrid(np.linspace(p[12, 0], p[18, 0], 60), np.linspace(mz + 4, eyes - 14, 40)), -1).reshape(-1, 2); c = at(g); c = c[luma(c) >= np.percentile(luma(c), 30)]; skin = np.median(c, 0); col['skin'] = skin; L = luma(skin)
    # the network's chin moved to the line of the jaw
    for x in (0., -1.5, 1.5):
        z = np.arange(mz - .55 * (mz - chin[1]), chin[1] - 8, -1 / M); d = far(at(np.stack([np.full(len(z), mx + x), z], -1)), skin) > .15; k = np.flatnonzero(d[:-1] & d[1:]); ends = [] if x == 0 else ends; ends.append(z[k[0]] if len(k) else np.nan)
    if np.isfinite(ends).all() and np.ptp(ends) < 1.5 and abs(np.median(ends) - chin[1]) < 8: p[2] = chin = np.array([chin[0], np.median(ends)])
    val = {k: [] for k in ('iris', 'lash', 'crease', 'brow')}; low, cheek, brow, crease = [], [], [], []
    for s, (o, t, i, lo, b, li), B in ((-1, (11, 12, 13, 14, 15, 16), (5, 6, 7)), (1, (19, 18, 17, 22, 21, 20), (10, 9, 8))):
        top, bot = p[t, 1], p[b, 1]; h = top - bot; cx = (p[t, 0] + p[b, 0]) / 2; w = abs(p[o, 0] - p[i, 0]); xs = np.arange(-.62 * w, .62 * w, 1 / M)
        # iris: from the middle outwards until the white of the eye
        rows = []
        for f in np.linspace(.40, .72, 9):
            r = at(np.stack([cx + xs, np.full(len(xs), top - f * h)], -1)); l = luma(r); sat = (r.max(1) - r.min(1)) / np.maximum(r.max(1), 1); white = (l > .74 * max(L, 190)) & (sat < .17) & (far(r, skin) > .05) | (l > 235) & (sat < .1); m = len(xs) // 2; e = []
            for d in (1, -1):
                k = m + d * int(.10 * w * M); run = 0
                while 0 < k < len(xs) - 1 and run < 3: run = run + 1 if white[k] else 0; k += d
                e.append(abs(k - m) / M - 3 / M if run >= 3 else np.nan)
            rows.append(e)
        e = np.nanmedian(rows, 0) if np.isfinite(rows).any() else [np.nan] * 2; val['iris'].append(np.sum(e) if np.isfinite(e).all() else 2 * np.nanmin(e) if np.isfinite(e).any() else np.nan); half = np.nanmean(e) if np.isfinite(e).any() else .2 * w
        # its colour: lower half, beside the middle line
        g = np.stack(np.meshgrid(cx + np.linspace(-.6, .6, 15) * half, top - np.linspace(.60, .80, 9) * h), -1).reshape(-1, 2); r = at(g); q = r[(luma(r) < 225) & (luma(r) > 35)]; low.append(np.median(q, 0) if len(q) > 20 else [np.nan] * 3)
        # lashes: the longest dark run in columns beside the iris; the fold above them
        n, c2 = [], []
        for f in np.r_[np.linspace(.10, .26, 5), np.linspace(.74, .88, 5)]:
            x = p[o, 0] + (p[i, 0] - p[o, 0]) * f; z = np.arange(top + 9, bot, -1 / M); d = luma(at(np.stack([np.full(len(z), x), z], -1))) < .42 * L; run = best = 0
            for v in d: run = run + 1 if v else 0; best = max(best, run)
            n.append(best / M)
        val['lash'].append(np.mean(n))
        for f in np.linspace(.35, .7, 8):
            x = p[o, 0] + (p[i, 0] - p[o, 0]) * f; z = np.arange(top - 2, top + 12, 1 / M); r = at(np.stack([np.full(len(z), x), z], -1)); d = luma(r) < .42 * L; k = int(d.argmax()) if d[:16].any() else 0; k += next((j for j in range(len(d) - k - 3) if not d[k + j:k + j + 2].any()), 0) + 1
            r = r[k:]; dark = (1 - luma(r) / L).clip(0) * (far(r, skin) > .06); c2.append(dark.sum() / M if len(dark) > 8 and dark[-6:].max() < .15 else np.nan)
            if len(dark) > 8 and dark.max() > .15: crease.append(r[dark.argmax()])
        val['crease'].append(np.nanmean(c2) if np.isfinite(c2).sum() > 3 else np.nan)
        # brow: across it at places that no hair covers
        q = p[list(B)]; f = np.linspace(.2, .8, 13); u = q[0] * ((1 - f) * (1 - 2 * f))[:, None] + q[1] * (4 * f * (1 - f))[:, None] + q[2] * (f * (2 * f - 1))[:, None]; n = []
        for x, z0 in u:
            z = np.arange(z0 - 9, z0 + 9, 1 / M); r = at(np.stack([np.full(len(z), x), z], -1)); d = far(r, skin); m = len(z) // 2; core = d[m - 8:m + 9].max()
            if core < .12: continue
            on = d > .4 * core; a1 = a0 = m - 8 + int(on[m - 8:m + 9].argmax()) if not on[m] else m
            while a0 > 0 and on[a0 - 1]: a0 -= 1
            while a1 < len(z) - 1 and on[a1 + 1]: a1 += 1
            g0, g1 = max(a0 - 3, 0), min(a1 + 4, len(z))         # its own run, with clear skin on both sides
            if a0 > 2 and a1 < len(z) - 3 and max(d[g0:a0 + 1].min(), d[a1:g1].min()) < max(.09, .33 * core) and a1 - a0 < 9.5 * M: n.append(((d[g0:g1] / core).clip(0, 1).sum() / M, r[(a0 + a1) // 2]))
        if len(n) > 3:                                           # columns of the commonest colour: the others are locks
            q = np.median([v[1] for v in n], 0); n = [v for v in n if far(v[1], q) < .12]
        val['brow'].append(np.median([v[0] for v in n]) if len(n) > 3 else np.nan); brow += [v[1] for v in n] if len(n) > 3 else []
        cheek.append(_colour(a, to_px(np.array([[cx + s * 1.5, bot - 9.5]])), 6)[0])
    for k, v in val.items(): out[k] = np.nanmean(v) if np.isfinite(v).any() else np.nan
    # outline: from the middle outwards until the colour is no longer skin
    drop = mz - chin[1]; reach = np.arange(0, 95, 1 / M)
    for j, f in enumerate(JAW_AT):
        z = mz - f * drop; e = []
        for s in (-1, 1):
            r = at(np.stack([mid + s * reach, np.full(len(reach), z)], -1)); d = far(r, skin) > .17; k = int(((abs(p[26, 0] - p[24, 0]) / 2 + 3) if abs(f) < .3 else 2.) * M)
            while k < len(d) - 3 and not d[k:k + 2].all(): k += 1
            e.append(k / M)
        out[f'jaw{j}'] = (e[0] + e[1]) / 2 if abs(e[0] - e[1]) < 7 else max(e) if f > .1 else np.nan
    e = []
    for z in (chin[1] - 9, chin[1] - 12, chin[1] - 15):
        shade = _colour(a, to_px(np.array([[mid, z]])), 4)[0]
        n = []
        for s in (-1, 1): r = at(np.stack([mid + s * reach, np.full(len(reach), z)], -1)); d = (far(r, skin) > .2) & (far(r, shade) > .2); k = int(8 * M); n.append(k + np.argmax(d[k:]) if d[k:].any() else 400)
        e.append(sum(n) / 2 / M)
    out['neck'] = min(np.median(e), 52) if np.ptp(e) < 6 and 18 < np.median(e) < 90 else np.nan
    tidy = lambda v: np.nanmedian(np.array(v, float).reshape(-1, 3), 0) if len(v) and np.isfinite(v).any() else None
    col.update(iris=tidy(low), cheek=tidy(cheek), brow=tidy(brow), line=tidy(crease)); return out, col


EXTRA = ['iris', 'lash', 'crease', 'brow', 'neck'] + [f'jaw{j}' for j in range(len(JAW_AT))]


def reading(im, p):
    """Everything as one row: 28 x (across, height) in mm, then the widths."""
    p = p.copy(); out, col = measure(im, p); return np.r_[p.ravel(), [out[k] for k in EXTRA]], col


def look(im):
    """Reading of a picture at M px per mm with the head in its usual place."""
    P = landmarks._look(im, [(*(to_px(np.array([0, 1384.])) - s * M / 2), s * M) for s in (190, 212, 236)]); w = np.maximum(P[:, :, 2:], .01) ** 2; p = (P[:, :, :2] * w).sum(0) / w.sum(0)
    r, col = reading(im, np.stack([p[:, 0] / M - WIDE / 2, MIDZ + TALL / 2 - p[:, 1] / M], -1)); return r, col, P[:, :, 2].mean(0)


# ---------------------------------------------------------------- learning how readings follow settings
def _sample(seed):
    import onnxruntime; r = np.random.default_rng(seed); warnings.simplefilter('ignore')
    while True:
        c = {p: {k: round(float(r.uniform(v[0] + .06 * (v[1] - v[0]), v[1] - .06 * (v[1] - v[0]))), 3) for k, v in q.items()} for p, q in looks.LIMITS.items()}; c['ears']['point'] = c['head']['sinew'] = 0.; c['head']['neck'] = round(float(r.uniform(.95, 1.42)), 3)
        try: looks.settings(c); break
        except ValueError: pass
    c['colours'] = dict(skin=str(r.choice(['#f8e3d8', '#fbe6d6', '#ecc7a8', '#c99a78'])), iris=str(r.choice(['#4f9ba0', '#b07a35', '#7d9a3c', '#6a59b8', '#b03a48', '#5f7390']))); c['rosy'] = float(r.uniform(0, .7)); yaw, pitch = r.uniform(-22, 22), r.uniform(-9, 9)
    y, _, sure = look(view(model(c, str(r.choice(['short', 'bob', 'ponytail', 'long']))), yaw, pitch)); y[:56][np.repeat(sure < .45, 2)] = np.nan; return c, yaw, pitch, y


def learn(n=240, out=HERE / 'reader.npz'):
    with Pool(4) as p: S = [s for s in p.imap_unordered(_sample, range(n), 4) ]
    X = np.array([[(s[0][p][k] - LIMIT) / u for (p, k), LIMIT, u in zip(READ, PLAIN, UNIT)] + [s[1] / 20, s[2] / 10] for s in S]); Y = np.array([s[3] for s in S]); m = X.shape[1]
    A = np.hstack([X, np.ones((len(X), 1)), X[:, -2:] ** 2, X[:, -2:-1] * X[:, -1:]]); J, off, err = np.zeros((Y.shape[1], m)), np.zeros(Y.shape[1]), np.zeros(Y.shape[1])
    for i in range(Y.shape[1]):
        ok = np.isfinite(Y[:, i]); w = np.ones(ok.sum()); a, y = A[ok], Y[ok, i]
        for _ in range(15): b = np.linalg.solve((a * w[:, None]).T @ a + np.diag([.3] * m + [1e-6] + [.3] * 3), (a * w[:, None]).T @ y); e = y - a @ b; s = 1.48 * np.median(abs(e)) + 1e-3; w = 1 / (1 + (e / (2 * s)) ** 2)
        J[i], off[i], err[i] = b[:m], b[m], s
    np.savez_compressed(out, J=J, off=off, err=err, n=len(S)); return S, J, off, err


# ---------------------------------------------------------------- from a drawing to settings
def settled(u):
    """Numbers in the units of the solver -> settings, moved just inside what looks.py takes."""
    v = np.clip(PLAIN + u[:len(READ)] * UNIT, LOW, HIGH); c = {}
    for (p, k), x, q in zip(READ, v, PLAIN): c.setdefault(p, {})[k] = float(round(x, 3 if abs(q) == 1 else 2))
    for _ in range(60):
        try: looks.settings(c); break
        except ValueError:                                       # the eyes would reach round the side
                e, h = c['eyes'], c['head']; h['cheek'] = round(min(h['cheek'] + .004, 1.08), 3); h['width'] = round(min(h['width'] + .002, 1.08), 3); e['apart'] = round(max(e['apart'] - .06, -3), 2); e['width'] = round(max(e['width'] - .003, .8), 3)
    return c


def lay(im, T):
    """The drawing turned, scaled and moved so that the head lies where the model's does. T: mm = T[:, :2] @ px + T[:, 2]"""
    w, h = int(WIDE * M), int(TALL * M); B = np.linalg.inv(T[:, :2]); A = B @ np.array([[1 / M, 0], [0, -1 / M]]); t = B @ (np.array([-WIDE / 2, MIDZ + TALL / 2]) - T[:, 2]); k = max(1, int(np.sqrt(abs(np.linalg.det(A))) * 1.2)); q = im.reduce(k) if k > 1 else im
    return q.transform((w, h), Image.AFFINE, tuple(np.r_[A[0], t[0], A[1], t[1]] / k), Image.BICUBIC, fillcolor=im.getpixel((2, 2)))


def _similar(q):
    """Rows of the linear map from (a, b, x, y) to the moved points; heights run against the picture's rows."""
    x, y = q.T; o, n = np.ones(len(q)), np.zeros(len(q)); return np.stack([np.stack([x, y, o, n], -1), np.stack([y, -x, n, o], -1)], 1).reshape(-1, 4)


def _solve(J, D, G, w, u0, prior):
    """u (within limits) and g so that J (u - u0) - G g = D, with outliers held back."""
    n = J.shape[1]; k = np.ones(len(D)); lo = np.r_[(LOW - PLAIN) / UNIT, -1.3, -1.5]; hi = np.r_[(HIGH - PLAIN) / UNIT, 1.3, 1.5]
    A = np.hstack([J, -G]); y = D + J @ u0; P = np.hstack([np.diag(prior), np.zeros((n, G.shape[1]))]); free = np.full(G.shape[1], np.inf)
    for _ in range(12):
        s = (w * k)[:, None]; x = lsq_linear(np.vstack([A * s, P]), np.r_[y * s[:, 0], np.zeros(n)], (np.r_[lo - 1e-6, -free], np.r_[hi + 1e-6, free])).x; e = (y - A @ x) * w; k = np.sqrt(1 / (1 + (e / 2.2) ** 2))
    s = (w * k)[:, None]; wish = np.linalg.lstsq(np.vstack([A * s, P]), np.r_[y * s[:, 0], np.zeros(n)], rcond=None)[0][:n]; return x[:n], x[n:], wish, e


def read(im, rounds=6, say=lambda *a: None):
    """-> settings for characters/*.json, and a report with what could not be read"""
    im = im.convert('RGB'); D = np.load(HERE / 'reader.npz'); J, off, err = D['J'], D['off'], D['err']; p = find(im); n = J.shape[1]; w0 = 1 / np.hypot(err, np.r_[np.full(56, .9), [.7, .5, .3, .4, 2.5], np.full(len(JAW_AT), 1.2)]); w0[[0, 1, 8, 9]] *= .5
    prior = np.r_[[dict(width=1.3, cheek=1.6, jaw=.9, crease=2.).get(k, .7) if q in ('head', 'eyes') and not (q == 'eyes' and k == 'width') else .7 for q, k in READ], 1.5, 8]; mirror = p[:, :2] * [1, -1]
    # first from the 28 points alone: their place in mm follows the settings, their place in the drawing follows size, tilt and position
    G = _similar(mirror); w = w0[:56] * np.repeat(p[:, 2].clip(0, 1), 2) ** 2; u, g, wish, e = _solve(J[:56], -off[:56], G, w, np.zeros(n), prior)
    T = np.array([[g[0], -g[1], g[2]], [-g[1], -g[0], g[3]]])
    rgb = lambda c: np.array([int(c[k:k + 2], 16) for k in (1, 3, 5)], float); hexa = lambda v: '#' + ''.join(f'{int(round(x)):02x}' for x in np.clip(v, 0, 255)); colours = dict(skin='#f8e3d8', iris='#4f9ba0'); rosy = .42; best = None
    prior0, step, u1, T1 = prior, 1., u, T
    for i in range(rounds):
        flat = lay(im, T); y, col, sure = look(flat); c = settled(u); full = dict(c, colours=colours, rosy=round(float(rosy), 2)); m, mine, _ = look(view(model(full), u[-2] * 20, u[-1] * 10)); d = y - m
        w = w0.copy(); w[:56] *= np.repeat(sure.clip(0, 1), 2) ** 2; ok = np.isfinite(d); hair = 56 + len(EXTRA) - len(JAW_AT); w[hair:hair + 3] *= np.where(d[hair:hair + 3] < -2, .15, 1); w = np.where(ok, w, 0); d = np.where(ok, d, 0)
        fit = float(np.sqrt((np.minimum((d * w)[ok], 4) ** 2).mean())); say(f'round {i}: {fit:.2f}  points {np.median(np.hypot(*d[:56].reshape(-1, 2).T)):.2f} mm')
        if best is None or fit < best['fit']:
            best = dict(fit=fit, points=float(np.median(np.hypot(*d[:56].reshape(-1, 2).T))), mid=float(p[:, 0].mean()), face=full, turn=(float(u[-2] * 20), float(u[-1] * 10)), T=T, flat=flat, reading=y, model=m, colours=col, wish=wish); u1, T1, y1, d1, w1, ok1 = u, T, y, d, w, ok
        else: step *= .5                                         # too far: again from the best, half as much
        colours = dict(skin=hexa(col['skin']), iris=hexa(col['iris'] + np.clip(rgb(colours['iris']) - mine['iris'], -70, 70)) if col['iris'] is not None and mine['iris'] is not None else colours['iris'])
        tint = lambda c: float(far(c['cheek'], c['skin'])) if c['cheek'] is not None else 0; rosy = np.clip(rosy * np.clip(tint(col) / max(tint(mine), .01), .3, 3) if tint(col) > .015 else 0, 0, .7)
        if i == rounds - 1: break
        prior = prior0.copy()                                    # what cannot be seen stays as it is on the courier
        for k, q in dict(iris=('eyes', 'iris'), brow=('brows', 'thick'), neck=('head', 'neck'), crease=('eyes', 'crease')).items():
            if not ok1[56 + EXTRA.index(k)]: prior[READ.index(q)] = 6
        q = y1[:56].reshape(-1, 2); mid = np.array([0, MIDZ]); g_ = np.zeros((len(y1), 4)); g_[:56] = _similar(np.where(np.isfinite(q), q, 0) - mid); g_[56:, 0] = np.where(ok1[56:], y1[56:], 0)
        new, g, wish, _ = _solve(J, d1, g_, w1, u1, prior); u = u1 + (new - u1) * step; g = g * step; S = np.array([[1 + g[0], g[1]], [-g[1], 1 + g[0]]]); T = np.hstack([S @ T1[:, :2], (S @ (T1[:, 2] - mid) + mid + g[2:])[:, None]])
    wide = throat(best['flat'], best['reading'], best['colours']['skin'], im.getpixel((2, 2)))
    if wide: best['face']['head']['neck'] = round(float(np.clip(wide / 33.5, *looks.LIMITS['head']['neck'][:2])), 2); best['reading'][56 + EXTRA.index('neck')] = wide; say(f'neck: {wide:.0f} mm to each side')
    return best


def sides(flat, y, skin, ground):
    """Where the skin ends to both sides at the height of the chin, looked for from outside inwards so that muscles drawn on the neck do not matter: [(left, right), ...] in mm, from below the chin upwards. ground: colour of the background, which may show between the neck and hair that hangs beside it."""
    a = np.asarray(flat.convert('RGB'), float); at = lambda q: a[np.round(to_px(q)[..., 1]).astype(int).clip(0, a.shape[0] - 1), np.round(to_px(q)[..., 0]).astype(int).clip(0, a.shape[1] - 1)]; P = y[:56].reshape(-1, 2); mid, chin = np.nanmean(P[:, 0]), np.nanmin(P[:, 1]); x = np.arange(0, 97, 1 / M); n = int(2.5 * M); shade = _colour(a, to_px(np.array([[mid, chin - 6]])), 4)[0]; own = lambda c: np.minimum(far(c, skin), far(c, shade)); W = []
    for z in chin + np.arange(-2, 12, 1.):
        e = []
        for s in (-1, 1):
            r = at(np.stack([mid + s * x, 0 * x + z], -1)); out = np.median(r[-8 * int(M):], 0); on = (own(r) < .2) & (own(r) < far(r, out)) & (own(r) < far(r, np.array(ground, float))); run = np.convolve(on, np.ones(n), 'valid') >= n - 1; e.append(x[len(run) - 1 - run[::-1].argmax() + n - 1] if run.any() and own(out) > .05 else np.nan)
        W.append(e)
    return np.array(W)


def throat(flat, y, skin, ground):
    """Half the width of the neck, or None where its sides do not run straight down beside the chin."""
    w = sides(flat, y, skin, ground).mean(1); w = w[np.isfinite(w)]; return float(np.median(w)) if len(w) > 7 and np.ptp(np.percentile(w, [20, 80])) < 4 and 27 < np.median(w) < 92 else None


# ---------------------------------------------------------------- the side view: how far nose and lips stand out
def _profile(im, z0, z1, skin, other):
    """Front edge of the skin of a head that looks to the left: mm from the left border for heights z1 .. z0 of a picture at M px per mm. other: colours that are not skin (background, hair)."""
    a = np.asarray(im.convert('RGB'), float); z = np.arange(z1, z0, -.5); rows = np.round(to_px(np.stack([0 * z, z], -1))[:, 1]).astype(int).clip(0, a.shape[0] - 1); q = a[rows]
    d = far(q, skin); on = (d < .32) & (d < np.min([far(q, c) for c in other], 0)); n = int(2 * M); run = np.cumsum(np.pad(on, ((0, 0), (1, 0))), 1); run = run[:, n:] - run[:, :-n] >= n - 1      # two mm of skin in a row
    x = np.where(run.any(1), run.argmax(1) / M, np.nan); ok = np.isfinite(x)
    if ok.sum() > 9: near = np.array([np.nanmedian(x[max(0, i - 6):i + 7]) for i in range(len(x))]); x[np.abs(x - near) > 7] = np.nan      # a lock in front of the skin
    return z, x


def _bumps(z, x, nose, mouth, chin):
    """Nose: how far its tip lies before the line from the lips to the hollow under the brows, and its height; lips: before the line from the nose's foot to the chin."""
    ok = np.isfinite(x); f = lambda q: np.interp(q, z[ok][::-1], x[ok][::-1]); s = np.arange(nose - 9, nose + 12, .5); foot = np.arange(mouth - 2, nose - 2, .5); tip = s[f(s).argmin()]; base = f(foot).max(); top = f(np.arange(nose + 14, nose + 30, .5)).max(); lips = np.arange(mouth - 9, mouth + 7, .5)
    return (base + top) / 2 - f(tip), tip, np.interp(lips, [mouth - 14, mouth + 11], [f(mouth - 14), f(mouth + 11)]).mean() - f(lips).mean()


def side_view(face, brow=('#4b3338', '#6f6884')):
    """The model looking to the left, its nose near the left border."""
    return shot.picture(*model(face, None, brow), size=(int(WIDE * M), int(TALL * M)), at=(-SIDE_AT, MIDZ), scale=M, yaw=90., fine=2)


def read_side(im, b, say=lambda *a: None):
    """Settings nose out and mouth lips from a side view drawn next to the front view: same scale, eyes at the same height (three-view sheets are).
    -> (face, the side view laid over the model, the model) or None"""
    im = im.convert('RGB'); face = json.loads(json.dumps(b['face'])); T = b['T']; k = np.sqrt(abs(np.linalg.det(T[:, :2]))); drop = T[1, 2] + T[1, 0] * b['mid']; P = b['reading'][:56].reshape(-1, 2); nose, mouth, chin = P[23, 1], P[[24, 26], 1].mean(), P[2, 1]
    skin = b['colours']['skin']; hair = hair_colours(b); rgb = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float); other = [np.array(im.getpixel((5, 5)), float)] + ([c for c in map(rgb, (hair['lit'], hair['dark'])) if far(c, skin) > .1] if hair else []); best = None
    for flip in (False, True):                                   # it looks to where the nose is
        q = im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im
        for left in np.arange(0, im.width * k - 40, WIDE * .45):
            f = lay(q, np.array([[k, 0, -left - WIDE / 2], [0, -k, drop]])); z, x = _profile(f, chin - 14, nose + 32, skin, other); face_ = (z < nose + 12) & (z > chin + 3)
            if np.isfinite(x[face_]).mean() < .8 or np.nanmin(x[face_]) < 3: continue
            left += np.nanmin(x[face_]) - 30; f = lay(q, np.array([[k, 0, -left - WIDE / 2], [0, -k, drop]])); z, x = _profile(f, chin - 14, nose + 32, skin, other)
            if np.isfinite(x).mean() < .6: continue
            v = _bumps(z, x, nose, mouth, chin); a = np.asarray(f, float); rows = to_px(np.stack([0 * z, z], -1))[:, 1].astype(int); e = np.isfinite(x) & (z < nose + 12) & (z > chin); front = far(a[rows[e], (x[e] * M).astype(int).clip(12) - 12], other[0]) < .09      # in front of a profile there is nothing
            say(f'side view {"mirrored" if flip else "as drawn"}: open in front {front.mean():.2f}, nose {v[0]:.1f} mm')
            if 2 < v[0] < 45 and front.mean() > .45 and (best is None or front.mean() > best[2]): best = v, f, front.mean()
            break
    if best is None: say('the side view shows no profile'); return None
    (out, tip, lips), flat, _ = best; L = looks.LIMITS; face.setdefault('nose', {}).setdefault('out', 1.); face['mouth'].setdefault('lips', 1.); own = rgb(face['colours']['skin']); tried = []
    def mine(): m = side_view(face); return m, _bumps(*_profile(m, chin - 14, nose + 32, own, [np.array([215., 215, 215])]), nose, mouth, chin)
    for i in range(3):
        m, (o, t, l) = mine(); say(f'side {i}: nose {o:.1f} of {out:.1f} mm, lips {l:.2f} of {lips:.2f} mm'); N, U = face['nose']['out'], face['mouth']['lips']; tried.append((N, o, U, l))
        slope = lambda a, b_, c, d, plain: (d - b_) / (c - a) if abs(c - a) > .05 and abs(d - b_) > .05 else plain
        a = tried[0]; gn, gl = (slope(a[0], a[1], N, o, 8.), slope(a[2], a[3], U, l, 1.6)) if i else (8., 1.6)
        if i < 2: face['nose']['out'] = round(float(np.clip(N + (out - o) / gn, *L['nose']['out'][:2])), 3); face['mouth']['lips'] = round(float(np.clip(U + (lips - l) / gl, *L['mouth']['lips'][:2])), 3)
    return face, flat, m


# ---------------------------------------------------------------- command
def hair_colours(b):
    """The four tones of strands.picture from the hair above the face, or None for a bald or hidden head."""
    a = np.asarray(b['flat'], float); P = b['reading'][:56].reshape(-1, 2); top = np.nanmax(P[5:11, 1]); g = np.stack(np.meshgrid(np.linspace(-62, 62, 90), np.linspace(top + 40, top + 80, 50)), -1).reshape(-1, 2); q = to_px(g).round().astype(int); c = a[q[:, 1].clip(0, a.shape[0] - 1), q[:, 0].clip(0, a.shape[1] - 1)]
    c = c[(far(c, b['colours']['skin']) > .13) & (far(c, a[3, 3]) > .05)]
    if len(c) < 700: return None
    l = luma(c); lit = np.median(c[(l >= np.percentile(l, 40)) & (l <= np.percentile(l, 85))], 0); hexa = lambda v: '#' + ''.join(f'{int(round(x)):02x}' for x in np.clip(v, 0, 255)); return dict(lit=hexa(lit), dark=hexa(lit * [.70, .68, .74]), glint=hexa(lit + (255 - lit) * .38), line=hexa(lit * .30))


def doubts(b):
    """What the reading could not settle: [(setting or part, why)]"""
    out = []; y = b['reading']; bare = dict(zip(EXTRA, np.isfinite(y[56:]))); P = y[:56].reshape(-1, 2)
    for i, (p, k) in enumerate(READ):
        v = PLAIN[i] + b['wish'][i] * UNIT[i]
        if v < LOW[i] - .12 * UNIT[i] or v > HIGH[i] + .12 * UNIT[i]: out.append((f'{p}.{k}', f'the drawing asks for {v:.2f}, the model goes from {LOW[i]:g} to {HIGH[i]:g}'))
    for k, s in dict(iris='eyes.iris', brow='brows.thick', neck='head.neck').items():
        if not bare[k]: out.append((s, 'hidden or unclear in the drawing: a guess'))
    if not bare['iris'] and b['face']['eyes']['height'] < .5: out.append(('eyes', 'they look closed in the drawing: use one with open eyes'))
    if P[25, 1] - P[27, 1] > 5: out.append(('mouth', 'open or with full lips in the drawing; the model has a closed mouth drawn as one line'))
    if abs(b['turn'][0]) > 18: out.append(('head', f"the head is turned by {abs(b['turn'][0]):.0f} degrees: less certain"))
    if b['fit'] > 1.6: out.append(('all', 'the drawing and the model differ more than usual: compare them by eye'))
    return out


def check(b, face, brow, hair, side=None):
    """Drawing, model and both on top of each other; with a side view a second row."""
    m = model(face, 'short', brow, hair); a = b['flat']; k = view(m, *b['turn']); rows = [(a, k)]
    if side:                                                     # nose tips on top of each other
        f, q = side[1:]; skin = b['colours']['skin']; z = np.array(b['reading'][:56]).reshape(-1, 2); own = np.array([int(face['colours']['skin'][i:i + 2], 16) for i in (1, 3, 5)], float); x = np.nanmin(_profile(q, z[23, 1] - 6, z[23, 1] + 9, own, [np.array([215., 215, 215])])[1])
        q = q.transform(q.size, Image.AFFINE, (1, 0, (x - 30) * M, 0, 1, 0), fillcolor=(215, 215, 215)); rows.append((f, q))
    w = Image.new('RGB', (3 * a.width, len(rows) * a.height)); [w.paste(i, (n * a.width, r * a.height)) for r, (p, q) in enumerate(rows) for n, i in enumerate((p, q, Image.blend(p, q, .5)))]; return w


def main():
    g = argparse.ArgumentParser(description='Read the face of a drawing into settings for looks.py'); g.add_argument('drawing', nargs='?'); g.add_argument('out', nargs='?'); g.add_argument('--side'); g.add_argument('--check'); g.add_argument('--into'); g.add_argument('--learn', action='store_true'); g.add_argument('--box', help='left,top,width,height of the front view in a larger picture'); g.add_argument('--side-box'); o = g.parse_args(); warnings.simplefilter('ignore')
    if o.learn: print(len(learn()[0]), 'faces'); return
    cut = lambda im, b: im if not b else (lambda v: im.crop((v[0], v[1], v[0] + v[2], v[1] + v[3])))([int(x) for x in b.split(',')])
    im = cut(Image.open(o.drawing).convert('RGB'), o.box); side = None
    try: b = read(im, say=lambda t: print(t, file=sys.stderr)); face = b['face']
    except ValueError as e: raise SystemExit(str(e))
    if o.side or o.side_box: side = read_side(cut(Image.open(o.side or o.drawing).convert('RGB'), o.side_box), b, say=lambda t: print(t, file=sys.stderr)); face = side[0] if side else face
    hexa = lambda v: '#' + ''.join(f'{int(round(x)):02x}' for x in v); c = b['colours']; hair = hair_colours(b); brow = [hexa(c['line']) if c['line'] is not None and luma(c['line']) < 130 else '#4b3338', hexa(c['brow']) if c['brow'] is not None else (hair or {}).get('dark', '#6f6884')]; r = dict(face=face, brow=brow, **(dict(hair_colours=hair) if hair else {}))
    if o.out: Path(o.out).write_text(json.dumps(r, indent=1, ensure_ascii=False) + '\n')
    if o.into: p = Path(o.into); p.write_text(json.dumps({**json.loads(p.read_text()), **r}, indent=1, ensure_ascii=False) + '\n')
    if o.check: check(b, face, brow, hair, side).save(o.check, quality=90)
    print(json.dumps(dict(r, apart_mm=round(b['points'], 2), turned=[round(v, 1) for v in b['turn']], doubts=doubts(b)), ensure_ascii=False))


if __name__ == '__main__':
    main()
