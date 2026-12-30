"""All the pictures of a figure on a few sheets, one per material: 'solid', 'cut' (holes), 'fade' (see-through) for the realistic ones, 'toon' for the anime ones."""
import numpy as np
from numba import njit
from PIL import Image

PAD = 6
FINE = dict(face_picture=1., eye=1., eye_corner=.35, skin=.75, hair_picture=1., hair_rim=1., lashes=1., eye_shade=1.)      # share of its own pixels a picture keeps when there is room; the rest get half
to_linear = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4); to_srgb = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.clip(c, 1e-9, None) ** (1 / 2.4) - .055)


@njit(cache=True)
def fill(Q, F, A, out, hit, low):
    """Triangles with corners Q (pixels) and values A, blended across, into out; low: keep the smallest value instead of the last"""
    H, W = hit.shape
    for f in range(len(F)):
        a, b, c = F[f]; x0, y0, x1, y1, x2, y2 = Q[a, 0], Q[a, 1], Q[b, 0], Q[b, 1], Q[c, 0], Q[c, 1]; ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(ar) < 1e-12: continue
        for j in range(max(0, int(np.floor(min(y0, y1, y2) - .5))), min(H, int(np.ceil(max(y0, y1, y2))) + 1)):
            for i in range(max(0, int(np.floor(min(x0, x1, x2) - .5))), min(W, int(np.ceil(max(x0, x1, x2))) + 1)):
                px, py = i + .5, j + .5; w1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / ar; w2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / ar; w0 = 1 - w1 - w2
                if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6: continue
                for n in range(out.shape[2]):
                    v = w0 * A[a, n] + w1 * A[b, n] + w2 * A[c, n]
                    if not (low and hit[j, i] and out[j, i, n] <= v): out[j, i, n] = v
                hit[j, i] = 1


@njit(cache=True)
def layers(Q, F, V, first, hit, twice):
    """Marks in twice the pixels that two places of the figure share, as the outside and the inside of a collar do. A left hand may share with the right one"""
    H, W = hit.shape
    for f in range(len(F)):
        a, b, c = F[f]; x0, y0, x1, y1, x2, y2 = Q[a, 0], Q[a, 1], Q[b, 0], Q[b, 1], Q[c, 0], Q[c, 1]; ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(ar) < 1e-12: continue
        for j in range(max(0, int(np.floor(min(y0, y1, y2) - .5))), min(H, int(np.ceil(max(y0, y1, y2))) + 1)):
            for i in range(max(0, int(np.floor(min(x0, x1, x2) - .5))), min(W, int(np.ceil(max(x0, x1, x2))) + 1)):
                px, py = i + .5, j + .5; w1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / ar; w2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / ar
                if w1 < -1e-6 or w2 < -1e-6 or w1 + w2 > 1 + 1e-6: continue
                m = V[a] * (1 - w1 - w2) + V[b] * w1 + V[c] * w2
                if hit[j, i]: d = first[j, i] - m; twice[j, i] |= min(d[0] ** 2, (first[j, i, 0] + m[0]) ** 2) + d[1] ** 2 + d[2] ** 2 > .003 ** 2
                else: first[j, i] = m; hit[j, i] = 1


def pack(sizes, W, H):
    """Places for rectangles (w, h) on a sheet, tallest first along the skyline, or None when they do not fit"""
    sky = [(0, 0, W)]; out = [None] * len(sizes)
    for i in sorted(range(len(sizes)), key=lambda i: (-sizes[i][1], -sizes[i][0])):
        w, h = sizes[i]; best = None
        for k in range(len(sky)):
            x = sky[k][0]; y = 0; m = k; left = w
            if x + w > W: break
            while left > 0: y = max(y, sky[m][1]); left -= sky[m][2]; m += 1
            if y + h <= H and (best is None or (y, x) < best): best = (y, x)
        if best is None: return None
        y, x = best; out[i] = (x, y); new = []
        for a, b, c in sky:
            if a < x: new.append((a, b, min(c, x - a)))
            if a + c > x + w: s = max(a, x + w); new.append((s, b, a + c - s))
        sky = sorted(new + [(x, y + h, w)])
    return out


def crop(im, box, size):
    """box: left, top, right, bottom in pixels, may reach over the edge, where the border goes on"""
    a = np.asarray(im); H, W = a.shape[:2]; l, t, r, b = box; a = a[np.clip(np.arange(t, b), 0, H - 1)][:, np.clip(np.arange(l, r), 0, W - 1)]; return Image.fromarray(a).resize(size, Image.LANCZOS)


def palette(col):
    """Colours of points -> a small picture and the places of the points on it. The picture is flat colour that changes evenly along the two main directions, so colours in between come out right.
    The points lie on its innermost quarter: seen from afar a picture is read from smaller and smaller copies, and those must not mix in what lies beside it on the sheet."""
    c = col[:, :3]; m = c.mean(0); _, _, D = np.linalg.svd(c - m, full_matrices=False) if len(c) > 2 else (0, 0, np.eye(3)); q = (c - m) @ D[:2].T; lo, hi = q.min(0), np.maximum(q.max(0), q.min(0) + 1e-4); n, s = 64, 16
    k = ((np.arange(n) + .5 - (n - s) / 2) / s).clip(0, 1); im = m + (lo + np.stack(np.meshgrid(k, k), -1) * (hi - lo)) @ D[:2]; uv = ((q - lo) / (hi - lo) * s + (n - s) / 2) / n
    return Image.fromarray((to_srgb(im.clip(0, 1)) * 255 + .5).astype('u1')), uv


def sheet(fig, page, parts, most):
    """Move the uv of parts onto one sheet -> dict(base, ...) of pictures; most: largest side in pixels"""
    toon = page == 'toon'; tiles = {}; images = fig['images']
    for p in parts:
        m = p['mat']; uv = p['uv']
        if m['image'] is None:
            col = p['col'] if p['col'] is not None else np.ones((len(uv), 3)); im, uv = palette(col[:, :3] * m['tint'][:3]); p['flat'] = True; key = ('colours', id(p)); src = im
            p['uv'] = uv
        elif m['image'] is not None:
            thin = p['col'] is not None and p['col'].shape[1] == 4 and page == 'fade'; key = (m['image'], id(p) if thin else 0); src = images[m['image']]
            if thin:      # see-through by the point, not by the picture: painted into a copy of the picture
                src = src.convert('RGBA'); a = np.ones((src.height, src.width, 1)); hit = np.zeros(a.shape[:2], 'u1'); fill(uv * [src.width, src.height], p['F'], p['col'][:, 3:].astype(float), a, hit, True); b = np.asarray(src).copy(); b[..., 3] = b[..., 3] * a[..., 0]; src = Image.fromarray(b)
        t = tiles.setdefault(key, dict(im=src, parts=[], lo=np.full(2, 9.), hi=np.full(2, -9.), fine=0.)); t['parts'].append(p); k = np.unique(p['F']); t['lo'] = np.minimum(t['lo'], uv[k].min(0)); t['hi'] = np.maximum(t['hi'], uv[k].max(0)); t['fine'] = max(t['fine'], 1. if toon or key[0] == 'colours' else FINE.get(m['name'], .5))
    T = list(tiles.values())
    for t in T:
        s = np.array(t['im'].size); t['box'] = np.r_[np.floor(t['lo'].clip(-.05) * s), np.ceil(t['hi'].clip(None, 1.05) * s)].astype(int); t['box'][2:] = np.maximum(t['box'][2:], t['box'][:2] + 1); t['want'] = np.maximum(t['box'][2:] - t['box'][:2], 4) * t['fine']
    def sizes(k): return [tuple(int(v) + 2 * PAD for v in np.maximum(np.ceil(t['want'] * (k if min(t['want']) > 80 else 1)), 4)) for t in T]
    best = None
    for W, H in ((256, 256), (512, 256), (512, 512), (1024, 512), (1024, 1024), (2048, 1024), (2048, 2048), (4096, 2048), (4096, 4096)):
        if W > most: break
        a, b = .02, 1.; spots = pack(sizes(1.), W, H)
        if spots: best = (W, H, 1., spots); break
        if W * 2 > most and H == most:
            for _ in range(14):
                k = (a + b) / 2; s = pack(sizes(k), W, H)
                if s: a = k; best = (W, H, k, s)
                else: b = k
    W, H, k, spots = best; mode = 'RGB' if page in ('solid', 'toon') else 'RGBA'; base = Image.new(mode, (W, H)); out = dict(base=base, scale=k)
    if toon: out.update(shade=Image.new('RGB', (W, H)), line=Image.new('RGB', (W // 4, H // 4)))
    for t, (x, y), (w, h) in zip(T, spots, sizes(k)):
        l, u, r, b = t['box']; iw, ih = w - 2 * PAD, h - 2 * PAD; gx, gy = (r - l) / iw, (b - u) / ih; ex, ey = int(np.ceil(PAD * gx)), int(np.ceil(PAD * gy)); box = (l - ex, u - ey, r + ex, b + ey); full = (round(iw + 2 * ex / gx), round(ih + 2 * ey / gy)); off = (round(ex / gx) - PAD, round(ey / gy) - PAD); m = t['parts'][0]['mat']
        def put(on, im, tint=None, div=1):
            q = crop(im, box, full).crop((off[0], off[1], off[0] + w, off[1] + h))
            if tint is not None and abs(np.asarray(tint) - 1).max() > 1e-3: a = np.asarray(q).astype(float) / 255; a[..., :3] = to_srgb(to_linear(a[..., :3]) * tint); q = Image.fromarray((a.clip(0, 1) * 255 + .5).astype('u1'))
            on.paste(q if div == 1 else q.resize((max(1, w // div), max(1, h // div)), Image.BOX), (x // div, y // div))
        tint = m['tint'][:3] if m['image'] is not None else np.ones(3); put(base, t['im'].convert(mode), tint)
        if toon:
            put(out['shade'], t['im'].convert('RGB') if m['flat'] or m['dusk'] is None else images[m['dusk']].convert('RGB'), tint if m['flat'] else m['shade']); c = tuple(int(v * 255 + .5) for v in to_srgb(m['line'])); out['line'].paste(c, (x // 4, y // 4, (x + w + 3) // 4, (y + h + 3) // 4))
        s = np.array(t['im'].size)
        for p in t['parts']: p['uv'] = (((p['uv'] * s - [l, u]) / [gx, gy]) + [x + PAD, y + PAD]) / [W, H]; p['uv'] = p['uv'].clip(0, 1); p['spot'] = np.array([x / W, y / H, (x + w) / W, (y + h) / H])
    if mode == 'RGBA': base = _bleed(base); out['base'] = base
    return out


def _bleed(im, steps=24):
    """Colour under the clear parts, so that no dark rim shows where the picture is made smaller"""
    from scipy.ndimage import distance_transform_edt
    a = np.asarray(im).copy(); solid = a[..., 3] > 16
    if solid.all() or not solid.any(): return im
    d, (i, j) = distance_transform_edt(~solid, return_indices=True); a[..., :3] = a[i, j][..., :3]; return Image.fromarray(a)


def tangents(V, N, uv, F):
    """uv with v up -> tangent and hand of it at each point"""
    e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]; u1, u2 = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]; r = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; s = np.sign(r)[:, None]
    t = (e1 * u2[:, 1:] - e2 * u1[:, 1:]) * s; t /= np.linalg.norm(t, axis=1, keepdims=True).clip(1e-12); b = (e2 * u1[:, :1] - e1 * u2[:, :1]) * s; T = np.zeros_like(V); B = np.zeros_like(V)
    for k in range(3):
        p, q = V[F[:, (k + 1) % 3]] - V[F[:, k]], V[F[:, (k + 2) % 3]] - V[F[:, k]]; a = np.arccos(((p * q).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1)).clip(1e-15)).clip(-1, 1))[:, None]; np.add.at(T, F[:, k], t * a); np.add.at(B, F[:, k], b)
    T -= N * (T * N).sum(1, keepdims=True); T /= np.linalg.norm(T, axis=1, keepdims=True).clip(1e-12); return T, np.where((np.cross(N, T) * B).sum(1) < 0, -1., 1.)


def relief(parts, light, size):
    """The folds that went with the triangles, as a normal map: the old surface seen from the new one. light: the new triangles of each part"""
    from scipy.ndimage import binary_dilation
    W, H = size; px = lambda p: p['uv'] * [W, H]; old = np.zeros((H, W, 3)); new = np.zeros((H, W, 7)); a, b, c, twice = (np.zeros((H, W), 'u1') for _ in range(4)); first = np.zeros((H, W, 3))
    for p, F in zip(parts, light):
        if p.get('flat'): continue      # all its triangles lie on top of each other there
        layers(px(p), p['F'], np.ascontiguousarray(p['V']).astype(float), first, c, twice); fill(px(p), p['F'], np.ascontiguousarray(p['N']), old, a, False); up = p['uv'] * [1, -1] + [0, 1]; T, s = tangents(p['V'], p['N'], up, F); fill(px(p), F, np.c_[p['N'], T, s], new, b, False)
    n = new[..., :3]; n = n / np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-9); t = new[..., 3:6]; o = old / np.linalg.norm(old, axis=-1, keepdims=True).clip(1e-9); c = np.cross(n, t) * np.sign(new[..., 6:]); m = np.stack([(o * t).sum(-1), (o * c).sum(-1), (o * n).sum(-1)], -1)
    bad = (a == 0) | (b == 0) | (binary_dilation(twice > 0, iterations=2)) | (m[..., 2] < .35); m[bad] = [0, 0, 1]; m /= np.linalg.norm(m, axis=-1, keepdims=True); return Image.fromarray(((m * .5 + .5) * 255 + .5).astype('u1'))


def gloss(parts, size, base):
    """Metal in red, smoothness in alpha, as Unity's Standard shader reads them. Green: how far the light of the sky is kept out (our shader only). It is nought but inside the mouth, where dark means deep; without it the wet tongue mirrors the sky and turns blue."""
    W, H = size; o = np.zeros((H, W, 2)); hit = np.zeros((H, W), 'u1'); shut = np.zeros((H, W))
    for p in parts:
        m = p['mat']; v = [m['metal'], 1. - m['rough']]
        if p.get('flat'): l, u, r, b = np.round(p['spot'] * [W, H, W, H]).astype(int); o[u:b, l:r] = v; hit[u:b, l:r] = 1; shut[u:b, l:r] = (1 - (to_linear(np.asarray(base.convert('RGB').resize((W, H), Image.BOX))[u:b, l:r] / 255.).mean(2) - .03) / .3).clip(0, .95) if m.get('inside') else 0; continue
        fill(p['uv'] * [W, H], p['F'], np.tile(v, (len(p['V']), 1)).astype(float), o, hit, False)
    from scipy.ndimage import distance_transform_edt
    if not hit.all(): _, (i, j) = distance_transform_edt(hit == 0, return_indices=True); o = o[i, j]
    a = np.zeros((H, W, 4)); a[..., 0] = o[..., 0]; a[..., 1] = shut; a[..., 3] = o[..., 1]; return Image.fromarray((a * 255 + .5).astype('u1'))
