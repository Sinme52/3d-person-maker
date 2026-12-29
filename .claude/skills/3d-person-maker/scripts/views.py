#!/usr/bin/env python3
"""Three views of a head -> depth maps in millimetres.

    python views.py split SHEET.png --project face.json [--boxes "l,t,w,h l,t,w,h l,t,w,h"] [--flip-side]
    python views.py sheet face.json [--out sheet.png]
    python views.py nohair BALD.png --project face.json
    python views.py depth face.json [--out depth]

split  cuts a model sheet (front | side | back) into views/front.png, left.png and back.png and lists them in the project.
sheet  puts the three views side by side again, to hand them to an image generator.
nohair takes the same sheet drawn without hair, lays its faces over the faces of the first sheet (needs the marked points), says how
       far the features moved, and has "depth" use it: hair in front of the face hides the shape and leads the network astray.
depth  needs the marked points of the front and the side view. Writes depth/{front,left,back}.png (16 bit), depth/depth.json,
       depth/head.ply (coloured points of all views) and depth/check.jpg (look at this one).

How it works: a network trained on people (Microsoft DAViD, MIT licence) gives the direction of the surface at every pixel. Adding
those slopes up gives the relief; the outline of the neighbouring view and the points marked in both views fix it in millimetres.

Needs: pip install numpy scipy pillow onnxruntime. The network (1.4 GB) is fetched once into ~/.cache/3d-person-maker.
"""
import argparse, hashlib, json, os, sys, urllib.request
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_closing, binary_erosion, binary_fill_holes, binary_opening, gaussian_filter, label
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

URL = 'https://facesyntheticspubwedata.z6.web.core.windows.net/iccv-2025/models/multi-task-model-vitl16_384.onnx'
SHA = 'cf993e33ac7d6acac642c59b1512bdf97cd576975e93fe5c9697f3425023b6c1'
SIZE, SPAN = 512, 340.                       # working grid: pixels and millimetres along one side
MM, MID = SPAN / SIZE, (SIZE - 1) / 2
VIEWS = ('front', 'left', 'back')
YAW = {'front': 0, 'left': -90, 'back': 180}
# world: x = the character's left, y = backwards. For every view: what picture-right is, and what "away from the viewer" is
AXES = {'front': ((1, 0), (0, 1)), 'left': ((0, 1), (-1, 0)), 'back': ((-1, 0), (0, -1))}
# the network draws steep surfaces too flat; measured on nine renders of three heads whose shape is known (degrees)
TILT = ([0, 11, 21, 34, 46.5, 56.5, 70, 90], [0, 10, 23.5, 38, 52, 67, 80, 90])
GUIDE_MM = 340 / 1024                        # scale of a sheet drawn over guide.png
EYES_TO_MOUTH = 59.7                         # mm on the untouched face; sets the scale of any other sheet


def die(m): sys.exit('Error: ' + m)


# ---------------------------------------------------------------- the network

def weights():
    n = URL.rsplit('/', 1)[1]; f, old = (os.path.join(os.path.expanduser('~/.cache'), d, n) for d in ('3d-person-maker', 'face-maker'))      # the skill was called face-maker before
    for q in (f, old):
        if os.path.exists(q): return q
    os.makedirs(os.path.dirname(f), exist_ok=True); part = f'{f}.{os.getpid()}.part'; h = hashlib.sha256()
    print('Fetching the depth network once (1.4 GB) ...', flush=True)
    try:
        with urllib.request.urlopen(URL, timeout=60) as r, open(part, 'wb') as o:
            while b := r.read(1 << 22): o.write(b); h.update(b)
        if h.hexdigest() != SHA: raise OSError('the file differs from the one this tool was tested with')
        os.replace(part, f)
    except OSError as e:
        die(f'could not fetch the depth network: {e}\n  {URL}')
    finally:
        if os.path.exists(part): os.remove(part)
    return f


def predict(images):
    """for every picture: depth (any unit, far = large), normals (x right, y up, z to the viewer), foreground 0..1"""
    try: import onnxruntime
    except ImportError: die('pip install numpy scipy pillow onnxruntime')
    net = onnxruntime.InferenceSession(weights(), providers=['CPUExecutionProvider']); out = {}
    for v, im in images.items():
        x = np.asarray(im.convert('RGB').resize((512, 512), Image.LANCZOS), np.float32)[..., ::-1] / 255
        d, n, f = net.run(None, {'input': x.transpose(2, 0, 1)[None].copy()})
        n = n[0] / np.linalg.norm(n[0], axis=0); t = np.radians(np.interp(np.degrees(np.arccos(np.clip(n[2], -1, 1))), *TILT)); s = np.hypot(n[0], n[1]) + 1e-6
        out[v] = d[0], np.stack([n[0] / s * np.sin(t), n[1] / s * np.sin(t), np.cos(t)]), f[0, 0]
    return out


# ---------------------------------------------------------------- the solver

def edges(mask):
    a = mask.any(1); return np.where(a, mask.argmax(1), np.nan), np.where(a, mask.shape[1] - 1 - mask[:, ::-1].argmax(1), np.nan)


def slopes(n):
    z = np.maximum(n[2], .12); return n[0] / z * MM, -n[1] / z * MM


def tears(im):
    """how firmly neighbouring pixels hang together: loose where the colour jumps (hair over skin, collar over neck)"""
    a = np.asarray(im.convert('RGB').resize((SIZE, SIZE), Image.LANCZOS), float); g = 0
    for c in range(3): q = gaussian_filter(a[..., c], 1.); g = np.maximum(g, np.hypot(*np.gradient(q)))
    return np.clip(np.exp(-np.maximum(g - 6, 0) / 6), .004, 1)


class Surface:
    """one view: finds the depth whose slopes follow the normals, whose nearest point per row is `near`"""
    def __init__(s, depth, normals, mask, near, hold):
        s.mask, s.near, s.nz = mask, near, normals[2]; s.idx = -np.ones(mask.shape, int); s.n = int(mask.sum()); s.idx[mask] = np.arange(s.n)
        sx, sy = slopes(normals); s.rows = np.flatnonzero(mask.any(1) & ~np.isnan(near))
        # the network's depth in mm: compare its slopes with those of the normals, then move it to the outline
        k, m, A, B = 6, binary_erosion(mask, iterations=6) & (s.nz > .5), [], []
        for ax, g in ((1, sx), (0, sy)):
            c = np.cumsum(g, axis=ax); ok = m & np.roll(m, -k, ax) & np.roll(m, k, ax); A.append((np.roll(depth, -k, ax) - np.roll(depth, k, ax))[ok]); B.append((np.roll(c, -k, ax) - np.roll(c, k, ax))[ok])
        A, B = np.concatenate(A), np.concatenate(B); u = A @ B / (A @ A)
        for _ in range(30): w = 1 / np.maximum(np.abs(A * u - B), .5); u = (w * A @ B) / (w * A @ A)
        D = depth * u; D = D + np.median(near[s.rows] - np.where(mask, D, np.inf)[s.rows].min(1)); E = []
        for ax, g in ((1, sx), (0, sy)):
            a, b = ((slice(None), slice(None, -1)), (slice(None), slice(1, None))) if ax else ((slice(None, -1), slice(None)), (slice(1, None), slice(None))); m = mask[a] & mask[b]
            E.append((s.idx[a][m], s.idx[b][m], ((g[a] + g[b]) / 2)[m], (D[b] - D[a])[m], (np.clip(np.minimum(s.nz[a], s.nz[b]), .03, 1) ** 2 * np.minimum(hold[a], hold[b]))[m]))
        s.i, s.j, s.g, s.gd, q = [np.concatenate(e) for e in zip(*E)]; jump = np.abs(s.gd - s.g) > 6 * MM
        s.w = np.where(jump, 1e-3, q); s.wd = np.where(jump, .3, 0) + .003; s.rough = D; s.full = np.full(mask.shape, np.nan); s.set(D[mask])

    def set(s, d): s.d = d; s.full[s.mask] = d

    def solve(s, rounds, known=(), rims=()):
        m = len(s.i); r, c = np.r_[np.arange(m), np.arange(m), np.arange(m) + m, np.arange(m) + m], np.r_[s.j, s.i, s.j, s.i]; d = s.d; lam = 1e-4
        ahead = np.full(s.mask.shape[0], -1e9); ahead[s.rows] = s.near[s.rows]; ahead = np.broadcast_to(ahead[:, None], s.mask.shape)[s.mask]
        for _ in range(rounds):
            w = s.w / np.maximum(1, np.abs(d[s.j] - d[s.i] - s.g) / MM); A = coo_matrix((np.r_[w ** .5, -w ** .5, s.wd ** .5, -s.wd ** .5], (r, c)), (2 * m, s.n)).tocsr()
            b = A.T @ np.r_[w ** .5 * s.g, s.wd ** .5 * s.gd] + lam * s.rough[s.mask]; dia = np.full(s.n, lam)
            def pin(at, value, weight): np.add.at(dia, at, weight); np.add.at(b, at, weight * value)
            f = np.full(s.mask.shape, np.inf); f[s.mask] = d; col = f[s.rows].argmin(1); e = np.abs(f[s.rows, col] - s.near[s.rows]); pin(s.idx[s.rows, col], s.near[s.rows], 1 / np.maximum(1, e / 4))
            out = np.flatnonzero(d < ahead - .3); pin(out, ahead[out], .05)                       # nothing sticks out beyond the outline
            for rows, cols, value, weight in rims: at = s.idx[rows, cols]; k = at >= 0; pin(at[k], value[k], weight / np.maximum(1, np.abs(d[at[k]] - value[k]) / 12))
            for value, weight in known:
                v = value[s.mask]; k = np.flatnonzero(~np.isnan(v)); e = np.abs(v[k] - d[k]); k, e = k[e < 25], e[e < 25]; pin(k, v[k], weight[s.mask][k] / np.maximum(1, e / 4))
            d = spsolve((A.T @ A + coo_matrix((dia, (np.arange(s.n),) * 2), (s.n, s.n))).tocsc(), b)
        s.set(d)

    def pull(s, cols, rows, value, reach=22.5):
        """move the surface smoothly so that it passes through points whose depth is known; returns how far off it was"""
        c, r = (np.clip(np.rint(q).astype(int), 1, SIZE - 2) for q in (cols, rows)); now = np.array([np.nan if not s.mask[a, b] else np.nanmedian(s.full[a - 1:a + 2, b - 1:b + 2]) for a, b in zip(r, c)])
        ok = np.abs(now - value) < 45; P, e = np.c_[c, r][ok] * MM, (value - now)[ok]
        if len(e) < 3: return []
        near = lambda q: np.exp(-((q[:, None] - P[None]) ** 2).sum(-1) / (2 * reach ** 2)); a = np.linalg.solve(near(P) + .15 * np.eye(len(e)), e); yy, xx = np.nonzero(s.mask)
        add = near(np.c_[xx, yy] * MM) @ a; s.rough[s.mask] += add; t = add[s.j] - add[s.i]; s.g = s.g + t; s.gd = s.gd + t; s.set(s.d + add); return e


def carry(a, b, S, weight):
    """what view a sees of the surface that faces view b, as depths for b; best where a sees it slanting"""
    (r, away), (R, Away) = AXES[a], AXES[b]; f = S[a].full; g = np.gradient(f, axis=1) / MM; yy, xx = np.nonzero(S[a].mask & (np.abs(g) > .35) & (np.abs(g) < 4)); u, d, g = (xx - MID) * MM, f[yy, xx], g[yy, xx]
    x, y = u * r[0] + d * away[0], u * r[1] + d * away[1]; col, D = np.rint((x * R[0] + y * R[1]) / MM + MID).astype(int), x * Away[0] + y * Away[1]
    ok = (g * (-r[0] * Away[0] - r[1] * Away[1]) > 0) & (col >= 0) & (col < SIZE); o = np.flatnonzero(ok)[np.argsort(-D[ok])]
    value, trust = np.full(f.shape, np.nan), np.zeros(f.shape); value[yy[o], col[o]] = D[o]; trust[yy[o], col[o]] = weight * np.minimum(1, g[o] ** 2); return value, trust


def solve(pred, masks, holds, chin, points=()):
    """points: (x, row, y) of marks seen from the front and from the side, x and y in mm, row on the grid"""
    px = lambda i: (i - MID) * MM; lo, hi = {}, {}
    for v in VIEWS: lo[v], hi[v] = edges(masks[v])
    near = {'front': px(lo['left']), 'left': -px(hi['front']), 'back': -px(hi['left'])}; S = {}
    for v in VIEWS:
        near[v][int(chin + 25 / MM):] = np.nan                       # shoulders and arms are cut off differently in every view
        if np.isfinite(near[v]).sum() < 40: die(f'the outline that measures the {v} view is missing; look at the pictures in views/')
        S[v] = Surface(*pred[v][:2], masks[v], near[v], holds[v]); S[v].solve(4)
    off = []
    if len(points): x, row, y = np.array(points, float).T; off = S['front'].pull(x / MM + MID, row, y); S['front'].solve(3)     # and back onto the profile line
    f = np.where(masks['front'], S['front'].full, np.inf); top = np.where(np.isfinite(f.min(1)), (f < f.min(1)[:, None] + .5) @ np.arange(SIZE) / np.maximum(1, (f < f.min(1)[:, None] + .5).sum(1)), np.nan)
    rows = np.flatnonzero(~np.isnan(near['front']) & ~np.isnan(lo['left']) & ~np.isnan(top)); rim = (rows, lo['left'][rows].astype(int), -px(top[rows]) - 5, .3)     # the profile line lies on the front's ridge
    for _ in range(2): S['left'].solve(4, [carry('front', 'left', S, .3), carry('back', 'left', S, .15)], [rim]); S['back'].solve(3, [carry('left', 'back', S, .15)])
    return {v: S[v].full for v in VIEWS}, off


# ---------------------------------------------------------------- bringing the three pictures to one scale

def clean(fore, opened=True):
    m = binary_fill_holes(fore > .5); m = binary_opening(m, iterations=3) if opened else m; n, k = label(m); return n == np.bincount(n.ravel())[1:].argmax() + 1 if k else m


def warp(im, a, bx, by, fill=None):
    """picture px = a * grid px + b, drawn at twice the grid"""
    q = im.convert('RGB'); c = tuple(int(v) for v in np.median(np.asarray(q)[:8].reshape(-1, 3), 0)); n = SIZE * 2
    return q.transform((n, n), Image.AFFINE, (a / 2, 0, bx - a / 4, 0, a / 2, by - a / 4), Image.BICUBIC, fillcolor=fill or c)


def register(project):
    """grid of every view (picture px = a * grid + b) from the marked points; the back view follows from its outline"""
    base = os.path.dirname(os.path.abspath(project)); d = json.load(open(project, encoding='utf-8')); got = {}
    for w in d.get('views', []):
        for v in VIEWS:
            if w.get('sheet') == v: got[v] = {**w, 'im': Image.open(os.path.join(base, w.get('nohair') or w['image']))}
    miss = [v for v in VIEWS if v not in got]
    if miss: die('the project lacks the view ' + ', '.join(miss) + ' (run "split" first)')
    F, L = (got[v].get('points') or {} for v in ('front', 'left')); need = ['eye_in_l', 'eye_in_r', 'eye_out_l', 'eye_out_r', 'mouth_l', 'mouth_r', 'chin']
    if [k for k in need if k not in F]: die('mark these points in views/front.png first: ' + ' '.join(k for k in need if k not in F))
    both = [k for k in F if k in L and not k.startswith('edge')]
    if len(both) < 5: die('mark at least five points in views/left.png that are also marked in front.png (its near side is "_r")')
    eyes, mouth = np.mean([F[k][1] for k in need[:4]]), np.mean([F[k][1] for k in need[4:6]])
    unit = got['front'].get('mm') or EYES_TO_MOUTH / (mouth - eyes)                             # mm per picture px
    pairs = [k[:-2] for k in F if k.endswith('_l') and k[:-2] + '_r' in F and k[:3] in ('eye', 'mou', 'nos')]; mid = np.median([(F[k + '_l'][0] + F[k + '_r'][0]) / 2 for k in pairs])
    a = MM / unit; grid = {'front': (a, mid - a * MID, eyes - a * (SIZE * .44))}
    # side: scale and height from the rows of the shared points
    rf, rl = np.array([F[k][1] for k in both]), np.array([L[k][1] for k in both]); w = np.ones(len(both))
    for _ in range(10): k = np.polyfit(rf, rl, 1, w=w ** .5); e = np.abs(np.polyval(k, rf) - rl); w = 1 / np.maximum(e, 1)
    al = a * k[0]; grid['left'] = (al, 0, k[0] * grid['front'][2] + k[1]); off = {n: (rl[i] - np.polyval(k, rf[i])) * unit / k[0] for i, n in enumerate(both)}
    return got, grid, unit, k[0], off, F, L, both


def measure(project):
    got, grid, unit, ratio, off, F, L, both = register(project); im = {}
    print(f'Scale: 1 px = {unit:.3f} mm. The side view is drawn {100 * (ratio - 1):+.1f}% larger than the front.')
    print('Height differences between front and side, mm: ' + '  '.join(f'{k} {e:+.1f}' for k, e in sorted(off.items(), key=lambda q: -abs(q[1]))[:6]))
    bad = [k for k, e in off.items() if abs(e) > 5]
    if bad or abs(ratio - 1) > .06: print('Note: the two views disagree' + (f' at {", ".join(bad)}' if bad else ' in size') + '. Check those points with the ruler; if they are right, draw the sheet again.')
    im['front'] = warp(got['front']['im'], *grid['front']); a, _, by = grid['left']; w = got['left']['im'].width; tip = min(L[k][0] for k in both)
    grid['left'] = (a, tip - a * (SIZE * .5 - 105 / MM), by); im['left'] = warp(got['left']['im'], *grid['left'])     # the nose sits 105 mm in front of the middle
    b = got['back']['im']; a = grid['front'][0]; im['back'] = warp(b, a, b.width / 2 - a * MID, grid['front'][2] * b.width / got['front']['im'].width)
    pred = predict(im); chin = (F['chin'][1] - grid['front'][2]) / grid['front'][0]
    # back: slide and scale its outline onto the mirrored front
    ref = clean(pred['front'][2])[:, ::-1]; mb = clean(pred['back'][2]); cut = int(chin); best = (-1,); yy, xx = np.mgrid[0:cut:2, 0:SIZE:2]
    for step, span, base in ((6, 24, (0, 0, 1.)), (2, 6, None), (1, 2, None)):
        cx, cy, cs = base or best[1:]
        for s in (cs + np.array([-2, -1, 0, 1, 2]) * step * .005):
            for dy in range(-span, span + 1, step):
                for dx in range(-span, span + 1, step):
                    u, v = np.rint((xx - MID) * s + MID + cx + dx).astype(int), np.rint(yy * s + cy + dy).astype(int); ok = (u >= 0) & (u < SIZE) & (v >= 0) & (v < SIZE); q = np.zeros(xx.shape, bool); q[ok] = mb[v[ok], u[ok]]; r = ref[yy, xx]
                    i = (q & r).sum() / max(1, (q | r).sum()); best = max(best, (i, cx + dx, cy + dy, s))
    i, dx, dy, s = best; a, bx, by = a, b.width / 2 - a * MID, grid['front'][2] * b.width / got['front']['im'].width; grid['back'] = (a * s, bx + a * (MID + dx - MID * s), by + a * dy)
    print(f'Back outline against the mirrored front: {100 * i:.0f}% overlap' + ('' if i > .9 else '. Low: the hair may differ between the two pictures.'))
    im['back'] = warp(b, *grid['back']); pred.update(predict({'back': im['back']}))
    marks = []; g, l = grid['front'], grid['left']
    for k in both:
        x, row, y = (F[k][0] - g[1]) / g[0], (F[k][1] - g[2]) / g[0], (L[k][0] - l[1]) / l[0]; twin = k[:-2] + '_l'
        if abs(off[k]) > 8 or k == 'chin' or k.startswith('ear'): continue        # the underside of the chin is another spot in each view; an ear stands apart from the face
        marks.append(((x - MID) * MM, row, (y - MID) * MM))
        if k.endswith('_r') and twin in F: marks.append(((F[twin][0] - g[1]) / g[0] * MM - MID * MM, (F[twin][1] - g[2]) / g[0], (y - MID) * MM))
    masks = {v: clean(pred[v][2]) for v in VIEWS}; depth, moved = solve(pred, masks, {v: tears(im[v]) for v in VIEWS}, chin, marks)
    spread = float(np.std(moved)) if len(moved) else 9.
    print(f'The network and the marks disagree by {spread:.1f} mm on the relief of the front.')
    f = np.where(np.isnan(depth['front']), np.inf, depth['front']).min(1); e = edges(clean(pred['left'][2]))[0]; r = np.arange(int(SIZE * .44 - 25 / MM), int(chin - 3 / MM)); q = np.abs(f[r] - (e[r] - MID) * MM); q = q[np.isfinite(q)]
    print(f'Profile from the front depth against the side picture, brows to chin: {q.mean():.1f} mm on average, {q.max():.1f} at most.')
    g = grid['front']; row = lambda k: (F[k][1] - g[2]) / g[0]; jaw = jawline(depth['front'], MID, max([row(k) for k in ('mouth_l', 'mouth_r')] + [row(k) + 4 / MM for k in F if k.startswith('ear_bottom')]) - (0 if any(k.startswith('ear_bottom') for k in F) else 8 / MM), chin)
    print('Outline of the jaw: ' + ('read on ' + ' and '.join({'edge_l': 'the left', 'edge_r': 'the right'}[k] for k in jaw) if jaw else 'not found; mark edge_l and edge_r by hand'))
    skin = {v: bare(im[v], masks[v], {k: ((q[0] - grid[v][1]) / grid[v][0], (q[1] - grid[v][2]) / grid[v][0]) for k, q in p.items() if not k.startswith('edge')}) for v, p in (('front', F), ('left', L))}
    return im, depth, grid, chin, {k: round(float(e), 1) for k, e in off.items()}, i, skin, spread, jaw


def bare(im, fore, points):
    """the skin of the face (eyes, brows and lips included, hair and clothes not); points: marks of this view on the grid"""
    a = np.asarray(im.convert('RGB').resize((SIZE, SIZE), Image.LANCZOS), float) / 255; a = np.where(a > .04045, ((a + .055) / 1.055) ** 2.4, a / 12.92) @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / [.9505, 1, 1.089]
    q = np.cbrt(a + 1e-4); lab = np.stack([gaussian_filter(c, .8) for c in (116 * q[..., 1] - 16, 500 * (q[..., 0] - q[..., 1]), 200 * (q[..., 1] - q[..., 2]))], -1); g = lambda n, i: [p[i] for k, p in points.items() if k.startswith(n)]
    x0, x1 = (min(g('eye_out', 0)), max(g('eye_out', 0))) if len(g('eye_out', 0)) > 1 else sorted((np.mean(g('nose_side', 0) or g('mouth', 0)), g('eye_out', 0)[0] + 12 / MM)); y0, y1 = max(g('eye_out', 1)) + 14 / MM, np.mean(g('mouth', 1)) - 3 / MM
    yy, xx = np.mgrid[:SIZE, :SIZE]; box = (xx > x0) & (xx < x1) & (yy > y0) & (yy < y1) & fore; mid = np.median(lab[box], 0); wide = np.maximum(1.4826 * np.median(np.abs(lab[box] - mid), 0), [5, 2.2, 2.2])
    dark = np.clip(mid[0] - lab[..., 0], 0, None); near = np.sqrt((((lab - mid) / wide) ** 2 * [.35, 1, 1]).sum(-1)) < 4; near &= (dark < 38) & fore; m = binary_opening(near, iterations=2) | (box & fore); n, _ = label(m); m = n == np.bincount(n[box & m]).argmax()
    m = binary_fill_holes(binary_closing(np.pad(m, 20), iterations=8)[20:-20, 20:-20]) & fore; return binary_erosion(m, iterations=2)


def jawline(d, mid, top, chin):
    """the outline of the jaw in the front view, read where the face ends and something further back (neck, background, hair) begins; {edge_l: [(col, row)...], edge_r: ...}"""
    out = {}; f = np.where(np.isnan(d), 1e3, d); rows = np.linspace(top, chin - 9 / MM, 9)
    for name, g in (('edge_l', -1), ('edge_r', 1)):
        p = []
        for y in rows:
            y0 = int(round(y)); c = int(round(mid + g * 12 / MM))
            while 4 < c < SIZE - 5:
                step = f[y0, c + g * 3] - f[y0, c]
                if step > 7:
                    q = f[y0, c:(c + g * 14 if c + g * 14 >= 0 else None):g]; o = np.flatnonzero(q > 900); o = o[0] if len(o) else 14; e = np.diff(q[:o]); j = int(e.argmax()) if len(e) else 0
                    if o < 14 and not (e[j:] < 1.2).any() and not (j < o - 4 and e[j] > 1.6 * np.median(e[j + 1:])): j = o - 1                              # rounds off into nothing: the outline is where the head ends; else a neck shows behind it
                    elif o == 14: j = int(e[:3].argmax())
                    p.append((c + g * (j + .5), y0)); break
                if step < -4: break                                                          # hair in front of the cheek
                c += g
        if len(p) < 4: continue
        q = np.array(p, float); keep = np.ones(len(q), bool)
        for _ in range(3): k = np.polyfit(q[keep, 1], q[keep, 0], min(3, keep.sum() - 2)); e = np.abs(np.polyval(k, q[:, 1]) - q[:, 0]); keep = e < max(2 / MM, 2 * np.median(e))
        if keep.sum() > 3: out[name] = q[keep].tolist()
    return out


# ---------------------------------------------------------------- output

def clay(d):
    f = np.where(np.isnan(d), np.nanmax(d), d); gy, gx = np.gradient(gaussian_filter(f, .7)); n = np.stack([gx, -gy, np.full(d.shape, MM)]) / np.sqrt(gx ** 2 + gy ** 2 + MM ** 2)
    s = 60 + 185 * np.clip(n[0] * -.45 + n[1] * .5 + n[2] * .74, 0, 1); return np.where(np.isnan(d), 235, s)


def cloud(im, depth):
    P, C = [], []
    for v in VIEWS:
        d = depth[v]; g = np.hypot(*np.gradient(d)) / MM; yy, xx = np.nonzero(g < 2.5); u, z = (xx - MID) * MM, d[yy, xx]; r, a = AXES[v]
        P.append(np.c_[u * r[0] + z * a[0], u * r[1] + z * a[1], (SIZE * .44 - yy) * MM]); C.append(np.asarray(im[v].resize((SIZE, SIZE), Image.LANCZOS))[yy, xx])
    return np.concatenate(P), np.concatenate(C)


def turned(P, C, yaw, n=SIZE):
    a = np.radians(yaw); u, d = P[:, 0] * np.cos(a) - P[:, 1] * np.sin(a), P[:, 0] * np.sin(a) + P[:, 1] * np.cos(a); x, y = np.rint(u / MM + MID).astype(int), np.rint(SIZE * .44 - P[:, 2] / MM).astype(int)
    o = np.argsort(-d); out = np.full((n, n, 3), 235, np.uint8)
    for dx, dy in ((1, 1), (0, 1), (1, 0), (0, 0)):
        X, Y = x[o] + dx, y[o] + dy; k = (X >= 0) & (X < n) & (Y >= 0) & (Y < n); out[Y[k], X[k]] = C[o][k]
    return out


def fitting(out, depth, skin):
    """what face.mjs fit reads: front and left in 1/100 mm, bare face only"""
    np.concatenate([np.where(skin[v] & ~np.isnan(depth[v]), np.clip(np.nan_to_num(depth[v]) * 100, -32000, 32000), -32768).astype('<i2').ravel() for v in ('front', 'left')]).tofile(os.path.join(out, 'fit.bin'))


def write(project, out, im, depth, grid, chin, off, overlap, skin, spread, jaw):
    os.makedirs(out, exist_ok=True); meta = {'mm_per_px': MM, 'size': SIZE, 'depth_mm': 'value / 100 - 300; 0 = nothing there; smaller = nearer to the viewer', 'eye_row': SIZE * .44, 'middle_column': MID, 'chin_row': round(float(chin), 1), 'front_side_height_difference_mm': off, 'back_overlap': round(float(overlap), 3), 'disagreement_mm': round(spread, 2), 'jaw': {k: [[round(q[0] * grid['front'][0] + grid['front'][1], 1), round(q[1] * grid['front'][0] + grid['front'][2], 1)] for q in p] for k, p in jaw.items()}, 'views': {}}
    head = slice(0, min(SIZE, int(chin + 60 / MM))); near = {v: np.nanmin(depth[v][head]) for v in VIEWS}; rows = []
    for v in VIEWS:
        d = depth[v]; Image.fromarray(np.where(np.isnan(d), 0, np.clip((np.nan_to_num(d) + 300) * 100, 1, 65535)).astype(np.uint16)).save(os.path.join(out, v + '.png'))
        meta['views'][v] = {'yaw': YAW[v], 'picture_px': 'scale * grid px + offset', 'scale': round(float(grid[v][0]), 5), 'offset': [round(float(q), 2) for q in grid[v][1:]], 'nearest_mm': round(float(near[v]), 1)}
        g = np.where(np.isnan(d), 0, np.clip(255 - (d - near[v]) * 1.35, 20, 255)); rows.append(np.hstack([np.asarray(im[v].resize((SIZE, SIZE), Image.LANCZOS))] + [np.repeat(np.uint8(q)[..., None], 3, 2) for q in (g, clay(d))]))
        if v == 'front':
            for p in jaw.values():
                for x, y in p: rows[-1][int(y) - 2:int(y) + 3, 2 * SIZE + int(x) - 2:2 * SIZE + int(x) + 3] = (255, 60, 0)
        if v in skin: m = skin[v] ^ binary_erosion(skin[v]); rows[-1][:, 2 * SIZE:][m] = (40, 120, 255)
    P, C = cloud(im, depth); rows.append(np.hstack([turned(P, C, a) for a in (35, -35, -145)])); sheet = Image.fromarray(np.vstack(rows)); t = ImageDraw.Draw(sheet)
    for r, v in enumerate((*VIEWS, 'turned')):
        for c, n in enumerate(('picture', 'depth', 'surface') if v != 'turned' else ('all points, 35', '-35', '-145')): t.text((c * SIZE + 8, r * SIZE + 6), f'{v}: {n}', fill=(255, 40, 40))
    # the profile that the front depth predicts, over the side picture
    f = np.where(np.isnan(depth['front']), np.inf, depth['front']).min(1); k = [(y / MM + MID, SIZE + r) for r, y in enumerate(f) if np.isfinite(y) and r < chin + 5]; t.line(k, fill=(0, 220, 90), width=1)
    sheet.save(os.path.join(out, 'check.jpg'), quality=92); json.dump(meta, open(os.path.join(out, 'depth.json'), 'w'), indent=1)
    fitting(out, depth, skin)
    d = json.load(open(project, encoding='utf-8')); d['depth'] = os.path.relpath(out, os.path.dirname(os.path.abspath(project))); json.dump(d, open(project, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(os.path.join(out, 'head.ply'), 'wb') as o:
        o.write(f'ply\nformat binary_little_endian 1.0\ncomment millimetres, x = the character\'s left, y = backwards, z = up from the eyes\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'.encode())
        q = np.empty(len(P), [('p', '<f4', 3), ('c', 'u1', 3)]); q['p'], q['c'] = P, C; o.write(q.tobytes())
    print(f'Written: {out}/front.png left.png back.png depth.json head.ply\nLook at: {out}/check.jpg')


def cut(a):
    im = Image.open(a.sheet).convert('RGB'); W, H = im.size
    if a.boxes:
        boxes = [tuple(float(q) for q in b.split(',')) for b in a.boxes.split()]
        if len(boxes) != 3 or any(len(b) != 4 for b in boxes): die('--boxes needs three times l,t,w,h: front, side, back')
    else:
        if abs(W / H - 3) > .05: die(f'{W} x {H} is not three squares side by side; give the heads with --boxes "l,t,w,h l,t,w,h l,t,w,h" (front, side, back; squares of one size)')
        boxes = [(i * W / 3, 0, W / 3, H) for i in range(3)]
    for v, (l, t, w, h) in zip(VIEWS, boxes): yield v, w, im.crop((round(l), round(t), round(l + w), round(t + h)))


def sheet(a):
    base = os.path.dirname(os.path.abspath(a.project)); got = {w.get('sheet'): w for w in json.load(open(a.project, encoding='utf-8'))['views']}; o = Image.new('RGB', (3072, 1024))
    if [v for v in VIEWS if v not in got]: die('the project lacks the three views (run "split" first)')
    for i, v in enumerate(VIEWS):
        q = Image.open(os.path.join(base, got[v]['image'])).convert('RGB')
        if abs(q.width / q.height - 1) > .02: die(f'{got[v]["image"]} is not a square; cut squares with "split --boxes"')
        o.paste(q.resize((1024, 1024), Image.LANCZOS), (1024 * i, 0))
    f = a.out or os.path.join(base, 'sheet_hair.png'); o.save(f); print('Written: ' + f)


def relief(im):
    q = np.asarray(im.convert('L'), float); return gaussian_filter(q, 1.2) - gaussian_filter(q, 14)


def find(big, part, x, y, reach):
    """where the piece "part", expected at (x, y) of "big", really is: (dx, dy, likeness 0-1)"""
    h, w = part.shape; x, y = int(x), int(y); q = np.pad(big, reach)[y:y + h + 2 * reach, x:x + w + 2 * reach]; p = part - part.mean(); n = [k + 1 for k in q.shape]
    m = np.fft.irfft2(np.fft.rfft2(q, n) * np.conj(np.fft.rfft2(p, n)), n)[:2 * reach + 1, :2 * reach + 1]; box = lambda z: (lambda c: c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w])(np.pad(z.cumsum(0).cumsum(1), ((1, 0), (1, 0))))
    m = m / np.sqrt(np.maximum(box(q ** 2) - box(q) ** 2 / p.size, 1e-6) * (p ** 2).sum()); j, i = np.unravel_index(m.argmax(), m.shape); c = lambda a, b, d: 0 if a + d - 2 * b == 0 else .5 * (a - d) / (a - 2 * b + d)
    return i - reach + (c(m[j, i - 1], m[j, i], m[j, i + 1]) if 0 < i < 2 * reach else 0), j - reach + (c(m[j - 1, i], m[j, i], m[j + 1, i]) if 0 < j < 2 * reach else 0), m[j, i]


def nohair(a):
    f = os.path.abspath(a.project); base = os.path.dirname(f); d = json.load(open(f, encoding='utf-8')); got = {w.get('sheet'): w for w in d['views']}; worst = 0; bald = {v: q for v, _, q in cut(a)}
    if [v for v in VIEWS if v not in got]: die('the project lacks the three views (run "split" first)')
    if any(len(got[v].get('points') or {}) < 5 for v in ('front', 'left')): die('mark the points of views/front.png and views/left.png first; they say where the face is')
    F = got['front']['points']; unit = got['front'].get('mm') or EYES_TO_MOUTH / (np.mean([F[k][1] for k in ('mouth_l', 'mouth_r')]) - np.mean([F[k][1] for k in ('eye_in_l', 'eye_in_r', 'eye_out_l', 'eye_out_r')]))
    for v in VIEWS:
        im = Image.open(os.path.join(base, got[v]['image'])).convert('RGB'); q = bald[v].resize(im.size, Image.LANCZOS)
        if v != 'back':
            P = {k: p for k, p in got[v]['points'].items() if k.startswith(('eye', 'nose', 'lip', 'mouth'))}; A = relief(im); m = 7 / unit; c = np.array(list(P.values())); (x0, y0), (x1, y1) = np.maximum(c.min(0) - m, 0).astype(int), (c.max(0) + m).astype(int); best = (-1,)
            for k in np.arange(.93, 1.0701, .01):                                        # size and place of the whole face
                n = [round(e * k) for e in q.size]; dx, dy, e = find(relief(q.resize(n, Image.BICUBIC)), A[y0:y1, x0:x1], x0, y0, int(18 / unit)); best = max(best, (e, k, dx, dy))
            e, k, dx, dy = best; q = q.transform(im.size, Image.AFFINE, (1 / k, 0, dx / k, 0, 1 / k, dy / k), Image.BICUBIC, fillcolor=q.getpixel((3, 3))); B = relief(q); out = []
            for name in ('eye', 'nose', 'mouth' if v == 'front' else 'lip'):                # did a feature move by itself?
                c = np.array([p for n, p in P.items() if n.startswith(name)])
                if not len(c): continue
                (l, t), (rr, b) = np.maximum(c.min(0) - m, 0).astype(int), (c.max(0) + m).astype(int); ex, ey, _ = find(B, A[t:b, l:rr], l, t, int(9 / unit)); out.append((name, float(np.hypot(ex, ey) * unit)))
            worst = max([worst] + [o for _, o in out]); print(f'{v}: likeness of the face {e:.2f}, size corrected by {100 * (k - 1):+.0f}%, moved by {np.hypot(dx, dy) * unit:.1f} mm. Left over: ' + ', '.join(f'{n} {o:.1f} mm' for n, o in out))
            if e < .6: worst = 99
        got[v]['nohair'] = f'views/{v}_nohair.png'; q.save(os.path.join(base, got[v]['nohair']))
    d.pop('depth', None); json.dump(d, open(f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('Written: views/*_nohair.png, used by "depth" from now on.' + (' Note: the generator changed the face itself (more than 2 mm). Draw it again, or delete the "nohair" lines from the project.' if worst > 2 else ' The face is the same; points that were under the hair can be read from these pictures.'))


def split(a):
    f = os.path.abspath(a.project); base = os.path.dirname(f); os.makedirs(os.path.join(base, 'views'), exist_ok=True); d = json.load(open(f, encoding='utf-8')) if os.path.exists(f) else {'name': '', 'look': {}}
    old = [w for w in d.get('views', []) if w.get('sheet') not in VIEWS]; new = []
    for v, w, q in cut(a):
        n = max(1024, round(w)); q = q.resize((n, round(n * q.height / q.width)), Image.LANCZOS)
        if v == 'left' and a.flip_side: q = q.transpose(Image.FLIP_LEFT_RIGHT)
        q.save(os.path.join(base, 'views', v + '.png')); new.append({'image': f'views/{v}.png', 'sheet': v, 'yaw': YAW[v], 'pitch': 0, **({'points': {}} if v != 'back' else {}), **({} if a.boxes else {'mm': 340 / n})})
        if w < 400: print(f'Note: the {v} view is only {w:.0f} px wide; a sheet of the head alone gives a better surface.')
    d['views'] = new + old; d.pop('depth', None); json.dump(d, open(f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(f'Written: {base}/views/front.png left.png back.png, listed in {f}\nNow mark the points of front.png and left.png in the project.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest='cmd', required=True)
    q = s.add_parser('split'); q.add_argument('sheet'); q.add_argument('--project', default='face.json'); q.add_argument('--boxes'); q.add_argument('--flip-side', action='store_true', help='the side view looks to the right: mirror it')
    q = s.add_parser('sheet'); q.add_argument('project'); q.add_argument('--out')
    q = s.add_parser('nohair'); q.add_argument('sheet'); q.add_argument('--project', default='face.json'); q.add_argument('--boxes')
    q = s.add_parser('depth'); q.add_argument('project'); q.add_argument('--out')
    a = p.parse_args()
    if a.cmd != 'depth': {'split': split, 'sheet': sheet, 'nohair': nohair}[a.cmd](a)
    else: write(a.project, a.out or os.path.join(os.path.dirname(os.path.abspath(a.project)), 'depth'), *measure(a.project))
