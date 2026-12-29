"""Lay the drawings in reference/ over the knight: bake(parts, uv) -> one picture per texture set.

Every view of the drawings is matched to the model first: the model is drawn flat from the same side, and the drawing is pulled over it until
colours and edges meet (register). A point of the surface then takes its colour from the views that see it, the more squarely the more.
A colour that cannot belong to the material (red on a steel rim, the grey background) is not used. What no view shows, the inside of the
skirt or the far side of a strap, is filled in from the nearest seen places of the same material. Needs numpy, scipy, scikit-image, pillow.
"""
import hashlib, os
import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening, distance_transform_edt as edt, gaussian_filter as gf, map_coordinates, zoom
from scipy.spatial import cKDTree
from skimage.color import rgb2lab, lab2rgb

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'reference')
SETS = dict(head=(['Head'], 2048), hair=(['Hair'], 2048), body=(['Torso', 'Skirt', 'Legs', 'Arms', 'Hands', 'Circlet'], 4096), gear=(['Shield', 'Sword'], 2048))
BODY = [g for k, (gs, _) in SETS.items() if k != 'gear' for g in gs]
PX = .6                                      # mm per pixel of the matching canvas
X, Y, Z = np.eye(3)
s = 1432 / 1700                              # turnaround: pixels per mm, the ground at 1472
# groups, right, up, towards the viewer, sheet, pixel of the origin, pixels per mm, trust
VIEWS = dict(
    front=(BODY, X, Z, -Y, 'turnaround', (490, 1472), s, 1), back=(BODY, -X, Z, Y, 'turnaround', (1812, 1472), s, 1),
    left=(BODY, Y, Z, X, 'turnaround', (1145, 1472), s, .8), right=(BODY, Y, Z, -X, 'turnaround', (1145, 1472), s, .6),      # her right side is not drawn: the left one, mirrored
    shield=(['Shield'], X, Z, -Y, 'equipment', (340, 316), .8676, 1), shield_back=(['Shield'], -X, Z, Y, 'equipment', (1195, 315), .861, 1),
    sword=(['Sword'], Z, X, -Y, 'equipment', (64 + 112 * 1.4577, 738), 1.4577, 1), sword_back=(['Sword'], Z, X, Y, 'equipment', (64 + 112 * 1.4577, 738), 1.4577, 1))
REACH = dict(Head=5, Hair=10, Circlet=8, Torso=12, Skirt=14, Legs=12, Arms=14, Hands=14, Shield=8, Sword=8)      # mm the drawing may be pulled
METAL = ('steel', 'steel_dark', 'brass', 'bronze', 'bronze_steel', 'blade')
CHROMA = dict(skin=14, hair=10, steel=9, steel_dark=9, bronze=9, bronze_steel=9, blade=9)      # how far (Lab) a sample may be from the colour of its material: default 11
DARKER = dict(cream=26, crimson=24, skin=42, hair=30, leather=34, charcoal=30)                      # and how much darker: default 60, for drawn lines
SKY = rgb2lab(np.array([[[.655, .643, .631]]]))[0, 0]      # the grey behind the drawings
FLATTEN = dict(skin=(.5, 7))                 # drawn light and shade kept, and how much lighter (Lab): the model is lit once more
KEEP = ('eye', 'brow', 'lash')               # finer than the drawing: these keep their own colours


def raster(P, T, w, h, depth=None):
    """Triangles P[T] (pixel coordinates) on a w x h grid -> triangle per pixel (-1: none) and its barycentric weights. With depth the larger one wins."""
    a, b, c = (P[T[:, i]] for i in range(3))
    lo = np.floor(np.minimum(np.minimum(a, b), c) - .5).astype(int); hi = np.ceil(np.maximum(np.maximum(a, b), c) - .5).astype(int)
    lo = np.maximum(lo, 0); hi = np.minimum(hi, [w - 1, h - 1]); size = (hi - lo).max(1) + 1
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    good = (abs(det) > 1e-9) & (hi >= lo).all(1)
    pix, tri, bar = [], [], []
    k = 0
    while k < max(w, h):
        n = max(2, 2 * k); ids = np.flatnonzero(good & (size > k) & (size <= n)); k = n
        g = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2)
        for j in range(0, len(ids), max(1, 4000000 // len(g))):
            i = ids[j:j + max(1, 4000000 // len(g))]
            q = lo[i, None] + g; d = q + .5 - a[i, None]
            u = (d[..., 0] * (c[i, 1] - a[i, 1])[:, None] - d[..., 1] * (c[i, 0] - a[i, 0])[:, None]) / det[i, None]
            v = (d[..., 1] * (b[i, 0] - a[i, 0])[:, None] - d[..., 0] * (b[i, 1] - a[i, 1])[:, None]) / det[i, None]
            m = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (q <= hi[i, None]).all(-1)
            r = np.nonzero(m)
            pix.append(q[m][:, 1] * w + q[m][:, 0]); tri.append(i[r[0]]); bar.append(np.stack([1 - u[m] - v[m], u[m], v[m]], -1).astype('f4'))
    pix, tri, bar = np.concatenate(pix), np.concatenate(tri), np.concatenate(bar)
    if depth is not None:
        o = np.argsort((depth[T[tri]] * bar).sum(1), kind='stable'); pix, tri, bar = pix[o], tri[o], bar[o]
    I = np.full(w * h, -1); I[pix] = np.arange(len(pix)); on = I >= 0
    out = np.full(w * h, -1); out[on] = tri[I[on]]; B = np.zeros((w * h, 3), 'f4'); B[on] = bar[I[on]]
    return out.reshape(h, w), B.reshape(h, w, 3)


class Mesh:
    """All parts as one triangle soup, with the loop of every triangle corner for the texture coordinates."""

    def __init__(self, parts):
        self.parts = parts; V, T, L, W, N, C = [], [], [], [], [], []
        off = 0; loop = {}
        for k, p in enumerate(parts):
            t, l = [], []; n0 = loop.get(p['group'], 0)
            for f in p['F']:
                t += [(f[0], f[i], f[i + 1]) for i in range(1, len(f) - 1)]; l += [(n0, n0 + i, n0 + i + 1) for i in range(1, len(f) - 1)]; n0 += len(f)
            loop[p['group']] = n0; t = np.array(t); v = np.asarray(p['V'], float)
            fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); n = np.zeros_like(v)
            for i in range(3):
                np.add.at(n, t[:, i], fn)
            V.append(v); N.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)); T.append(t + off); L.append(np.array(l)); W.append(np.full(len(t), k)); off += len(v)
            C.append(p['rgb'])
        self.V, self.N, self.T, self.L, self.part, self.C = map(np.concatenate, (V, N, T, L, W, C))
        self.group = np.array([p['group'] for p in parts]); self.mat = np.array([p['mat'] for p in parts])
        self.of = lambda gs: np.isin(self.group, gs)[self.part]


def warp(I, f, order=1):
    g = np.mgrid[:I.shape[0], :I.shape[1]].astype('f4') + f[..., ::-1].transpose(2, 0, 1)
    return np.stack([map_coordinates(I[..., k], g, order=order, mode='nearest') for k in range(I.shape[2])], -1)


def register(M, R, w, reach, soft=5):
    """Displacement (x, y) that makes R(p + f) look like M where w > 0. Lucas-Kanade on several channels, coarse to fine."""
    f = None
    for k in (16, 8, 4, 2):
        z = lambda I: gf(I, (.4 * k, .4 * k) + (0,) * (I.ndim - 2))[k // 2::k, k // 2::k]
        m, r, q = z(M), z(R), z(w.astype('f4')); h = m.shape[:2]
        f = np.zeros(h + (2,), 'f4') if f is None else 2 * np.stack([zoom(f[..., i], (h[0] / f.shape[0], h[1] / f.shape[1]), order=1) for i in (0, 1)], -1)
        for it in range(10):
            a = warp(r, f); e = m - a; gy, gx = np.gradient((m + a) / 2, axis=(0, 1))
            c = q / (1 + (e ** 2).sum(-1) / 900); G = lambda x: gf(c * x, soft)
            xx, yy, xy, bx, by = G((gx * gx).sum(-1)) + 4, G((gy * gy).sum(-1)) + 4, G((gx * gy).sum(-1)), G((gx * e).sum(-1)), G((gy * e).sum(-1))
            d = xx * yy - xy ** 2; f = f + np.clip(np.stack([(yy * bx - xy * by) / d, (xx * by - xy * bx) / d], -1), -1, 1)
            f = np.stack([gf(f[..., i] * (q + .001), soft / 1.7) / gf(q + .001, soft / 1.7) for i in (0, 1)], -1); n = np.linalg.norm(f, axis=-1, keepdims=True); f *= np.minimum(1, reach / k / np.maximum(n, 1e-6))
    h, w = M.shape[:2]
    return np.stack([map_coordinates(f[..., i] * k, (np.mgrid[:h, :w] - k // 2) / k, order=1, mode='nearest') for i in (0, 1)], -1)


class View:
    def __init__(self, name, mesh, want):
        self.groups, self.r, self.u, self.d, sheet, o, k, self.trust = VIEWS[name]; self.name, self.mesh = name, mesh
        t = mesh.of(self.groups); T = mesh.T[t]; self.part = mesh.part[t]; V = mesh.V[np.unique(T)]
        self.x0, self.z1 = (V @ self.r).min() - 25, (V @ self.u).max() + 25
        w, h = int(((V @ self.r).max() + 25 - self.x0) / PX), int((self.z1 - (V @ self.u).min() + 25) / PX)
        depth = mesh.V @ self.d; I, B = raster(self.pixel(mesh.V), T, w, h, depth); on = I >= 0; self.on = on
        self.Z = np.where(on, (depth[T[I]] * B).sum(-1), -1e9).astype('f4'); self.P = np.where(on, self.part[I], -1)
        n = (mesh.N[T[I]] * B[..., None]).sum(2); light = .62 + .30 * np.clip(n @ self.d, 0, 1) + .14 * n[..., 2]
        M = np.where(on[..., None], (mesh.C[T[I]] * B[..., None]).sum(2) * light[..., None], .60); self.model = M = np.clip(M, 0, 1)
        img = np.asarray(Image.open(os.path.join(REF, f'knight_b1_{sheet}.png')).convert('RGB'), 'f4') / 255
        yy, xx = np.mgrid[:h, :w]; px, py = self.x0 + (xx + .5) * PX, self.z1 - (yy + .5) * PX
        self.R = np.stack([map_coordinates(img[..., c], (o[1] - py * k - .5, o[0] + px * k - .5), order=3, mode='nearest') for c in range(3)], -1).clip(0, 1).astype('f4')
        lab = lambda I: gf(rgb2lab(I), (1, 1, 0)).astype('f4') * np.array([.6, 1.4, 1.4], 'f4')
        m, r = lab(M), lab(self.R); self.flow = {}; G = np.where(on, np.searchsorted(np.unique(mesh.group), mesh.group)[self.P], -1)
        arm = np.isin(self.P, np.flatnonzero(np.isin(mesh.group, ('Arms', 'Hands')))); self.arm = (edt(~arm) * PX if arm.any() and self.name in ('left', 'right') else np.full((h, w), 99.)).astype('f4')
        eye = np.isin(self.P, np.flatnonzero(mesh.mat == 'eye'))
        sky = binary_opening(np.linalg.norm(rgb2lab(self.R) - SKY, axis=-1) < 5, iterations=3); self.rim = edt(~sky).astype('f4')      # pixels from the edge of the figure
        for g in self.groups:
            if g not in want:
                continue
            if self.name == 'right' and g == 'Hair':      # the mirrored drawing shows an ear and a bare temple there
                continue
            a = G == np.searchsorted(np.unique(mesh.group), g)
            if a.any():                          # each group by itself, so that an arm does not drag the chest behind it
                y, x = np.nonzero(a); b = tuple(slice(max(0, q.min() - 40), q.max() + 40) for q in (y, x)); f = np.zeros((h, w, 2), 'f4')
                f[b] = register(m[b], r[b], (edt(~a[b]) < 5) & ~eye[b], REACH[g] / PX, 9 if g == 'Hair' else 5); self.flow[g] = f

    def pixel(self, V):
        return np.stack([(V @ self.r - self.x0) / PX, (self.z1 - V @ self.u) / PX], -1)

    def matched(self):
        """The drawing as the model wears it, for looking at the match."""
        O = np.full_like(self.R, .6)
        for g, f in self.flow.items():
            a = np.isin(self.P, np.flatnonzero(self.mesh.group == g)); O[a] = warp(self.R, f, 1)[a]
        return O

    def look(self, P, N, group):
        """Colour of the points P with normals N of one part group, and how well this view sees them."""
        q = self.pixel(P) - .5; at = (q[:, 1], q[:, 0]); face = N @ self.d; f = self.flow.get(group)
        if f is None:
            return np.zeros((len(P), 3), 'f4'), np.zeros(len(P), 'f4')
        z = map_coordinates(self.Z, at, order=0, mode='nearest'); slope = np.sqrt(np.clip(1 - face ** 2, 0, 1)) / np.maximum(face, .1)
        see = (P @ self.d > z - 1.2 - 1.5 * PX * slope) & (face > .12)
        d = np.stack([map_coordinates(f[..., i], at, order=1, mode='nearest') for i in (0, 1)], -1); at = (q[:, 1] + d[:, 1], q[:, 0] + d[:, 0])
        c = np.stack([map_coordinates(self.R[..., i], at, order=1, mode='nearest') for i in range(3)], -1)
        w = np.clip(face, 0, 1) ** 3 * self.trust * np.clip((map_coordinates(self.rim, at, order=1, mode='nearest') - 2) / 4, 0, 1)
        if group in ('Torso', 'Skirt', 'Legs'):       # the drawn arm does not hang quite where the model's does, and throws a shadow
            w = w * np.clip((map_coordinates(self.arm, (q[:, 1], q[:, 0]), order=0, mode='nearest') - 14) / 16, 0, 1)
        return c, np.where(see, w, 0).astype('f4')


def seams(I, on, n=8):
    """Carry the colours a few pixels past the edges of the islands."""
    d, i = edt(~on, return_indices=True); O = I[i[0], i[1]]; O[d > 4 * n] = O[on].mean(0) if on.any() else 0
    return O


def bake(parts, uv, sets=SETS, say=lambda *a: None):
    """parts: kit.PARTS with 'rgb', the plain colour of every vertex (sRGB). uv: {group: texture coordinates of every face corner}.
    -> {set: picture}"""
    from concurrent.futures import ThreadPoolExecutor
    mesh = Mesh(parts); names = [v for v in VIEWS if any(g in gs for gs, _ in sets.values() for g in VIEWS[v][0])]
    with ThreadPoolExecutor(4) as ex:
        views = list(ex.map(lambda v: View(v, mesh, [g for gs, _ in sets.values() for g in gs]), names))
    say('matched'); jobs = {}
    for k, (gs, n) in sets.items():
        t = np.flatnonzero(mesh.of(gs) & (mesh.mat[mesh.part] != 'eye')); q = np.empty((len(t) * 3, 2)); g = mesh.group[mesh.part[t]]
        for a in gs:
            i = np.flatnonzero(g == a); q.reshape(-1, 3, 2)[i] = uv[a][mesh.L[t[i]]]
        I, B = raster(np.stack([q[:, 0] * n, (1 - q[:, 1]) * n], -1), np.arange(len(q)).reshape(-1, 3), n, n); on = I >= 0; tri = t[I[on]]; b = B[on][..., None]
        P, N, C = ((x[mesh.T[tri]] * b).sum(1).astype('f4') for x in (mesh.V, mesh.N, mesh.C)); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        pt = mesh.part[tri]; col, wt = np.zeros((len(views), len(P), 3), 'f4'), np.zeros((len(views), len(P)), 'f4')
        for j, v in enumerate(views):
            for a in v.groups:
                i = np.flatnonzero(mesh.group[pt] == a)
                if len(i):
                    col[j, i], wt[j, i] = v.look(P[i], N[i], a)
        jobs[k] = [n, on, P, C, mesh.mat[pt], pt, col, wt]; say(k, len(P), 'seen %.2f' % (wt.max(0) > .02).mean())
    # what colour a material has in the drawings, and which samples cannot be it
    sums = {}
    for n, on, P, C, mat, pt, col, wt in jobs.values():
        for m in np.unique(mat):
            i = np.flatnonzero(mat == m)[::7]; w = wt[:, i]; sel = w > .5
            if sel.any():
                sums.setdefault(m, []).append(rgb2lab(col[:, i][sel][None])[0])
    own = {m: np.median(np.concatenate(a), 0) for m, a in sums.items()}; out = {}
    for k, (n, on, P, C, mat, pt, col, wt) in jobs.items():
        O = C.copy(); fine = np.isin(mesh.mat[mesh.part], KEEP) & mesh.of(['Head'])
        lash = cKDTree(mesh.V[np.unique(mesh.T[fine])]) if fine.any() else None
        for m in np.unique(mat):
            i = np.flatnonzero(mat == m)
            if m in KEEP or m not in own:
                continue
            c, w = col[:, i], wt[:, i]; q = w > 0; l = rgb2lab(c[q][None])[0]; far = np.hypot(l[:, 1] - own[m][1], l[:, 2] - own[m][2]); lim, dark = CHROMA.get(m, 11), DARKER.get(m, 60)
            if m == 'skin' and lash:             # drawn lashes and brows next to the modelled ones
                dark = np.where(lash.query(P[i], workers=4)[0] < 13, 8, dark)[np.nonzero(q)[1]]
            w[q] *= np.clip((lim * 1.4 - far) / (lim * .4), 0, 1) * np.clip((l[:, 0] - own[m][0] + dark) / 8 + 1, 0, 1)
            if m not in METAL:
                w[q] *= np.linalg.norm(l - SKY, axis=-1) > 4
            W = w.sum(0); a = (c * w[..., None]).sum(0) / np.maximum(W, 1e-6)[:, None]; sure = np.flatnonzero(W > .15)
            if len(sure) < 50:
                continue
            j = sure[:: max(1, len(sure) // 60000)]; tree = cKDTree(np.vstack([P[i][j], P[i][j] * [-1, 1, 1]])); ac = np.vstack([a[j], a[j]])
            need = np.flatnonzero(W < (.5 if m == 'hair' else .15)); f = a.copy()
            if len(need) and m == 'hair':        # strands that no view shows keep their modelled light and dark
                f[need] = np.median(a[sure], 0) * (C[i][need].mean(1) / np.median(C[i].mean(1)))[:, None] ** .8
            elif len(need):
                d, q = tree.query(P[i][need], 12, workers=4); u = 1 / (d + 3) ** 2; f[need] = (ac[q] * u[..., None]).sum(1) / u.sum(1)[:, None]
            t = (np.clip((W - .1) / .4, 0, 1) if m == 'hair' else np.clip(W / .15, 0, 1))[:, None]; v = a * t + f * (1 - t)
            if m in FLATTEN:
                l = rgb2lab(v[None])[0]; l[:, 0] = own[m][0] + (l[:, 0] - own[m][0]) * FLATTEN[m][0] + FLATTEN[m][1]; v = lab2rgb(l[None])[0]
            O[i] = v
        I = np.zeros((n, n, 3), 'f4'); I[on] = O; out[k] = Image.fromarray((seams(I, on).clip(0, 1) * 255 + .5).astype('u1')); say(k, 'painted')
    return out


def plain(p, mats):
    """The colour of every vertex of a part without the drawings, sRGB."""
    h = mats[p['mat']][0]; c = np.tile([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], (len(p['V']), 1))
    return c if p['col'] is None else np.clip(np.where((q := np.asarray(p['col'], float)[:, :3]) <= .0031308, 12.92 * q, 1.055 * np.maximum(q, 1e-6) ** (1 / 2.4) - .055), 0, 1)


def unwrap():
    """Texture coordinates of every face corner, one layout per set, from Blender's own unwrapping."""
    import bpy, scene
    objs = scene.make_objects({'eye': None}); uv = {}
    for gs, n in SETS.values():
        sel = [o for o in objs if o.name in gs]
        for o in objs:
            o.select_set(o in sel)
        bpy.context.view_layer.objects.active = sel[0]
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=np.radians(66), island_margin=.0006, area_weight=0)
        bpy.ops.object.mode_set(mode='OBJECT')
        for o in sel:
            a = np.empty(len(o.data.loops) * 2, 'f4'); o.data.uv_layers[0].data.foreach_get('uv', a); uv[o.name] = a.reshape(-1, 2)
    for o in objs:
        me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    for m in list(bpy.data.materials):
        bpy.data.materials.remove(m)
    return uv


def lay(parts, mats, cache):
    """Give every part but the eyes its texture coordinates ('luv') and the name of its picture. -> {set: file}. Reuses the last result while nothing changed."""
    for p in parts:
        p['rgb'] = plain(p, mats)
    h = hashlib.sha256(open(__file__, 'rb').read())
    for f in sorted(os.listdir(REF)):
        h.update(open(os.path.join(REF, f), 'rb').read())
    for p in parts:
        h.update(p['name'].encode()); h.update(np.round(p['V'], 3).tobytes()); h.update(p['rgb'].astype('f4').tobytes())
    key = h.hexdigest(); os.makedirs(cache, exist_ok=True); file = {k: os.path.join(cache, f'knight_{k}.jpg') for k in SETS}; note = os.path.join(cache, 'uv.npz')
    old = dict(np.load(note)) if os.path.exists(note) else {}
    if str(old.pop('key', '')) != key or not all(map(os.path.exists, file.values())):
        old = unwrap()
        for k, im in bake(parts, old, say=lambda *a: print('drawing:', *a, flush=True)).items():
            im.save(file[k], quality=93, subsampling=0)
        np.savez(note, key=key, **old)
    at = {}
    for p in parts:
        n = sum(map(len, p['F'])); i = at.get(p['group'], 0); at[p['group']] = i + n; del p['rgb']
        if p['mat'] != 'eye':
            p['luv'] = old[p['group']][i:i + n]; p['picture'] = next(k for k, (gs, _) in SETS.items() if p['group'] in gs)
    return file
