"""a whole figure from a bust and one drawing, step by step; the work folder keeps everything

  person.py new  WORK --bust bust.glb --sex male|female [--height 1780] [--kind suit|gown] [--name x] [--blend human_base_meshes_bundle.blend]
        a grey figure of that height with the head on it: WORK/guide1.png, to paint the design on; first settings in WORK/ref/char.json
  person.py plain WORK         no picture to be had: draws plain clothes itself, as WORK/ref/clothes.json says (plain.py) -> ref/design.jpg, side.jpg, hand.jpg; then read
  person.py views WORK         a three-view drawing was given: brings its clothes into the pose of the figure, as WORK/ref/views.json says (lay.py) -> the same three; then read
  person.py hand WORK          after WORK/ref/design.jpg: is it in its place? lays the hand over the drawn one -> WORK/hand_guide.png, WORK/side_in.png
  person.py read WORK          reads waist, hems, cuff, collar, shoes and colours off the design -> marks.json, char.json, WORK/check.jpg
                               a value that is wrong goes under "fixed" in marks.json ({"fixed": {"cuff": 950}}); then run it again
  person.py make WORK          all steps up to the 3D file (needs ref/design.jpg, side.jpg, hand.jpg)
  person.py show WORK          pictures: beside the design, and in its poses -> WORK/compare.jpg, WORK/poses.jpg, WORK/head.jpg
Millimetres; x = the figure's left, y = backwards, z = up.
"""
import argparse, json, os, shutil, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, '../..', d) for d in ('.claude/skills/3d-person-maker/scripts', 'scripts')]      # in the repository, in the packed plugin
import ground
REF = os.path.join(HERE, '..', '..', 'reference'); FROM = dict(male='pilot', female='guide')
BUNDLE = 'https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip'
CROWN = 128      # from the origin of the bust to the top of the hair, about


def die(t): sys.exit('person.py: ' + t)


def load(f): return json.load(open(f, encoding='utf8'))


def save(d, f): json.dump(d, open(f, 'w', encoding='utf8'), ensure_ascii=False, indent=1)


def run(work, script, *a):
    """a step of the pipeline, in the output folder"""
    r = subprocess.run([sys.executable, os.path.join(HERE, script + '.py'), *a], cwd=os.path.join(work, 'out'), capture_output=True, text=True)
    open(os.path.join(work, 'out', f'log_{script}.txt'), 'w').write(r.stdout + r.stderr)
    if r.returncode: die(f'{script} stopped:\n' + (r.stdout + r.stderr)[-1500:])
    return r.stdout


def scaled(t, f):
    """the settings of an example, for a body f times as large"""
    S = lambda v: [S(x) for x in v] if isinstance(v, (list, tuple)) else round(v * f, 4); c = json.loads(json.dumps(t))
    for k in ('scale', 'k', 'px', 'top', 'neck', 'hem', 'offset', 'handlow', 'suit', 'boot', 'waist', 'band', 'armpit', 'arm', 'joints', 'joints0', 'hand', 'side'):
        if k in c: c[k] = {a: (b if a in ('folds', 'even') else S(b)) for a, b in c[k].items()} if isinstance(c[k], dict) else S(c[k])
    if 'cuff' in c: c['cuff']['at'] = S(c['cuff']['at'])
    return c


def bundle(work, path):
    if path: return os.path.abspath(path)
    home = os.path.expanduser('~/.cache/human-base-meshes'); found = [os.path.join(r, f) for r, _, n in os.walk(home) for f in n if f == 'human_base_meshes_bundle.blend']
    if found: return found[0]
    import urllib.request, zipfile; os.makedirs(home, exist_ok=True); z = os.path.join(home, 'bundle.zip'); print('Fetching the bodies once (Human Base Meshes 1.4.1, CC0, 50 MB) ...', flush=True)
    urllib.request.urlretrieve(BUNDLE, z + '.part'); os.replace(z + '.part', z)
    with zipfile.ZipFile(z) as q: q.extractall(home)
    return bundle(work, None)


def new(a):
    ref, out = os.path.join(a.work, 'ref'), os.path.join(a.work, 'out')
    if os.path.exists(os.path.join(ref, 'char.json')) and not a.again: die(f'{ref}/char.json exists already; --again starts over')
    os.makedirs(ref, exist_ok=True); os.makedirs(os.path.join(out, 'img'), exist_ok=True); t = load(os.path.join(REF, 'pianist' if a.kind == 'gown' else FROM[a.sex], 'char.json'))
    if a.kind == 'gown' and a.sex != 'female': die('a gown exists for the female body only')
    up = t['bust'] - t['joints']['neck'][2]; f = ((a.height or t['bust'] + CROWN) - up - CROWN) / t['joints']['neck'][2]
    if not .88 < f < 1.13: die(f'{a.height} mm: the bodies are adults; this one goes from {(.88 * t["joints"]["neck"][2] + up + CROWN):.0f} to {(1.13 * t["joints"]["neck"][2] + up + CROWN):.0f} mm')
    c = scaled(t, f)
    if a.kind == 'gown':
        for k in ('gown', 'pose'): c[k] = {q: (v if q in ('folds', 'slim') else [[round(x * f, 2), y] for x, y in v] if q == 'flare' else [round(x * f, 2) if np.isscalar(x) else [round(y * f, 2) for y in x] for x in v] if isinstance(v, list) else round(v * f, 2)) for q, v in t[k].items()}
    c['bust'] = round(c['joints']['neck'][2] + up, 1); c['name'] = a.name; c['kind'] = a.kind; c['sex'] = a.sex; c['shift'] = [0, 0]
    for k in ('head', 'eye'): c['joints'][k][2] = round(c['bust'] + t['joints'][k][2] - t['bust'], 1)
    for k in ('not', 'tell', 'leather', 'eyes', 'lashes'): c.pop(k, None)
    save(c, os.path.join(ref, 'char.json')); save(dict(blend=bundle(a.work, a.blend)), os.path.join(a.work, 'work.json')); shutil.copy(a.bust, os.path.join(a.work, 'bust.glb')); shutil.copy(a.bust, os.path.join(out, 'bust.glb')); sync(a.work)
    run(a.work, 'body', load(os.path.join(a.work, 'work.json'))['blend'])
    if a.kind == 'gown':
        for s in ('pose', 'gown', 'skin'): run(a.work, s)
    run(a.work, 'guide'); shutil.copy(os.path.join(out, 'guide1.png'), os.path.join(a.work, 'guide1.png'))
    print(f'{c["name"]}: {c["bust"] + CROWN:.0f} mm tall, from the example "{t.get("name")}" x {f:.3f}\nPaint the design over {a.work}/guide1.png (3840 x 2160: front, her or his left side, back) and store it as {ref}/design.jpg')


def sync(work):
    ref, out = os.path.join(work, 'ref'), os.path.join(work, 'out'); shutil.copy(os.path.join(ref, 'char.json'), out)
    for n in ('design', 'side', 'hand'):
        f = os.path.join(ref, n + '.jpg')
        if os.path.exists(f): shutil.copy(f, os.path.join(out, 'img'))


def jpg(work, n, size):
    """accepts any picture type; stores it at the size the steps expect"""
    ref = os.path.join(work, 'ref'); f = next((os.path.join(ref, n + e) for e in ('.jpg', '.png', '.webp', '.jpeg') if os.path.exists(os.path.join(ref, n + e))), None)
    if not f: die(f'{ref}/{n}.jpg is missing')
    im = Image.open(f).convert('RGB')
    if abs(im.width / im.height / (size[0] / size[1]) - 1) > .02: die(f'{f} is {im.width} x {im.height}; it has to keep the shape of its guide ({size[0]} x {size[1]})')
    if im.size != size or not f.endswith('.jpg'): im.resize(size, Image.LANCZOS).save(os.path.join(ref, n + '.jpg'), quality=95, subsampling=0)
    sync(work)


def settle(work):
    """slides (and, if needed, scales) every panel of the design until its head lies on that of the guide and its soles stand on the floor; paints the background over where the figure has nearly its colour"""
    ref, out = os.path.join(work, 'ref'), os.path.join(work, 'out'); keep = os.path.join(ref, 'design_as_drawn.jpg'); src = os.path.join(ref, 'design.jpg'); c = load(os.path.join(ref, 'char.json'))
    if not os.path.exists(keep): shutil.copy(src, keep)
    im = Image.open(keep).convert('RGB'); A = [np.asarray(im.crop((i * 1280, 0, i * 1280 + 1280, 2160)), float) / 255 for i in range(3)]; F = [ground.figure(a) for a in A]
    if max(ground.close(a, m) for a, (m, _) in zip(A, F)) > .015 or any(p.any() for _, p in F):
        new_ = ground.choose(np.vstack([a[ground.inside(m)][::50] for a, (m, _) in zip(A, F)])); A = [ground.paint(a, m, new_) for a, (m, _) in zip(A, F)]; print(f'The figure has places in nearly the colour of the background (white cloth, white shoes): the background is now {new_}. Look at ref/design.jpg; if the background ate into the figure, draw the design on a darker, coloured background.')
    im = Image.fromarray((np.hstack(A) * 255 + .5).astype('u1')); im.save(src, quality=95, subsampling=0); sync(work); got = {}; t = run(work, 'masks')
    for l in t.splitlines(): q = l.replace('[', ' ').replace(']', ' ').split(); got[q[0]] = [float(x) for x in q[1:]]
    new_ = Image.new('RGB', im.size); worst = 0; floor = c['top'] / c['px']; pivot = (c['top'] - c['neck']) / c['px']; feet = {}
    for i, s in enumerate(('front', 'left', 'back')):
        off, k, dx, dy = got[s]; k = k if abs(k - 1) > .004 else 1.; p = im.crop((i * 1280, 0, i * 1280 + 1280, 2160)); sky = tuple(int(v) for v in np.median(np.asarray(p)[:40].reshape(-1, 3), 0))
        # guide = (drawn - c) * k + c + d   ->   drawn = (guide - c - d) / k + c.   One per cent of scale, read off the head, is 17 mm at the feet: below the neck the height follows the soles
        sole = np.flatnonzero(F[i][0].any(1)).max() + 1; low = (sole - 200) * k + 200 + dy; r = (low - pivot) / (floor - pivot); feet[s] = (floor - low) * c['px']; x = (1 / k, 0, 640 - (640 + dx) / k); y = lambda f, r: (0, r / k, 200 + (pivot - 200 - dy) / k - r / k * (pivot - f))
        n = round(pivot); up, down = p.transform((1280, n), Image.AFFINE, x + y(0, 1.), Image.BICUBIC, fillcolor=sky), p.transform((1280, 2160 - n), Image.AFFINE, x + y(n, r), Image.BICUBIC, fillcolor=sky); new_.paste(up, (i * 1280, 0)); new_.paste(down, (i * 1280, n)); worst = max(worst, off); print(f'{s}: head {off:.1f} px off the guide after scaling by {got[s][1]:.3f} and moving {got[s][2]:.1f}, {got[s][3]:.1f} px; the soles stood {feet[s]:.0f} mm above the floor, the figure below the neck is drawn {1 / r - 1:+.1%} taller')
    if worst > 5: print('Note: the drawn head does not fit the guide. Look at the design; draw it again if head or stance differ.')
    if max(abs(v) for v in feet.values()) > 70: print('Note: the drawn legs are much longer or shorter than those of the guide. Draw the design again.')
    new_.save(src, quality=95, subsampling=0); sync(work); run(work, 'masks', 'far')


def hand(a):
    jpg(a.work, 'design', (3840, 2160)); c = load(os.path.join(a.work, 'ref', 'char.json')); settle(a.work); out = os.path.join(a.work, 'out')
    run(a.work, 'barehand' if c.get('kind') == 'gown' else 'hand')
    run(a.work, 'handguide'); shutil.copy(os.path.join(out, 'hg.png'), os.path.join(a.work, 'hand_guide.png')); Image.open(os.path.join(a.work, 'ref', 'design.jpg')).crop((1620, 300, 2220, 1380)).resize((1200, 2160), Image.LANCZOS).save(os.path.join(a.work, 'side_in.png'))
    print(f'Paint the hand over {a.work}/hand_guide.png (2048 x 2048) -> ref/hand.jpg\nPaint {a.work}/side_in.png without the near arm (1200 x 2160) -> ref/side.jpg\nLook at {out}/a.png: the green hand has to cover the drawn one.')


def plain(a, given=False):
    """all three pictures without a picture generator"""
    ref = os.path.join(a.work, 'ref'); c = load(os.path.join(ref, 'char.json'))
    if c.get('kind') == 'gown': die('plain clothes are a jacket with trousers; a gown needs a drawn design')
    old = os.path.join(ref, 'design_as_drawn.jpg')
    if os.path.exists(old): os.remove(old)
    sync(a.work); print(run(a.work, 'plain', 'base' if given else 'design', ref).strip()); print(*([run(a.work, 'lay', ref).strip()] if given else []), sep='\n', end=''); sync(a.work); settle(a.work); run(a.work, 'hand'); run(a.work, 'handguide'); run(a.work, 'plain', 'hand', ref); sync(a.work)
    print(f'Look at {ref}/design.jpg; what is wrong goes into {ref}/{"views" if given else "clothes"}.json. Then "read".')


def views(a):
    """a three-view drawing that somebody gave us, brought into the pose of the figure"""
    if not os.path.exists(os.path.join(a.work, 'ref', 'views.json')): die('ref/views.json is missing: where the three views and their joints are (see lay.py)')
    plain(a, True)


# ---------------------------------------------------------------- reading the design

class Sheet:
    def __init__(s, work):
        from skimage.color import rgb2lab
        s.c = load(os.path.join(work, 'ref', 'char.json')); s.im = Image.open(os.path.join(work, 'ref', 'design.jpg')).convert('RGB'); a = np.asarray(s.im); s.lab = {n: rgb2lab(a[:, i * 1280:i * 1280 + 1280]) for i, n in enumerate(('front', 'left', 'back'))}; s.mask = {n: np.load(os.path.join(work, 'out', f'mask_{n}.npy')) for n in s.lab}; s.px, s.top = s.c['px'], s.c['top']

    def row(s, z): return (s.top - np.asarray(z, float)) / s.px

    def col(s, u, side): return np.asarray(u, float) / s.px + (640 if side != 'left' else 640 - 20 / s.px)      # u: x in front, y at the side, -x behind

    def z(s, row): return s.top - np.asarray(row, float) * s.px

    def u(s, col, side): return (np.asarray(col, float) - (640 if side != 'left' else 640 - 20 / s.px)) * s.px

    def edge(s, side, u, z0, z1, gap=14, wide=26):
        """height between z0 and z1 at which the colours along the column(s) u change most: medians of a stretch above against below"""
        zs = np.arange(z0, z1, 1.5); r = s.row(zs)[:, None].astype(int).clip(0, 2159); k = np.round(s.col(np.atleast_1d(u), side))[None].astype(int).clip(0, 1279); L = s.lab[side][r, k]
        on = s.mask[side][r, k]; q = np.where(on[..., None], L, np.nan); best = (0, None); n = int(wide / 1.5); g = int(gap / 1.5 / 2); import warnings; warnings.simplefilter('ignore')
        d = np.full(len(zs), np.nan)
        for i in range(n + g, len(zs) - n - g): d[i] = np.linalg.norm((np.nanmedian(q[i + g:i + g + n].reshape(-1, 3), 0) - np.nanmedian(q[i - g - n:i - g].reshape(-1, 3), 0)) * [1, 1.5, 1.5])
        if np.isnan(d).all(): return None, 0
        m = np.nanmax(d); k = int(round(np.flatnonzero(d > .92 * m).mean())); w = [1, 1.5, 1.5]; near = lambda a, b: np.nanmedian(q[max(a, 0):max(b, 0)].reshape(-1, 3), 0); up, low = near(k + 8, k + 28), near(k - 28, k - 8)
        # the shadow under a hem belongs to what is below: downwards, the first rows that no longer have the colour above
        off = np.linalg.norm((np.nanmedian(q, 1) - up) * w, axis=1) > .5 * np.linalg.norm((low - up) * w)
        for i in range(min(k + 18, len(zs) - 1), max(k - 12, 3), -1):
            if off[i - 2:i + 1].all(): return float(zs[i]), float(m)
        return float(zs[k]), float(m)


def ends(S, side, u, z0, z1, from_, f):
    """height between z0 and z1 where the cloth ends that covers the heights from_ further up: what is below differs from it by more than its folds do. The strongest change of colour would often be the edge of a sole."""
    from scipy.ndimage import gaussian_filter1d as g1; k = np.round(S.col(u, side)).astype(int).clip(0, 1279); L = S.lab[side]; on = S.mask[side]; r = S.row(np.arange(*from_, 1.5)).astype(int); q = L[r[:, None], k[None]][on[r[:, None], k[None]]]
    if len(q) < 200: return None, 0
    c = np.median(q, 0); q = q[np.abs(q - c).max(1) < 25]; I = np.linalg.inv(np.cov(q.T) + np.diag([9., 1.5, 1.5])); zs = np.arange(z0 - 45 * f, z1 + 90 * f, 1.5); r = S.row(zs).astype(int).clip(0, 2159)[:, None]; e = L[r, k[None]] - c; d = np.sqrt(np.einsum('ijk,kl,ijl->ij', e, I, e)).clip(0, 7); d = np.where(on[r, k[None]], d, np.nan)
    import warnings; warnings.simplefilter('ignore'); d = np.nanmedian(d, 1); d = np.where(np.isnan(d), np.nanmedian(d), d); C = np.r_[0, np.cumsum(d)]; mean = lambda a, b: (C[(np.asarray(b) / 1.5).round().astype(int)] - C[(np.asarray(a) / 1.5).round().astype(int)]) / ((np.asarray(b) - np.asarray(a)) / 1.5); t = np.arange(45 * f, 45 * f + z1 - z0, 1.5); J = mean(t - 36 * f, t - 3 * f) - mean(t + 3 * f, t + 75 * f); n = int(12 * f); top = [i for i in range(n, len(t) - n) if J[i] > .7 * J.max() and J[i] == J[i - n:i + n + 1].max()] or [int(J.argmax())]; return float(z0 - 45 * f + t[top[0]]), float(J.max())      # of near ties the lowest: dirt and shade grow downwards


def measure(S):
    """first guesses for marks.json"""
    c, f = S.c, S.c['k'] / (1.07 if S.c['sex'] == 'male' else 1.); J = c['joints']; M = {}; note = []
    def put(n, got, weak=9):
        z, d = got; M[n] = None if z is None else round(z)
        if z is None or d < weak: note.append(f'{n}: the colours hardly change there; read it yourself with a ruler')
    hip = J['hips'][2]; put('jacket_hem_front', S.edge('front', np.arange(-60, 61, 6) * f, hip - 260 * f, hip + 190 * f)); put('jacket_hem_back', S.edge('back', np.arange(-60, 61, 6) * f, hip - 260 * f, hip + 190 * f))
    leg = np.arange(-24, 25, 4) * f; x = J['shin'][0] * .25 + J['foot'][0] * .75
    for s in ('front', 'back'): put('trouser_hem_' + s, ends(S, s, np.r_[x + leg, -x + leg], 50 * f, 260 * f, (330 * f, 470 * f), f), 1.5)
    h = [M['trouser_hem_' + s] for s in ('front', 'back')]
    if None not in h and abs(h[0] - h[1]) > 60: note.append(f'trouser_hem: {h[0]} in front and {h[1]} behind; one of them is misread, or the drawing differs')
    # the end of the sleeve, along the arm: skin below, cloth above
    A, H = np.array(J['forearm'], float), np.array(J['hand'], float); ax = (H - A) / np.linalg.norm(H - A); L = np.linalg.norm(H - A); t = np.arange(.35 * L, L + 60 * f, 1.5); P = A + t[:, None] * ax; score = []
    for side, sg in (('front', 1), ('back', 1)):
        u = P[:, 0] if side == 'front' else -P[:, 0]; l = np.stack([S.lab[side][S.row(P[:, 2] + 0).astype(int).clip(0, 2159), S.col(u + o, side).astype(int).clip(0, 1279)] for o in (-9, -5, 0, 5, 9)], 1); l = np.median(l, 1); score.append(l)
    l = np.mean(score, 0); hand_ = np.median(l[-int(45 / 1.5):], 0); arm_ = np.median(l[:int(60 / 1.5)], 0); k = np.linalg.norm(l - arm_, axis=1) < np.linalg.norm(l - hand_, axis=1); cut = np.cumsum(np.where(k, 1, -1)).argmax(); M['cuff'] = round(float(P[cut, 2]))
    if np.linalg.norm(hand_ - arm_) < 12: note.append('cuff: sleeve and hand have nearly the same colour; read it yourself')
    return M, note


def axis(V):
    """the middle of the neck, front to back: the circle through the upper edge of the collar, which may stand much higher behind than in front"""
    D = V[np.hypot(V[:, 0], V[:, 1] - np.median(V[V[:, 2] > V[:, 2].max() - 30, 1])) < 170]; mid = float(np.median(D[D[:, 2] > D[:, 2].max() - 30, 1])) - 20
    for _ in range(12):
        d = D[:, :2] - [0, mid]; r = np.hypot(*d.T); a = np.degrees(np.arctan2(d[:, 0], -d[:, 1])); q = []
        for g in range(-175, 180, 10):
            m = (abs(a - g) < 5) & (r > 25) & (r < 125)
            if m.sum() < 5: continue
            p = D[m]; q.append(np.median(p[p[:, 2] > p[:, 2].max() - 4, :2], 0))
        q = np.array(q); w = np.ones(len(q))
        for _ in range(20): (m2, k), *_ = np.linalg.lstsq(np.c_[2 * q[:, 1], np.ones(len(q))] * w[:, None], (q ** 2).sum(1) * w, rcond=None); e = np.sqrt(max(k + m2 ** 2, 1)) - np.hypot(q[:, 0], q[:, 1] - m2); w = 1 / np.sqrt(1 + (e / 4) ** 2)
        if abs(m2 - mid) < .2: break
        mid = mid + .7 * float(m2 - mid)
    return mid


def collar(work, S):
    """the line round the neck where the collar of the bust ends and its shoulders begin -> [[angle (0 in front, 180 behind), height, how far out], ...], the middle of the neck. Going down from its upper edge the collar is steep; the line is in the hollow where it turns outwards."""
    os.chdir(os.path.join(work, 'out')); sys.path.insert(0, HERE); import util; c, _, _ = util.bust(); w = c['clothes_picture']; V = np.asarray(w['V'], float); N = util.vnorm(V, np.asarray(w['T']))
    mid = axis(V); D = V[:, :2] - [0, mid]; r = np.hypot(*D.T); a = np.degrees(np.arctan2(abs(D[:, 0]), -D[:, 1])); on = (N[:, :2] * D).sum(1) > -.1 * r; Z = np.arange(V[r < 130, 2].max(), V[r < 130, 2].max() - 170, -3.); G = np.arange(0, 181, 5); H = np.full((len(G), len(Z)), -1e3); R = np.full_like(H, np.nan)
    for i, g in enumerate(G):
        m = on & (abs(a - g) < 6); near = m & (r < 130)
        if near.sum() < 20: continue
        k = [q for q in range(len(Z)) if V[near, 2].max() - 72 <= Z[q] <= V[near, 2].max() - 3 and (b := m & (abs(V[:, 2] - Z[q]) < 3.5)).any() and not R.__setitem__((i, q), r[b].max())]
        if len(k) < 8: continue
        z, x = Z[k], R[i, k]; H[i, k] = x[0] + (x[-1] - x[0]) * (z[0] - z) / (z[0] - z[-1]) - x; H[i, k[:5]] = H[i, k[18:]] = -1e3      # deepest in the hollow between collar and shoulder
    # the line goes round without jumps: the hollow is looked for in all directions together
    use = np.flatnonzero((H > -1e3).any(1)); step = -.09 * (Z[:, None] - Z[None]) ** 2; best = H[use[0]].clip(None, 25); way = []
    for i in use[1:]: q = best[None] + step; way.append(q.argmax(1)); best = q.max(1) + H[i].clip(None, 25)
    k = [int(best.argmax())]
    for q in way[::-1]: k.append(int(q[k[-1]]))
    k = np.array(k[::-1]); out = np.stack([G[use], Z[k] - 4, [np.nanmin(np.r_[R[i, max(q - 1, 0):q + 2], 999.]) if np.isnan(R[i, q]) else R[i, q] for i, q in zip(use, k)]], 1); ok = out[:, 2] < 900; out = out[ok]
    f = out[:, 0] < 20; q = out[(out[:, 0] >= 30) & (out[:, 0] <= 45)]
    if f.any() and len(q): out[f, 1] = q[:, 1].mean()      # in front it may stand open
    e = np.pad(out[:, 1], 3, 'edge'); out[:, 1] = np.convolve(e, np.array([1, 3, 5, 6, 5, 3, 1]) / 24, 'valid')
    return [[int(g), round(float(z)), round(float(x))] for g, z, x in out if g % 15 == 0], round(mid, 1)


def boots(S, c, M):
    """toe, heel, outline and thickness of the shoes from the outlines in front and at the side"""
    b = c['boot']; toe, heel = np.array(b['toe'], float), np.array(b['heel'], float); L0 = np.linalg.norm(heel - toe); e = (heel - toe) / L0; m = S.mask['left']; low = int(S.row(-60)); rows = np.flatnonzero(m[:low].any(1)); ground = float(S.z(rows.max() + 1)); foot = {s: float(S.z(np.flatnonzero(S.mask[s][:low].any(1)).max() + 1)) for s in ('front', 'back')}
    band = m[int(S.row(ground + 38)):int(S.row(ground))]; cols = np.flatnonzero(band.any(0)); y0, y1 = float(S.u(cols.min(), 'left')), float(S.u(cols.max() + 1, 'left'))
    # the example's own reach in y: its outline is a little wider than the line from toe to heel
    tab = lambda n: np.array(b[n], float); s = np.linspace(0, L0, 80); half = np.interp(s, *tab('half').T); q = np.array([-e[1], e[0]]); q = q if q[0] > 0 else -q; pts = np.vstack([toe + e * s[:, None] + q * half[:, None] * k for k in (-1, 1)]); r = (y1 - y0 - 2 * b.get('welt', 4.5)) / np.ptp(pts[:, 1])
    if not .8 < r < 1.25: print(f'shoes: {y1 - y0:.0f} mm long in the side view, the example {np.ptp(pts[:, 1]):.0f}; look at check.jpg'); r = float(np.clip(r, .8, 1.25))
    fm = S.mask['front'][int(S.row(foot['front'] + 45)):int(S.row(foot['front'] + 4))]; cc = np.flatnonzero(fm.any(0)); x = S.u(cc, 'front'); xl = x[x > 15]; x0, x1 = xl.min(), xl.max(); back = S.mask['back'][int(S.row(foot['back'] + 45)):int(S.row(foot['back'] + 4))]; xb = -S.u(np.flatnonzero(back.any(0)), 'back'); xb = xb[xb > 15]; x0, x1 = (x0 + xb.min()) / 2, (x1 + xb.max()) / 2
    wide = float(np.clip(((x1 - x0) - 2 * b.get('welt', 4.5) - abs(e[0]) * L0 * r) / (np.ptp(pts[:, 0]) - abs(e[0]) * L0), .82, 1.2)); half2 = half * wide; s2 = s * r; pts = np.vstack([toe + e * s2[:, None] + q * half2[:, None] * k for k in (-1, 1)]); sh = np.array([(x0 + x1) / 2 - (pts[:, 0].min() + pts[:, 0].max()) / 2, (y0 + y1) / 2 - (pts[:, 1].min() + pts[:, 1].max()) / 2]); L = L0 * r; toe2 = toe + sh; heel2 = toe2 + e * L
    # upper outline and ground line at the side; the far foot lies behind the near one
    def tall(v):      # top of the lowest part that is thicker than a shadow on the floor
        d = np.diff(np.r_[0, v.astype(int), 0]); a, z = np.flatnonzero(d > 0), np.flatnonzero(d < 0); q = np.flatnonzero(z - a > 12 / S.c['px']); return a[q[-1]] if len(q) else a[-1] if len(a) else len(v)
    ys = np.arange(y0 + 2, y1 - 1, 3.); col = np.round(S.col(ys, 'left')).astype(int); M_ = m[:rows.max() + 1, col]; zt = S.z(np.array([tall(M_[:, i]) for i in range(len(col))])); zb = S.z(rows.max() + 1 - np.argmax(M_[::-1], 0)); st = ((ys - toe2[1]) / e[1]).clip(0, L); hem = min(M['trouser_hem_front'], M['trouser_hem_back']); end = np.flatnonzero(zt > M['trouser_hem_front'] - 12); end = st[end[0]] if len(end) else L * .5
    old = lambda n, k=1.: [[round(x * r, 1), round(y * k, 1)] for x, y in b[n]]; k = (st < end) & (st > 2)
    if k.sum() < 12:      # no outline to follow: the shoe of the example, in the size of the drawn one
        print('shoes: their upper outline could not be read at the side (is the hem of the trousers right?); the shape comes from the example'); st = np.linspace(3, L * .5, 30); k = np.ones(30, bool); zt = np.interp(st / r, *tab('top').T) + ground
    top = [[0, round(float(zt[k][0] - ground) * .82, 1)]] + [[round(float(x), 1), round(float(z - ground), 1)] for x, z in zip(st[k][::3], zt[k][::3])]; last = top[-1]; o = [[x, y] for x, y in old('top') if x > last[0] + 18]; o = [[x, max(y, last[1] * .9) if x < L * .75 else y] for x, y in o]
    k0 = b['shaft']; b2 = dict(b, toe=[round(float(v), 1) for v in toe2], heel=[round(float(v), 1) for v in heel2], half=[[round(x * r, 1), round(y * wide, 1)] for x, y in b['half']], mid=old('mid'), top=top + o, sole=old('sole'), under=old('under'), breast=round(b['breast'] * r, 1))
    J = c['joints']; b2['shaft'] = [round(k0[0] + (heel2[0] + toe2[0] - heel[0] - toe[0]) / 2, 1), round(k0[1] + float(heel2[1] - heel[1]), 1), k0[2], k0[3]]; b2['height'] = round(max(M['trouser_hem_front'], M['trouser_hem_back']) + 24); b2['hem'] = round(hem + 4 - 12 * (c['sex'] == 'male')); return b2, ground


def colours(S, c, M):
    """colours that the neighbours of a part have and the part itself has not: char.json "not" """
    zc, zt = min(M['jacket_hem_front'], M['jacket_hem_back']), max(M['jacket_hem_front'], M['jacket_hem_back']); hl, hh = min(M['trouser_hem_front'], M['trouser_hem_back']), max(M['trouser_hem_front'], M['trouser_hem_back']); k = c['k']; J = c['joints']; got = {}
    def take(n, z0, z1, u0, u1, side=('front', 'back')):
        q = []
        for s in side:
            r0, r1 = int(S.row(z1)), int(S.row(z0))
            for sg in (1, -1):
                a, b = sorted((int(S.col(u0 * sg, s)), int(S.col(u1 * sg, s)))); m = S.mask[s][r0:r1, a:b]; q.append(S.lab[s][r0:r1, a:b][m])
        got[n] = np.vstack(q)[::7]
    take('coat', zt + 25, c['joints']['chest'][2], 0, 110 * k); take('trousers', hh + 25, zc - 25, J['shin'][0] - 25, J['shin'][0] + 25); take('boot', 25, hl - 20, J['foot'][0] - 25, J['foot'][0] + 25); H = np.array(J['hand'], float); take('skin', H[2] - 75 * k, H[2] - 25 * k, H[0] - 15, H[0] + 20)
    box = lambda q, lo=4, hi=96, pad=(3, 1.5, 1.5): [v for i in range(3) for v in (float(np.percentile(q[:, i], lo)) - pad[i], float(np.percentile(q[:, i], hi)) + pad[i])]; inside = lambda q, b: np.mean([(q[:, 0] > b[0]) & (q[:, 0] < b[1]) & (q[:, 1] > b[2]) & (q[:, 1] < b[3]) & (q[:, 2] > b[4]) & (q[:, 2] < b[5])]); out = {n: [] for n in ('coat', 'trousers', 'boot')}; said = []
    for part, other, lim in (('coat', 'trousers', dict(to=zt + 70 * k)), ('trousers', 'coat', {'from': zc - 70 * k}), ('trousers', 'boot', dict(to=hh + 40 * k)), ('boot', 'trousers', {'from': hl - 45 * k})):
        b = box(got[other]); share = inside(got[part], b)
        for _ in range(6):      # narrower, until the part itself has next to none of it
            if share < .02: break
            mid = [np.median(got[other][:, i]) for i in range(3)]; b = [mid[i // 2] + (v - mid[i // 2]) * .75 for i, v in enumerate(b)]; share = inside(got[part], b)
        if share < .05: out[part].append(dict(lab=[round(v, 1) for v in b], open=4, grow=4, **{q: round(v) for q, v in lim.items()}))
        else: said.append(f'{part} and {other} have the same colours')
    # paint_suit.py keeps skin and brass off the jacket by fixed limits; a jacket that lies within them is told from the skin by the two colours themselves
    q, w = got['coat'], got['skin']; tell = None; mid = lambda q: [round(float(v), 1) for v in np.median(q, 0)]
    if np.mean((q[:, 1] > 11) & (q[:, 0] > 38) & (q[:, 2] > 8)) > .05 or np.mean((q[:, 2] > 19) & (q[:, 0] > 30)) > .2:
        w = w[(w[:, 1] > 5) & (w[:, 2] > 5)] if np.mean((w[:, 1] > 5) & (w[:, 2] > 5)) > .3 else w; tell = dict(skin=mid(w), coat=mid(q)); a, b = (np.array(tell[n][1:]) / max(tell[n][0], 8) for n in ('skin', 'coat')); d = float(np.hypot(*(a - b)))
        if d < .15: tell = None; said.append('coat and skin have nearly the same colour: look at the painted jacket')
    return {k: v for k, v in out.items() if v}, said, tell


def read(a):
    S = Sheet(a.work); c = S.c
    if c.get('kind') == 'gown': die('for a gown the settings come first and the design is painted over the finished shape: change "gown" in ref/char.json, run "new --again" or gown.py, and paint; there is nothing to read')
    f = os.path.join(a.work, 'marks.json'); old = load(f) if os.path.exists(f) else {}; M, note = measure(S)
    for k, v in old.get('fixed', {}).items(): M[k] = v
    ring, mid = collar(a.work, S); M['collar'] = old.get('fixed', {}).get('collar', ring)
    if None in M.values(): die('marks.json: ' + ', '.join(k for k, v in M.items() if v is None) + ' could not be read; put it under "fixed"')
    save(dict(marks=M, fixed=old.get('fixed', {}), notes=note), f)
    L = np.array(M['collar'], float); front, back, half = (float(L[L[:, 0] < 40, 1].min()), float(L[L[:, 0] > 140, 1].max()), float((L[:, 2] * np.sin(np.radians(L[:, 0]))).max()))
    c['wear'] = dict(ring=[q[:2] for q in M['collar']], middle=mid, half=round(half), neck=round(float(L[:, 1].max()) + 18), thick=2, tuck=10, under=2.5); c['hem'] = round(front - 52); c['suit'].update(top=round(back + 54), collar=round(front - 6), shoulder=round(half), hem=min(M['trouser_hem_front'], M['trouser_hem_back']))
    J = c['joints']; A, H = np.array(J['forearm'], float), np.array(J['hand'], float); ax = (H - A) / np.linalg.norm(H - A); t = (M['cuff'] - A[2]) / ax[2]; at = A + ax * t; c['cuff'] = dict(at=[round(float(v), 1) for v in at], axis=[round(float(v), 4) for v in ax]); c['suit']['wrist'] = round(M['cuff'] - 44)
    c['inside'] = True
    c['waist'] = [[-140, M['jacket_hem_front']], [110, M['jacket_hem_back']]]; b, ground = boots(S, c, M); y = [c['boot']['shaft'][1] - 55, c['boot']['shaft'][1] + 55]; c['suit']['hemline'] = [[round(b['shaft'][1] - 55), M['trouser_hem_front']], [round(b['shaft'][1] + 55), M['trouser_hem_back']]]; c['boot'] = b
    z1 = c['top'] - 1380 * c['px']; c['side'] = [round(z1 + 25), round(z1 + 85)]; c['not'], said, tell = colours(S, c, M); c.pop('tell', None); c.update(dict(tell=tell) if tell else {}); c['ground'] = round(ground, 1); c['band'] = 20; c['leather'] = [.9, 0]
    save(c, os.path.join(a.work, 'ref', 'char.json')); sync(a.work); draw(a.work, S, c, M)
    print('marks:', json.dumps(M)); print(*['Note: ' + n for n in note + said], sep='\n') if note + said else None; print(f'ground of the design at {ground:.0f} mm\nLook at {a.work}/check.jpg: red lines on the hems, the end of the sleeve and the lower edge of the collar, green outline round the shoes. Put corrections under "fixed" in {f} and run "read" again.')


def draw(work, S, c, M):
    im = S.im.copy(); d = ImageDraw.Draw(im); X = dict(front=0, left=1280, back=2560); P = lambda u, z, s: (float(S.col(u, s)) + X[s], float(S.row(z))); red, green = (230, 20, 40), (0, 170, 80)
    def line(q, s, col=red, w=4): d.line([P(u, z, s) for u, z in q], fill=col, width=w)
    k = c['k']; x = c['joints']['foot'][0]
    for s in ('front', 'back'): z = M['jacket_hem_' + s]; line([(-190 * k, z), (190 * k, z)], s); z = M['trouser_hem_' + s]; [line([(g * x - 75, z), (g * x + 75, z)], s) for g in (1, -1)]; L = [(r * np.sin(np.radians(q)), z) for q, z, r in M['collar'] if (q <= 90) == (s == 'front') or q == 90]; [line([(g * u, z) for u, z in L], s) for g in (1, -1)]
    line([(-140, M['jacket_hem_front']), (110, M['jacket_hem_back'])], 'left'); line(c['suit']['hemline'], 'left'); at, ax = np.array(c['cuff']['at']), np.array(c['cuff']['axis']); n = np.array([-ax[2], ax[0]]); n = n / np.linalg.norm(n)
    for s, g in (('front', 1), ('front', -1), ('back', 1), ('back', -1)): line([(g * (at[0] + n[0] * r), at[2] + n[1] * r) for r in (-48, 48)], s)
    b = c['boot']; toe, heel = np.array(b['toe']), np.array(b['heel']); L = np.linalg.norm(heel - toe); e = (heel - toe) / L; q = np.array([-e[1], e[0]]); q = q if q[0] > 0 else -q; s_ = np.linspace(0, L, 60); g_ = c['ground']; top = np.interp(s_, *np.array(b['top'], float).T); line([(toe[1] + e[1] * s, z + g_) for s, z in zip(s_, top)], 'left', green, 3); sole = np.interp(s_, *np.array(b['sole'], float).T); line([(toe[1] + e[1] * s, z + g_) for s, z in zip(s_, sole)], 'left', green, 3); h = np.interp(s_, *np.array(b['half'], float).T); p = np.vstack([toe + e * s_[:, None] + q * h[:, None] * j for j in (-1, 1)]); [line([(g * v, 0), (g * v, 60)], 'front', green, 3) for g in (1, -1) for v in (p[:, 0].min(), p[:, 0].max())]
    im = im.crop((0, 0, 3840, 2160)); im.resize((1920, 1080), Image.LANCZOS).save(os.path.join(work, 'check.jpg'), quality=90)
    feet = [im.crop((int(P(-230 * k, 0, 'front')[0]), int(S.row(260)), int(P(230 * k, 0, 'front')[0]), 2160)), im.crop((int(P(-220 * k, 0, 'left')[0]), int(S.row(260)), int(P(220 * k, 0, 'left')[0]), 2160))]; neck = [im.crop((int(P(-150, 0, s)[0]), int(S.row(c['bust'] - 40)), int(P(150, 0, s)[0]), int(S.row(c['bust'] - 260)))) for s in ('front', 'back')]; q = feet + neck; h = 520; q = [i.resize((int(i.width * h / i.height), h), Image.LANCZOS) for i in q]; o = Image.new('RGB', (sum(i.width for i in q), h)); x = 0
    for i in q: o.paste(i, (x, 0)); x += i.width
    o.save(os.path.join(work, 'check_close.jpg'), quality=90)


def even(work):
    """the side picture gets the background of the design, where a white zip or shoe was told from it by a coloured one"""
    from skimage.color import rgb2lab; ref = os.path.join(work, 'ref'); f = os.path.join(ref, 'side.jpg'); a, d = (np.asarray(Image.open(os.path.join(ref, n + '.jpg')).convert('RGB'), float) / 255 for n in ('side', 'design')); sky = np.median(d[:60, 1280:2560].reshape(-1, 3), 0); old = np.median(a[:40].reshape(-1, 3), 0); q = rgb2lab(np.stack([sky, old])[None])[0]
    if np.linalg.norm(q[0] - q[1]) > 9: m, _ = ground.figure(a); Image.fromarray((ground.paint(a, m, sky * 255) * 255 + .5).astype('u1')).save(f, quality=95, subsampling=0); sync(work); print('ref/side.jpg: the background is now that of the design')


def make(a):
    c = load(os.path.join(a.work, 'ref', 'char.json'))
    for n, s in (('design', (3840, 2160)), ('side', (1200, 2160)), ('hand', (2048, 2048))): jpg(a.work, n, s)
    even(a.work)
    sh = os.path.join(HERE, 'make_gown.sh' if c.get('kind') == 'gown' else 'make_suit.sh'); r = subprocess.run(['bash', sh, load(os.path.join(a.work, 'work.json'))['blend'], os.path.join(a.work, 'bust.glb'), os.path.join(a.work, 'ref'), os.path.join(a.work, 'out')], env=dict(os.environ, PY=sys.executable))
    if r.returncode: die('stopped; the last step above has its log in out/log_*.txt')


def show(a):
    c = load(os.path.join(a.work, 'ref', 'char.json')); r = subprocess.run([sys.executable, os.path.join(HERE, 'show.py'), os.path.join(a.work, 'out', c['name'] + '_web.glb'), os.path.join(a.work, 'ref', 'design.jpg'), a.work, str(a.samples)], capture_output=True, text=True)
    print(r.stdout[-600:] if r.returncode == 0 else r.stdout[-800:] + r.stderr[-1500:]); sys.exit(r.returncode)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); q = p.add_subparsers(dest='do', required=True)
    n = q.add_parser('new'); n.add_argument('work'); n.add_argument('--bust', required=True); n.add_argument('--sex', choices=('male', 'female'), required=True); n.add_argument('--height', type=float); n.add_argument('--kind', choices=('suit', 'gown'), default='suit'); n.add_argument('--name', default='figure'); n.add_argument('--blend'); n.add_argument('--again', action='store_true')
    for s in ('plain', 'views', 'hand', 'read', 'make'): q.add_parser(s).add_argument('work')
    s = q.add_parser('show'); s.add_argument('work'); s.add_argument('--samples', type=int, default=16); a = p.parse_args(); a.work = os.path.abspath(a.work); globals()[a.do](a)
