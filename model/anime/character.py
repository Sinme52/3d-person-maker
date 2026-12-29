"""python model/anime/character.py character.json out.vrm [light|standard|fine]

A figure from one settings file: hair and clothes are simulated on its body (strands.py, sewing.py); the face is the courier's with changes (looks.py), hands and boots are hers.

  body: factors for sewing.Shape (legs, trunk, shoulders, waist, hips, chest, deep, arms, thighs, hands; sewing.BUILD)
  face: how it differs from the courier's (looks.py: head, eyes, brows, nose, mouth, ears, colours, rosy, marks)
  hair: name of a file in styles/ or the style itself; clip: true for the courier's hair clip and the curl on top
  parts: hand-made parts to keep: jacket, sleeve, collar, neckerchief, skirt, legs, boots, hands
  hair_colours: lit, dark, glint, line, and outline for the line round the locks
  tights: their colour; bells: little round bells on the ears or in the hair (see bells)
  clothes: garments, inner ones first (see sewing.py), each with colour, shade, line, and
    trims: [[mm from the hem, width, colour], ...], band / cuff / neckband: [height, colour]
    a pullover also: sleeve_ease, sleeve_slack (room in the sleeves), sleeve_trims, ribs and sleeve_ribs (how many ribs go round the trims)
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
import body, build, face, hair, looks, paint, sewing, strands, vrm
import skeleton as sk
from shape import *
from sim import Body

HERE = os.path.dirname(os.path.abspath(__file__)); SWAY = dict(light=(4, 2), standard=(8, 2), fine=(12, 3)); hexa = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)


def skirt_chains(G, name, count, joints, shape):
    """Swaying bones down the skirt -> joints, and the weights of its points."""
    n, m = G.shape[:2]; mid = G[:, 0].mean(0); a = np.arctan2(G[:, :, 0] - mid[0], -(G[:, :, 1] - mid[1])); top, hem = G[0, 0, 2] - 46, G[:, -1, 2].mean(); smooth = gaussian_filter1d(G, n / 60, axis=0, mode='wrap'); out = []
    for j in range(count):
        at = 2 * np.pi * (j + .5) / count; i = np.argmin(abs((a[:, -1] - at + np.pi) % (2 * np.pi) - np.pi)); z = np.linspace(top - 5, hem, joints + 1); out.append(sk.chain(f'{name}{j}', [[np.interp(-q, -smooth[i, :, 2], smooth[i, :, c]) for c in (0, 1)] + [q] for q in z], ('left' if at < np.pi else 'right') + 'UpperLeg'))
    thigh = float(shape.z(sk.HIP[2]) - shape.z(sk.KNEE[2]))

    def bones(V):
        k = np.clip((top - V[:, 2]) / (top - hem), 0, 1); x = (np.arctan2(V[:, 0] - mid[0], -(V[:, 1] - mid[1])) / (2 * np.pi) * count - .5) % count; i = np.floor(x).astype(int) % count; f = x - np.floor(x); f = f * f * (3 - 2 * f); down = np.clip((top - V[:, 2]) / thigh, 0, 1); leg = .5 * step(.02, .36, down); l = step(-62, 62, V[:, 0]); sway = step(0, .14 * 330 / max(top - hem, 60), k); w = {'hips': (1 - sway) * (1 - leg), 'leftUpperLeg': leg * l, 'rightUpperLeg': leg * (1 - l)}
        r = sway * (1 - leg); parts = []; rest = r
        for q in range(1, joints): lo = step(q / joints - .12, q / joints + .12, k); parts.append(rest - r * lo); rest = r * lo
        parts.append(rest)
        for j in range(count):
            m_ = (i == j) * (1 - f) + ((i + 1) % count == j) * f
            for q in range(joints): w[f'{name}{j}_{q}'] = m_ * parts[q]
        return list(w.items())
    return out, bones


def cloth(P, name, G, mat, bones, thick=2.6, uv=None, middle=None, inside=None, seam=.98, lined=True):
    """A simulated tube of cloth as a part; shaded by its folds, not by its triangles."""
    n, m = G.shape[:2]; uv = np.stack(np.broadcast_arrays((np.arange(n) / n)[:, None] * .98 + .01, (np.linspace(0, 1, m) * .98 + .01)[None]), -1) if uv is None else uv; C = G.mean(0)
    p = body.shell(P, name, G, mat, bones, uv, thick, True, seam=seam, inside=inside, hollow=lambda V: np.repeat((C if middle is None else middle + 0 * C)[None], n, 0).reshape(-1, 3) * ([1, 1, 1] if middle is None else [1, 1, 0]) + (0 if middle is None else V * [0, 0, 1]))
    if not lined:                                                # nobody sees the inside: only the outer face is kept
        o = n * m; F = p['F'][~((p['F'] >= o) & (p['F'] < 2 * o)).any(1)]; k, F = np.unique(F, return_inverse=True); p.update(V=p['V'][k], N=p['N'][k], uv=p['uv'][k], F=F.reshape(-1, 3), bones=[(b, w[k]) for b, w in p['bones']]); p.pop('outside')
    return p


def ring(P, name, G, row, to, high, colour, bones, out=3., mat='trim', rows=4):
    """A knitted band that goes on from the edge of a garment. to: direction."""
    e = gaussian_filter1d(G[:, row], len(G) / 60, axis=0, mode='wrap'); c = e.mean(0); to = norm(np.asarray(to, float)); r = norm((e - c) - ((e - c) @ to)[:, None] * to); t = np.linspace(0, 1, rows); k = -4 + (high + 4) * t; R = np.stack([e + to * a + r * (out * np.sin(np.pi * np.clip(q, .12, .88)) - .5) for a, q in zip(k, t)], 1)
    return body.shell(P, name, R, mat, bones, np.tile(colour, (R.shape[0] * rows, 1)), 3, True, hollow=lambda V: np.repeat((c + to * k[:, None])[None], len(e), 0).reshape(-1, 3))


def arms(P, sleeve=0.):
    """Bare arms under short sleeves, down into the hands. They begin a hand's width inside the sleeve: higher up they would only show through at the armpit when the arm is lifted."""
    t0 = max(1.12 * (.18 + .82 * sleeve) - .32, 0); C = curve([sk.SHO, (sk.SHO + sk.ELB) / 2, sk.ELB, (sk.ELB + sk.WRI) / 2, sk.WRI - sk.HAND * 18], 200); t = np.linspace(t0, 1, 22); C = np.stack([np.interp(t, np.linspace(0, 1, 200), C[:, i]) for i in range(3)], 1); G = body.limb([(q, a, b) for q, a, b in zip(C, np.interp(t, [0, .5, .72, 1], [30, 26, 24, 16.8]), np.interp(t, [0, .5, .72, 1], [32, 27, 25, 20.6]))], 18); V = G.reshape(-1, 3)
    body.mirrored(P, P.add('arm.L', V, outward(V, grid(18, 22, True), V - np.tile(C, (18, 1))), 'skin', body.arm_bones(V), uv=face.plain_uv(len(V))))


def fabric(G, g, size=(1024, 1024)):
    """Picture of a garment: its colour, its deepest folds drawn as lines and flat shadow, its trims."""
    c = np.tile(hexa(g['colour']), (size[1], size[0], 1)); dark, line = hexa(g['shade']), hexa(g['line']); mix = lambda c, m, q: c * (1 - m[..., None]) + q * m[..., None]
    far = np.linalg.norm(np.diff(G, axis=1), axis=2).mean(0).sum(); up = (1 - (np.arange(size[1]) + .5) / size[1])[:, None] * far + np.zeros((size[1], size[0]))
    ribs = g.get('ribs'); across = (np.arange(size[0]) + .5) / size[0] * (ribs or 1) % 1
    for a, w, q in g.get('trims', ()):
        m = np.clip((w / 2 - abs(up - a - w / 2)) * 2 + .5, 0, 1); c = mix(c, m, hexa(q))
        if ribs: c = mix(c, m * (abs(across - .5) < .06), hexa(q) * .72)      # knitted: lines between the ribs
    if not g.get('pleats'): k = g.get('sharp', .02); c = mix(c, sewing.creases(G, size, k) * .9, dark); c = mix(c, sewing.creases(G, size, k * 3) * .5, line)
    return Image.fromarray(c.clip(0, 255).round().astype('uint8'))


def pleats(on, G, g, w=160, h=1024):
    """Picture of one knife pleat, its face on the left and the folded-back side on the right."""
    c = np.tile(hexa(g['colour']), (h, w, 1)); x = (np.arange(w) + .5) / w; far = np.linalg.norm(np.diff(G, axis=1), axis=2).mean(0).sum(); up = (1 - (np.arange(h) + .5) / h) * far
    for a, q, k in g.get('trims', ()): c[(up > a) & (up < a + q)] = hexa(k)
    c[:, (x > .455) & (x < .48)] *= hexa(g['shade']) / np.maximum(hexa(g['colour']), 1); c[:, x > .62] = hexa(g['shade']); return Image.fromarray(c.clip(0, 255).round().astype('uint8'))


def bells(P, given, ear, uv):
    """Round little bells on a link, hanging from the ear lobes or from any point of the head: [{at: 'ears' or [x, y, z], r, drop, colour, slit, both}], mm on the courier's head."""
    for i, g in enumerate(given):
        lobes = isinstance(g['at'], str); r = g.get('r', 7.); drop = g.get('drop', 6.); low = ear[np.argmin(ear[:, 2])]; at = np.array([low[0] + 6., low[1], low[2] + 3.]) if lobes else np.array(g['at'], float); c = at - [0, 0, drop + r]; a = np.arange(20) / 20 * 2 * np.pi
        e = np.radians([-89.9, -70, -50, -30, -14, -9, -8.5, 8.5, 9, 14, 30, 50, 70, 89.9]); k = r * np.array([1, 1, 1, 1, 1, 1, 1.16, 1.16, 1, 1, 1, 1, 1, 1]); o = np.stack([np.cos(a), np.sin(a)], -1); ball = np.stack(np.broadcast_arrays(o[:, None, 0] * np.cos(e) * k, o[:, None, 1] * np.cos(e) * k, r * np.sin(e)), -1).reshape(-1, 3)
        link, F = tube(np.array([at, (at + c + [0, 0, r]) / 2, c + [0, 0, r - .5]]), np.full(3, r * .13 + .3), np.full(3, r * .13 + .3), [0, -1., 0], 8); y = np.array([-1, 1.]) * r * .09; z = np.radians(np.linspace(-80, -16, 6)); slit = np.array([[x, -np.sqrt(max(1 - np.sin(b) ** 2, 0)) * r * 1.03, np.sin(b) * r * 1.03] for x in y for b in z])      # the slit is a dark strip on the lower half, in front
        for m in ((1, -1) if g.get('both', lobes) else (1,)):
            f = np.array([m, 1, 1]); n = f'bell{i}' + ('.L' if m > 0 else '.R')
            for q, V, F_, N, col, line in (('', c + ball, grid(20, 14, True), ball, g['colour'], True), ('_link', link, F, normals(link, F), g['colour'], False), ('_slit', c + slit, grid(2, 6), slit, g.get('slit', '#3a2412'), False)):
                V, N = V * f, norm(N * f); P.add(n + q, V, outward(V, F_, N), 'trim', 'head', 'Hair', N, np.tile(uv(col), (len(V), 1)), line=line)


def make(c, level='standard', out=None, report=print):
    if isinstance(c, str): c = json.load(open(c))
    with looks.worn(c.get('face')): return _make(c, level, out, report)


def _make(c, level, out, report):
    """c: settings. -> parts, pictures, bones and what is needed to move it all."""
    t0 = time.time(); keep = dict(sk.BONES); shape = sewing.Shape(**c.get('body', {})); st = c['hair'] if isinstance(c['hair'], dict) else json.load(open(f"{HERE}/styles/{c['hair']}.json")); st = strands.grade(st, level); P, H, note = Parts(), Parts(), {}; chains = body.chains(); on = c.get('parts', ['hands', 'boots'])
    face.build(H); [getattr(body, n)(P) for n in ('jacket', 'sleeve', 'collar', 'neckerchief', 'skirt', 'legs', 'boots', 'hands') if n in on]
    short = [g.get('sleeve', 1) for g in c.get('clothes', ()) if g['kind'] == 'top']
    if short and max(short) < .95: arms(P, max(short))
    used = [k for k in chains if (k[0].startswith('skirt') and 'skirt' in on) or (k[0].startswith('scarf') and 'neckerchief' in on)]
    for k in chains:
        if k not in used: [sk.BONES.pop(b) for b in k]
    if c.get('clip'):
        q, own = Parts(), dict(sk.BONES); hair.chains(); hair.build(q); sk.BONES.clear(); sk.BONES.update(own); clip = [p for p in q if p['name'] == 'clip']; curl = [dict(p, bones=[('head', np.ones(len(p['V'])))], uv=np.tile([1 - .5 / strands.CELLS[0], 1 - .5 / strands.CELLS[1]], (len(p['V']), 1))) for p in q if p['name'] == 'hair_curl']
    # everything so far was made in the courier's size
    for p in [*P, *H]:                                           # neck and shoulders are one skin with the face
        sewing.dressed(shape, p, sewing.limb_of(p['name']) if any(p is q for q in P) else None)
    for b, (h, up) in list(sk.BONES.items()): sk.BONES[b] = (shape(h, sewing.limb_of(b)), up)
    limb = dict(legs='leg', shoulders='arm'); hold = [dict(q, a=shape(np.array(q['a'], float), limb.get(q['name'])), b=shape(np.array(q['b'], float), limb.get(q['name'])), r=q['r'] * dict(legs=shape.leg(700.), shoulders=shape.arm(.2)).get(q['name'], 1.)) for q in body.colliders()]
    # clothes
    t1 = time.time(); skin = Body.of(sewing.figure(shape) + [(p['V'], p['F']) for p in P if p['name'].split('.')[0] in ('boot', 'jacket', 'sleeve', 'collar')], 5.); mats, images, colours, made = dict(build.MATS), {}, ['#ffffff'], []; tone = lambda k: (colours.append(k) if k not in colours else None, [(colours.index(k) + .5) / 16, .5])[1]; first = lambda w, limb=None: (lambda V: w(shape.undo(V, limb)))
    for i, g in enumerate(c.get('clothes', ())):
        mat = f'cloth{i}'; mats[mat] = dict(image=mat, two=g['kind'] == 'skirt' and level == 'light', shade=g.get('dusk', '#b0a8bc'), line=g['line'], width=1.15, shift=.08, toony=.95); n0 = len(P)
        if g['kind'] == 'skirt':
            G, at = sewing.skirt(g, skin, level, shape); k, w = skirt_chains(G, f'skirt{i}x', *SWAY[level], shape); used += k; nu, nv = G.shape[:2]; mid = np.array([0, -20., 0])
            if g.get('pleats'): uv = np.stack(np.broadcast_arrays((.02 + .46 * at)[:, None], (np.linspace(0, 1, nv) * .98 + .01)[None]), -1); cloth(P, mat, G, mat, w, 3, uv, mid, (.75, .5), None, level != 'light'); images[mat] = pleats(at, G, g)
            else: cloth(P, mat, G, mat, w, 3, None, mid, lined=level != 'light'); images[mat] = fabric(G, g)
            if g.get('band'): ring(P, mat + '_band', G, 0, [0, 0, 1], g['band'][0], tone(g['band'][1]), first(lambda V: body.trunk(V[:, 2])), 2.5)
        elif g['kind'] == 'trousers':
            G = sewing.trousers(g, skin, level, shape); p = cloth(P, mat + '.L', G, mat, first(body.leg_bones, 'leg'), 2.4, lined=False); body.mirrored(P, p); images[mat] = fabric(G, g)
            if g.get('band'): V = np.concatenate([G[:G.shape[0] // 2 + 1], (G[:G.shape[0] // 2 + 1] * [-1, 1, 1])[::-1][1:-1]]); ring(P, mat + '_band', V, 0, [0, 0, 1], g['band'][0], tone(g['band'][1]), first(lambda V: body.trunk(V[:, 2])), 2.5)
            if g.get('cuff'): p = ring(P, mat + '_cuff.L', G, -1, G[:, -1].mean(0) - G[:, -3].mean(0), g['cuff'][0], tone(g['cuff'][1]), first(body.leg_bones, 'leg'), 3); body.mirrored(P, p)
        else:
            T, S = sewing.top(g, skin, level, shape); spine = first(lambda V: body.trunk(V[:, 2])); arm = first(body.arm_bones, 'arm'); cloth(P, mat, T, mat, spine, 2.6, None, np.array([0, -16., 0]), lined=False); images[mat] = fabric(T, g); p = cloth(P, mat + '_sleeve.L', S, mat + 's', arm, 2.2, lined=False); body.mirrored(P, p); images[mat + 's'] = fabric(S, dict(g, trims=g.get('sleeve_trims', []), ribs=g.get('sleeve_ribs'))); mats[mat + 's'] = dict(mats[mat], image=mat + 's')
            if g.get('neckband'): q = T[:, 0]; ring(P, mat + '_neck', T, 0, np.array([0, -.25, 1.]), g['neckband'][0], tone(g['neckband'][1]), spine, 2.5)
            if g.get('band'): ring(P, mat + '_band', T, -1, [0, 0, -1], g['band'][0], tone(g['band'][1]), spine, 2.5)
            if g.get('cuffs'): p = ring(P, mat + '_cuff.L', S, -1, shape(sk.WRI, 'arm') - shape(sk.ELB, 'arm'), g['cuffs'][0], tone(g['cuffs'][1]), arm, 3); body.mirrored(P, p)
        skin = skin + Body.of([(p['V'], p['F'][p['outside'][p['F']].all(1)] if 'outside' in p else p['F']) for p in P[n0:]], 6.); made += P[n0:]
    t2 = time.time()
    # hair: worked out where the courier's head is, then moved up or down with this one's
    th, t = np.meshgrid(np.linspace(-np.pi, np.pi, 181)[:-1], np.linspace(0, face.T_[-1], 150), indexing='ij'); V = face.shell(th, t).reshape(-1, 3); F = outward(V, grid(180, 150, True), V - np.tile(face.shell(np.zeros(150), np.linspace(0, face.T_[-1], 150)) * [0, 0, 1], (180, 1)))
    locks = strands.settle(st, Body.of([(shape(V) - shape.lift, F), *((p['V'] - shape.lift, p['F']) for p in H if p['name'].startswith('ear.'))], 4.) + Body(skin.V - shape.lift, skin.N)); move = strands.tuck(st, next(p['V'] for p in H if p['name'] == 'ear.L') - shape.lift, shape(V) - shape.lift); strands.tucked(locks, st, move); own = set(sk.BONES); q = Parts(); face_ = Parts([dict(p, V=p['V'] - shape.lift) for p in H]); strands.cap(q, st, move); joints = strands.mesh(q, locks, st); strands.bands(q, st, tone); bells(q, c.get('bells', ()), next(p['V'] for p in face_ if p['name'] == 'ear.L'), tone); names = tuple(f"hair_{g['name']}" for g in st['groups'] if g['name'].startswith('fringe'))
    for p in face.brows_over(q, face_, names): p['bones'] = [('head', np.ones(len(p['V'])))]
    if c.get('clip'): q += seat(clip, q) + curl
    for p in q: p['V'] = p['V'] + shape.lift
    strands.nape(q, st, shape)
    for b in set(sk.BONES) - own: sk.BONES[b] = (sk.BONES[b][0] + shape.lift, sk.BONES[b][1])
    t3 = time.time(); allp = Parts([*H, *q, *P]); tones = {**paint.HAIR, **st.get('colours', {}), **c.get('hair_colours', {})}; mats['hair'] = dict(mats['hair'], line=tones.get('outline', mats['hair']['line'])); im = strands.picture(locks, st, tones, tuple(int(2400 * dict(light=.5, standard=1, fine=1)[level]) for _ in range(2))); part = {p['name']: p for p in P}; skinned = paint.skin()
    images.update(skin=skinned, skin_dusk=paint.dusk(skinned, paint.SHADOW), eye=paint.eyes(), ink=paint.card(['#0d0a10', *(c.get('brow', ['#4b3338', '#6f6884'])), c.get('brow', ['', '#6f6884'])[1]]), mouth=paint.card(['#8c3a40', '#e88a86', '#fbf6f4', '#e88a86']), hair=im, hair_dusk=paint.dusk(im, tones['dark'], .1), trim=Image.fromarray(np.repeat(np.repeat(np.array([hexa(k) for k in (colours + ['#ffffff'] * 16)[:16]])[None], 8, 0), 16, 1).astype('uint8')))
    more = dict(clip=paint.envelope, jacket=lambda: paint.jacket(part['jacket']), sleeve=lambda: paint.sleeve(part['sleeve.L']), navy=paint.navy, skirt=paint.skirt, tights=lambda: paint.tights(c.get('tights')), boot=paint.boot, scarf=paint.scarf); mats['trim'] = dict(image='trim', shade='#b0a8bc', line='#1c1826', width=1.15, shift=.1, toony=.95)
    seen = {p['mat'] for p in allp}; images.update({k: f() for k, f in more.items() if k in seen}); images = {k: v for k, v in images.items() if any(k in (mats[m].get('image'), mats[m].get('dusk')) for m in seen)}
    springs = [dict(name=k[0][:-2], joints=k, **(dict(stiffness=1.1, gravity=.18, drag=.45, radius=14, colliders=('legs',)) if k[0].startswith('skirt') else dict(stiffness=.9, gravity=.25, drag=.4, radius=6, colliders=('chest',)))) for k in used] + [dict(name=k[0][:-2], joints=k, stiffness=1.6 if 'fringe' in k[0] else 1.1, gravity=.08, drag=.45, radius=9, colliders=('head', 'neck', 'chest', 'shoulders')) for k in joints]
    tri = lambda L: int(sum(len(p['F']) for p in L)); info = dict(level=level, cloth_seconds=round(t2 - t1, 1), hair_seconds=round(t3 - t2, 1), locks=len(locks), hair_triangles=tri(q), cloth_triangles=tri(made), hair_bones=2 * len(joints), skirt_bones=sum(len(k) - 1 for k in used if k[0].startswith('skirt')))
    scene = dict(parts=allp, mats=mats, images=images, springs=springs, colliders=hold, bones=dict(sk.BONES), locks=locks, shape=shape, skin=skin, info=info)
    if out: info.update(vrm.write(out, allp, mats, images, springs, hold)); info['seconds'] = round(time.time() - t0, 1); report(json.dumps(info))
    sk.BONES.clear(); sk.BONES.update(keep); return scene


def seat(clip, hairs):
    """The clip turned to the slope of the hair under it and moved out until no lock comes through."""
    V = np.vstack([p['V'] for p in clip]); c = V.mean(0); d = norm(c - strands.MID); own = np.linalg.svd(V - c, full_matrices=False)[2][2]; own = own * np.sign(own @ d)
    a = norm(np.cross(own, [0, 0, 1])); b = np.cross(own, a); big = max(np.ptp((V - c) @ a), np.ptp((V - c) @ b)) / 2
    q = np.vstack([np.vstack([p['V'], p['V'][p['F']].mean(1), (p['V'][p['F']] * [[[.7], [.15], [.15]]]).sum(1), (p['V'][p['F']] * [[[.15], [.7], [.15]]]).sum(1), (p['V'][p['F']] * [[[.15], [.15], [.7]]]).sum(1)]) for p in hairs if p['name'].startswith('hair_')]) - c
    x, y, h = q @ a, q @ b, q @ own; on = (abs(x) < big) & (abs(y) < big) & (abs(h) < 40); x, y, h = x[on], y[on], h[on]
    cell = np.floor(x / 4).astype(int) * 1000 + np.floor(y / 4).astype(int); top = np.array([np.flatnonzero(cell == k)[np.argmax(h[cell == k])] for k in np.unique(cell)]); x, y, h = x[top], y[top], h[top]
    s = np.linalg.lstsq(np.stack([x, y, np.ones(len(x))], -1), h, rcond=None)[0]; to = norm(own - a * s[0] - b * s[1]); v = np.cross(own, to); k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); R = np.eye(3) + k + k @ k / (1 + own @ to)
    out = np.max((np.stack([x, y, h], -1) @ np.stack([a, b, own])) @ to); low = ((V - c) @ own).min()
    return [dict(p, V=(p['V'] - c) @ R.T + c + to * (out - low - 1.), **({'N': p['N'] @ R.T} if p.get('N') is not None else {}), bones=[('head', np.ones(len(p['V'])))]) for p in clip]



if __name__ == '__main__':
    make(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 else 'standard', sys.argv[2] if len(sys.argv) > 2 else 'figure.vrm')
