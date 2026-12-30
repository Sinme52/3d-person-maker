"""A full body of this project (realistic GLB or anime VRM) -> what is needed to upload it to VRChat as an avatar for PCs.

    python model/vrchat/export.py figure.glb OUTDIR [--name NAME] [--triangles 69000] [--sheet 4096]

OUTDIR/NAME.unitypackage   drop into a Unity project that has the VRChat avatar SDK; it sets itself up (unity/PersonSetup.cs)
OUTDIR/NAME/               the same files one by one: NAME.fbx (Unity's bone names, mouth shapes, lids), pictures, NAME.person.json
"""
import argparse, hashlib, io, json, os, re, shutil, sys, tarfile, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body, light, sheets, source

HERE = os.path.dirname(os.path.abspath(__file__)); HOME = 'Assets/3DPersonMaker'
# VRChat's limits on PCs, from https://creators.vrchat.com/avatars/avatar-performance-ranking-system/ (read 2026-12-29)
RANKS = ('Excellent', 'Good', 'Medium', 'Poor')
LIMITS = dict(triangles=(32000, 70000, 70000, 70000), texture_mb=(40, 75, 110, 150), skinned_meshes=(1, 2, 8, 16), materials=(4, 8, 16, 32), bones=(75, 150, 256, 400), physbones=(4, 8, 16, 32), physbone_transforms=(16, 64, 128, 256), physbone_colliders=(4, 8, 16, 32), physbone_checks=(32, 128, 256, 512))
FACE = {'head', 'head_bottom', 'mouth_lining', 'eyes', 'eye_corners', 'teeth_tongue', 'eye_shade', 'lashes', 'Face', 'Brows'}
CREDIT = """この人物の歯の形には BodyParts3D のデータが入っていることがあります。配るときは次の表示を残してください。
BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International
https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html (modified by 3d-person-maker)
"""
unity = lambda v: [round(float(x), 5) + 0. for x in (-v[0], v[1], v[2])]          # glTF is right-handed, Unity left-handed


def swaying(fig, follow):
    """Hair, skirt and scarf: one PhysBone for all the strands that hang on the same bone. Adds the bones that hold them.
    The skirt hangs on the hips. Its front goes most of the way with a raised thigh, its back stays behind the shin; follow gets those shares."""
    B, S = fig['bones'], fig['sway']
    if not S or not S['chains']: return [], []
    groups = {}; chains = list(S['chains']); hips = next(i for i, b in enumerate(B) if b['human'] == 'Hips'); reach = lambda c: np.linalg.norm(B[c['bones'][-1]]['at'] - B[c['bones'][0]]['at'])
    for c in chains:
        k = re.match(r'[a-z]+', c['name']).group(); b = B[c['bones'][0]]; p = b['parent']; side = ''
        if k == 'skirt' and (B[p]['human'] or '').endswith('UpperLeg'): side = 'front' if b['at'][2] > B[hips]['at'][2] else 'back'
        groups.setdefault((k, p, side), []).append(c)
    while sum(1 + sum(len(c['bones']) for c in C) for C in groups.values()) > 64:       # more than "Good" allows: the shortest strand of hair stays still
        k, c = min(((k, c) for k, C in groups.items() if k[0] == 'hair' for c in C), key=lambda x: reach(x[1]), default=(None, None))
        if k is None: break
        groups[k].remove(c)
        if not groups[k]: del groups[k]
    out = []
    for (kind, p, side), C in groups.items():
        B.append(dict(name=f"{kind}_{side}{B[p]['human'] or p}", parent=hips if side else p, at=B[p]['at'].copy(), human=None)); h = len(B) - 1; n = 0
        if side: follow.append((B[h]['name'], B[p]['name'], .75 if side == 'front' else .25))
        for c in C: B[c['bones'][0]]['parent'] = h; n += len(c['bones'])
        f = lambda k: float(np.mean([c[k] for c in C])); cloth = kind == 'skirt'
        out.append(dict(kind=kind, root=h, count=n + 1, pull=round(min(.6, .12 + .12 * f('stiff')), 3), spring=round(.55 - .4 * f('drag'), 3), stiffness=.25 if cloth else .15, gravity=round(min(.3, .4 * f('gravity')), 3), falloff=1., immobile=.45 if cloth else .25, radius=round(f('radius'), 4), wants=sorted({k for c in C for k in c['colliders']}), leg=(B[p]['human'] or '')[:-8] if side else '', colliders=[]))
    # colliders in order of use, as long as the sums stay within "Good"
    prefer = dict(hair=('UpperChest', 'Neck', 'Chest', 'Head')); checks, used = 0, []
    for step in range(4):
        for g in out:
            legs = (g['leg'], 'Right' if g['leg'] == 'Left' else 'Left'); order = [s + n for s in legs for n in ('UpperLeg', 'LowerLeg')] if g['leg'] else prefer['hair']
            for k in g['wants']:
                name = B[S['colliders'][k]['bone']]['human'] or ''
                if step < len(order) and name == order[step] and checks + g['count'] <= 128 and (k in used or len(used) < 8): g['colliders'].append(k); checks += g['count']; used += [k] if k not in used else []
    for g in out: g['colliders'] = [used.index(k) for k in g['colliders']]
    hits = [dict(S['colliders'][k]) for k in used]
    for g in out:       # a strand that touches the body at rest would be pushed away from where it was drawn: there the body gets slimmer
        inside = [i for i in range(len(B)) if _above(B, i, g['root'])]; ends = [(B[B[i]['parent']]['at'], B[i]['at']) for i in inside if B[i]['parent'] != g['root']]
        if not ends: continue
        P = np.vstack([p + (q - p) * t for p, q in ends for t in ((1.,) if g['kind'] == 'skirt' else np.linspace(0, 1, 9))])
        for k in g['colliders']:
            c = hits[k]; a, b = B[c['bone']]['at'] + c['a'], B[c['bone']]['at'] + c['b']; t = ((P - a) @ (b - a) / max((b - a) @ (b - a), 1e-9)).clip(0, 1); c['r'] = max(.5 * c['r'], min(c['r'], np.linalg.norm(P - a - t[:, None] * (b - a), axis=1).min() - g['radius'] - .001))
    return out, hits


def _above(B, i, root):
    while i is not None and i >= 0:
        i = B[i]['parent']
        if i == root: return True
    return False


def hold_hem(fig):
    """A skirt worn under a loose top: what the top covers stays on the hips, or a raised leg would push the waist of the skirt out through the hem of the top.
    Below that hem the skirt takes up its own movement again bit by bit; over a longer way the thigh would show through the cloth."""
    from scipy.spatial import cKDTree
    B, P = fig['bones'], fig['parts']; sway = np.array([bool(re.match(r'skirt(\d|_\w*UpperLeg)', b['name'])) for b in B]); trunk = np.isin([b['human'] or '' for b in B], ('Hips', 'Spine', 'Chest')); hips = next(i for i, b in enumerate(B) if b['human'] == 'Hips'); c = B[hips]['at']
    share = lambda p, k: (p['W'] * k[p['J']]).sum(1) / np.maximum(p['W'].sum(1), 1e-9); skirts = [p for p in P if (share(p, sway) > .2).any()]
    if not skirts: return
    V, W = np.vstack([p['V'] for p in skirts]), np.concatenate([share(p, sway) for p in skirts]); tree = cKDTree(V); r = lambda v: np.linalg.norm((v - c)[:, [0, 2]], axis=1); hem = []
    for p in P:
        if any(p is q for q in skirts): continue
        t, i = tree.query(p['V']); k = (t < .035) & (r(p['V']) > r(V[i]) + .0005) & (share(p, trunk) > .5)
        if (k & (W[i] > .2)).sum() > 20: hem.append(p['V'][k][:, 1].min())
    if not hem: return
    for p in skirts:
        m = ((min(hem) - p['V'][:, 1]) / (.12 * c[1])).clip(0, 1); D = np.zeros((len(m), len(B))); np.add.at(D, (np.arange(len(m))[:, None], p['J']), p['W']); s = (D * sway).sum(1) * (1 - m); D[:, sway] *= m[:, None]; D[:, hips] += s
        J = np.argsort(-D, 1, kind='stable')[:, :4]; w = np.take_along_axis(D, J, 1); p['J'], p['W'] = J, w / w.sum(1, keepdims=True)
    print(f'skirt held on the hips down to {min(hem):.3f} m, where the top ends')


def order_bones(fig):
    """parents before children again, after bones were added or moved"""
    B = fig['bones']; o = []
    def go(i): o.append(i); [go(k) for k, b in enumerate(B) if b['parent'] == i]
    go(next(i for i, b in enumerate(B) if b['parent'] is None)); new = np.argsort(o)
    fig['bones'] = [dict(B[i], parent=None if B[i]['parent'] is None else int(new[B[i]['parent']])) for i in o]
    for p in fig['parts']: p['J'] = new[p['J']]
    return new


def write_fbx(path, fig, groups, mats):
    import bpy
    from mathutils import Vector
    bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; up = lambda v: np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1); B = fig['bones']; kids = lambda i: [k for k, b in enumerate(B) if b['parent'] == i]
    arm = bpy.data.objects.new('Armature', bpy.data.armatures.new('Armature')); S.collection.objects.link(arm); bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode='EDIT'); eb = []
    for i, b in enumerate(B):
        e = arm.data.edit_bones.new(b['name']); h = b['human'] or ''; e.head = Vector(up(b['at'])); c = kids(i); main = next((k for k in c if (B[k]['human'] or '').endswith({'Hips': 'Spine', 'Neck': 'Head', 'Hand': 'MiddleProximal'}.get(h.replace('Left', '').replace('Right', ''), '-'))), None)
        if main is None and h != 'Head': main = next((k for k in c if B[k]['human'] and np.linalg.norm(B[k]['at'] - b['at']) > .005), None) if h else next((k for k in c if np.linalg.norm(B[k]['at'] - b['at']) > .002), None)
        if h == 'Head': t = np.array([0, .12, 0])
        elif h.endswith('Eye'): t = np.array([0, 0, .03])
        elif main is not None: t = B[main]['at'] - b['at']
        elif '_twist' in b['name']: t = b['at'] - B[b['parent']]['at']; t = t / np.linalg.norm(t) * .05
        elif b['name'].startswith('skirt_'): t = np.array([0, -.2, 0])
        elif b['parent'] is not None and np.linalg.norm(b['at'] - B[b['parent']]['at']) > .002: t = (b['at'] - B[b['parent']]['at']) * .6
        else: t = np.array([0, -.03, 0])
        e.tail = Vector(up(b['at'] + t)); e.align_roll(Vector((0, 0, 1)) if abs(t[2]) > np.linalg.norm(t) * .7 else Vector((0, -1, 0)))
        if b['parent'] is not None: e.parent = eb[b['parent']]
        eb.append(e)
    bpy.ops.object.mode_set(mode='OBJECT'); M = {}
    for m in mats: M[m] = bpy.data.materials.new(m)
    for name, parts in groups:
        off = np.cumsum([0] + [len(p['V']) for p in parts]); V = np.vstack([p['V'] for p in parts]); N = np.vstack([p['N'] for p in parts]); uv = np.vstack([p['uv'] for p in parts]); F = np.vstack([p['F'] + o for p, o in zip(parts, off)]); J = np.vstack([p['J'] for p in parts]); W = np.vstack([p['W'] for p in parts]); slots = list(dict.fromkeys(p['slot'] for p in parts)); mi = np.concatenate([np.full(len(p['F']), slots.index(p['slot'])) for p in parts])
        me = bpy.data.meshes.new(name); me.from_pydata(up(V), [], F.tolist()); L = np.empty(len(me.loops), int); me.loops.foreach_get('vertex_index', L); assert len(me.polygons) == len(F)
        for s in slots: me.materials.append(M[s])
        me.polygons.foreach_set('material_index', mi.astype('i4')); me.polygons.foreach_set('use_smooth', np.ones(len(F), bool)); me.uv_layers.new(name='UVMap').data.foreach_set('uv', (uv * [1, -1] + [0, 1])[L].astype('f4').ravel()); me.normals_split_custom_set_from_vertices(up(N)); ob = bpy.data.objects.new(name, me); S.collection.objects.link(ob); ob.parent = arm; ob.modifiers.new('Armature', 'ARMATURE').object = arm
        for i, b in enumerate(B):
            w = np.where(J == i, W, 0).sum(1); k = np.flatnonzero(w > 1e-4)
            if not len(k): continue
            g = ob.vertex_groups.new(name=b['name'])
            for v, x in zip(k.tolist(), w[k].tolist()): g.add((v,), x, 'REPLACE')
        keys = [k for k in ['vrc.v_' + m for m in body.MOUTHS] + ['vrc.blink', 'vrc.look_up', 'vrc.look_down', *body.EXPRESSIONS] if any(k in p['morphs'] for p in parts)]
        if keys: ob.shape_key_add(name='Basis')
        for k in keys: d = np.vstack([p['morphs'].get(k, np.zeros_like(p['V'])) for p in parts]); q = ob.shape_key_add(name=k, from_mix=False); q.data.foreach_set('co', up(V + d).astype('f4').ravel()); q.value = 0      # a new shape starts out switched on
    bpy.ops.export_scene.fbx(filepath=path, use_selection=False, object_types={'ARMATURE', 'MESH'}, apply_scale_options='FBX_SCALE_ALL', add_leaf_bones=False, bake_anim=False, use_mesh_modifiers=False, mesh_smooth_type='OFF', use_armature_deform_only=False, path_mode='STRIP')


# What Unity should know before our script runs. A file that comes with an id and nothing else is read with the settings of a very old Unity: pictures as cubes, materials under other names.
NOTES = {'.png': 'TextureImporter:\n  serializedVersion: 12\n  textureShape: 1\n  textureType: 0\n', '.fbx': 'ModelImporter:\n  serializedVersion: 22200\n  materials:\n    materialImportMode: 2\n    materialName: 1\n    materialSearch: 1\n    materialLocation: 1\n'}


def package(path, files):
    """files: [(path in the Unity project, bytes)] -> a .unitypackage"""
    with tarfile.open(path, 'w:gz', compresslevel=6) as t:
        for where, data in files:
            g = hashlib.md5(('3d-person-maker:' + where).encode()).hexdigest()
            for n, b in (('asset', data), ('asset.meta', f'fileFormatVersion: 2\nguid: {g}\n{NOTES.get(os.path.splitext(where)[1], "")}'.encode()), ('pathname', where.encode())): i = tarfile.TarInfo(f'{g}/{n}'); i.size = len(b); i.mtime = 1767225600; t.addfile(i, io.BytesIO(b))


def rank(r): return {k: next((n for n, m in zip(RANKS, LIMITS[k]) if v <= m), 'Very Poor') for k, v in r.items() if k in LIMITS}


def go(src, out, name=None, triangles=69000, most=4096):
    t0 = time.time(); name = re.sub(r'[\\/:*?"<>|\s.]+', '_', name or os.path.splitext(os.path.basename(src))[0]).strip('_') or 'person'; fig = source.read(src); anime = fig['kind'] == 'anime'; print(f"{name}: {'anime' if anime else 'realistic'}, {len(fig['bones'])} bones, {sum(len(p['F']) for p in fig['parts']):,} triangles")
    follow = body.prepare(fig); body.lids(fig); turn = body.shapes(fig); feel = body.faces(fig); body.dim_mouth(fig); chains, hits = swaying(fig, follow); ends = [(fig['bones'][c['bone']]['at'] + c['a'], fig['bones'][c['bone']]['at'] + c['b']) for c in hits]; hb = [fig['bones'][c['bone']]['name'] for c in hits]; roots = [fig['bones'][c['root']]['name'] for c in chains]; order_bones(fig); body.names(fig); called = {b['old']: b['name'] for b in fig['bones']}
    P = fig['parts']; low = min(p['V'][:, 1].min() for p in P)
    for p in P: p['V'][:, 1] -= low
    for b in fig['bones']: b['at'] = b['at'] - [0, low, 0]
    if anime: hold_hem(fig)
    # one sheet of pictures per material
    mats, images = [], {}; pages = [g for g in ('solid', 'cut', 'fade', 'toon') if any(p['mat']['page'] == g for p in P)]; made = {}
    for g in pages: made[g] = sheets.sheet(fig, g, [p for p in P if p['mat']['page'] == g], most if g in ('solid', 'toon') else min(most, 2048)); print(f"sheet {g}: {made[g]['base'].size}, pictures at {made[g]['scale']:.2f} of the size they need")
    new = light.lighten(P, triangles)
    for g in pages:
        q = [p for p in P if p['mat']['page'] == g]; W, H = made[g]['base'].size
        if g in ('solid', 'cut'): half = (max(W // 2, 256), max(H // 2, 256)); made[g]['relief'] = sheets.relief(q, [F for p, F in zip(P, new) if p['mat']['page'] == g], half)
        if g == 'solid': made[g]['gloss'] = sheets.gloss(q, (max(W // 4, 128), max(H // 4, 128)), made[g]['base'])
    for p, F in zip(P, new):      # drop the points nobody uses any more
        k = np.unique(F); at = np.zeros(len(p['V']), int); at[k] = np.arange(len(k)); p.update(F=at[F], **{n: p[n][k] for n in ('V', 'N', 'uv', 'J', 'W')}, morphs={n: d[k] for n, d in p['morphs'].items()})
    P = [p for p in P if len(p['F'])]
    cloth = [i for i, b in enumerate(fig['bones']) if b['name'].startswith('skirt')]      # a swinging cloth is two walls 3 mm apart, which change places where a raised leg twists it: its outline is drawn further back, or the line of the back wall would show as a dark patch
    for p in P: g = p['mat']['page']; p['slot'] = {'solid': 'Body', 'cut': 'Hair', 'fade': 'Fade', 'toon': 'ToonPlain' if not p['mat'].get('width') else 'ToonSkirt' if (p['W'] * np.isin(p['J'], cloth)).max() > .2 else 'Toon'}[g]
    groups = [(n, q) for n, q in (('Body', [p for p in P if p['name'] in FACE]), ('Outfit', [p for p in P if p['name'] not in FACE])) if q]; slots = list(dict.fromkeys(p['slot'] for _, q in groups for p in q)); vram = 0
    for g in pages:
        for k, im in made[g].items():
            if k == 'scale': continue
            images[f'{g}_{k}'] = im; vram += im.width * im.height * (1 if im.mode == 'RGBA' or k == 'relief' else .5) * 4 / 3 / 2 ** 20
    f = lambda g, k: f'{name}_{g}_{k}.png' if k in made.get(g, {}) else ''
    for s in slots:
        g = {'Body': 'solid', 'Hair': 'cut', 'Fade': 'fade'}.get(s, 'toon'); m = [p['mat'] for p in P if p['slot'] == s]; mats.append(dict(name=s, page=g, base=f(g, 'base'), relief=f(g, 'relief'), gloss=f(g, 'gloss'), shade=f(g, 'shade'), line=f(g, 'line'), width=round(float(np.mean([x.get('width', 0) for x in m])), 6), back=.018 if s == 'ToonSkirt' else 0., cutoff=float(m[0]['cutoff']), rough=float(np.mean([x['rough'] for x in m]))))
    eyes = [b['at'] for b in fig['bones'] if b['human'] in ('LeftEye', 'RightEye')]; head = next(b for b in fig['bones'] if b['human'] == 'Head')['at']; view = np.mean(eyes, 0) + [0, 0, .05] if eyes else head + [0, .08, .1]
    folder = os.path.join(out, name); os.makedirs(folder, exist_ok=True); write_fbx(os.path.join(folder, name + '.fbx'), fig, groups, slots)
    for k, im in images.items(): im.save(os.path.join(folder, f'{name}_{k}.png'))
    r = dict(triangles=sum(len(p['F']) for p in P), texture_mb=round(vram, 1), skinned_meshes=len(groups), materials=sum(len({p['slot'] for p in q}) for _, q in groups), bones=len(fig['bones']), physbones=len(chains), physbone_transforms=sum(c['count'] for c in chains), physbone_colliders=len(hits), physbone_checks=sum(c['count'] * len(c['colliders']) for c in chains)); ranks = rank(r); worst = max(ranks.values(), key=lambda x: (*RANKS, 'Very Poor').index(x))
    names = {k for _, q in groups for p in q for k in p['morphs']}
    data = dict(format=1, name=name, kind=fig['kind'], height=round(float(max(p['V'][:, 1].max() for p in P)), 4), view=unity(view), humans=[dict(bone=b['name'], human=b['human']) for b in fig['bones'] if b['human']], eyeUp=turn['up'], eyeDown=turn['down'], eyeSide=turn['side'], mouths=['vrc.v_' + m for m in body.MOUTHS] if 'vrc.v_aa' in names else [], lids=['vrc.blink', 'vrc.look_up', 'vrc.look_down'] if 'vrc.blink' in names else [], faces=feel, materials=mats,
                twists=[dict(bone=called[b], follows=called[s], share=w, axis='y' if '_twist' in b else 'all') for b, s, w in follow] + [dict(bone=f'skirt_{n}_{s[0]}', follows=s + 'UpperLeg', share=w, axis='all') for s in ('Left', 'Right') for n, w in (('front', .95), ('side', .5), ('back', .45)) if any(b['name'] == f'skirt_{n}_{s[0]}' for b in fig['bones'])],
                sways=[dict({k: c[k] for k in ('kind', 'pull', 'spring', 'stiffness', 'gravity', 'falloff', 'immobile', 'radius', 'colliders')}, root=called[n]) for c, n in zip(chains, roots)], colliders=[dict(bone=called[b], a=unity(e[0] - [0, low, 0]), b=unity(e[1] - [0, low, 0]), radius=round(c['r'], 4)) for c, e, b in zip(hits, ends, hb)], numbers=r, rank=worst)
    json.dump(data, open(os.path.join(folder, name + '.person.json'), 'w'), ensure_ascii=False, indent=1); open(os.path.join(folder, 'README.txt'), 'w').write(open(os.path.join(HERE, 'unity', 'README.txt')).read() + ('\n' + CREDIT if not anime else ''))
    files = [(f'{HOME}/{name}/{n}', open(os.path.join(folder, n), 'rb').read()) for n in sorted(os.listdir(folder)) if not n.startswith('.') and not n.endswith('.meta')]; files += [(f'{HOME}/Setup/{d}{n}', open(os.path.join(HERE, 'unity', n), 'rb').read()) for d, n in (('Editor/', 'PersonSetup.cs'), ('', 'PersonSurface.shader'), ('', 'PersonFade.shader'))]
    pack = os.path.join(out, name + '.unitypackage'); package(pack, files); print(' '.join(f'{k}={v:,} ({ranks[k]})' for k, v in r.items())); print(f'{pack}: {os.path.getsize(pack) / 1e6:.1f} MB, estimated rank on PCs: {worst}, {time.time() - t0:.0f}s'); return data


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('figure'); a.add_argument('out'); a.add_argument('--name'); a.add_argument('--triangles', type=int, default=69000); a.add_argument('--sheet', type=int, default=4096, choices=(1024, 2048, 4096)); q = a.parse_args(); go(q.figure, q.out, q.name, q.triangles, q.sheet)
