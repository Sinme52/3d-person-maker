"""Write parts as a VRM 1.0 file: a glTF binary with a humanoid skeleton, toon materials (MToon), expressions, gaze and swaying chains."""
import io, json, struct
import numpy as np
from PIL import Image
import skeleton as sk
from shape import norm

SWAP = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]]) * .001     # mm, z up, front -y  ->  m, y up, front +z
PRESETS = ('happy', 'angry', 'sad', 'relaxed', 'surprised', 'aa', 'ih', 'ou', 'ee', 'oh', 'blink', 'blinkLeft', 'blinkRight', 'lookUp', 'lookDown', 'lookLeft', 'lookRight')


def linear(c):
    c = np.array([int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]) if isinstance(c, str) else np.asarray(c, float)
    return [round(float(v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4), 5) for v in c]


def write(path, parts, mats, images, springs=(), colliders=(), meta=None, first=None, animation=None, figure=True, frames=()):
    """mats: {name: dict(image, shade, line, width, toony, shift, two, cut, order)}; images: {name: PIL picture};
    springs: [dict(name, joints, stiffness, gravity, drag, radius, colliders)]; colliders: [dict(bone, a, b, r)]
    animation: dict(name, times, turns {bone: (T, 3, 3)}, moves {bone: (T, 3) from its parent}, weights {mesh: (T, morphs)}); figure=False: a plain glTF file without the VRM parts; frames: names of morphs that are pictures of a movement"""
    blob = bytearray(); views, acc = [], []

    def view(b, target=None):
        while len(blob) % 4: blob.append(0)
        views.append({k: v for k, v in dict(buffer=0, byteOffset=len(blob), byteLength=len(b), target=target).items() if v is not None}); blob.extend(b); return len(views) - 1

    def put(a, kind, target=None, box=False):
        a = np.ascontiguousarray(a); t = {'float32': 5126, 'uint16': 5123, 'uint32': 5125, 'uint8': 5121}[a.dtype.name]
        d = dict(bufferView=view(a.tobytes(), target), componentType=t, count=len(a), type=kind)
        if box: d.update(min=[float(x) for x in a.min(0)], max=[float(x) for x in a.max(0)])
        acc.append(d); return len(acc) - 1
    G, pos = sk.rest(); names = list(sk.BONES); index = {b: i for i, b in enumerate(names)}
    nodes = []
    for b in names:
        p = sk.BONES[b][1]; t = SWAP @ (pos[b] - (pos[p] if p else 0)); n = dict(name=b, translation=[round(float(x), 6) for x in t]); c = [index[k] for k in names if sk.BONES[k][1] == b]
        if c: n['children'] = c
        nodes.append(n)
    ibm = np.tile(np.eye(4), (len(names), 1, 1)); ibm[:, :3, 3] = -np.array([SWAP @ pos[b] for b in names])
    skin = dict(joints=list(range(len(names))), inverseBindMatrices=put(ibm.transpose(0, 2, 1).astype('float32').reshape(-1, 16), 'MAT4'), skeleton=0)
    # materials and pictures
    ims, tex, tn = [], [], {}
    for k, im in images.items():
        f = io.BytesIO(); im.save(f, 'PNG'); ims.append(dict(name=k, mimeType='image/png', bufferView=view(f.getvalue()))); tex.append(dict(source=len(ims) - 1, sampler=0)); tn[k] = len(tex) - 1
    used = list(dict.fromkeys((p['mat'], p.get('line', True)) for p in parts)); out = []
    for m, line in used:
        q = mats[m]; t = dict(index=tn[q['image']]) if q.get('image') else None; c = linear(q.get('color', '#ffffff'))
        mt = dict(specVersion='1.0', transparentWithZWrite=False, renderQueueOffsetNumber=0, shadeColorFactor=linear(q.get('shade', '#b09090')), shadingToonyFactor=q.get('toony', .95), shadingShiftFactor=q.get('shift', -.05), giEqualizationFactor=.9,
                  parametricRimColorFactor=linear(q.get('rim', '#000000')), parametricRimFresnelPowerFactor=5., parametricRimLiftFactor=0., rimLightingMixFactor=1., outlineWidthMode='worldCoordinates' if line and q.get('width') else 'none', outlineWidthFactor=q.get('width', 0) * .001, outlineColorFactor=linear(q.get('line', '#2a2230')), outlineLightingMixFactor=0.)
        if t: mt['shadeMultiplyTexture'] = dict(index=tn[q['dusk']]) if q.get('dusk') else t
        d = dict(name=m + ('' if line else '_plain'), pbrMetallicRoughness=dict(baseColorFactor=[*c, 1], metallicFactor=0, roughnessFactor=.9, **(dict(baseColorTexture=t) if t else {})), doubleSided=bool(q.get('two')), extensions=dict(KHR_materials_unlit={}, VRMC_materials_mtoon=mt))
        if q.get('cut'): d.update(alphaMode='MASK', alphaCutoff=.5)
        out.append(d)
    meshes, faces = [], {}
    for g in dict.fromkeys(p['mesh'] for p in parts):
        ps = [p for p in parts if p['mesh'] == g]; morphs = [k for k in (*PRESETS, *frames) if any(k in p['morphs'] for p in ps)]; prims = []
        for u in used:
            qs = [p for p in ps if (p['mat'], p.get('line', True)) == u]
            if not qs: continue
            V, N, uv, F, J, W, off = [], [], [], [], [], [], 0; M = {k: [] for k in morphs}
            for p in qs:
                v, n, I = sk.to_rest(p['V'], p['N'], p['bones'], G, pos); V.append(v @ SWAP.T); N.append(norm(n @ SWAP.T)); uv.append(p['uv']); F.append(p['F'] + off); off += len(v)
                w = np.stack([x[1] for x in p['bones']], 1).astype(float); b = np.array([index[x[0]] for x in p['bones']]); o = np.argsort(-w, 1)[:, :4]; w4 = np.take_along_axis(w, o, 1); j4 = b[o]
                if o.shape[1] < 4: z = 4 - o.shape[1]; w4 = np.pad(w4, ((0, 0), (0, z))); j4 = np.pad(j4, ((0, 0), (0, z)))
                j4 = np.where(w4 > 1e-4, j4, 0); w4 = np.where(w4 > 1e-4, w4, 0); W.append(w4 / w4.sum(1, keepdims=True)); J.append(j4)
                for k in morphs: M[k].append(np.einsum('nij,nj->ni', I, p['morphs'][k]) @ SWAP.T if k in p['morphs'] else np.zeros_like(v))
            n = put(np.vstack(V).astype('float32'), 'VEC3', 34962, True)
            pr = dict(attributes=dict(POSITION=n, NORMAL=put(np.vstack(N).astype('float32'), 'VEC3', 34962), TEXCOORD_0=put(np.vstack(uv).astype('float32'), 'VEC2', 34962), JOINTS_0=put(np.vstack(J).astype('uint16'), 'VEC4', 34962), WEIGHTS_0=put(np.vstack(W).astype('float32'), 'VEC4', 34962)),
                      indices=put(np.vstack(F).astype('uint32').ravel(), 'SCALAR', 34963), material=used.index(u))
            if morphs: pr['targets'] = [dict(POSITION=put(np.vstack(M[k]).astype('float32'), 'VEC3', 34962, True)) for k in morphs]
            prims.append(pr)
        meshes.append(dict(name=g, primitives=prims, **(dict(weights=[0.] * len(morphs), extras=dict(targetNames=morphs)) if morphs else {}))); nodes.append(dict(name=g, mesh=len(meshes) - 1, skin=0)); faces[g] = (len(nodes) - 1, morphs)
    ex = {}
    for k in PRESETS:
        if any(k in m for _, m in faces.values()):
            ex[k] = dict(morphTargetBinds=[dict(node=n, index=m.index(k), weight=1.) for n, m in faces.values() if k in m], isBinary=False, **(dict(overrideBlink='block', overrideMouth='blend') if k == 'happy' else {}))
    human = {b: dict(node=index[b]) for b in names if '_' not in b}
    vrm = dict(specVersion='1.0', humanoid=dict(humanBones=human), expressions=dict(preset=ex), meta=dict(dict(name='anime figure', version='1', authors=['Sinme52'], licenseUrl='https://vrm.dev/licenses/1.0/', avatarPermission='onlyAuthor', commercialUsage='personalNonProfit', creditNotation='required', modification='prohibited', allowRedistribution=False), **(meta or {})),
               lookAt=dict(offsetFromHeadBone=[0, .09, .1], type='expression', **{f'rangeMap{k}': dict(inputMaxValue=v, outputScale=1.) for k, v in dict(HorizontalInner=35, HorizontalOuter=35, VerticalDown=25, VerticalUp=25).items()}),
               firstPerson=dict(meshAnnotations=[dict(node=faces[g][0], type=(first or {}).get(g, 'both')) for g in faces]))
    local = lambda b, p: [round(float(x), 6) for x in SWAP @ (G[b] @ (np.asarray(p, float) - sk.BONES[b][0]))]
    spring = dict(specVersion='1.0', colliders=[dict(node=index[c['bone']], shape=dict(capsule=dict(offset=local(c['bone'], c['a']), radius=c['r'] * .001, tail=local(c['bone'], c['b'])))) for c in colliders], colliderGroups=[dict(name=c['name'], colliders=[i]) for i, c in enumerate(colliders)],
                  springs=[dict(name=s['name'], joints=[dict(node=index[j], hitRadius=s.get('radius', 6) * .001, stiffness=s.get('stiffness', 1.), gravityPower=s.get('gravity', .1), gravityDir=[0, -1, 0], dragForce=s.get('drag', .5)) for j in s['joints']], colliderGroups=[i for i, c in enumerate(colliders) if c['name'] in s.get('colliders', ())]) for s in springs])
    moving = []
    if animation:
        from scipy.spatial.transform import Rotation
        clock = put(np.asarray(animation['times'], 'float32')[:, None], 'SCALAR', None, True); ch, sa = [], []
        def track(node, path, a, kind): ch.append(dict(sampler=len(sa), target=dict(node=node, path=path))); sa.append(dict(input=clock, output=put(a.astype('float32'), kind), interpolation='LINEAR'))
        for b, R in animation.get('turns', {}).items():
            q = Rotation.from_matrix((SWAP * 1e3) @ R @ (SWAP * 1e3).T).as_quat()
            for i in range(1, len(q)): q[i] *= 1 if q[i] @ q[i - 1] >= 0 else -1
            track(index[b], 'rotation', q, 'VEC4')
        for b, p in animation.get('moves', {}).items(): track(index[b], 'translation', p @ SWAP.T, 'VEC3')
        for g, w in animation.get('weights', {}).items(): track(faces[g][0], 'weights', np.pad(w, ((0, 0), (len(faces[g][1]) - w.shape[1], 0))).ravel()[:, None], 'SCALAR')
        moving = [dict(name=animation.get('name', 'move'), channels=ch, samplers=sa)]
    while len(blob) % 4: blob.append(0)
    doc = dict(asset=dict(version='2.0', generator='3d-person-maker anime'), extensionsUsed=['KHR_materials_unlit', 'VRMC_materials_mtoon', 'VRMC_springBone', 'VRMC_vrm'], scene=0, scenes=[dict(nodes=[0] + [n for n, _ in faces.values()])], nodes=nodes, meshes=meshes, skins=[skin], materials=out, textures=tex, images=ims,
               samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)], accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(blob))], extensions=dict(VRMC_vrm=vrm, VRMC_springBone=spring))
    if moving: doc['animations'] = moving
    for k in ('images', 'textures', 'samplers'):                 # empty lists are not allowed
        if not ims: doc.pop(k)
    if not figure: doc['extensionsUsed'] = doc['extensionsUsed'][:2]; doc.pop('extensions')
    from scipy.spatial.transform import Rotation
    apose = {}
    for b in names:                                              # turns that bring the T-pose back to the pose the figure was modelled in
        p = sk.BONES[b][1]; R = (G[p] if p else np.eye(3)) @ G[b].T
        if abs(R - np.eye(3)).max() > 1e-6: apose[b] = [round(float(x), 6) for x in Rotation.from_matrix(SWAP @ R @ SWAP.T * 1e6).as_quat()]
    doc['extras'] = dict(apose=apose)
    j = json.dumps(doc, ensure_ascii=False, allow_nan=False).encode(); j += b' ' * (-len(j) % 4)
    with open(path, 'wb') as f: f.write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(j) + len(blob), len(j), 0x4E4F534A) + j + struct.pack('<II', len(blob), 0x004E4942) + blob)
    return dict(triangles=sum(len(p['F']) for p in parts), points=sum(len(p['V']) for p in parts), materials=len(out), bones=len(names), bytes=28 + len(j) + len(blob))
