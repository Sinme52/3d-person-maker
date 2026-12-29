"""python model/anime/build.py [out.vrm]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shape import Parts
import body, face, hair, paint, sewing, strands as combed, vrm
import skeleton as sk

LINE = '#2c2433'
MATS = dict(skin=dict(image='skin', dusk='skin_dusk', shade='#ffffff', line='#4a3038', width=.8, shift=.12, toony=.96), eye=dict(image='eye', shade='#ffffff', shift=-1, toony=.9), ink=dict(image='ink', shade='#ffffff', shift=-1),
            mouth=dict(image='mouth', shade='#d9a0a0', two=True), hair=dict(image='hair', dusk='hair_dusk', shade='#ffffff', line=LINE, width=.85, shift=.1, toony=.96), clip=dict(image='clip', shade='#c9a0a0', line=LINE, width=.85),
            jacket=dict(image='jacket', shade='#cdc6d0', line=LINE, width=1.15, shift=.1, toony=.96), sleeve=dict(image='sleeve', shade='#cdc6d0', line=LINE, width=1.15, shift=.1, toony=.96), navy=dict(image='navy', shade='#b0b0c4', line='#141828', width=1.15, shift=.1, toony=.96),
            skirt=dict(image='skirt', shade='#b0b0c4', line='#141828', width=1.15, shift=.05, toony=.95), tights=dict(image='tights', shade='#a8a2ac', line='#17151a', width=1.15, shift=.1, toony=.95), boot=dict(image='boot', shade='#b09c96', line='#1c1414', width=1.15, shift=.1, toony=.95),
            scarf=dict(image='scarf', shade='#cf8f7c', line='#4e2212', width=1.15, shift=.1, toony=.95))


def stand(P):
    """From the turnaround's bearing to a natural one (sewing.stand): parts and joints. Hair goes with the head as a whole."""
    shape = sewing.PLAIN; whole = ('hair', 'fringe', 'clip')
    for p in P:
        if p['name'].startswith(whole): p['V'] = p['V'] + shape.lift
        else: sewing.dressed(shape, p, sewing.limb_of(p['name']))
    for b, (h, up) in list(sk.BONES.items()): sk.BONES[b] = (h + shape.lift if b.startswith('hair') else shape(h, sewing.limb_of(b)), up)


def main(out):
    P = Parts(); cloth, strands = body.chains(), hair.chains(); head = face.build(P); hair.build(P); [hair.hang(p) for p in face.brows_over(P, head)]; body.build(P); part = {p['name']: p for p in P}; skin, locks = paint.skin(), paint.hair()
    images = dict(skin=skin, skin_dusk=paint.dusk(skin, paint.SHADOW), eye=paint.eyes(), ink=paint.card(['#0d0a10', '#4b3338', '#6f6884', '#6f6884']), mouth=paint.card(['#8c3a40', '#e88a86', '#fbf6f4', '#e88a86']),
                  hair=locks, hair_dusk=paint.dusk(locks, paint.HAIR['dark'], .1), clip=paint.envelope(), jacket=paint.jacket(part['jacket']), sleeve=paint.sleeve(part['sleeve.L']), navy=paint.navy(), skirt=paint.skirt(), tights=paint.tights(), boot=paint.boot(), scarf=paint.scarf())
    stand(P); combed.nape(P, {}, sewing.PLAIN, hair.hair_uv(0., 749.))
    springs = [dict(name=c[0][:-2], joints=c, **(dict(stiffness=1.1, gravity=.18, drag=.45, radius=14, colliders=('legs',)) if c[0].startswith('skirt') else dict(stiffness=.9, gravity=.25, drag=.4, radius=6, colliders=('chest',)))) for c in cloth]
    springs += [dict(name=c[0][:-2], joints=c, stiffness=1.6 if 'fringe' in c[0] else 1.1, gravity=.08, drag=.45, radius=9, colliders=('head', 'neck', 'chest', 'shoulders')) for c in strands]
    limb = dict(legs='leg', shoulders='arm'); hold = [dict(q, **{k: sewing.PLAIN(q[k], limb.get(q['name'])) for k in 'ab'}) for q in body.colliders()]
    print(vrm.write(out, P, MATS, images, springs, hold))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'courier.vrm')
