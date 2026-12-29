"""Turn kit.PARTS into Blender objects, and set up materials, light and cameras."""
import bpy, numpy as np
from mathutils import Vector
from kit import PARTS

MM = 0.001


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c] + [1]


# name: colour, metallic, roughness, extras
MATS = {
    'ivory': ('DDC9B2', 0, .34, dict(coat=.3)), 'steel': ('A39E99', 1, .37, {}), 'steel_dark': ('6A6664', 1, .42, {}),
    'crimson': ('7E2022', 0, .82, dict(sheen=.08)), 'cream': ('DCC6A8', 0, .7, {}), 'line': ('8A7058', 0, .8, {}),
    'leather': ('593A28', 0, .5, {}), 'leather_dark': ('3F2C22', 0, .55, {}), 'leather_sole': ('5E3A25', 0, .6, {}),
    'charcoal': ('463E39', 0, .85, dict(sheen=.08)), 'brass': ('AA9076', 1, .40, {}), 'bronze': ('7C6C5E', 1, .45, {}),
    'skin': ('FFFFFF', 0, .55, dict(sss=.12, col=True)), 'hair': ('D9B98A', 0, .5, dict(col=True)), 'hair_dark': ('8C6A48', 0, .6, {}),
    'mouth': ('FFFFFF', 0, .35, dict(col=True)), 'brow': ('5A3D28', 0, .8, {}), 'lash': ('1E1412', 0, .6, {}), 'eye': ('FFFFFF', 0, .3, dict(tex='eye', spec=.15)),
    'cloth': ('3F5573', 0, .8, dict(sheen=.2)), 'cloth_trim': ('D8D2C4', 0, .6, {}), 'linen': ('ECE7DC', 0, .75, {}), 'plate': ('B9BDC4', 1, .3, {}),
    'wood': ('5A3B28', 0, .7, dict(col=True)), 'bronze_steel': ('A89C8A', 1, .34, {}), 'blade': ('CFD2D6', 1, .2, {}), 'red_enamel': ('9A2226', 0, .32, dict(coat=.4)),
}


GRAIN = {'crimson': (900, .0008, (1, 1, .35)), 'cream': (900, .0006, (1, 1, 1)), 'charcoal': (700, .0008, (1, 1, .4)),
         'leather': (260, .0009, (1, 1, 1)), 'leather_dark': (260, .0009, (1, 1, 1)), 'leather_sole': (200, .0009, (1, 1, 1)), 'wood': (60, .0012, (6, 1, .4))}


PAINTED = {'steel': (.35, .42), 'steel_dark': (.35, .5), 'brass': (.35, .5), 'bronze': (.35, .5), 'bronze_steel': (.35, .42), 'blade': (.6, .3), 'ivory': (0, .42)}


def material(name, images, picture=None):
    """picture: the drawing laid over the surface (picture.py). It has its own highlights, so the metals reflect less."""
    m = bpy.data.materials.new(name if picture is None else f'{name}_{picture.name}')
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    c, metal, rough, x = MATS[name]
    if picture is not None:
        metal, rough = PAINTED.get(name, (metal, rough)); x = {k: v for k, v in x.items() if k not in ('col', 'coat')}
    b.inputs['Base Color'].default_value = srgb(c)
    b.inputs['Metallic'].default_value = metal
    b.inputs['Roughness'].default_value = rough
    if 'coat' in x:
        b.inputs['Coat Weight'].default_value = x['coat']; b.inputs['Coat Roughness'].default_value = .12
    if 'sheen' in x:
        b.inputs['Sheen Weight'].default_value = x['sheen']; b.inputs['Sheen Roughness'].default_value = .5
    if 'sss' in x:
        b.inputs['Subsurface Weight'].default_value = x['sss']
        b.inputs['Subsurface Radius'].default_value = (1, .35, .2); b.inputs['Subsurface Scale'].default_value = .006
    if 'spec' in x:
        b.inputs['Specular IOR Level'].default_value = x['spec']
    if x.get('col'):
        n = m.node_tree.nodes.new('ShaderNodeVertexColor'); n.layer_name = 'Col'
        m.node_tree.links.new(n.outputs[0], b.inputs['Base Color'])
    if 'tex' in x or picture is not None:
        n = m.node_tree.nodes.new('ShaderNodeTexImage'); n.image = picture or images[x['tex']]
        m.node_tree.links.new(n.outputs[0], b.inputs['Base Color'])
    if name in GRAIN:                            # fine grain for the Blender renders (not exported to glTF)
        scale, dist, stretch = GRAIN[name]
        nt = m.node_tree
        tc, mp, nz, bp = (nt.nodes.new('ShaderNode' + n) for n in ('TexCoord', 'Mapping', 'TexNoise', 'Bump'))
        mp.inputs['Scale'].default_value = stretch
        nz.inputs['Scale'].default_value = scale; nz.inputs['Detail'].default_value = 4
        bp.inputs['Distance'].default_value = dist; bp.inputs['Strength'].default_value = .6
        nt.links.new(tc.outputs['Object'], mp.inputs[0]); nt.links.new(mp.outputs[0], nz.inputs['Vector'])
        nt.links.new(nz.outputs[0], bp.inputs['Height']); nt.links.new(bp.outputs[0], b.inputs['Normal'])
    m.diffuse_color = srgb(c)
    return m


def make_objects(images=None, bones=None):
    """One object per part group. bones(V, spec) -> [(bone, weights)] gives the vertex groups."""
    mats = {}
    objs = []
    for g in dict.fromkeys(p['group'] for p in PARTS):
        ps = [p for p in PARTS if p['group'] == g]
        V, F, mi, col, uv, off, slots = [], [], [], [], [], 0, []
        weights = {}
        for p in ps:
            slot = (p['mat'], p.get('picture'))
            if slot not in slots:
                slots.append(slot)
            n = len(p['V'])
            V.append(p['V'] * MM); F += [tuple(i + off for i in f) for f in p['F']]
            mi += [slots.index(slot)] * len(p['F'])
            c = np.ones((n, 4))
            c[:] = srgb(MATS[p['mat']][0])
            if p['col'] is not None:
                c[:, :3] = p['col']
            col.append(c); uv.append(p['luv'] if 'luv' in p else (np.zeros((n, 2)) if p['uv'] is None else p['uv'])[[i for f in p['F'] for i in f]])
            if bones:
                for b, w in bones(p['V'], p['bone']):
                    weights.setdefault(b, []).append((off, w))
            off += n
        me = bpy.data.meshes.new(g)
        V = np.vstack(V)
        me.from_pydata(V.tolist(), [], F)
        for s in slots:
            if s not in mats:
                mats[s] = material(s[0], images, images[s[1]] if s[1] else None)
            me.materials.append(mats[s])
        me.polygons.foreach_set('material_index', mi)
        me.shade_smooth()
        me.set_sharp_from_angle(angle=np.radians(38))
        a = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
        a.data.foreach_set('color', np.vstack(col).ravel())
        lay = me.uv_layers.new(name='UVMap')
        lay.data.foreach_set('uv', np.vstack(uv).ravel())
        me.update()
        o = bpy.data.objects.new(g, me)
        bpy.context.scene.collection.objects.link(o)
        for b, l in weights.items():
            vg = o.vertex_groups.new(name=b)
            for start, w in l:
                if np.isscalar(w):
                    raise TypeError('weights must be arrays')
                for i in np.flatnonzero(w > .001):
                    vg.add([int(start + i)], float(w[i]), 'REPLACE')
        objs.append(o)
    return objs


def studio(bg=.42, floor=False):
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    c = s.cycles
    c.device = 'CPU'; c.samples = 24; c.use_denoising = True; c.use_adaptive_sampling = True
    c.max_bounces = 5; c.diffuse_bounces = 3; c.glossy_bounces = 3
    s.render.use_persistent_data = True
    s.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new('Studio'); s.world = w; w.use_nodes = True
    nt = w.node_tree
    b1 = nt.nodes['Background']; b1.inputs[0].default_value = (.62, .60, .58, 1); b1.inputs[1].default_value = .7
    b2 = nt.nodes.new('ShaderNodeBackground'); b2.inputs[0].default_value = (bg, bg * .98, bg * .965, 1)
    # vertical gradient so that steel has something to reflect
    tc, sep, rmp = (nt.nodes.new('ShaderNode' + n) for n in ('TexCoord', 'SeparateXYZ', 'ValToRGB'))
    nt.links.new(tc.outputs['Generated'], sep.inputs[0])
    mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs[1].default_value = -1; mr.inputs[2].default_value = 1
    nt.links.new(sep.outputs[2], mr.inputs[0]); nt.links.new(mr.outputs[0], rmp.inputs[0])
    e = rmp.color_ramp.elements
    e[0].position, e[0].color = 0, (.22, .20, .19, 1); e[1].position, e[1].color = 1, (1.5, 1.5, 1.55, 1)
    for p, v in ((.44, .30), (.52, .75), (.60, .55), (.75, 1.2)):
        x = e.new(p); x.color = (v, v * .985, v * .97, 1)
    nt.links.new(rmp.outputs[0], b1.inputs[0])
    mix = nt.nodes.new('ShaderNodeMixShader'); lp = nt.nodes.new('ShaderNodeLightPath')
    nt.links.new(lp.outputs['Is Camera Ray'], mix.inputs[0]); nt.links.new(b1.outputs[0], mix.inputs[1]); nt.links.new(b2.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes['World Output'].inputs[0])
    rig = bpy.data.objects.new('LightRig', None); s.collection.objects.link(rig)
    for nm, loc, size, e, col in (('Key', (-1.9, -2.6, 2.9), 1.8, 74, (1, .97, .93)), ('Fill', (2.6, -2.2, 1.6), 2.4, 34, (.92, .95, 1)),
                                  ('RimL', (1.7, 2.3, 2.6), 1.0, 75, (1, 1, 1)), ('RimR', (-2.1, 2.0, 1.9), 1.0, 38, (.9, .95, 1))):
        l = bpy.data.lights.new(nm, 'AREA'); l.size = size; l.energy = e; l.color = col
        o = bpy.data.objects.new(nm, l); o.location = loc; o.parent = rig
        o.rotation_euler = (Vector((0, 0, 1.0)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        s.collection.objects.link(o)
    return rig


def camera(name, loc, target, ortho=None, lens=85):
    d = bpy.data.cameras.new(name)
    if ortho:
        d.type = 'ORTHO'; d.ortho_scale = ortho
    else:
        d.lens = lens
    o = bpy.data.objects.new(name, d); o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.collection.objects.link(o)
    return o


def shoot(cam, w, h, path, samples=24):
    s = bpy.context.scene
    s.camera = cam; s.render.resolution_x, s.render.resolution_y = w, h; s.cycles.samples = samples
    s.render.filepath = path
    bpy.ops.render.render(write_still=True)
