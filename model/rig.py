"""Armature, vertex weights and the shield-bearer pose."""
import numpy as np
from kit import norm, smoothstep
from armor import SHO, ELB, WRI, FA, UP, d_torso, d_arm
from gear import FINGERS, HD, HF, HO, GRIP_X, GRIP_Y

HIP, KNEE, ANK = np.array([95, 0, 985.]), np.array([160, 10, 555.]), np.array([198, 36, 150.])
A = np.array


def _bones():
    b = {'root': (A([0, 0, 0.]), A([0, 80, 0.]), None), 'hips': (A([0, -5, 1050.]), A([0, -8, 1140.]), 'root'),
         'spine': (A([0, -8, 1140.]), A([0, -10, 1250.]), 'hips'), 'chest': (A([0, -10, 1250.]), A([0, 12, 1425.]), 'spine'),
         'neck': (A([0, 14, 1425.]), A([0, 6, 1505.]), 'chest'), 'head': (A([0, 6, 1505.]), A([0, 8, 1700.]), 'neck')}
    side = {'clavicle': (A([25, 15, 1405.]), SHO, 'chest'), 'upper_arm': (SHO, ELB, 'clavicle.L'), 'pauldron': (SHO, SHO + [60, 0, 0], 'clavicle.L'),
            'forearm': (ELB, WRI, 'upper_arm.L'), 'elbow': (ELB, ELB + FA.o * 50, 'upper_arm.L'), 'hand': (WRI, WRI + HD * 92, 'forearm.L'),
            'thigh': (HIP, KNEE, 'hips'), 'knee': (KNEE, KNEE + [0, -60, 0], 'thigh.L'), 'shin': (KNEE, ANK, 'thigh.L'), 'foot': (ANK, A([233, -150, 25.]), 'shin.L')}
    for n, j in FINGERS.items():
        for i in range(3):
            side[f'{n}{i + 1}'] = (j[i], j[i + 1], 'hand.L' if i == 0 else f'{n}{i}.L')
    m = A([-1., 1, 1])
    for k, (h, t, p) in side.items():
        b[k + '.L'] = (h, t, p)
        b[k + '.R'] = (h * m, t * m, p.replace('.L', '.R'))
    b['shield'] = (A([0, 0, 0.]), A([0, 0, 100.]), 'forearm.L')
    b['sword'] = (A([0, 0, 0.]), A([0, 0, 100.]), 'hand.R')
    return b


BONES = _bones()


def weights(V, spec):
    """Part binding -> [(bone, weight array)]. Plain bone names are rigid; a few names blend over a joint."""
    one = np.ones(len(V))
    name, s = (spec[:-2], spec[-2:]) if spec[-2:] in ('.L', '.R') else (spec, '')
    P = V * [-1 if s == '.R' else 1, 1, 1]
    z = P[:, 2]
    if name in ('neck_base',):
        return [('chest', one)]
    if name == 'torso':
        c, h = smoothstep(1150, 1270, z), smoothstep(1170, 1090, z)
        return [('chest', c), ('hips', h), ('spine', np.clip(1 - c - h, 0, 1))]
    if name == 'face':
        n = smoothstep(1492, 1462, z); c = smoothstep(1440, 1410, z)
        return [('head', 1 - n), ('neck', n * (1 - c)), ('chest', n * c)]
    if name in ('skirt_front', 'skirt_back'):
        k = .30 * smoothstep(1050, 560, z); r = smoothstep(-60, 60, P[:, 0])
        return [('hips', 1 - k), ('thigh.L', k * r), ('thigh.R', k * (1 - r))]
    if name == 'skirt_side':
        k = .6 * smoothstep(1080, 640, z)
        return [('hips', 1 - k), ('thigh' + s, k)]
    if name == 'arm':
        k = smoothstep(-40, 40, (P - ELB) @ norm(FA.d + UP.d)); c = smoothstep(30, -30, (P - SHO) @ UP.d)
        return [('upper_arm' + s, (1 - k) * (1 - c)), ('forearm' + s, k), ('clavicle' + s, (1 - k) * c)]
    if name == 'shoulder':                               # chest wall -> clavicle over the top -> arm
        k = smoothstep(-26, 12, d_torso(P, 6.2) - np.maximum(d_arm(P), 0)) * smoothstep(-45, 50, (P - SHO) @ UP.d)
        k = np.where((P - SHO) @ UP.d > 60, np.maximum(k, smoothstep(12, 4, d_arm(P)) * smoothstep(60, 100, (P - SHO) @ UP.d)), k)
        c = (1 - k) * smoothstep(95, 160, P[:, 0])
        return [('upper_arm' + s, k), ('clavicle' + s, c), ('chest', 1 - k - c)]
    if name == 'lame':
        k = .2 + .65 * smoothstep(1350, 1303, z)
        return [('pauldron' + s, 1 - k), ('upper_arm' + s, k)]
    if name == 'pauldron_tab':
        k = smoothstep(92, 136, P[:, 0])
        return [('pauldron' + s, k), ('chest', 1 - k)]
    if name == 'leg':
        h, k = smoothstep(910, 1010, z), smoothstep(595, 515, z)
        return [('hips', h), ('thigh' + s, (1 - h) * (1 - k)), ('shin' + s, k)]
    if name == 'glove':
        return [(b + s, w) for b, w in _glove(P)]
    return [(spec, one)]


def _glove(P):
    segs = {n: np.array(j) for n, j in FINGERS.items()}
    D = np.stack([np.min([np.linalg.norm(P - (a + np.clip((P - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)[:, None] * (b - a)), axis=1)
                          for a, b in zip(j[:-1], j[1:])], 0) for j in segs.values()])
    own = np.argmin(D, 0)
    out = {'hand': np.zeros(len(P))}
    for k, (n, j) in enumerate(segs.items()):
        w = own == k
        prev = np.ones(len(P))
        for i in range(3):
            d = norm(j[i + 1] - j[i])
            soft = 9 if n == 'thumb' and i == 0 else 5
            t = smoothstep(-soft, soft, (P - j[i]) @ d) * prev
            if i == 0:
                out['hand'] += w * (1 - t)
            else:
                out[f'{n}{i}'] = w * (prev - t)
            prev = t
        out[f'{n}3'] = w * prev
    return list(out.items())


# ------------------------------------------------------------------ pose

def rot(axis, deg):
    a = norm(axis); t = np.radians(deg); K = A([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def frame(d, o):
    d = norm(d); o = norm(o - d * np.dot(o, d))
    return np.stack([d, np.cross(o, d), o], 1)


def turn(a, b):
    """Shortest rotation taking direction a onto b."""
    a, b = norm(a), norm(b)
    return rot(np.cross(a, b), np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def aim(d0, o0, d1, o1):
    """Rotation taking direction d0 with outward o0 onto d1, o1."""
    return frame(d1, np.asarray(o1, float)) @ frame(d0, np.asarray(o0, float)).T


THUMB_REST = [(20, 24, -8), (52, 47, -20), (84, 53, -27), (108, 51, -31)]
THUMB_GRIP = [(20, 24, -8), (50, 45, -35), (78, 40, -58), (97, 23, -67)]
GRIP = (88.0, 1.0, -26.0)                 # handle centre in hand space


def pose_stance():
    """World-space rotation and position for every bone: shield up on the left, sword lowered on the right."""
    G = {'root': np.eye(3)}
    X, Y, Z = np.eye(3)
    mir = np.diag([-1., 1, 1])
    G['hips'] = rot(Z, 6)
    G['spine'] = rot(Z, 2) @ rot(X, -1)
    G['chest'] = rot(Z, -3) @ rot(X, -1) @ rot(Y, -1.5)
    G['neck'] = rot(Z, 4)
    G['head'] = rot(Z, 13) @ rot(X, 1.5) @ rot(Y, 2)
    # legs: weight on her right leg, left foot a small step forward
    for s, f, (hd, kd) in (('.L', 1, ((.17, -.10, -1), (.10, .13, -1))), ('.R', -1, ((-.16, .06, -1), (-.09, .10, -1)))):
        d0, d1 = KNEE - HIP, ANK - KNEE
        d0, d1 = (d0, d1) if f > 0 else (mir @ d0, mir @ d1)
        fw = norm([.22 * f, -1, 0])
        fw0 = A([0, -1., 0])
        G['thigh' + s] = aim(d0, fw0, A(hd, float), fw)
        G['shin' + s] = aim(d1, fw0, A(kd, float), fw)
        G['knee' + s] = slerp(G['thigh' + s], G['shin' + s], .5)
        G['foot' + s] = rot(Z, (14 if f > 0 else -12))
    # left arm carries the shield
    d, o = norm([-.42, -.89, .10]), A([.9, -.42, .06])
    G['clavicle.L'] = G['chest'] @ rot(Y, -5) @ rot(Z, -5)
    G['upper_arm.L'] = aim(UP.d, UP.o, [.60, -.10, -.79], [.8, .0, .6])
    G['forearm.L'] = aim(FA.d, FA.o, d, o)
    G['hand.L'] = aim(HD, HO, d, o)
    # right arm lowers the sword to the side
    B = norm([-.42, -.38, -.83])
    o_ = A([-.45, -.88, .15])
    ob = norm(o_ - B * np.dot(o_, B))
    bk = np.cross(ob, B); bk = bk if bk[1] > 0 else -bk
    hd = norm(np.cos(np.radians(44)) * B + np.sin(np.radians(44)) * bk)
    hd0, ho0, fd0, fo0, ud0, uo0 = (mir @ v for v in (HD, HO, FA.d, FA.o, UP.d, UP.o))
    G['clavicle.R'] = G['chest']
    G['upper_arm.R'] = aim(ud0, uo0, [-.42, .08, -.90], [-.9, .1, .42])
    G['forearm.R'] = aim(fd0, fo0, [-.36, -.40, -.84], ob)
    G['hand.R'] = aim(hd0, ho0, hd, ob)
    for s, m in (('.L', np.eye(3)), ('.R', mir)):
        G['pauldron' + s] = slerp(G['clavicle' + s], G['upper_arm' + s], .5)
        G['elbow' + s] = slerp(G['upper_arm' + s], G['forearm' + s], .5)
        ax = np.cross(HD, HO) * 1.0
        for n in FINGERS:
            R = np.eye(3)
            for i in range(3):
                if n == 'thumb':                         # fold over the closed index finger
                    a, b = (np.array(q[i + 1], float) - q[i] for q in (THUMB_REST, THUMB_GRIP))
                    B3 = np.stack([HD, HF, HO], 1)
                    R = turn(B3 @ a, B3 @ b)
                else:
                    R = R @ rot(ax, -[62, 78, 52][i] * _bend)
                G[f'{n}{i + 1}{s}'] = G['hand' + s] @ (m @ R @ m)
    pos = {'root': A([0, 0, 0.])}
    order = [b for b in BONES if b not in ('shield', 'sword')]
    for b in sorted(order, key=_depth):
        h, _, p = BONES[b]
        if p:
            pos[b] = pos[p] + G[p] @ (h - BONES[p][0])
    # plant the lower foot on the ground
    low = min((pos['foot' + s] + G['foot' + s] @ (A([hs * 210, -60, 0]) - A([hs * 198, 36, 150])))[2] for s, hs in (('.L', 1), ('.R', -1)))
    for b in pos:
        if b != 'root':
            pos[b] = pos[b] - [0, 0, low]
    grip = lambda s, m: pos['hand' + s] + G['hand' + s] @ (m @ (HD * GRIP[0] + HF * GRIP[1] + HO * GRIP[2]))
    dh, oh = G['hand.L'] @ HD, G['hand.L'] @ HO
    G['shield'] = np.stack([-dh, -oh, np.cross(dh, oh)], 1)
    pos['shield'] = grip('.L', np.eye(3)) - G['shield'] @ A([GRIP_X, GRIP_Y, 0])
    fl = G['hand.R'] @ (mir @ HO)
    G['sword'] = np.stack([np.cross(fl, B), fl, B], 1)
    pos['sword'] = grip('.R', mir)
    return G, pos


# finger direction signs, resolved once from the geometry: closing must move the fingertips towards the palm
def _sgn(axis, v):
    return 1.0 if (rot(axis, 10) @ v - v) @ HO < 0 else -1.0


_bend = -_sgn(np.cross(HD, HO), HD)


def slerp(R0, R1, t):
    from scipy.spatial.transform import Rotation as Ro, Slerp
    return Slerp([0, 1], Ro.from_matrix(np.stack([R0, R1])))(t).as_matrix()


def _depth(b):
    n = 0
    while BONES[b][2]:
        b = BONES[b][2]; n += 1
    return n


def make_armature():
    import bpy
    from mathutils import Vector
    arm = bpy.data.armatures.new('KnightRig'); o = bpy.data.objects.new('KnightRig', arm)
    bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode='EDIT')
    for n, (h, t, p) in BONES.items():
        e = arm.edit_bones.new(n)
        e.head, e.tail = Vector(h * .001), Vector(t * .001)
        if p:
            e.parent = arm.edit_bones[p]
    bpy.ops.object.mode_set(mode='OBJECT')
    o.show_in_front = True; arm.display_type = 'STICK'
    return o


def apply_pose(arm, G, pos, frame_=None):
    """Write the pose as local bone transforms, optionally keyed at a frame."""
    from mathutils import Matrix
    P = {}
    for n in sorted(BONES, key=_depth):
        b = arm.pose.bones[n]; rest = b.bone.matrix_local
        M = Matrix.Translation(pos[n] * .001) @ Matrix(G[n].tolist()).to_4x4() @ Matrix.Translation(-BONES[n][0] * .001) @ rest
        P[n] = M
        par = b.parent
        base = P[par.name] @ par.bone.matrix_local.inverted() @ rest if par else rest
        b.rotation_mode = 'QUATERNION'
        b.matrix_basis = base.inverted() @ M
        if frame_ is not None:
            for ch in ('location', 'rotation_quaternion'):
                b.keyframe_insert(ch, frame=frame_)


def bind(arm, objs):
    for o in objs:
        o.parent = arm
        m = o.modifiers.new('Rig', 'ARMATURE'); m.object = arm


def lbs(G, pos):
    """Pose kit.PARTS directly (used for fast previews)."""
    import kit
    for p in kit.PARTS:
        out = np.zeros_like(p['V']); tot = np.zeros(len(out))
        for b, w in weights(p['V'], p['bone']):
            out += w[:, None] * ((p['V'] - BONES[b][0]) @ G[b].T + pos[b]); tot += w
        p['V'] = out / np.maximum(tot, 1e-6)[:, None]
