"""The bones of the figure (VRM humanoid names), measured on the turnaround, and the change from its A-pose to the T-pose a VRM file rests in."""
import numpy as np
from shape import norm, D

A = np.array
SHO, ELB, WRI = A([113, 12, 1207.]), A([211, 15, 1031.]), A([304, 32, 862.])
HIP, KNEE, ANK = A([72, -14, 868.]), A([104, -22, 470.]), A([125, 14, 105.])
HAND = norm([.60, .06, -.80])                                  # the way the hand points
PALM = norm(np.cross(HAND, [0, -1., 0]) * 1.0)                  # out of the back of the hand: away from the body
PALM = PALM if PALM[0] > 0 else -PALM
FORE = norm(np.cross(HAND, PALM)); FORE = FORE if FORE[1] < 0 else -FORE     # towards the thumb (forward)


def _fingers():
    """Joints of each finger: root, middle, end joint, tip (her left hand)."""
    at = lambda l, f, o: WRI + HAND * l + FORE * f + PALM * o; out = {}
    for n, l, f, o, a, k in (('Index', 78, 21, 1, 1.5, (35, 21, 18)), ('Middle', 81, 7, 2, .5, (39, 24, 19)), ('Ring', 77, -7, 1, -1.5, (36, 22, 18)), ('Little', 69, -19.5, -1, -3.5, (28, 17, 16))):
        d = np.cos(a * D) * HAND + np.sin(a * D) * FORE; p = [at(l, f, o)]; bend = 0
        for i, s in enumerate(k): bend += (7, 11, 9)[i]; p.append(p[-1] + s * (np.cos(bend * D) * d - np.sin(bend * D) * PALM))
        out[n] = p
    p = [at(20, 19, -7), at(47, 33, -15), at(74, 40, -20), at(96, 42, -23)]; out['Thumb'] = p
    return out


FINGERS = _fingers()


def _bones():
    b = {'hips': (A([0, -14, 900.]), None), 'spine': (A([0, -18, 975.]), 'hips'), 'chest': (A([0, -18, 1060.]), 'spine'), 'upperChest': (A([0, -8, 1140.]), 'chest'), 'neck': (A([0, -11, 1285.]), 'upperChest'), 'head': (A([0, -12, 1383.]), 'neck'),
         'leftEye': (A([19.6, -54.7, 1437.]), 'head'), 'rightEye': (A([-19.6, -54.7, 1437.]), 'head')}      # eyes: on the line through the iris square to the eyeball, so that it glides along it; the joint sits higher than the iris, which so moves back behind the lower lid when it looks down
    side = {'Shoulder': (A([14, -36, 1256.]), 'upperChest'), 'UpperArm': (SHO, 'Shoulder'), 'LowerArm': (ELB, 'UpperArm'), 'Hand': (WRI, 'LowerArm'), 'UpperLeg': (HIP, 'hips'), 'LowerLeg': (KNEE, 'UpperLeg'), 'Foot': (ANK, 'LowerLeg'), 'Toes': (A([134, -82, 34.]), 'Foot')}
    for n, p in FINGERS.items():
        j = ('Metacarpal', 'Proximal', 'Distal') if n == 'Thumb' else ('Proximal', 'Intermediate', 'Distal')
        for i in range(3): side[n + j[i]] = (p[i], 'Hand' if i == 0 else n + j[i - 1])
    for s, m in (('left', 1), ('right', -1)):
        for n, (h, p) in side.items(): b[s + n] = (h * [m, 1, 1], p if p in ('upperChest', 'hips') else s + p)
    return b


BONES = _bones()


def chain(name, points, parent):
    """Extra bones along points, for hair, skirt and scarf; the last point only marks the end."""
    p = parent
    for i, q in enumerate(points): BONES[f'{name}_{i}'] = (np.asarray(q, float), p); p = f'{name}_{i}'
    return [f'{name}_{i}' for i in range(len(points))]


def between(a, b):
    """Shortest turn that takes direction a to b."""
    a, b = norm(a), norm(b); v = np.cross(a, b); c = a @ b; K = A([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def rest():
    """T-pose -> {bone: turn}, {bone: place}. Only the arms move."""
    G = {b: np.eye(3) for b in BONES}; T = {'left': A([1., 0, 0]), 'right': A([-1., 0, 0])}
    for s, m in (('left', A([1, 1, 1.])), ('right', A([-1, 1, 1.]))):
        p = lambda b: BONES[s + b][0]; G[s + 'UpperArm'] = between(p('LowerArm') - p('UpperArm'), T[s]); G[s + 'LowerArm'] = between(p('Hand') - p('LowerArm'), T[s]); h = between(HAND * m, T[s]); G[s + 'Hand'] = h
        for b, (_, p) in BONES.items():
            if b.startswith(s) and p and (p == s + 'Hand' or G[p] is h) and b != s + 'Hand': G[b] = h
    pos = {}
    for b, (h, p) in BONES.items(): pos[b] = h.copy() if p is None else pos[p] + G[p] @ (h - BONES[p][0])       # parents come first in BONES
    return G, pos


def to_rest(V, N, bones, G, pos):
    """Points and normals of the A-pose -> the T-pose points that the same weights bring back exactly to where they were."""
    M = np.zeros((len(V), 3, 3)); t = np.zeros((len(V), 3)); tot = np.zeros(len(V))
    for b, w in bones:
        R = G[b].T; M += w[:, None, None] * R; t += w[:, None] * (BONES[b][0] - R @ pos[b]); tot += w
    M /= tot[:, None, None]; t /= tot[:, None]; I = np.linalg.inv(M)
    return np.einsum('nij,nj->ni', I, V - t), norm(np.einsum('nji,nj->ni', M, N)), I
