"""python model/anime/motion.py character.json out [light|standard|fine]

Simulates the hair and the skirt of a figure while it walks and writes the same second of walking three ways:
  out_live.vrm    the body's movement only; hair and skirt sway by spring bones, worked out by whatever shows the file
  out_bones.glb   the simulation as a fixed animation of a few handles (bones) that carry the cloth and the locks along
  out_points.glb  the simulation as a fixed animation of every point (one morph target per picture)
"""
import json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import character, face, sewing, strands, vrm
import skeleton as sk
from shape import *
from sim import Body, Net

RATE, KEEP = 60, 2                                               # pictures per second of the solver; every KEEP-th is written


def walk(t, long=1.):
    """Turns (degrees about x: left, y: back, z: up) of the bones at moment t (0..1) of a pair of steps, and the shift of the hips in mm."""
    s = np.sin(2 * np.pi * t); c = np.cos(2 * np.pi * t); out = {'hips': (0, 0, 7 * s), 'spine': (3, 0, -5 * s), 'chest': (0, 0, -7 * s), 'neck': (-1, 0, 3 * s), 'head': (-2 + 1.5 * np.cos(4 * np.pi * t), 0, 2 * s)}
    for n, m in (('left', 1), ('right', -1)):
        q, p = m * s, m * c; out[n + 'UpperLeg'] = (-4 - 27 * q, 0, 0); out[n + 'LowerLeg'] = (8 + 44 * max(p, 0) ** 1.3 * (1 - .25 * q) + 8 * max(-q, 0), 0, 0); out[n + 'Foot'] = (-4 - 14 * max(q, 0) + 16 * max(-q, 0) * (1 - max(p, 0)), 0, 0); out[n + 'UpperArm'] = (22 * q, 4 * m, 0); out[n + 'LowerArm'] = (-12 + 10 * q, 0, 0)
    return out, np.array([5 * s, 0, -14 + 11 * np.cos(4 * np.pi * t)]) * long


class Figure:
    """Places and turns of all bones at a moment, and what hangs on them."""

    def __init__(self): self.G, self.pos = sk.rest(); self.up = {b: p for b, (_, p) in sk.BONES.items()}

    def at(self, turns, shift):
        Q, P, own = {}, {}, {}
        for b, p in self.up.items():
            R = Rotation.from_euler('xyz', turns.get(b, (0, 0, 0)), degrees=True).as_matrix(); own[b] = (self.G[p] if p else np.eye(3)) @ R @ self.G[b].T; Q[b] = own[b] if p is None else Q[p] @ own[b]; P[b] = self.pos[b] + shift if p is None else P[p] + Q[p] @ (self.pos[b] - self.pos[p])
        return Q, P, own

    def skin(self, V, bones, Q, P, N=None):
        """V, N: at rest (T-pose)."""
        out = np.zeros_like(V); n = np.zeros_like(V); tot = sum(w for _, w in bones)[:, None]
        for b, w in bones:
            if w.max() > 1e-5: out += w[:, None] * ((V - self.pos[b]) @ Q[b].T + P[b]); n += 0 if N is None else w[:, None] * (N @ Q[b].T)
        return out / tot, norm(n)


def solid(parts, fig, gap=6.):
    """What hair and cloth lie on, as points that move with the bones."""
    V, N, W = [], [], []
    for p in parts:
        F = p['F'][p['outside'][p['F']].all(1)] if 'outside' in p else p['F']; B = Body.of([(p['V'], F)], gap); i = cKDTree(p['V']).query(B.V)[1]; b = [(k, w[i]) for k, w in p['bones']]; v, n, _ = sk.to_rest(B.V, B.N, b, fig.G, fig.pos); V.append(v); N.append(n); W.append(b)
    V, N, o = np.vstack(V), np.vstack(N), np.cumsum([0] + [len(v) for v in V]); names = sorted({k for b in W for k, _ in b}); w = {k: np.zeros(len(V)) for k in names}
    for b, a, e in zip(W, o, o[1:]):
        for k, q in b: w[k][a:e] += q
    return lambda Q, P: Body(*fig.skin(V, list(w.items()), Q, P, N))


def follow(net, bone, moves, body, sub, **k):
    """Run the net while its goals and pinned points go with a bone. -> its points, seen from that bone, at every picture of the last round."""
    rest, fig, n = net.goal.copy(), moves[0], len(moves[1]); out = []; pin = net.w == 0; origin = fig.pos[bone]
    place = lambda f: (lambda Q, P: (Q[bone], P[bone]))(*moves[1][f % n][:2])
    def aim(f): R, p = place(f); net.goal = (rest - origin) @ R.T + p; return net.goal
    net.x = aim(0).copy(); rounds = 3
    def each(q, f):
        R, p = place(f + 1)
        if f >= (rounds - 1) * n - 1: out.append((q.x - p) @ R + origin)
        aim(f + 2); q.x[pin] = q.goal[pin]
    aim(1); net.x[pin] = net.goal[pin]; net.run(rounds * n / RATE, lambda t: body(*moves[1][int(round(t * RATE)) % n][:2]), sub=sub, turns=2, drag=1.2, each=each, **k)
    X = np.array(out); return X - (X[-1] - X[0])[None] * np.linspace(0, 1, len(X))[:, None, None]           # the end meets the beginning


def fitted(A, B, w):
    """Turn and shift that bring points A to B best, by weight."""
    a, b = (A * w[:, None]).sum(0) / w.sum(), (B * w[:, None]).sum(0) / w.sum(); U, _, T = np.linalg.svd(((A - a) * w[:, None]).T @ (B - b)); R = T.T @ np.diag([1, 1, np.sign(np.linalg.det(T.T @ U.T))]) @ U.T; return R, b - R @ a


def handles(parts, rest, moved, weights, bone, name):
    """Weights of a few handles for all points -> tracks and how far the points end up from the simulation (mm)."""
    turns, shifts, places = {}, {}, {}; T = len(moved); near = np.zeros((T, len(rest), 3)); tot = weights.sum(1)
    for j in range(weights.shape[1]):
        w = weights[:, j]; c = (rest * w[:, None]).sum(0) / w.sum(); k = f'{name}{j}'; sk.BONES[k] = (c, bone); o = sk.BONES[bone][0]; q = [fitted(rest, m, w) for m in moved]; turns[k] = np.array([R for R, _ in q]); shifts[k] = np.array([R @ c + t - o for R, t in q])
        for f, (R, t) in enumerate(q): near[f] += w[:, None] * (rest @ R.T + t)
    near += (1 - tot)[None, :, None] * rest[None]; return turns, shifts, np.linalg.norm(near - moved, axis=2)


def main(c, out, level='standard'):
    keep = dict(sk.BONES); c = json.load(open(c)) if isinstance(c, str) else c
    if c['clothes'][0]['kind'] != 'skirt': raise SystemExit('only a skirt, as the first of the clothes, is simulated in movement so far')
    S = character.make(c, level); sk.BONES.clear(); sk.BONES.update(S['bones']); up = S['shape'].lift; n = RATE; fig = Figure(); long = float(S['shape'].z(868.) / 868); poses = [fig.at(*walk(f / n, long)) for f in range(n)]; moves = (fig, poses); P = S['parts']; q = strands.LEVELS[level]
    lie = [p for p in P if p['mesh'] != 'Hair' and p['name'].split('.')[0] in ('leg', 'hips', 'boot', 'jacket', 'collar', 'sleeve', 'chest', 'neck') or (p['name'].startswith('cloth') and 'outside' not in p and p['name'] != 'cloth0')]; ground = solid(lie, fig); g = c['clothes'][0]; skirt = next(p for p in P if p['name'] == 'cloth0'); t1 = time.time()
    # skirt
    nv = int(22 * sewing.LEVELS[level]['down']); o = int(skirt['outside'].sum() - nv if 'outside' in skirt and len(skirt['V']) % (2 * nv) else (skirt['outside'].sum() if 'outside' in skirt else len(skirt['V']) - (0 if g.get('pleats') else nv))); nu = o // nv; G = skirt['V'][:o]; net = Net(G); I = np.arange(o).reshape(nu, nv); net.w[I[:, 0]] = 0; net.gap[:] = 4 if g.get('pleats') else 12; t = np.linspace(0, 1, nv); net.hold[:] = np.repeat((.05 * (1 - t) ** 6 + (.0002 if g.get('pleats') else 0))[None], nu, 0).ravel(); sewing.links(net, I, True, 10 ** -g.get('swing', 4.2)); wave = follow(net, 'hips', moves, ground, 8, grip=.2); t2 = time.time()
    # hair
    L = S['locks']; X = np.array([l['X'] for l in L]) + up; on = np.array([l['on'] for l in L]); N, k = X.shape[1], len(L); net = Net(X.reshape(-1, 3)); I = np.arange(k * N * 3).reshape(k, N, 3); fixed = on | (np.arange(N)[None] < 2); net.w[I[fixed].ravel()] = 0; sway = np.array([bool(l['group'].get('bones', 3)) for l in L]); free = np.cumsum(~on, 1) / np.maximum((~on).sum(1, keepdims=True), 1); net.hold = np.repeat((np.where(sway, .003, .05)[:, None] * (1 - .7 * free))[..., None], 3, 2).ravel(); net.gap[:] = 1.
    for a, b, s in ((I[:, 1:], I[:, :-1], 0), (I[:, :, 1:], I[:, :, :-1], 0), (I[:, 1:, 1:], I[:, :-1, :-1], 0), (I[:, 1:, :-1], I[:, :-1, 1:], 0), (I[:, :, 0], I[:, :, 2], 1e-7), (I[:, 2:], I[:, :-2], 1e-5)): net.link(a, b, s)
    face_ = [p for p in P if p['name'] in ('head', 'skin', 'face')]; both = solid(lie + face_, fig); locks = follow(net, 'head', moves, both, 6, grip=.1).reshape(-1, k, N, 3, 3); t3 = time.time(); wave, locks = wave[::KEEP], locks[::KEEP]; T = len(wave)
    # the points of the finished parts in every picture
    def cloth(Y):
        Q = Y; F = grid(nu, nv, True); m = welded(Q, F); m = m * np.sign(np.sum(m * (Q - Q.mean(0)) * [1, 1, 0])); m0 = skirt['N'][:o]; out = [Q]
        if 'outside' in skirt: out.append(Q - m * 3)
        rest = len(skirt['V']) - sum(map(len, out)); return np.vstack(out + ([Q[:rest]] if rest else []))
    first = cloth(G); wave = np.array([skirt['V'] + cloth(Y) - first for Y in wave]); hairs = [l['part'] for l in L]; own = dict(sk.BONES); st = dict(json.load(open(f"{character.HERE}/styles/{c['hair']}.json")) if isinstance(c['hair'], str) else c['hair'], **{k: q[k] for k in ('finer', 'across')})
    def strand(Y): D = Parts(); strands.mesh(D, [dict(l, X=y - up, group=dict(l['group'], bones=0)) for l, y in zip(L, Y)], st); return np.vstack([p['V'] for p in D]) + up
    base = strand(X); H0 = np.vstack([p['V'] for p in hairs]); flow = np.array([H0 + strand(Y) - base for Y in locks]); sk.BONES.clear(); sk.BONES.update(own); times = np.arange(T) * KEEP / RATE; body = [poses[(f * KEEP) % n] for f in range(T)]; human = [b for b in keep if '_' not in b and any(abs(m[2][b] - np.eye(3)).max() > 1e-9 for m in body)]
    tracks = dict(name='walk', times=times, turns={b: np.array([m[2][b] for m in body]) for b in human}, moves={'hips': np.array([m[1]['hips'] for m in body])}, weights={}); report = dict(level=level, skirt_seconds=round(t2 - t1, 1), hair_seconds=round(t3 - t2, 1), pictures=T); springs = S['springs']; common = (S['mats'], S['images'])
    report['live'] = vrm.write(out + '_live.vrm', P, *common, springs, S['colliders'], animation=tracks); sway_ = {j for s in springs for j in s['joints'] if j.startswith(('skirt', 'hair_'))}
    # handles
    for b in sway_: sk.BONES.pop(b)
    count, rows = dict(light=(8, 3), standard=(16, 5), fine=(24, 6))[level]; V = skirt['V']; mid = G.mean(0); a = (np.arctan2(V[:, 0] - mid[0], -(V[:, 1] - mid[1])) / (2 * np.pi) * count) % count; d = np.clip((V[:, 2].max() - V[:, 2]) / np.ptp(V[:, 2]), 0, 1) * rows; hat = lambda x: np.clip(1 - abs(x), 0, 1) ** 2 * (3 - 2 * np.clip(1 - abs(x), 0, 1)); W = np.stack([hat((a - i + count / 2) % count - count / 2) * hat(d - j) for i in range(count) for j in range(1, rows + 1)], 1)
    turn, move, e1 = handles([skirt], V, wave, W, 'hips', 'cloth_'); names = [f'cloth_{j}' for j in range(W.shape[1])]; A = [p for p in P if not any(p is x for x in [skirt] + hairs)]; A1 = A + [dict(skirt, bones=[('hips', 1 - W.sum(1))] + [(b, W[:, j]) for j, b in enumerate(names)])]
    jn = sorted({b for p in hairs for b, _ in p['bones'] if b != 'head'}); W = np.zeros((len(H0), len(jn))); s = 0; cut = []
    for p in hairs:
        for b, w in p['bones']:
            if b != 'head': W[s:s + len(w), jn.index(b)] = w
        cut.append((s, s + len(p['V']))); s += len(p['V'])
    t_, m_, e2 = handles(hairs, H0, flow, W, 'head', 'lock_'); A1 += [dict(p, bones=[('head', 1 - W[a:b].sum(1))] + [(f'lock_{j}', W[a:b, j]) for j in range(len(jn))]) for p, (a, b) in zip(hairs, cut)]
    report['bones'] = vrm.write(out + '_bones.glb', A1, *common, animation=dict(tracks, turns={**tracks['turns'], **turn, **t_}, moves={**tracks['moves'], **move, **m_}), figure=False); report['bones']['off_mm'] = dict(skirt=[round(float(e1.mean()), 1), round(float(np.quantile(e1, .99)), 1)], hair=[round(float(e2.mean()), 1), round(float(np.quantile(e2, .99)), 1)])
    # every point
    for b in list(sk.BONES):
        if b.startswith(('cloth_', 'lock_')): sk.BONES.pop(b)
    f = [f'p{i:02d}' for i in range(T - 1)]; one = lambda p, D, b: dict(p, mesh='Moving', bones=[(b, np.ones(len(p['V'])))], morphs={k: D[i] - p['V'] for i, k in enumerate(f)}); A2 = A + [one(skirt, wave, 'hips')] + [one(p, flow[:, a:b], 'head') for p, (a, b) in zip(hairs, cut)]; E = np.eye(T - 1)[np.r_[np.arange(T - 1), 0]]
    report['points'] = vrm.write(out + '_points.glb', A2, *common, animation=dict(tracks, weights={'Moving': E}), figure=False, frames=f); report['moving_points'] = len(V) + len(H0); sk.BONES.clear(); sk.BONES.update(keep); print(json.dumps(report, indent=1)); return report


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'standard')
