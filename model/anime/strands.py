"""Hair from settings: every lock is combed over the skull from where it grows to where it leaves the head, then hangs, and the solver (sim.py) settles it.

A style is a dict (styles/*.json). Lengths in mm, angles in degrees; azimuth 0 is the front, + her left, 180 the back; elevation 90 is the top.
  volume: [[elevation, mm off the skull], ...]     how full the hair stands, may be given per group too
  hairline: [[azimuth, elevation], ...]    where the smooth top ends at the forehead and over the ears
  nape: [[degrees round the neck, mm above the chin], ...]   where hair stops growing behind the ears and on the neck; short: mm of the points along that edge; napes: 'lit' or 'dark'
  behind_ears: [names of groups that make way for the ears, as hair put behind them does]; the smooth top then does too
  groups: the locks, inner ones first; each settles on the head, the shoulders and all groups before it
    grow: [az, el, az, el, ...]       the line the roots stand on, from the first lock to the last; 'hairline' for all the way round from temple to temple, behind the ears and along the nape (with both: her left half)
    leave: [az, el, az, el, ...]      where the locks leave the head; locks run the shortest way over the skull from grow to leave
    ends: [[az, mm above the chin], ...]   height of the tips
    spray: [x, y, z], aim, full, drop, length: a tail that starts at a point towards aim, full mm thick, and turns down within drop mm
    band: [mm from the middle, mm wide, colour]   a ring round the start of a tail
    count, width (1 = just closed), jag (mm by which every second lock is shorter), stray (mm of chance)
    flare, curl (degrees out from the vertical below the head, and inwards at the tip), hold [at the head, at the tip] (0 hangs freely .. 1 stays as combed)
    sink: mm by which the roots start below where they are combed; out: [from, to] share of the length in which they come up
    tie: [x, y, z] of a band: locks are gathered there instead of leaving
"""
import numpy as np
import face as fc
import skeleton as sk
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from shape import *
from sim import Body, Net

MID = np.array([0., 2., 1452.])                                  # inside the skull, where directions are counted from
CHIN = fc.ZC


def ray(az, el):
    az, el = np.radians(az), np.radians(el); return np.stack(np.broadcast_arrays(np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)), -1)


def _skull():
    """Distance from MID to the plain skull by direction."""
    th, t = np.meshgrid(np.linspace(-np.pi, np.pi, 361), np.linspace(0, fc.T_JAW, 260), indexing='ij'); P = fc.shell(th, t).reshape(-1, 3) - MID; r = np.linalg.norm(P, axis=1)
    from scipy.spatial import cKDTree
    a, e = np.linspace(-180, 180, 181), np.linspace(-75, 90, 111); q = ray(a[:, None], e[None]); d, i = cKDTree(P / r[:, None]).query(q.reshape(-1, 3), k=4); w = 1 / (d + 1e-3); R = (r[i] * w).sum(1) / w.sum(1); R = R.reshape(181, 111)
    R = gaussian_filter1d(gaussian_filter1d(R, 1.5, axis=1, mode='nearest'), 1.5, axis=0, mode='wrap'); f = RegularGridInterpolator((a, e), R, bounds_error=False, fill_value=None)
    return lambda d: f(np.stack([np.degrees(np.arctan2(d[..., 0], -d[..., 1])), np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1))).clip(-75, 90)], -1))


SKULL = _skull()


def over(d, volume, sides=None):
    """Point above the skull in direction d. sides: [[azimuth, factor]] makes it fuller or flatter round the head."""
    el = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1))); v = np.array(volume, float); v = v[np.argsort(v[:, 0])]; o = np.interp(el, v[:, 0], v[:, 1])
    if sides is not None: s = np.array(sides, float); o = o * (1 + (np.interp(abs(np.degrees(np.arctan2(d[..., 0], -d[..., 1]))), s[:, 0], s[:, 1]) - 1) * step(85, 45, el))
    return MID + d * (SKULL(d) + o)[..., None]


# Where the back hair ends, read from photographs of people from behind (README): behind the ear it runs down close to the ear, passes the lobe, reaches lowest about two thirds out from the middle of the neck
# (half an ear's length below the lobe) and is a little higher in the middle. Degrees round the neck (0 front, 180 back), mm above the chin.
TOP = [[0, 32], [40, 26], [60, 4], [80, -14], [100, -20], [180, -38]]
NAPE = [[106, 80], [110, 66], [117, 52], [126, 38], [135, 26], [143, 21], [152, 25], [163, 31], [180, 32]]


def low(style):
    """The edge of the back hair on the skin of this very head: function of the angle round the neck (degrees) and mm above it -> points."""
    h = np.array(style.get('nape', NAPE), float); t = np.linspace(fc.T_[5], fc.T_[-1], 500)
    def at(th, up=0.):
        th, up = np.broadcast_arrays(np.asarray(th, float), up); z = CHIN + np.interp(abs(th), h[:, 0], h[:, 1]) + up; q = np.radians(th)[..., None]; Z = fc.shell(q, t)[..., 2]; i = np.argmin(abs(Z - z[..., None]), -1); return fc.shell(q[..., 0], t[i])
    return at


def around(style):
    """The whole hairline from her left temple over the ear, down behind it, along the nape and back up: directions from MID."""
    p = low(style)(np.linspace(abs(np.array(style.get('nape', NAPE), float)[0, 0]), 180, 40)) - MID; p = norm(p); h = np.array([q for q in style.get('hairline', TOP) if 50 <= q[0] <= 104], float); d = np.vstack([ray(h[:, 0], h[:, 1]), p]); d = np.vstack([d, d[-2::-1] * [-1, 1, 1]]); return even(d, 400)


def comb(g, style, rng):
    """Centre lines of a group as styled, before anything hangs: (locks, N, 3), and which part lies on the head."""
    n, N = g['count'], style.get('nodes', 26); f = np.linspace(0, 1, n) if n > 1 else np.array([.5])
    if 'spray' in g:                                          # a tail: locks fan out of one point and bend down
        out, face_ = [], []; aim = norm(g['aim']); x = norm(np.cross(aim, [0, 0, 1.])); L = max(g['length']); s = np.linspace(0, L, 120); T = norm(aim + np.array([0, 0, -1.]) * (s[:, None] / g.get('drop', 60)) ** 1.4); A = np.array(g['spray']) + np.r_[np.zeros((1, 3)), np.cumsum(T[1:] * np.diff(s)[:, None], 0)]; y = np.cross(x, T); t = s / L; full = g.get('full', 26) * np.interp(t, [0, .12, .45, 1], [.3, .75, 1, .55])
        for k in range(n):
            r, a = np.sqrt((k + .4) / n), k * 2.39996; o = x * np.cos(a) + y * np.sin(a); l = g['length'][1] + (g['length'][0] - g['length'][1]) * r + rng.uniform(-1, 1) * g.get('stray', 0); m = s <= l; out.append(even((A + o * (r * full)[:, None])[m], N)); face_.append(even(o[m], N))
        on = np.zeros((n, N), bool); on[:, :2] = True; return np.array(out), on, np.array(face_)
    line = lambda q: (lambda p: lambda f: ray(*[np.interp(f, np.linspace(0, 1, len(p)), p[:, i]) for i in (0, 1)]))(np.array(q, float).reshape(-1, 2)); grow, leave, azs = (lambda d: lambda f: norm(d[int(round(f * (len(d) - 1)))]))(around(style)[:200 if g.get('both') else 400]) if g['grow'] == 'hairline' else line(g['grow']), line(g['leave']), np.array(g['leave'], float).reshape(-1, 2)[:, 0]; vol, sides = g.get('volume', style['volume']), g.get('sides', style.get('sides')); out, on, tilt = [], [], []
    ends = np.array(g.get('ends', [[0, 0]]), float); mm = g.get('stray', 0)
    for k in range(n):
        az = np.interp(f[k], np.linspace(0, 1, len(azs)), azs); r, t = grow(f[k]), leave(f[k])
        if 'tie' in g: t = norm(np.array(g['tie']) - MID)
        w = np.arccos(np.clip(r @ t, -1, 1)); s = np.linspace(0, 1, 60)[:, None]; d = (np.sin((1 - s) * w) * r + np.sin(s * w) * t) / max(np.sin(w), 1e-6); A = over(norm(d), vol, sides)
        if 'tie' in g: A = A + (np.array(g['tie']) - A[-1]) * step(.55, 1, s); L = [A]; free = 0
        else:
            q = A[-1].copy(); T = norm(A[-1] - A[-4]); h = norm(q * [1, 1, 0] - MID * [1, 1, 0]); z1 = CHIN + np.interp(az if len(ends) > 1 else 0, ends[:, 0], ends[:, 1]) + (g.get('jag', 0) if k % 2 else 0) + rng.uniform(-1, 1) * mm
            th = np.arctan2(T @ h, -T[2]); need = max(q[2] - z1, 4); fl, cu = np.radians(g.get('flare', 0)), np.radians(g.get('curl', 0)); side = np.cross(h, [0, 0, 1.]) * (T @ np.cross(h, [0, 0, 1.])); pts = []; c = 0.
            for _ in range(700):
                c = (A[-1][2] - q[2]) / need
                if q[2] <= z1: break
                an = (th * (1 - step(0, .3, c)) + fl * step(0, .3, c) * (1 - step(.45, .8, c)) - cu * step(.45, 1, c)); q = q + 3 * norm(h * np.sin(an) + np.array([0, 0, -max(np.cos(an), .25)]) + side * (1 - step(0, .5, c))); pts.append(q)
            L = [A, np.array(pts).reshape(-1, 3)]; free = 1
        P = np.vstack(L); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; out.append(even(P, N)); on.append(np.linspace(0, 1, N) * l[-1] < l[59] if free else np.ones(N, bool))
    return np.array(out), np.array(on), None


def lay(style, seed=3):
    """The locks as styled: yields group, side, points (locks, N, 3 across, 3), which of them lie on the head, outward directions, half widths, how high every lock lies on its neighbours."""
    rng = np.random.default_rng(seed)
    for g in style['groups']:
        for m in ((1, -1) if g.get('both') else (0,)):
            C, on, fan = comb(g, style, rng); n, N = C.shape[:2]
            if m < 0: C = C * [-1, 1, 1]
            T = norm(np.gradient(C, axis=1)); O = C - MID; O[..., 2] *= .35; O = O if fan is None else fan * [m or 1, 1, 1]; O = norm(O - T * np.sum(O * T, -1, keepdims=True)); A = np.cross(T, O)                             # along, out, across
            gap = np.linalg.norm(np.diff(C, axis=0), axis=2) if n > 1 else np.full((1, N), g.get('wide', 20.)); wide = np.vstack([gap[:1], (gap[1:] + gap[:-1]) / 2, gap[-1:]]) if n > 2 else np.repeat(gap[:1], n, 0)
            if 'spray' in g: wide = np.full_like(wide, g['wide'])
            if 'tie' in g: wide = np.maximum(wide, 2)
            s = np.linspace(0, 1, N); p = g.get('point', .55); prof = np.where(s > p, 1 - (np.maximum(s - p, 0) / (1 - p)) ** g.get('blunt', 1.7), 1.) if 'tie' not in g else 1 + 0 * s; half = np.minimum(wide * .5 * g.get('width', 1.3), g.get('wide', 60) / 2 * (.35 + .65 * step(0, .4, s))) * np.maximum(prof, .02) * rng.uniform(.85, 1.15, (n, 1))
            if g.get('grow') == 'hairline': half = half * (.4 + .6 * step(0, .12, s))              # thin where they leave the skin, so that the edge is the hairline's
            lay = np.where(np.arange(n) % 2, g.get('over', 2.2), 0)[:, None, None] * step(.0, .3, s)[None, :, None]; C = C + O * lay
            u = np.array([-1, 0, 1.]); X = C[:, :, None] + A[:, :, None] * (half[..., None] * u)[..., None]; X = X - O[:, :, None] * (half[..., None] * u ** 2 * g.get('round', .22))[..., None]
            yield g, m, X, on, O, half, lay


def settle(style, body, seed=3, seconds=1.6):
    """-> [dict(name, group, X (N, 3, 3) points across and along, on)] of all locks."""
    locks = []
    for g, m, X, on, O, half, lay_ in lay(style, seed):
        n, N = on.shape
        net = Net(X.reshape(-1, 3)); I = np.arange(n * N * 3).reshape(n, N, 3); net.w[I[:, :2].ravel()] = 0; h0, h1 = g.get('hold', [.5, .02]); q = np.where(on, 1., 0); free = np.cumsum(~on, 1) / np.maximum((~on).sum(1, keepdims=True), 1)
        hold = np.where(on, .5, h0 * .12 * (1 - free) ** 2 + h1 * .12); net.hold = np.repeat(hold[..., None], 3, 2).ravel(); net.gap = np.repeat(np.where(on, 2., g.get('gap', 3.) + lay_[..., 0])[..., None], 3, 2).ravel()
        net.link(I[:, 1:], I[:, :-1]); net.link(I[:, :, 1:], I[:, :, :-1]); net.link(I[:, 1:, 1:], I[:, :-1, :-1]); net.link(I[:, 1:, :-1], I[:, :-1, 1:]); net.link(I[:, :, 0], I[:, :, 2], 1e-7); net.link(I[:, 2:], I[:, :-2], 10 ** -g.get('stiff', 5.))
        fall = g.get('fall', 0)
        if fall:                                                 # long hair starts lifted off the shoulders and comes down on them
            first = net.x.reshape(n, N, 3, 3).copy()
            for k in range(n):
                i = max(int(on[k].sum()) - 1, 1); h = norm((first[k, i, 1] - MID) * [1, 1, 0]); ax = np.cross(h, [0, 0, 1.]); a = np.radians(fall); q = first[k, i:] - first[k, i, 1]; first[k, i:] = first[k, i, 1] + q * np.cos(a) + np.cross(ax, q) * np.sin(a) + ax * (q @ ax)[..., None] * (1 - np.cos(a))
                if (first[k, -1, 1] - first[k, i, 1]) @ h < 0: raise ValueError('lifted inwards')
            net.x = first.reshape(-1, 3)
        net.run(g.get('seconds', seconds), body, sub=max(style.get('steps', 6), 8 if fall else 0), drag=4., grip=g.get('grip', .2)); Y = net.x.reshape(n, N, 3, 3)
        for k in range(n): locks.append(dict(group=g, name=f"{g['name']}{'' if m == 0 else '.L' if m > 0 else '.R'}", i=k, n=n, X=Y[k], on=on[k], half=half[k], first=X[k]))
        N_ = norm(np.cross(np.gradient(Y, axis=1), np.gradient(Y, axis=2))); N_ = N_ * np.sign(np.sum(N_ * O[:, :, None], -1, keepdims=True)); k = ~np.repeat(np.repeat(on[..., None], 3, 2)[..., None], 1, 3)[..., 0]
        up = lambda G: np.stack([(G[:, :-1] * (1 - t) + G[:, 1:] * t) for t in (0, .34, .67)], 2).reshape(n, -1, 3, 3); q = up(Y); m_ = up(N_); q2 = np.concatenate([q, (q[:, :, :1] + q[:, :, 1:2]) / 2, (q[:, :, 1:2] + q[:, :, 2:]) / 2], 2); m2 = np.concatenate([m_, m_[:, :, :1], m_[:, :, 2:]], 2)
        if not g.get('ghost'): body = body + Body(q2.reshape(-1, 3), m2.reshape(-1, 3))
    return locks


def tuck(style, ear, skin):
    """How hair makes way for the ears, as when it is put behind them: function of the middle of a lock, half its width and its points. ear: points of the left one, skin: of the head."""
    from matplotlib.path import Path as Line
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import ConvexHull
    q = ear[:, 1:]; q = q[ConvexHull(q).vertices]; c = np.array([q[:, 0].min() + 2.5, np.mean([q[:, 1].min(), q[:, 1].max()]) - 4]); d = q - c; a = np.degrees(np.arctan2(d[:, 1], d[:, 0])); o = np.argsort(a); edge = lambda t: np.interp(t, a[o], np.hypot(*d.T)[o], period=360)
    k = (skin[:, 0] > 30) & (abs(skin[:, 1]) < 95); side = LinearNDInterpolator(skin[k][:, 1:], skin[k][:, 0])
    def move(mid, half, X, reach=1.):
        """Spots within the outline go out over its edge, those round it make room."""
        e = mid[..., 1:] - c; r = np.hypot(e[..., 0], e[..., 1]); R = edge(np.degrees(np.arctan2(e[..., 1], e[..., 0]))) + half; w = np.where(r < R * (1 + reach), (R + r * reach / (1 + reach) - r), 0) * step(40, 58, abs(mid[..., 0])); u = e / np.maximum(r, 1e-6)[..., None]
        Y = X.copy(); Y[..., 1:] += (w[..., None] * u)[..., None, :] if X.ndim > mid.ndim else w[..., None] * u; x0, x1 = side(X[..., 1:]), side(Y[..., 1:]); Y[..., 0] += np.sign(X[..., 0]) * np.nan_to_num(x1 - x0) * step(40, 58, abs(X[..., 0])); return Y
    return move


def tucked(locks, style, move):
    for l in locks:
        if l['group']['name'] not in style.get('behind_ears', ()): continue
        X = l['X']; h = np.minimum(np.linalg.norm((X[:, 2] - X[:, 0])[:, 1:], axis=1) / 2, 9.) + .5
        for reach in (1., .3, .3): X = X + gaussian_filter1d(move(X[:, 1], h, X, reach) - X, 1.3, axis=0, mode='nearest')      # only the way it moves is smoothed: roots and bands stay where they are
        l['X'] = move(X[:, 1], h * .7, X, .2)
    return locks


LEVELS = {'light': dict(locks=.6, finer=.5, across=3, nodes=16, steps=5, bones=.6), 'standard': dict(locks=1, finer=1, across=5, nodes=26, steps=6, bones=1), 'fine': dict(locks=1.6, finer=1.5, across=7, nodes=40, steps=9, bones=1.6)}


def grade(style, level):
    """The same style, coarser or finer: number of locks, rows and columns of each, points and steps of the solver, swaying bones."""
    q = LEVELS[level]; more = min(q['locks'], (CELLS[0] * CELLS[1] - 2) / sum(g['count'] * (2 if g.get('both') else 1) for g in style['groups'])); out = dict(style, finer=q['finer'], across=q['across'], nodes=q['nodes'], steps=q['steps'], groups=[])
    for g in style['groups']:
        n = max(int(g['count'] * more), min(g['count'], 2)) if more > 1 else max(int(np.ceil(g['count'] * more)), min(g['count'], 2)); h = dict(g, count=n)
        if 'spray' in g: h['wide'] = g['wide'] * (g['count'] / n) ** .5
        if g.get('bones', 3): h['bones'] = max(1, int(round(g.get('bones', 3) * q['bones'])))
        out['groups'].append(h)
    return out


CELLS = (20, 6)                                                 # locks across and down the picture


def _smooth(X, m):
    """The same lock with m rows, closer together towards the tip."""
    n = len(X); t = np.linspace(0, 1, n); q = np.linspace(0, 1, m) ** .9; return CubicSpline(t, gaussian_filter1d(X, .7, axis=0, mode='nearest') * np.sin(np.pi * t.clip(0, 1))[:, None, None] ** .3 + X * (1 - np.sin(np.pi * t)[:, None, None] ** .3), axis=0)(q), q


def chains(locks):
    """Swaying bones: a few per group, each along the locks around it. -> joint names; every lock learns its weights."""
    out = []
    for name in dict.fromkeys(l['name'] for l in locks):
        L = [l for l in locks if l['name'] == name]; g = L[0]['group']; k = min(g.get('bones', 3), len(L))
        if not k: continue
        f = np.array([l['i'] / max(l['n'] - 1, 1) for l in L]); at = np.linspace(0, 1, k) if k > 1 else np.array([.5]); w = np.exp(-((f[:, None] - at) * max(k - 1, 1) / .55) ** 2) + 1e-6; w /= w.sum(1, keepdims=True)
        for j in range(k):
            v = w[:, j] / w[:, j].sum(); p = []
            for c in (0, .5, 1): p.append(sum(q * np.array([np.interp((l['a'] + (1 - l['a']) * c), np.linspace(0, 1, len(l['X'])), l['X'][:, 1, i]) for i in range(3)]) for q, l in zip(v, L)))
            out.append(sk.chain(f'hair_{name.replace(".", "")}{j}', p, 'head'))
        for l, r in zip(L, w): l['sway'] = [(f'hair_{name.replace(".", "")}{j}', r[j]) for j in range(k)]
    return out


def mesh(P, locks, style, rows=17):
    """Every lock as a closed lens with a picture of its own."""
    cw, ch = 1 / CELLS[0], 1 / CELLS[1]; c5 = style.get('across', 5); u = np.linspace(-1, 1, c5); core = {k: np.mean([l['X'][:, 1] for l in locks if l['name'] == k], 0) for k in {l['name'] for l in locks if 'spray' in l['group']}}
    for k, l in enumerate(locks):
        g = l['group']; Y, s = _smooth(l['X'], int(round(g.get('rows', rows) * style.get('finer', 1)))); m = len(Y); a, b, c = Y[:, 0], Y[:, 1], Y[:, 2]
        S = np.stack([a * (x * (x - 1) / 2) + b * (1 - x * x) + c * (x * (x + 1) / 2) for x in u]); T = np.gradient(b, axis=0); n = norm(np.cross(T, c - a)); o = b - MID; o[:, 2] *= .35
        if 'side' not in l: l['side'] = np.sign(np.sum(n * o, -1, keepdims=True)) if l['name'] not in core else np.full((m, 1), np.sign(np.sum(n * (b - _smooth(core[l['name']][:, None], m)[0][:, 0]))) or 1.)      # the locks of a tail face away from its middle
        n = n * l['side']; half = np.linalg.norm(c - a, axis=1) / 2
        sink = -g.get('sink', 6) * (1 - step(*g.get('out', (.05, .3)), s)); th = np.minimum(g.get('thick', 3.4), half * .5); S = S + n[None] * (sink + th * (1 - u[:, None] ** 2) * g.get('bulge', 1.))[..., None]; I = b + n * (sink - th * .5)[:, None]
        V = np.vstack([S.reshape(-1, 3), I]); G = grid(c5, m); e = lambda i, j, flip: (lambda q: q[:, ::-1] if flip else q)(np.vstack([np.stack([i[:-1], j[:-1], j[1:]], 1), np.stack([i[:-1], j[1:], i[1:]], 1)])); r = np.arange(m)
        G = outward(V, G, np.vstack([np.tile(n, (c5, 1)), n])); q = np.vstack([e(r, c5 * m + r, False), e(c5 * m + r, (c5 - 1) * m + r, False)]); q = outward(V, q, -np.vstack([np.tile(n, (c5, 1)), n])); F = np.vstack([G, q])
        ball = norm(V - MID - np.array([0, 0, 1.]) * np.minimum(V[:, 2:] - MID[2], 0) * .8); N = normals(V, F); N[c5 * m:] = -np.repeat(n, 1, 0); w = g.get('ball', .55); N[:c5 * m] = norm(N[:c5 * m] * (1 - w) + ball[:c5 * m] * w)
        cx, cy = k % CELLS[0], k // CELLS[0]; uv = np.stack([np.repeat((cx + .5 + .44 * u) * cw, m), np.tile((cy + .02 + .93 * s) * ch, c5)], -1); uv = np.vstack([uv, np.tile([(cx + .5) * cw, (cy + .985) * ch], (m, 1))])
        l['a'] = float(l['on'].mean()) * .8; l['s'] = np.r_[np.tile(s, c5), s]; l['z'] = b[:, 2]
        l['part'] = P.add(f"hair_{l['name']}{k}", V, F, 'hair', 'head', 'Hair', N, uv, line=g.get('line', True))
    joints = chains(locks)
    for l in locks:
        if 'sway' not in l: continue
        s, a = l['s'], l['a']; on = step(a, a + (1 - a) * .3, s); low = step(a + (1 - a) * .35, a + (1 - a) * .75, s)
        l['part']['bones'] = [('head', 1 - on)] + [(b + f'_{j}', w * on * (low if j else 1 - low)) for b, w in l['sway'] for j in (0, 1)]
    return joints


def bands(P, style, uv):
    """The rings that hold the tails. uv: colour -> its spot in the picture 'trim'."""
    for g in style['groups']:
        if 'band' not in g: continue
        big, wide, c = g['band']; aim = norm(np.array(g['aim'], float)); x = norm(np.cross(aim, [0, 0, 1.])); y = np.cross(aim, x); a, b = np.meshgrid(np.arange(20) / 20 * 2 * np.pi, np.arange(10) / 10 * 2 * np.pi, indexing='ij'); o = x * np.cos(a)[..., None] + y * np.sin(a)[..., None]
        n = o * np.cos(b)[..., None] + aim * np.sin(b)[..., None]; V = (np.array(g['spray'], float) + aim * wide * .5 + o * big + o * np.cos(b)[..., None] * 1.8 + aim * (np.sin(b) * wide / 2)[..., None]).reshape(-1, 3); i = np.arange(200).reshape(20, 10); F = np.vstack([np.stack([i, np.roll(i, -1, 0), np.roll(np.roll(i, -1, 0), -1, 1)], -1).reshape(-1, 3), np.stack([i, np.roll(np.roll(i, -1, 0), -1, 1), np.roll(i, -1, 1)], -1).reshape(-1, 3)]); n = n.reshape(-1, 3)
        e, c5 = np.meshgrid(np.linspace(-1, 1, 7) * np.pi / 2, np.arange(12) / 12 * 2 * np.pi); ball = aim * np.sin(e)[..., None] * (wide / 2 + 5) + (x * np.cos(c5)[..., None] + y * np.sin(c5)[..., None]) * np.cos(e)[..., None] * (big + 1); ball = ball.reshape(-1, 3); knot = grid(12, 7, True)      # hair that fills the ring
        for m in ((1, -1) if g.get('both') else (1,)): P.add(f"hair_knot_{g['name']}{'.L' if m > 0 else '.R'}", (np.array(g['spray'], float) + aim * wide * .5 + ball) * [m, 1, 1], outward(ball * [m, 1, 1], knot, ball * [m, 1, 1]), 'hair', 'head', 'Hair', ball * [m, 1, 1], np.tile([(CELLS[0] - .5) / CELLS[0], (CELLS[1] - .7) / CELLS[1]], (84, 1)), line=False)
        for m in ((1, -1) if g.get('both') else (1,)): P.add(f"band_{g['name']}{'.L' if m > 0 else '.R'}", V * [m, 1, 1], outward(V * [m, 1, 1], F, n * [m, 1, 1]), 'trim', 'head', 'Hair', n * [m, 1, 1], np.tile(uv(c), (200, 1)))


def cap(P, style, move=None):
    """The smooth top the locks come out of, down to the hairline."""
    h = np.array(style.get('hairline', TOP), float); f = style.get('finer', 1); nu, nv = int(12 * f) * 4 + 1, int(14 * f) + 1; az = np.linspace(-180, 180, nu); t = np.linspace(0, 1, nv) ** 1.2; el = 89.9 + (np.interp(abs(az), h[:, 0], h[:, 1])[:, None] - 89.9) * t; d = ray(az[:, None], el)
    v = [[a, b * style.get('under', .72) - 1] for a, b in style['volume']]; V = over(d, v, style.get('sides')).reshape(-1, 3); V = move(V, 1.5, V, .5) if move and style.get('behind_ears') else V; n = norm(d.reshape(-1, 3)); u = .5 + az[:, None] / 360 * .98 + 0 * el
    P.add('hair_cap', V, outward(V, grid(nu, nv), n), 'hair', 'head', 'Hair', n, np.stack([(CELLS[0] - 1 + .1 + .8 * u) / CELLS[0], (CELLS[1] - 1 + .05 + .55 * np.broadcast_to(t, u.shape)) / CELLS[1]], -1).reshape(-1, 2))


def nape(P, style, shape, uv=None):
    """The short hair on the neck, laid on the skin down to the hairline; it bends with the neck as the skin does."""
    f = style.get('finer', 1); teeth = int(11 * f) * 2 + 1; nu, nv = teeth * 2 + 1, 11; h = np.array(style.get('nape', NAPE), float); a = np.linspace(h[0, 0], 360 - h[0, 0], nu); a[1:-1] += np.random.default_rng(9).uniform(-.32, .32, nu - 2) * (a[1] - a[0]); a = np.where(a > 180, a - 360, a); at = low(style); t = np.linspace(0, 1, nv)[None]
    rng = np.random.default_rng(4); jag = style.get('short', 7.); up = np.where(np.arange(nu) % 2, 0, 1.) * jag * rng.uniform(.6, 1.3, nu); up = up + rng.uniform(-.3, .3, nu) * jag; top = np.maximum(118 - (at(a)[:, 2] - CHIN), 6)
    q = at(a[:, None] + 0 * t, top[:, None] * (1 - t) + up[:, None] * t); s = at(a[:, None] + 1. + 0 * t, top[:, None] * (1 - t) + up[:, None] * t) - at(a[:, None] - 1. + 0 * t, top[:, None] * (1 - t) + up[:, None] * t); n = norm(np.cross(np.gradient(q, axis=1), s)); n = n * np.sign(np.sum(n * (q - [0, -10, 0]) * [1, 1, 0], -1, keepdims=True)); V = (q + n * (2.2 - 1.7 * t)[..., None]).reshape(-1, 3); n = n.reshape(-1, 3)
    dark = style.get('napes', 'dark') == 'dark'; k = uv if uv is not None else (.5 / CELLS[0], .985 / CELLS[1]) if dark else ((CELLS[0] - .5) / CELLS[0], (CELLS[1] - .7) / CELLS[1])
    return P.add('nape', shape(V), outward(V, grid(nu, nv), n), 'hair', fc._head_bones(V), 'Hair', n, np.tile(k, (len(V), 1)), line=False)


def picture(locks, style, colours, size=(2400, 2400), seed=5):
    """One small picture per lock: plain, darker towards the tip where the style says so, a few lines along it, glints at one height of the head."""
    hexa = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float); lit, dark, glint, line = (hexa(colours[k]) for k in ('lit', 'dark', 'glint', 'line')); W, H = size; w, h = W // CELLS[0], H // CELLS[1]; im = np.tile(lit, (H, W, 1)); rng = np.random.default_rng(seed)
    y, x = (np.mgrid[0:h, 0:w] + .5) / [[[h]], [[w]]]; u = (x - .5) / .44; s = (y - .02) / .93; band = style.get('glints', [1512, 14])
    for k, l in enumerate(locks):
        g = l['group']; c = np.tile(lit, (h, w, 1)); z = np.interp(s, np.linspace(0, 1, len(l['z'])) ** .9, l['z']); wide = max(np.max(l['half']), 2); mix = lambda c, m, q: c * (1 - m[..., None]) + q * m[..., None]
        if g.get('dim'): c = np.tile(dark, (h, w, 1))
        else:
            at, much = g.get('shade', [.74, .16]); f = s - at                     # dark wedges that grow towards the tip between brighter ones
            for q in np.linspace(-1, 1, max(int(wide / 3.2), 3)): q = q + rng.uniform(-.12, .12); f = f - rng.choice([.15, .5, 1.3]) * much * np.clip(1 - abs(u - q) / rng.uniform(.14, .34), 0, 1)
            c = mix(c, np.clip(f * 180 + .5, 0, 1), dark)
            for _ in range(max(1, int(wide / 9))):                                  # lines along the lock
                q, a, b = rng.uniform(-.7, .7), rng.uniform(.15, .6), rng.uniform(.6, 1.0); t = np.clip((s - a) / (b - a), 0, 1); c = mix(c, np.clip((np.sin(np.pi * t) ** .6 * .55 - abs(u - q * (1 - .3 * s)) * wide) * 3, 0, 1) * .75, line if rng.random() < .35 else dark)
            for _ in range(int(wide * .9)):                                         # glints
                q = rng.uniform(-.95, .95); r = band[1] * rng.uniform(.4, 1.1); m = np.clip(1 - abs(z - band[0] - 5 * np.sin(k + q * 2)) / r, 0, 1); c = mix(c, np.clip((m ** .7 * rng.uniform(.3, .8) - abs(u - q) * wide) * 4, 0, 1), glint)
        c[y > .965] = dark; j, i = k // CELLS[0], k % CELLS[0]; im[j * h:(j + 1) * h, i * w:(i + 1) * w] = c
    return Image.fromarray(im.clip(0, 255).round().astype('uint8'))
