"""python model/anime/fit.py style.json out.json: turns the numbers of a hair style until its outline is the drawn one in the three views of the reference."""
import copy, json, sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import face as fc
import strands
from shape import *

MM = 3.                                                       # size of a pixel of the comparison
LOW, HIGH, SIDE = 1290., 1580., 165.                           # what is compared: heights, and how far to the sides
VIEWS = dict(front=(0, 1, 531.5, 1, 0), side=(1, 0, 500., 1, 1024), back=(0, 1, 463., -1, 2048))      # axis across, axis of depth, middle column, which way, first column


def drawn(path, colour, far=42):
    """Where the drawing shows hair: near one colour, or a line inside of it."""
    a = np.asarray(Image.open(path).convert('RGB')).astype(float); c = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], float); q = a - a.mean(2, keepdims=True); hue = (np.linalg.norm(q - (c - c.mean()), axis=2) < 9) & (abs(a.mean(2) - c.mean()) < far * 1.6) & (np.linalg.norm(a - a[4, 4], axis=2) > 16)
    ink = a.mean(2) < 100; hue = nd.binary_opening(hue, iterations=2); m = nd.binary_closing(hue, iterations=5) | (ink & nd.binary_dilation(hue, iterations=4)); out = {}
    for v, (_, _, mid, way, first) in VIEWS.items():
        x, z = np.meshgrid(np.arange(-SIDE, SIDE, MM), np.arange(HIGH, LOW, -MM)); out[v] = nd.map_coordinates(m.astype(float), [fc.CHIN - (z - fc.ZC) / fc.K, first + mid + way * x / fc.K], order=1) > .5
    return out


def shown(X, solid):
    """The same from the points of the locks: hair where it is nearer than the head."""
    out = {}; shape = (len(np.arange(HIGH, LOW, -MM)), len(np.arange(-SIDE, SIDE, MM)))
    for v, (ax, dx, *_) in VIEWS.items():
        near = -1 if v == 'front' else 1; z = []
        for P in (X, solid):
            j, i = ((P[:, ax] + SIDE) / MM).round().astype(int), ((HIGH - P[:, 2]) / MM).round().astype(int); k = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1]); b = np.full(shape, -1e9); np.maximum.at(b, (i[k], j[k]), near * P[k, dx]); z.append(nd.grey_closing(b, 3))
        out[v] = (z[0] > z[1]) & (z[0] > -1e8)
    return out


def head():
    """Points of face, neck and ears."""
    th, t = np.meshgrid(np.linspace(-np.pi, np.pi, 260), np.linspace(0, fc.T_[21], 240), indexing='ij'); P = Parts(); fc.ears(P); e = np.vstack([p['V'] for p in P]); return np.vstack([fc.shell(th, t).reshape(-1, 3), *[e + np.random.default_rng(i).normal(0, 1.2, e.shape) for i in range(4)]])


def locks(style):
    out = []; t = np.linspace(0, 1, 60); u = np.linspace(-1, 1, 9)
    for g, m, X, on, O, half, _ in strands.lay(style):
        i = t * (X.shape[1] - 1); a = np.minimum(i.astype(int), X.shape[1] - 2); f = (i - a)[None, :, None, None]; Y = X[:, a] * (1 - f) + X[:, a + 1] * f; out.append(np.stack([Y[:, :, 0] * (x * (x - 1) / 2) + Y[:, :, 1] * (1 - x * x) + Y[:, :, 2] * (x * (x + 1) / 2) for x in u], 2).reshape(-1, 3))
    return np.vstack(out)


def score(style, want, solid):
    have = shown(locks(style), solid); return [float((have[v] & want[v]).sum() / (have[v] | want[v]).sum()) for v in VIEWS]


def knobs(style):
    """(place, step) of every number that may turn."""
    out = [(('volume', i, 1), 5.) for i in range(len(style['volume']))] + [(('sides', i, 1), .14) for i in range(len(style.get('sides', [])))]
    for k, g in enumerate(style['groups']):
        if g.get('dim') or g.get('fixed'): continue
        out += [(('groups', k, 'ends', i, 1), 10.) for i in range(len(g.get('ends', [])))] + [(('groups', k, n), 7.) for n in ('flare', 'curl') if n in g] + ([(('groups', k, 'width'), .18)] if 'width' in g else [])
        if g.get('both'): out += [(('groups', k, 'leave', i), 5.) for i in (0, 2)]
    return out


def fit(style, want, rounds=4, say=print):
    solid = head(); style = copy.deepcopy(style); K = knobs(style); size = dict((k, s) for k, s in K); best = sum(score(style, want, solid)); say('start', score(style, want, solid))
    def at(s, k):
        for i in k[:-1]: s = s[i]
        return s
    for r in range(rounds):
        for k, _ in K:
            for way in (1, -1):
                t = copy.deepcopy(style); at(t, k)[k[-1]] = round(at(t, k)[k[-1]] + way * size[k], 3); q = sum(score(t, want, solid))
                if q > best + 1e-4: style, best = t, q; size[k] *= 1.3; break
            else: size[k] *= .5
        say('round', r + 1, [round(x, 3) for x in score(style, want, solid)])
    return style


if __name__ == '__main__':
    import os
    s = json.load(open(sys.argv[1])); here = os.path.dirname(os.path.abspath(__file__)); w = drawn(sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, '..', '..', 'reference', 'courier_head.png'), s.get('colours', {}).get('lit', '#b3acc1')); s = fit(s, w)
    json.dump(s, open(sys.argv[2], 'w'), ensure_ascii=False, indent=1)
