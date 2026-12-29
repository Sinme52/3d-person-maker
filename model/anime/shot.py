"""A quick picture of a model without a browser: flat colours in two tones and outlines, seen from straight ahead or turned.

  picture(parts, mats, images, size=(600, 700), at=(0, 1400), scale=2.4, yaw=0, pitch=0, morphs={'happy': 1})

at: mm across and up in the middle of the picture; scale: pixels per mm. Good for comparing with a drawing (reader.py); the real look is the one in the viewer.
"""
import numpy as np
from numba import njit
from PIL import Image
from shape import *

LIGHT = norm([-.18, -1., .42])


@njit(cache=True)
def _fill(Q, UV, S, F, tex, dark, buf, col, cull, shift, soft):
    """Triangles with depth Q[:, 2] (small is near) into buf/col; tex in the light, dark in the shade (S: light at each point)."""
    H, W = buf.shape; th, tw = tex.shape[:2]
    for f in range(len(F)):
        a, b, c = F[f]; x0, y0, x1, y1, x2, y2 = Q[a, 0], Q[a, 1], Q[b, 0], Q[b, 1], Q[c, 0], Q[c, 1]; ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if ar == 0 or (cull and ar * cull > 0): continue
        for j in range(max(0, int(np.ceil(min(y0, y1, y2) - .5))), min(H, int(np.floor(max(y0, y1, y2) - .5)) + 1)):
            for i in range(max(0, int(np.ceil(min(x0, x1, x2) - .5))), min(W, int(np.floor(max(x0, x1, x2) - .5)) + 1)):
                px, py = i + .5, j + .5; w1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / ar; w2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / ar; w0 = 1 - w1 - w2
                if w0 < 0 or w1 < 0 or w2 < 0: continue
                z = w0 * Q[a, 2] + w1 * Q[b, 2] + w2 * Q[c, 2]
                if z >= buf[j, i]: continue
                buf[j, i] = z; u = w0 * UV[a, 0] + w1 * UV[b, 0] + w2 * UV[c, 0]; v = w0 * UV[a, 1] + w1 * UV[b, 1] + w2 * UV[c, 1]; u -= np.floor(u); v -= np.floor(v)
                k = (w0 * S[a] + w1 * S[b] + w2 * S[c] + shift) / soft + .5; k = min(1., max(0., k)); r, s = min(th - 1, int(v * th)), min(tw - 1, int(u * tw))
                for n in range(3): col[j, i, n] = tex[r, s, n] * k + dark[r, s, n] * (1 - k)


def turn(yaw, pitch):
    """Rotation of the head for a camera yaw degrees towards her left and pitch degrees above."""
    a, b = np.radians([yaw, pitch]); return np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])


def picture(parts, mats, images, size=(600, 700), at=(0, 1400), scale=2.4, yaw=0., pitch=0., morphs=None, back='#d7d7d7', fine=2, about=(0, 0, 1400)):
    W, H = size[0] * fine, size[1] * fine; buf = np.full((H, W), np.inf); col = np.empty((H, W, 3)); col[:] = [int(back[i:i + 2], 16) for i in (1, 3, 5)]; R = turn(yaw, pitch); k = scale * fine; about = np.array(about, float); arr = {}

    def tex(n):
        if n not in arr: arr[n] = np.ascontiguousarray(np.asarray(images[n].convert('RGB'), np.float64))
        return arr[n]
    for p in parts:
        m = mats[p['mat']]; V = p['V'] + sum((d * (morphs or {}).get(n, 0) for n, d in p['morphs'].items() if (morphs or {}).get(n)), np.zeros(3)); N = p['N'] @ R.T; see = lambda V: (lambda q: np.stack([W / 2 + (q[:, 0] + about[0] - at[0]) * k, H / 2 - (q[:, 2] + about[2] - at[1]) * k, q[:, 1]], -1))((V - about) @ R.T)
        t = tex(m['image']); d = tex(m['dusk']) if m.get('dusk') else t * (np.array([int(m.get('shade', '#ffffff')[i:i + 2], 16) for i in (1, 3, 5)]) / 255); s = N @ LIGHT; F = np.ascontiguousarray(p['F'])
        _fill(see(V), p['uv'], s, F, t, d, buf, col, 0 if m.get('two') else 1, m.get('shift', 0) + .02, max(.02, 1 - m.get('toony', .95)))
        if m.get('line') and p.get('line', True):
            ink = np.full((1, 1, 3), 0.); ink[0, 0] = [int(m['line'][i:i + 2], 16) for i in (1, 3, 5)]; _fill(see(V + p['N'] * m.get('width', 1) * .62), p['uv'], s, F, ink, ink, buf, col, -1, 0., 1.)
    im = Image.fromarray(col.clip(0, 255).round().astype(np.uint8)); return im.resize(size, Image.BOX) if fine > 1 else im
