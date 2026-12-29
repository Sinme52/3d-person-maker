"""Another face from the courier's: every number says how far it differs from hers (1 or 0 = the same).

  with looks.worn({'eyes': {'height': .8, 'tilt': 6}, 'head': {'jaw': 1.1}, 'colours': {'iris': '#8a5a3c'}}): ...

While the face is worn, face.py, paint.py and strands.py build it, its expressions, its picture and the skull under the hair. LIMITS names all settings.
"""
import colorsys
from contextlib import contextmanager
import numpy as np
import body
import face as fc
import paint
import skeleton as sk
import strands
from shape import *

# part: setting: (lowest, highest, plain, what it does)
LIMITS = {
    'head': dict(width=(.94, 1.08, 1, 'width of the whole head'), cheek=(.95, 1.08, 1, 'width at the cheeks'), jaw=(.86, 1.18, 1, 'width at the corners of the jaw'), corner=(0, 1.5, 1, 'how marked the corners of the jaw below the ears are'), chin=(.6, 3.2, 1, 'pointed .. broad chin'), length=(-6, 16, 0, 'mm the chin lies lower'), recede=(-4, 10, 0, 'mm the lower lip and the chin lie further back, seen from the side'), neck=(.92, 2.3, 1, 'thickness of the neck; from 1.8 it is as wide as the jaw, and the muscle down to the shoulders grows with it'), sinew=(0, 1, 0, 'how clearly the muscles at the front of the neck are drawn')),
    'eyes': dict(width=(.65, 1.12, 1, 'width'), height=(.35, 1.15, 1, 'how far they are open'), tilt=(-8, 12, 0, 'degrees: outer corner higher (+) or lower (-)'), apart=(-9, 3, 0, 'mm further apart'), up=(-6, 9, 0, 'mm higher'), iris=(.7, 1.25, 1, 'size of the iris'), lash=(.3, 1.4, 1, 'thickness of the lashes'), crease=(0, 2, 1, 'thickness of the fold above the eye')),
    'brows': dict(up=(-12, 6, 0, 'mm higher'), tilt=(-10, 18, 0, 'degrees: outer end higher (+) or lower (-)'), thick=(.6, 3.6, 1, 'thickness'), width=(.7, 1.15, 1, 'length'), arch=(0, 1.8, 1, 'how bent they are')),
    'nose': dict(out=(.6, 1.35, 1, 'how far it stands out'), up=(-8, 3, 0, 'mm higher'), bridge=(-3, 8, 0, 'mm the bridge stands out further: from scooped to straight'), wide=(.8, 1.35, 1, 'width')),
    'mouth': dict(width=(.7, 1.75, 1, 'width'), up=(-7, 4, 0, 'mm higher'), lips=(.4, 1.6, 1, 'how full the lips are'), muzzle=(0, 1.6, 1, 'how far the skin between nose and mouth is carried forward')),
    'ears': dict(size=(.8, 1.2, 1, 'size'), point=(0, 1.3, 0, 'pointed: 1 is an elf')),
}
COLOURS = ('skin', 'shadow', 'blush', 'iris'); OTHER = ('rosy', 'marks')      # rosy: strength of the blush 0..1; marks: [[mm to her left, mm above the chin, radius mm, colour], ...]


def settings(c):
    """All settings with the plain ones filled in; says so if one is unknown or beyond what the face can take."""
    for k in c:
        if k not in LIMITS and k not in ('colours', *OTHER): raise ValueError(f'face: no part {k}; there are {", ".join(LIMITS)}, colours, {", ".join(OTHER)}')
    out = {}
    for part, L in LIMITS.items():
        given = c.get(part, {}); out[part] = {k: v[2] for k, v in L.items()}
        for k, v in given.items():
            if k not in L: raise ValueError(f'face: {part} has no {k}; there are {", ".join(L)}')
            if not L[k][0] <= v <= L[k][1]: raise ValueError(f'face: {part} {k} = {v} is outside {L[k][0]} .. {L[k][1]}')
            out[part][k] = v
    narrow, reach = out['head']['width'] * out['head']['cheek'], 46.7 * (out['eyes']['width'] - 1) * .5 + out['eyes']['apart']
    if narrow < .92 or reach > 73.5 * (narrow - 1) + 5.9: raise ValueError('face: the eyes reach round the side of this head; make head width or cheek larger, or eyes width or apart smaller')
    for k in c.get('colours', {}):
        if k not in COLOURS: raise ValueError(f'face: no colour {k}; there are {", ".join(COLOURS)}')
    return out


def _hsv(c): return np.array(colorsys.rgb_to_hsv(*[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]))
def _hex(h): return '#' + ''.join(f'{int(round(v * 255)):02x}' for v in colorsys.hsv_to_rgb(h[0] % 1, *np.clip(h[1:], 0, 1)))


def irises(colour):
    """The colours of an iris from the one of its lower half, spread as in the courier's eyes."""
    own = dict(paint.IRISES, edge='#a5dcd6'); a, b = _hsv(paint.IRISES['low']), _hsv(colour); grey = min(b[1] / a[1], 1.6); out = {}
    for k, c in own.items():
        h = _hsv(c); d = abs((h[0] - a[0] + .5) % 1 - .5) * .5; sun = np.sign((1 / 6 - b[0] + .5) % 1 - .5); d = d * sun * (1 if h[2] > a[2] else -1); f = np.clip((h[2] - a[2]) / (1 - a[2]), 0, 1); v = h[2] / a[2] * b[2] if h[2] <= a[2] else b[2] + (1 - b[2]) * f; out[k] = _hex((b[0] + d, h[1] * grey, v)) if k not in ('pupil', 'rim') else c
    return out


def skins(c):
    """Shadow, blush and lines that go with a colour of skin."""
    a, b = _hsv(paint.SKIN), _hsv(c['skin']); like = lambda q, much=1.: (lambda h: _hex((h[0] + (b[0] - a[0]) * .6, h[1] + (b[1] - a[1]) * .8 * much, h[2] * (b[2] / a[2]) ** 1.15)))(_hsv(q))
    return dict(SKIN=c['skin'], SHADOW=c.get('shadow') or like(paint.SHADOW), BLUSH=c.get('blush') or like(paint.BLUSH), SHINE=like(paint.SHINE, .8), NOSTRIL=like(paint.NOSTRIL))


@contextmanager
def worn(c):
    """Everything built inside has this face."""
    if not c: yield; return
    q = settings(c); own = [(m, dict(vars(m))) for m in (fc, paint, strands, body)]; bones = dict(sk.BONES)
    try: _put(q, c); yield
    finally:
        for m, d in own: vars(m).update(d)
        for b in ('leftEye', 'rightEye'): sk.BONES[b] = bones[b]


def _neck(R, own, much, jaw):
    """Rings under the jaw for a neck this much thicker. It grows into the shoulders: what is left of the way out to them is shared out anew, and the muscle that runs down there (trapezius) is lifted."""
    k = much - 1; more = max(k, 0); side = 33.5 * much; at = lambda x, y: np.interp(np.arange(16, 27), x, y); old = R.copy()
    edge = min(side, R[15, 3]); R[16:19, 3] = np.maximum(own[16:19] * [jaw, jaw, (1 + jaw) / 2], [edge * .965, edge * .99, edge + 4 * max(1 - more / .6, 0)]) + (side - edge) * np.array([.12, .3, .55]); R[19:21, 3] = (side - np.array([.2, 0]) * (side - edge)) * (1 + .03 * min(more, 1) * np.array([1, 2.5]))
    R[21:, 3] = 116 - (116 - own[21:]) * (116 - R[20, 3]) / 82.5; R[21:, 2] += more * np.array([8, 13, 18, 20, 16, 3])
    R[18:, 1] *= 1 + .45 * k / (1 + .5 * more) * at([16, 21, 25, 26], [1, 1, 0, 0])[2:]; R[17, 1] = min(R[17, 1], R[18, 1] - 2.5)      # the throat comes forward less than the sides go out
    nape = 27 * (1 + .7 * k); R[11:19, 5] *= 1 + .7 * k * np.array([.1, .2, .32, .48, .65, .82, .95, 1]); R[19:, 5] = 61 - (61 - old[19:, 5]) * (61 - nape) / 34; R[20:, 4] += more * np.array([3, 6, 7, 7, 5, 2, 0])
    if not k: return
    z = np.linspace(1240, 1304, 9); y = lambda A, a, b, z: np.interp(z, A[18:, a][::-1], A[18:, b][::-1]); t = body.TORSO; new = np.array(t(z)); new = new + [y(R, a, b, z) - y(old, a, b, z) for a, b in ((2, 3), (0, 1), (4, 5))]      # the body under the clothes follows
    low = np.array([950, 978, 1010, 1040, 1080, 1120, 1160, 1185, 1212.]); body.TORSO = table([(a, *v) for a, v in zip(np.r_[low, z], np.vstack([np.array(t(low)).T, new.T]))]); body.NECK = much


def _put(q, c):
    h, e, b, n, m, a = (q[k] for k in ('head', 'eyes', 'brows', 'nose', 'mouth', 'ears')); K = fc.K; form = dict(fc.FORM)
    # shell: widths by ring, chin and jaw
    i = np.arange(len(fc.RINGS)); f = lambda x, y: PchipInterpolator(x, y)(i); R = fc.RINGS.copy(); w = h['width']
    wide = f([0, 6, 9, 13, 15, 26], [w, w, w * h['cheek'], w * h['jaw'], w * h['jaw'], w * h['jaw']]); own = R[:, 3].copy(); R[:16, 3] *= wide[:16]; _neck(R, own, h['neck'], w * h['jaw'])
    R[11:19, 1] += h['recede'] * np.array([.35, .8, 1, 1, 1, .85, .45, .15])
    for j in range(8, 17): R[j, 3] = min(R[j, 3], R[j - 1, 3] - .35)                     # the jaw never stands out below the cheeks
    R[:, 8] = 1 + (R[:, 8] - 1) * f([0, 9, 14, 17, 22], [1, 1, h['chin'], h['chin'] ** .5, 1]); drop = lambda z: -h['length'] * step(1398, 1332, z) * step(1262, 1318, z)
    for k in (0, 2, 4): R[:, k] += drop(R[:, k])
    T = np.r_[0, np.cumsum(np.maximum.reduce([np.hypot(np.diff(R[:, 0]), np.diff(R[:, 1])), np.hypot(np.diff(R[:, 2]), np.diff(R[:, 3])), np.full(len(R) - 1, 6.)]))]
    # eyes
    mid = np.array([636., 471.]); t = np.radians(e['tilt']); turn = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]); size = np.array([e['width'], e['height']]); move = np.array([e['apart'], -e['up']]) / K
    at = lambda p: ((np.asarray(p, float) - mid) * size) @ turn.T + mid + move; near = lambda p: np.asarray(p, float) + move
    flat = at; end = (flat(fc.CORNERS)[1, 0] - fc.CX) * K; room = 70.5 * min(1, w, w * h['cheek']) - .8; x0 = end - 20      # on a narrow head the outer corner stays in front of the turn to the side
    if end > room: at = lambda p: (lambda q: np.stack([np.where((q[:, 0] - fc.CX) * K > x0, fc.CX + (x0 + ((q[:, 0] - fc.CX) * K - x0) * (room - x0) / 20) / K, q[:, 0]), q[:, 1]], -1))(np.atleast_2d(flat(p)))
    up = PchipInterpolator(*np.array(fc.EYE_UP, float).T, extrapolate=False); lash = np.array(fc.LASH, float); over = up(np.clip(lash[:, 0], 589.5, 683)) - lash[:, 1]
    fold = np.array(fc.LID, float); thick = lambda p, d: p - np.stack([0 * d, np.maximum(d, 0) * (e['lash'] / size[1] - 1) * (size[1] > 0)], -1)
    lash = at(thick(lash, over)); lid = at(fold) - [0, 6 * max(1 - size[1], 0)]; spikes = [(at(np.array(p, float) - [0, 9 * (e['lash'] / size[1] - 1)]), tuple(np.array(v) * e['lash'])) for p, v in fc.SPIKES]
    box = np.array([560., 420, 150, 100]); grow = np.array([size[0], max(size[1], .8)]); s2 = grow * (1 + abs(np.sin(t)) * np.array([.3, 1.2])); c0 = mid + move; form['eye_box'] = (*(c0 + (box[:2] - mid) * s2), *(box[2:] * s2)); k = (size[0] * size[1]) ** .5 * e['iris']
    iris = (tuple(flat(fc.IRIS[0])), tuple(np.array(fc.IRIS[1]) * k)); shift = (np.array(iris[0]) - fc.IRIS[0]) * K * [1, -1]
    form['socket'] = (38 + e['apart'], 1420 + e['up'], 23 * size[0], 18 * max(size[1], .8)); least = min(w, w * h['cheek']); form['front'] = 70.5 * min(1, least); form['lash'] = 62 * min(1, least); form.update(crease=e['crease'], lid=.4, ball=2., tuck=4., bare=True)
    # brows
    bm = np.array([630., 386.]); t = np.radians(b['tilt']); B = np.array(fc.BROW, float); line = np.interp(B[:, 0], B[[0, -1], 0], B[[0, -1], 1]); B[:, 1] = line + (B[:, 1] - line) * b['arch'] + 8 * (b['arch'] - 1); B = ((B - bm) * [b['width'], 1]) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]).T + bm + [e['apart'] / K, -b['up'] / K - max(e['up'], 0) / K * .5]
    form.update(brow=b['thick'], brow_at=tuple(np.array([630, 381]) + (B.mean(0) - np.array(fc.BROW, float).mean(0))))
    # nose, mouth, ears
    z = np.linspace(1350, 1445, 60); own, broad = fc.NOSE, fc.NOSE_W; nu = n['up'] - h['length'] * .12; mu = m['up'] - h['length'] * .45; form.update(mouth=mu, jaw=-h['length'], corner=h['corner'], recede=h['recede'], under=34 + 50 * float(np.clip(h['neck'] - 1, 0, 1)), lips=m['lips'], sides=73.5 * (wide[8] - 1), ear=a['size'], point=a['point'])
    fc.NOSE = lambda v: own(np.asarray(v, float) - nu) * n['out'] + n['bridge'] * gauss(np.asarray(v, float) - nu, 1405, 7.5); fc.MUZZLE = (fc.MUZZLE[0] * m['muzzle'], *fc.MUZZLE[1:]); fc.NOSE_W = lambda v: broad(np.asarray(v, float) - nu) * n['wide']; fc.NOSE_UP = nu
    fc.RINGS, fc.T_, fc._ring, fc.T_JAW = R, T, PchipInterpolator(T, R, axis=0), T[15]; fc.eye_at = lambda p: [tuple(v) for v in at(p)]; fc.FORM = form
    fc.EYE_UP, fc.EYE_LO, fc.LASH, fc.LID, fc.LOW, fc.SPIKES, fc.IRIS, fc.BROW = ([tuple(v) for v in at(fc.EYE_UP)], [tuple(v) for v in at(fc.EYE_LO)], [tuple(v) for v in lash], [tuple(v) for v in lid], [tuple(v) for v in at(fc.LOW)], spikes, iris, [tuple(v) for v in B])
    fc.UP, fc.LO, fc.SHUT, fc.SMILE = (fc._line(p) for p in (fc.EYE_UP, fc.EYE_LO, at(fc.MEET), at(fc.BEAM))); fc.EX0, fc.EX1 = fc.px(at(fc.CORNERS))[:, 0]; fc.MOUTH_Z, fc.MOUTH_W = fc.MOUTH_Z - mu / K, fc.MOUTH_W * m['width']
    for s, side in ((1, 'left'), (-1, 'right')): p, up_ = sk.BONES[side + 'Eye']; sk.BONES[side + 'Eye'] = (p + np.array([s * shift[0], 0, shift[1]]), up_)
    # colours
    col = c.get('colours', {})
    if col.get('skin'): vars(paint).update(skins(col))
    else: vars(paint).update({k.upper(): col[k] for k in ('shadow', 'blush') if col.get(k)})
    if col.get('iris'): paint.IRISES = irises(col['iris'])
    paint.SINEW = h['sinew']; paint.ROSY = c.get('rosy', paint.ROSY); paint.MARKS = [(fc.CX + x / K, fc.CHIN - z / K, r / K, q_, .85) for x, z, r, q_ in c.get('marks', [])]
    strands.SKULL = strands._skull()
