"""What the drawing itself says about shade: the dark shapes between the locks of hair and the folds of the white cloth are read off the reference pictures and laid into the pictures of the figure."""
import os
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.interpolate import RegularGridInterpolator
import face as fc
from shape import norm, step

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'reference')
BODY = 1.0307                                                 # mm per pixel of the body picture, whose floor is row 1605
# view: towards the viewer, picture, column of the middle, which way the columns run (x, y), first and last column
HEAD = dict(front=((0, -1), 531.5, (1, 0), 0), side=((1, 0), 500., (0, 1), 1024), back=((0, 1), 463., (-1, 0), 2048))
WHOLE = dict(front=((0, -1), 532., (1, 0), 83, 1010), side=((1, 0), 1254., (0, 1), 1030, 1450), back=((0, 1), 1964., (-1, 0), 1500, 2420))


def _load(name):
    return np.asarray(Image.open(os.path.join(REF, name)).convert('RGB')).astype(float)


def _spread(a, ok, far):
    """Fill what is not ok from the nearest ok point, up to far pixels away -> values, where there are any."""
    d, i = nd.distance_transform_edt(~ok, return_indices=True); return a[tuple(i)], d <= far


def _specks(a, least):
    """Without spots, and without holes, of fewer than so many pixels."""
    for up in (True, False):
        on = (a > .5) == up; lab, n = nd.label(on, np.ones((3, 3))); small = np.r_[False, nd.sum(on, lab, np.arange(1, n + 1)) < least][lab]; small = nd.binary_dilation(small, iterations=2) & ~nd.binary_dilation(on & ~small, iterations=1); a = np.where(small, 0. if up else 1., a)
    return a


def _mix(maps, V, N, power=4):
    """maps: {view: (function of (V) -> layers (…, k), weight)}: every point takes the views it faces."""
    out = 0; total = 1e-9
    for (dx, dy), get in maps:
        w = np.clip(N[..., 0] * dx + N[..., 1] * dy, 0, 1) ** power; a, ok = get(V); w = w * ok; out = out + a * w[..., None]; total = total + w
    return out / np.maximum(total, 1e-9)[..., None], total


def _sampler(layers, ok, col, row):
    g = (np.arange(ok.shape[0]), np.arange(ok.shape[1])); f = RegularGridInterpolator(g, np.dstack([layers, ok.astype(float)]), bounds_error=False, fill_value=0)
    def get(V):
        a = f(np.stack([row(V), col(V)], -1)); k = a[..., -1]; return a[..., :-1] / np.maximum(k, 1e-6)[..., None], k * (k > .5)
    return get


def hair(volumes, az, py):
    """Shade and drawn lines (0..1) at (degrees, pixel row) of the hair, and how well they are known."""
    im = _load('courier_head.png'); maps = []
    for d, mid, (cx, cy), at in HEAD.values():
        a = im[:, at:at + 1024]; r, g, b = a.transpose(2, 0, 1); l = a.mean(2); hue = (b - g > 7) & (b > r + 2) & (l > 100); hue = nd.binary_opening(hue, iterations=2); ink = (l < 100) & nd.binary_dilation(hue, iterations=4) & ~nd.binary_dilation(nd.binary_opening(l < 100, iterations=4), iterations=4)
        body = nd.binary_dilation(nd.binary_erosion(hue | ink, iterations=5), iterations=2)       # without the outline of the figure
        s, _ = _spread(l, hue & ~nd.binary_dilation(ink, iterations=1), 9); s = nd.gaussian_filter(s, .8); shade = step(161, 147, s)
        maps.append((d, _sampler(np.dstack([shade, nd.gaussian_filter((ink & body).astype(float), .6)]), nd.binary_erosion(hue | ink, iterations=2), lambda V, m=mid, x=cx, y=cy: m + (V[..., 0] * x + V[..., 1] * y) / fc.K, lambda V: fc.CHIN - (V[..., 2] - fc.ZC) / fc.K)))
    a = abs(az); out = np.zeros((*a.shape, 2)); w = np.zeros(a.shape)
    for vol, k in zip(volumes, (step(46, 38, a), step(38, 46, a) * step(80, 72, a), step(72, 80, a))):
        V, N = vol(az, py), vol.normal(az, py); m = N[..., 0] < 0
        for flip in (False, True):                               # the side picture shows her left; the right side takes it turned over
            use = ~m if not flip else m; f = -1. if flip else 1.
            use = use & (k > 0); q, t = _mix(maps, V[use] * [f, 1, 1], N[use] * [f, 1, 1]); out[use] += q * k[use][:, None]; w[use] += np.minimum(t, 1) * k[use]
    ok = w > .02; shade = np.where(ok | (a > 78), _spread(out[..., 0], ok, 40)[0], 0); least = a.size / 2048 / 1024; return np.dstack([_specks(shade, 260 * least), _specks(out[..., 1] * ok, 90 * least)]) * (step(135, 175, py) * (1 - step(72, 64, a) * step(690, 650, py) * step(300, 330, py)))[..., None]          # below the hem behind the ears the dark tips go on; the locks round the face stay plain down to their tips


def _texels(part, w, h):
    """Place and direction of every pixel of a part's picture."""
    uv = part['uv'] * [w, h]; V, N = part['V'], part['N']; P = np.zeros((h, w, 6)); ok = np.zeros((h, w), bool); A = np.hstack([V, N]); outside = part['outside']
    for f in part['F']:
        if not outside[f].all(): continue                        # only the outside of the cloth
        a, b, c = uv[f]; lo = np.floor(np.min([a, b, c], 0)).astype(int).clip(0); hi = np.ceil(np.max([a, b, c], 0)).astype(int) + 1
        x, y = np.meshgrid(np.arange(lo[0], min(hi[0], w)), np.arange(lo[1], min(hi[1], h))); det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-9: continue
        px, py = x + .5 - a[0], y + .5 - a[1]; u = (px * (c[1] - a[1]) - (c[0] - a[0]) * py) / det; v = ((b[0] - a[0]) * py - px * (b[1] - a[1])) / det; k = (u >= -.01) & (v >= -.01) & (u + v <= 1.01)
        P[y[k], x[k]] = A[f[0]] * (1 - u - v)[k][:, None] + A[f[1]] * u[k][:, None] + A[f[2]] * v[k][:, None]; ok[y[k], x[k]] = True
    i = nd.distance_transform_edt(~ok, return_indices=True)[1]; return P[tuple(i)]


def folds(part, w, h, views=('front', 'back')):
    """Shade (0..1) of the folds in white cloth for a part's picture."""
    im = _load('courier_body.png'); P = _texels(part, w, h); V, N = P[..., :3], norm(P[..., 3:]); maps = []
    l = im.mean(2); grey = im.max(2) - im.min(2); lab, _ = nd.label(abs(im - im[5, 5]).max(2) < 13); out = nd.binary_dilation(lab == lab[5, 5], iterations=2)
    white = ~out & (grey < 24) & (l > 176); white = nd.binary_opening(white, iterations=1)
    pale, _ = _spread(l, white, 6); pale = nd.grey_closing(pale, footprint=nd.generate_binary_structure(2, 1)); shade = step(224, 208, nd.gaussian_filter(pale, .6))      # thin seams go, broad folds stay
    for v in views:
        d, mid, (cx, cy), lo, hi = WHOLE[v]; ok = white.copy(); ok[:, :lo] = ok[:, hi:] = False
        maps.append((d, _sampler(shade[..., None], ok, lambda V, m=mid, x=cx, y=cy: m + (V[..., 0] * x + V[..., 1] * y) / BODY, lambda V: 1605 - V[..., 2] / BODY)))
    q, t = _mix(maps, V, N, 10); ok = t > 1e-4; far = 0
    for v in views: far = np.maximum(far, N[..., 0] * WHOLE[v][0][0] + N[..., 1] * WHOLE[v][0][1])
    return _specks(step(.3, .7, _spread(q[..., 0], ok, 1e9)[0]) * step(.36, .56, far), 40 * w * h / 768 ** 2)       # nothing where no view looks straight enough
