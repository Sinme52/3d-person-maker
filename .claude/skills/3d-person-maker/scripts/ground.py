"""The plain background of a drawing: python ground.py picture.png out.png [#7086a4]  ->  the same drawing on another background

White cloth or a white shoe on a light grey background differs from it by less than a shadow does, so a threshold on the colour loses it.
Here the background is what can be reached from the border of the picture without crossing an edge, and where the figure comes close to the
colour of the background, the background is painted over: everything after that can tell the two apart by colour again.
"""
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_dilation, binary_erosion, binary_opening, binary_propagation, find_objects, gaussian_filter as gf, label

COLOURS = ((112, 134, 164), (104, 146, 120), (150, 120, 104), (120, 104, 150))      # backgrounds to choose from, the first one if it will do
CLOSE = 14.                                   # nearer than this in Lab, cloth and background are mixed up further on


def lab(a):
    from skimage.color import rgb2lab
    return rgb2lab(np.asarray(a, float))


def key(a, border=None):
    """a: 0..1 rgb of one panel -> (background, how far every pixel is from its colour, that colour, what looks like background). border: where the background is sure to begin (default: the upper edge and the upper half of both sides)"""
    l = lab(a); h, w = l.shape[:2]; at = np.zeros((h, w), bool); at[0] = at[:h // 2, 0] = at[:h // 2, -1] = True; at = at if border is None else border; c = np.median(l[:max(8, h // 36)].reshape(-1, 3), 0); e = np.linalg.norm(l - c, axis=-1); near = binary_propagation(at & (e < 6), mask=e < 6)
    # a drawn background is not quite even: a plane through what is surely background
    y, x = np.nonzero(near); i = np.linspace(0, len(y) - 1, 40000).astype(int); f = lambda y, x: np.stack([np.ones(np.shape(y)), y / h, x / w, (y / h) ** 2, (x / w) ** 2], -1); q, *_ = np.linalg.lstsq(f(y[i], x[i]), l[y[i], x[i]], rcond=None); yy, xx = np.mgrid[:h, :w]; e = np.linalg.norm(np.stack([gf(l[..., k], .7) for k in range(3)], -1) - f(yy, xx) @ q, axis=-1)
    t = float(np.clip(2 * np.percentile(e[near], 90), 1.1, 5)); s_ = np.stack([gf(l[..., k], 1.5) for k in range(3)], -1); steep = np.sqrt(sum(d ** 2 for k in range(3) for d in np.gradient(s_[..., k]))); sure = (e < t) | (e < 7) & (steep < .2); core = binary_erosion(sure, iterations=2, border_value=1); back = binary_propagation(at & core, mask=core); back = binary_dilation(back, iterations=2, mask=sure)      # two pixels thick, so that it does not run through a gap in an outline
    return back, e, c, sure


def fades(part, back, e):
    """a shadow on the floor, a glow round a hand: it goes over into the background little by little, where cloth ends at an edge"""
    rim = binary_dilation(back & binary_dilation(part, iterations=4), iterations=3); return bool(rim.any()) and float(np.percentile(np.hypot(*np.gradient(gf(e, .8)))[rim], 75)) < .6


def figure(a, least=7., border=None):
    """what is not background: the plain threshold, and whatever pale things the background cannot be reached through. -> (mask, the pale things alone)"""
    back, e, c, sure = key(a, border); l = lab(a); door = binary_propagation(back, mask=sure); far = np.linalg.norm(l - c, axis=-1) > least; more = binary_opening(~back & ~far, iterations=2); pale, clear = np.zeros_like(far), np.zeros_like(far); m, _ = label(more)
    for i, box in enumerate(find_objects(m), 1):
        if (m[box] == i).sum() < 150: continue
        big = tuple(slice(max(s.start - 9, 0), s.stop + 9) for s in box); q = m[big] == i
        if door[big][q].mean() > .3: continue      # behind a narrow gap, between fingers
        if fades(q, back[big], e[big]): continue
        pale[big] |= q
        if door[big][q].mean() < .02 and np.median(e[big][q]) > 3: clear[big] |= q      # inside the figure and plainly another colour, like a white zip
    if not pale.any(): return far, pale
    pale = binary_closing(np.pad(pale, 6), iterations=4)[6:-6, 6:-6] & ~back & ~far; n, _ = label(binary_dilation(pale, iterations=2)); size = np.bincount(n.ravel(), pale.ravel()); pale &= ((size > 1500) | (np.bincount(n.ravel(), clear.ravel()) > 0))[n] & (n > 0)      # up to the drawn outline; the dim corner of an armpit is smaller
    if not pale.any(): return far, pale
    n, k = label(~(far | pale | door))      # and what lies inside, unless it is background seen through a hole
    free = np.bincount(n.ravel(), binary_dilation(door).ravel(), k + 1) > 0; free[0] = True
    for i, box in enumerate(find_objects(n), 1):
        if not free[i]: q = n[box] == i; pale[box] |= q & (np.median(e[box][q]) > 1.2)
    return far | pale, pale


def close(a, mask):
    """share of the figure that has nearly the colour of the background"""
    l = lab(a); c = np.median(l[:max(8, len(l) // 36)].reshape(-1, 3), 0); m = binary_erosion(mask, iterations=3); return float((np.linalg.norm(l - c, axis=-1)[m] < CLOSE).mean()) if m.any() else 0.


def inside(mask): return binary_erosion(mask, iterations=4)      # clear of the mixed edge


def choose(colours):
    """a background that none of the colours (n x 3, rgb 0..1) comes near"""
    l = lab(colours[None])[0]; far = [np.percentile(np.linalg.norm(l - lab(np.array(c, float)[None, None] / 255)[0, 0], axis=1), 1) for c in COLOURS]; return COLOURS[0] if far[0] > 22 else COLOURS[int(np.argmax(far))]


def paint(a, mask, colour):
    """the figure on another background; the thin mixed edge changes along"""
    k = gf(binary_erosion(mask, iterations=1).astype(float), .8)[..., None]; old = np.median(a[:max(8, len(a) // 36)].reshape(-1, 3), 0); return (a + (np.asarray(colour, float) / 255 - old) * (1 - k)).clip(0, 1)


def main():
    a = np.asarray(Image.open(sys.argv[1]).convert('RGB'), float) / 255; m, pale = figure(a); c = tuple(int(sys.argv[3].lstrip('#')[i:i + 2], 16) for i in (0, 2, 4)) if len(sys.argv) > 3 else choose(a[inside(m)][::50])
    Image.fromarray((paint(a, m, c) * 255 + .5).astype('u1')).save(sys.argv[2]); print(f'{sys.argv[2]}: background {c}; {close(a, m):.1%} of the figure had nearly the colour of the old one, {pale.mean():.2%} of the picture was found by its outline alone')


if __name__ == '__main__':
    main()
