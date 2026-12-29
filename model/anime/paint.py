"""The pictures of the figure, drawn from scratch at any size: skin with blush and nose, eyes, small colour cards."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.interpolate import PchipInterpolator
import drawing
import face as fc
import hair as hr
from shape import curve, even, stroke, step

hexa = lambda c: tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


class Sheet:
    """A picture drawn at twice its size; at() turns the caller's coordinates into pixels."""

    def __init__(self, w, h, colour, at=lambda p: p, k=2):
        self.k, self.at, self.size = k, at, (w, h); self.im = Image.new('RGB', (w * k, h * k), hexa(colour)); self.d = ImageDraw.Draw(self.im)

    def poly(self, p, colour, soft=0, alpha=1.):
        q = [tuple(map(float, v)) for v in np.asarray(self.at(np.asarray(p, float))) * self.k]
        if soft or alpha < 1:
            m = Image.new('L', self.im.size, 0); ImageDraw.Draw(m).polygon(q, fill=int(255 * alpha))
            if soft: m = m.filter(ImageFilter.GaussianBlur(soft * self.k))
            self.im.paste(Image.new('RGB', self.im.size, hexa(colour)), (0, 0), m); self.d = ImageDraw.Draw(self.im)
        else: self.d.polygon(q, fill=hexa(colour))

    def line(self, p, width, colour, n=40, **k):
        C, m, w = stroke(p, np.atleast_1d(np.array(width, float)) if np.ndim(width) else [width, width], n); self.poly(np.vstack([C + m * w, (C - m * w)[::-1]]), colour, **k)

    def oval(self, c, r, colour, n=64, turn=0., **k):
        a = np.linspace(0, 2 * np.pi, n)[:-1]; q = np.stack([r[0] * np.cos(a), r[1] * np.sin(a)], -1); t = np.radians(turn); q = q @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        self.poly(q + c, colour, **k)

    def done(self):
        return self.im.resize(self.size, Image.LANCZOS)


def tint(im, amount, colour):
    """Lay a colour over a picture, amount (0..1) of it at every pixel."""
    k = np.clip(amount, 0, 1)[..., None]; return Image.fromarray((np.asarray(im, float) * (1 - k) + np.array(hexa(colour)) * k).round().astype('uint8'))


SKIN, SHADOW, BLUSH, LINE = '#f8e3d8', '#e6b0a1', '#f3c6ba', '#3a2a30'
SHINE, NOSTRIL, ROSY = '#fdf1ea', '#a8685e', .42             # light on the nose, its line, how strong the blush is
MARKS = []                                                   # moles and freckles: (px across, px down, radius px, colour, strength)


SINEW = 0.                                                      # how clearly the muscles of the neck are drawn


def skin():
    """Front of the face, neck, ear and a spot of bare skin in one picture (see face.front_uv and the rest)."""
    k = fc.FS / 2; at = lambda p: (np.stack([(fc.px(p)[:, 0] - fc.FX), fc.FZ - fc.px(p)[:, 1]], -1)) * k      # half size, scaled up again: soft shapes need no more
    s = Sheet(fc.ATLAS // 2, fc.ATLAS // 2, SKIN, at, 2)
    for m in (1, -1):
        f = lambda x: fc.CX + m * (x - fc.CX)
        bx, by = fc.eye_at([(640, 536)])[0]; s.oval((f(bx), by), (30, 13), BLUSH, soft=9, alpha=ROSY)
        s.poly([(f(x), y) for x, y in fc.eye_at([(585, 438), (588, 428), (598, 421), (612, 419), (624, 420.5), (606, 426), (594, 431)])], SHADOW, soft=1.2, alpha=.7)      # fold beside the nose
    n, l = fc.NOSE_UP / fc.K, fc.MOUTH_Z - 603.3; s.oval((531.5, 532 - n), (4.2, 4.6), SHINE, soft=1); s.poly([(530.6, 541.5 - n), (532.4, 541.5 - n), (532.7, 547 - n), (531.6, 552.5 - n), (530.3, 547 - n)], NOSTRIL); s.oval((532.8, 549 - n), (2.4, 4.4), SHADOW, soft=1.4, alpha=.6)
    s.oval((531.5, 612 + l), (9, 1.6), SHADOW, soft=1.2, alpha=.55)
    for x, y, r, c, much in MARKS: s.oval((x, y), (r, r), c, soft=.5, alpha=much)
    im = s.done().resize((fc.ATLAS, fc.ATLAS), Image.LANCZOS); d = ImageDraw.Draw(im)
    # neck: in the shade of the chin, down to an edge that climbs from the throat to the ear
    a, b, w, h = fc.NECK_AT; big = Image.new('RGB', (w * 2, h * 2), hexa(SKIN)); q = ImageDraw.Draw(big); az = np.linspace(-180, 180, 121); edge = fc.ZC + fc.FORM['jaw'] + PchipInterpolator([0, 25, 50, 75, 100, 125, 180], [-25, -18.5, -13, -4, 8, 14, 13])(abs(az))
    t = np.linspace(fc.T_JAW, fc.T_[-1], 600); low = (fc.shell(np.radians(az)[:, None], t[None])[..., 2] < edge[:, None]).argmax(1) / 599; q.polygon([(0, 0), *zip((az / 360 + .5) * 2 * w, low * 2 * h), (2 * w, 0)], fill=hexa(SHADOW))
    if SINEW:                                                    # the muscle from behind the ear to the hollow between the collarbones
        z = np.linspace(1340, 1262, 60) + fc.FORM['jaw'] * np.linspace(1, 0, 60); az = PchipInterpolator([1262, 1272, 1290, 1312, 1340], [9, 13, 24, 40, 62])(np.linspace(1340, 1262, 60)); keep = fc.FORM; fc.FORM = {**keep, 'corner': 0}; at = (fc.shell(np.radians(az)[:, None], t[None])[..., 2] < z[:, None]).argmax(1) / 599 * 2 * h; fc.FORM = keep; one = 2 * w / 360
        for m in (1, -1):
            x = (m * az / 360 + .5) * 2 * w; f = np.sin(np.pi * np.linspace(.12, 1, 60)) ** .7; q.polygon([*zip(x, at), *zip((x + m * one * 7.5 * f * SINEW)[::-1], at[::-1])], fill=hexa(SHADOW)); q.polygon([*zip(x, at), *zip((x + m * one * 1.3 * f * SINEW)[::-1], at[::-1])], fill=hexa(LINE))
    im.paste(big.resize((w, h), Image.LANCZOS), (a, b))
    # ear
    a, b, w, h = fc.EAR_AT; e = Sheet(w, h, SKIN, lambda p: np.stack([((p[:, 0] - fc.CY) * fc.K + 16) / 40 * w, (1442 - (fc.ZC + (fc.CHIN - p[:, 1]) * fc.K)) / 68 * h], -1))
    e.poly(fc.BOWL, SHADOW); e.poly(fc.GROOVE, SHADOW)
    for q, thick in (([(490, 470), *fc.GROOVE[1:8], (531, 494), (525, 505), (514, 517), (500, 524), (484, 533)], (.9, 1.7, 1.2)), ([fc.BOWL[0], *fc.BOWL[1:5], (488, 477)], (1.2, 1.6, .9)), ([(489, 476), *fc.BOWL[6:10]], (.8, 1.4, .7))): e.line(q, thick, LINE)
    im.paste(e.done(), (a, b))
    d.rectangle((1600, 1800, 2047, 2047), fill=hexa(SKIN)); return im


IRISES = dict(rim='#0b1418', top='#101a2c', mid='#2f5268', low='#4f9ba0', glow='#74c3be', light='#b4e4d2', pupil='#04090b')


def eyes(c=None):
    """Left half: her left and right iris; right half: the white with the shade of the lid."""
    c = c or IRISES
    n = 1024; im = Image.new('RGB', (n, n), hexa(c['rim'])); (ix, iy), (rx, ry) = fc.IRIS
    for i, own in enumerate((1, -1)):
        k = .47 * (n // 2)                                       # px per half width
        s = Sheet(n // 2, n // 2, c['rim'], lambda p: np.stack([256 + p[:, 0] * k, 256 + p[:, 1] * k], -1)); O = lambda x, y, r, q, col, **o: s.oval((x, y), (r, q), col, **o)
        O(0, 0, .89, .91, c['mid']); O(0, .62, .80, .62, c['low'], soft=5); O(0, .62, .62, .52, c['glow'], soft=2); O(0, .73, .50, .34, c['light'], soft=1)
        # the lower half is lighter towards its edge on one side; the upper is in the shade of the lid
        s.poly([(-.95, -.95), (.95, -.95), (.95, -.42), (.72, -.58), (.35, -.70), (0, -.73), (-.35, -.70), (-.72, -.58), (-.95, -.42)], c['top'], soft=2)
        s.line([(-.86, .22), (-.74, .52), (-.48, .77), (-.2, .88)], (.02, .05, .02), c.get('edge', '#a5dcd6')); O(-.02, -.02, .275, .33, c['pupil'])
        a = np.linspace(0, 2 * np.pi, 90); r = np.stack([np.cos(a), np.sin(a)], -1); s.poly(np.vstack([r * 1.1, r[::-1] * [.885, .905]]), c['rim'])
        O(-.56, -.44, .255, .23, '#ffffff'); O(.40, .47, .075, .08, '#eafaf6')
        if own < 0: O(.52, -.36, .12, .12, '#ffffff')
        im.paste(s.done(), (0, i * n // 2))
    bx, by, bw, bh = fc.FORM['eye_box']; at = lambda p: np.stack([(p[:, 0] - bx) / bw * n / 2, (p[:, 1] - by) / bh * n], -1); s = Sheet(n // 2, n, '#fbfbfb', at)
    u = curve(fc.EYE_UP, 60); s.poly(np.vstack([u + [0, -40], (u + np.stack([0 * u[:, 0], np.interp((u[:, 0] - bx) / bw * 150 + 560, [589, 610, 640, 683], np.array([6, 9, 12.5, 16]) * bh / 100)], -1))[::-1]]), '#c3c0c8'); im.paste(s.done(), (n // 2, 0)); return im


HAIR = dict(lit='#b3acc1', dark='#837d98', glint='#d3cede', line='#5a5468')


def hair(c=HAIR, w=2048, h=1024):
    """All of the hair unrolled: across = degrees round the head, down = pixel rows of the drawing, whose shade and lines it takes. The last rows are the dark inside."""
    at = lambda p: np.stack([(.5 + np.asarray(p)[:, 0] / 360 * .98) * w, (np.asarray(p)[:, 1] - 90) / 660 * h], -1); s = Sheet(w, h, c['lit'], at, 1); r = np.random.default_rng(5)
    for x in np.arange(-178, 178, 2.1):                           # glints: a broken band of short upright strokes
        if r.random() < .52 + .3 * np.sin(x / 9): y0 = 262 + 9 * np.sin(x / 23) + r.uniform(-9, 9); l = r.uniform(9, 26); s.line([(x, y0 - l), (x + r.uniform(-.4, .4), y0), (x, y0 + l)], (.1, r.uniform(.4, 1.1), .1), c['glint'], 10)
    az, py = np.meshgrid(((np.arange(w) + .5) / w - .5) * 360 / .98, 90 + 660 * (np.arange(h) + .5) / h); q = drawing.hair((hr.FRINGE, hr.SIDE, hr.REAR), az, py.clip(hr.CROWN + .3, 725))
    s.im = tint(tint(s.im, q[..., 0], c['dark']), q[..., 1] * .9, c['line'])
    im = s.im; d = ImageDraw.Draw(im); d.rectangle((0, h - 6, w, h), fill=hexa(c['dark'])); return im


def envelope(n=256):
    s = Sheet(n, n, '#ea7f4d', lambda p: np.asarray(p) * n); k = '#5e2c1c'
    for p in ([(.04, .05), (.27, .33), (.46, .55)], [(.96, .05), (.73, .33), (.54, .55)], [(.46, .55), (.5, .59), (.54, .55)], [(.04, .95), (.2, .72), (.36, .44)], [(.96, .95), (.8, .72), (.64, .44)]): s.line(p, .014, k)
    s.oval((.5, .47), (.022, .022), '#b4532c'); return s.done()


NAVY, WHITE, ORANGE, FOLD = '#364159', '#f1eeeb', '#e57f51', '#cfc6ca'


def jacket(part, w=1536, h=768):
    """Unrolled trunk: across = round the body (front in the middle), down = 330 mm from the shoulders."""
    at = lambda p: np.stack([(.5 + np.asarray(p)[:, 0] / 360 * .99) * w, (1300 - np.asarray(p)[:, 1]) / 330 * h], -1); s = Sheet(w, h, WHITE, at, 1); k, f = '#8d8590', '#d3ccd1'
    s.line([(1.2, 1180), (1.2, 1090), (1.2, 992)], .35, k); s.line([(180, 1290), (180, 970)], .3, f); s.line([(-179.6, 1290), (-179.6, 970)], .3, f)
    for m in (1, -1): s.line([(m * 62, 1185), (m * 45, 1150), (m * 36, 1110), (m * 35, 1050), (m * 39, 972)], (.1, .34, .34, .3), f)
    q = drawing.folds(part, w, h); q[:, int(.44 * w):int(.56 * w)] = 0; q[:int(.34 * h), int(.2 * w):int(.8 * w)] = 0; s.im = tint(s.im, q, FOLD); s.d = ImageDraw.Draw(s.im)
    s.d.rectangle((0, h - 20, 60, h), fill=hexa('#dcd5d6')); return s.im


def sleeve(part, n=768):
    return tint(Image.new('RGB', (n, n), hexa(WHITE)), drawing.folds(part, n, n, ('front', 'back', 'side')), FOLD)


def navy(n=1024):
    """Upper left: collar (across: along its edge, down: from the neck to the edge); below: insert and cuffs, with their white lines."""
    im = Image.new('RGB', (n, n), hexa(NAVY)); d = ImageDraw.Draw(im); b = lambda x0, x1, y0, y1: d.rectangle((x0 * n, y0 * n, x1 * n, y1 * n), fill=hexa(WHITE)); b(0, .53, .02 + .44 * .80, .02 + .44 * .87); b(0, .1, .52 + .055, .52 + .095); b(.5, 1, .52 + .2 * .60, .52 + .2 * .74); return im


def skirt(w=512, h=1024):
    """One pleat (left half), its inside (right half)."""
    im = Image.new('RGB', (w, h), hexa(NAVY)); d = ImageDraw.Draw(im); v = lambda z: int(((986 - z) / 380 * .98 + .01) * h); d.rectangle((0, v(632), w // 2, v(622)), fill=hexa(WHITE)); d.rectangle((int(.455 * w), 0, int(.48 * w), h), fill=hexa('#28304a')); d.rectangle((int(.455 * w), v(632), int(.48 * w), v(622)), fill=hexa('#cfccd4')); d.rectangle((int(.62 * w), 0, w, h), fill=hexa('#222840')); return im


def tights(colour=None, w=256, h=512):
    a = np.zeros((h, w, 3)) + hexa(colour or '#3d3b3f'); return Image.fromarray(a.astype('uint8'))


def boot(w=1024, h=512):
    at = lambda p: np.stack([(np.asarray(p)[:, 0] / 360 + .5) * w, (210 - np.asarray(p)[:, 1]) / 180 * h], -1); s = Sheet(w, h, '#5c4b45', at, 2); k = '#2c2222'
    for m in (1, -1): s.line([(0, 96), (m * 14, 97), (m * 30, 92), (m * 44, 74), (m * 58, 52)], .8, k); s.line([(0, 128), (m * 40, 126), (m * 78, 112), (m * 96, 96)], .8, k); s.line([(0, 112), (m * 38, 110), (m * 72, 97), (m * 92, 80)], .8, k); s.line([(m * 96, 96), (m * 92, 80)], .8, k); s.line([(m * 180, 100), (m * 140, 96), (m * 118, 78), (m * 110, 40)], .6, k); s.line([(m * 78, 204), (m * 80, 150), (m * 78, 112)], .5, k)
    s.line([(-180, 192), (0, 192), (180, 192)], .5, k); im = s.done(); ImageDraw.Draw(im).rectangle((0, h - 16, 60, h), fill=hexa('#454044')); return im


def scarf(n=256):
    s = Sheet(n, n, ORANGE, lambda p: np.asarray(p) * n, 2); s.line([(.5, .12), (.47, .5), (.52, .9)], (.004, .02, .004), '#a34d2b'); s.poly([(.62, .05), (.72, .4), (.66, .55), (.58, .3)], '#cf6b40', soft=2); return s.done()


def dusk(im, tone, keep=0.):
    """The same picture in the shade: nowhere lighter than tone, so that painted shade and cast shade are one."""
    a = np.asarray(im.convert('RGB'), float); return Image.fromarray((np.minimum(a, np.array(hexa(tone))) * (1 - keep) + a * keep).round().astype('uint8'))


def card(colours, n=64):
    """2 x 2 plain colours."""
    im = Image.new('RGB', (n, n)); h = n // 2
    for i, c in enumerate(colours): im.paste(hexa(c), ((i % 2) * h, (i // 2) * h, (i % 2) * h + h, (i // 2) * h + h))
    return im
