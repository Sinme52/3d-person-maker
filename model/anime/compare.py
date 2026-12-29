"""A drawing beside the figure made from a settings file, on one ruler: python compare.py character.json drawing.png out.jpg [--level light] [--box left,top,width,height] [--vrm figure.vrm]

Both are as tall as each other and stand on 0; the lines are 100 mm apart, so that the heights a garment needs (waist, hem, neck) can be read off the drawing in the
millimetres of the model. Below: the head, from the front, the side and behind. If the chin of the figure is too low, its legs or trunk are too short for its head.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw
import character, shot


def cut(f, box=None):
    """the figure in the drawing: cropped to what differs from the paper"""
    im = Image.open(f).convert('RGB'); im = im.crop((box[0], box[1], box[0] + box[2], box[1] + box[3])) if box else im; a = np.asarray(im).astype(int); edge = np.concatenate([a[:6].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)]); m = abs(a - np.median(edge, 0)).max(2) > 26
    rows, cols = np.flatnonzero(m.sum(1) > 3), np.flatnonzero(m.sum(0) > 3); return im, cols[0], rows[0], cols[-1] + 1, rows[-1] + 1


def main():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); q.add_argument('character'); q.add_argument('drawing'); q.add_argument('out'); q.add_argument('--level', default='light'); q.add_argument('--box'); q.add_argument('--vrm'); a = q.parse_args()
    s = character.make(a.character, a.level, a.vrm); z = np.concatenate([p['V'][:, 2] for p in s['parts']]); low, high = z.min(), z.max(); k = 1000 / (high - low); H, W = 1080, 620; Y = lambda mm: 1040 - (mm - low) * k
    im, x0, y0, x1, y1 = cut(a.drawing, [int(v) for v in a.box.split(',')] if a.box else None); f = 1000 / (y1 - y0); d = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS); left = Image.new('RGB', (W, H), im.getpixel((2, 2))); left.paste(d, (round(W / 2 - (x0 + x1) / 2 * f), round(40 - y0 * f)))
    view = lambda yaw, size, at, scale: shot.picture(s['parts'], s['mats'], s['images'], size, at, scale, yaw, about=(0, 0, at[1]))
    mid = low + (1040 - H / 2) / k; row = [left] + [view(yaw, (W, H), (0, mid), k) for yaw in (0, 90, 180)]
    for im_ in row:
        g = ImageDraw.Draw(im_)
        for mm in range(0, int(high) + 1, 100): g.line([(0, Y(mm)), (W if mm % 500 == 0 else 46, Y(mm))], fill='#c33' if mm % 500 == 0 else '#777'); g.text((4, Y(mm) - 12), str(mm), fill='#333')
    eye = s['shape'].lift[2] + 1400; e = 620 / 300; n = round(300 * k / f); cy = y1 - (eye - low) * k / f; cx = (x0 + x1) / 2; heads = [im.crop((round(cx - n / 2), round(cy - n / 2), round(cx + n / 2), round(cy + n / 2))).resize((620, 620), Image.LANCZOS)] + [view(yaw, (620, 620), (0, eye), e) for yaw in (0, 90, 180)]
    o = Image.new('RGB', (4 * W, H + 620)); [o.paste(i, (j * W, 0)) for j, i in enumerate(row)]; [o.paste(i, (j * W, H)) for j, i in enumerate(heads)]; o.save(a.out, quality=90); print(f'{a.out}: the figure is {high - low:.0f} mm tall with its hair, 1 pixel of the drawing is {f / k:.2f} mm')


if __name__ == '__main__': main()
