"""Finds the skill that draws pictures, and draws with it: gpt-image first, nano-image when that cannot be used

  draw.py check                       which of the two is installed, has a key and answers. Costs nothing. Last line: "Use: gpt-image", "Use: nano-image" or "Use: none"
  draw.py edit --image a.png [--image b.png ...] --prompt "…" --size 3072x1024 --out sheet.png
  draw.py generate --prompt "…" --size 1024x1536 --out front.png
                                      one picture (paid), exactly --size large whichever skill draws it
Both take --with gpt-image | nano-image to stay with one of them, and --quality to overrule the resolution chosen here.
GPT_IMAGE_SKILL and NANO_IMAGE_SKILL name the folders of the skills when they are not found by themselves.

The two take the same commands but not the same sizes: nano-image has a list of shapes, and its quality is the resolution. A layout such as
three squares side by side is therefore set into the nearest shape with an empty border, and the border is cut off the finished picture.
"""
import argparse, glob, importlib.util, json, math, os, subprocess, sys, tempfile, urllib.error, urllib.request
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); SKILLS = os.path.dirname(os.path.dirname(HERE))
TOOLS = {'gpt-image': ('gpt_image.py', 'GPT_IMAGE_SKILL', lambda k: {'Authorization': 'Bearer ' + k}), 'nano-image': ('nano_image.py', 'NANO_IMAGE_SKILL', lambda k: {'x-goog-api-key': k})}


def die(t): sys.exit('draw.py: ' + t)


def script(tool):
    """the script of an installed skill: named by hand, beside this skill, or where Claude keeps skills and plugins"""
    file, env, _ = TOOLS[tool]; named = os.environ.get(env)
    if named: return next((f for f in (named, os.path.join(named, 'scripts', file)) if os.path.isfile(f)), None)
    home = os.path.expanduser('~/.claude'); tail = os.path.join(tool, 'scripts', file); roots = [SKILLS, os.path.join(os.getcwd(), '.claude/skills'), *(os.path.join(home, *(['skills'] + ['*'] * n)) for n in range(3)), '/mnt/skills/user', *(os.path.join(home, 'plugins', *['*'] * n, 'skills') for n in range(1, 6))]
    return next((f for r in roots for f in sorted(glob.glob(os.path.join(r, tail)))), None)


def test(tool):
    """-> (can it be used, why), without drawing anything: the list of models is free"""
    f = script(tool)
    if not f: return False, 'not installed'
    try:
        s = importlib.util.spec_from_file_location(tool.replace('-', '_'), f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
        try: key = m.load_api_key()
        except m.SkillError: return False, 'installed, but it has no API key'
        url = m.base_url() + '/models'
    except Exception as e: return True, f'installed; its key could not be tested ({type(e).__name__})'
    try: urllib.request.urlopen(urllib.request.Request(url, headers=TOOLS[tool][2](key)), timeout=20).read(1)
    except urllib.error.HTTPError as e:
        why = e.read(4000).decode('utf8', 'replace')
        if e.code == 401 or 'API_KEY_INVALID' in why or 'API key not valid' in why: return False, 'installed, but its API key is refused'
        if 'x-deny-reason' in {k.lower() for k in e.headers} or e.code == 407: return False, 'installed, but the network here does not allow ' + url.split('/')[2]
        return True, f'installed, has a key (the test answered {e.code}, so a first picture has to show whether it draws)'      # a key may be allowed to draw but not to list the models
    except OSError as e: return False, f'installed, but {url.split("/")[2]} cannot be reached ({getattr(e, "reason", e)})'
    return True, 'installed, and its key is accepted'


def choose(say=False):
    best = None
    for tool in TOOLS:
        ok, why = test(tool)
        if say: print(f'{tool}: {why}')
        if ok and not best:
            best = tool
            if not say: break
    return best


def shape(w, h, offered):
    """the offered shape that needs the least border: its name, and the size of a w x h picture with that border"""
    q = []
    for r in offered: a, b = map(int, r.split(':')); W = max(w, h * a / b); q.append((W * W * b / a, r, round(W), round(W * b / a)))
    _, r, W, H = min(q); return (r, w, h) if abs(W * H / (w * h) - 1) < .015 else (r, W, H)


def draw(a):
    tool = a.tool or choose(); f = tool and script(tool)
    if not f: die(f'{a.tool} is not installed' if a.tool else 'no skill that draws can be used here (see "draw.py check"): ask for a three-view drawing, or go on without pictures')
    try: w, h = (int(v) for v in a.size.lower().split('x'))
    except ValueError: die('--size needs WIDTHxHEIGHT')
    with tempfile.TemporaryDirectory() as tmp:
        images, prompt, size, W, H, quality = list(a.image), a.prompt, f'{w}x{h}', w, h, a.quality
        if tool == 'nano-image':
            size, W, H = shape(w, h, ('1:1', '2:3', '3:2', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9', '21:9', '1:4', '4:1', '1:8', '8:1')); k = math.sqrt(W * H) / 1024; quality = quality or ('medium' if k < 1.1 else 'high' if k < 2.2 else 'xhigh')
            if (W, H) != (w, h):
                for i, p in enumerate(images):      # the pictures that already have the layout get the border too
                    im = Image.open(p).convert('RGB')
                    if abs(im.width / im.height / (w / h) - 1) > .015: continue
                    im = im.resize((w, h), Image.LANCZOS); o = Image.new('RGB', (W, H), im.getpixel((3, 3))); o.paste(im, ((W - w) // 2, (H - h) // 2)); images[i] = os.path.join(tmp, f'layout{i}.png'); o.save(images[i])
                where = 'above and below' if H > h else 'left and right of'; prompt += f'\nThe layout fills only the middle of the picture ({w} x {h} of {W} x {H}): the bands {where} it are empty plain background, and nothing reaches into them. Do not enlarge the figures to fill the picture.'
        r = subprocess.run([sys.executable, f, a.do, *(x for p in images for x in ('--image', p)), '--prompt', prompt, '--size', size, '--quality', quality or 'medium', '--name', 'picture', '--out-dir', tmp], capture_output=True, text=True)
        if r.returncode: die(f'{tool} could not draw it: {(r.stderr or r.stdout).strip()[-1200:]}')
        got = [p for p in glob.glob(os.path.join(tmp, 'picture*')) if not p.endswith('.json')]
        if not got: die(f'{tool} said that it was done, but left no picture')
        im = Image.open(got[0]).convert('RGB'); drawn = im.size; off = im.width / im.height / (W / H) - 1
        if abs(off) > .03: print(f'Note: the picture came back as {drawn[0]} x {drawn[1]}, not in the shape asked for; compare it with its layout.')
        if (W, H) != (w, h): x, y = im.width * (1 - w / W) / 2, im.height * (1 - h / H) / 2; im = im.crop((round(x), round(y), round(im.width - x), round(im.height - y)))
        out = os.path.abspath(a.out); os.makedirs(os.path.dirname(out), exist_ok=True); im = im if im.size == (w, h) else im.resize((w, h), Image.LANCZOS); im.save(out, **(dict(quality=95, subsampling=0) if out.lower().endswith(('.jpg', '.jpeg')) else {}))
        side = os.path.join(tmp, 'picture.json'); model = json.load(open(side, encoding='utf8')).get('model') if os.path.exists(side) else None; print(f'{out}: {w} x {h}, drawn by {tool} ({model or "its model"}, {drawn[0]} x {drawn[1]})')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest='do', required=True); s.add_parser('check')
    for n in ('edit', 'generate'):
        q = s.add_parser(n); q.add_argument('--image', action='append', default=[], required=n == 'edit'); q.add_argument('--prompt', required=True); q.add_argument('--size', required=True); q.add_argument('--out', required=True); q.add_argument('--with', dest='tool', choices=TOOLS); q.add_argument('--quality', choices=('low', 'medium', 'high', 'xhigh', 'max'))
    a = p.parse_args()
    if a.do == 'check': print('Use:', choose(True) or 'none')
    else: draw(a)
