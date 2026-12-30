"""What VRChat expects of the body: a skeleton Unity can read as a person, the 15 mouth shapes, lids and eyes that move on their own."""
import numpy as np
from PIL import Image

MOUTHS = ('sil', 'pp', 'ff', 'th', 'dd', 'kk', 'ch', 'ss', 'nn', 'rr', 'aa', 'e', 'ih', 'oh', 'ou')
# the mouth shapes of our figures that make each of them: the realistic heads have 22, the anime ones the five vowels
REAL = dict(pp={'M': 1}, ff={'F': 1}, th={'TH': 1}, dd={'T': 1}, kk={'K': 1}, ch={'SH': 1}, ss={'S': 1}, nn={'NN': 1}, rr={'R': 1}, aa={'A': 1}, e={'E': 1}, ih={'I': 1}, oh={'O': 1}, ou={'U': 1})
ANIME = dict(pp={'ou': .06}, ff={'ih': .22, 'aa': .05}, th={'aa': .28, 'ih': .15}, dd={'aa': .2, 'ih': .35}, kk={'aa': .38, 'ih': .2}, ch={'ou': .45, 'ih': .3}, ss={'ih': .55}, nn={'aa': .14, 'ih': .22}, rr={'ou': .3, 'ih': .3}, aa={'aa': 1}, e={'ee': 1}, ih={'ih': 1}, oh={'oh': 1}, ou={'ou': 1})
EXPRESSIONS = ('happy', 'angry', 'sad', 'relaxed', 'surprised', 'blinkLeft', 'blinkRight')
# what a player can put on: shape, its name in the menu, the shapes of the hand that show it (VRChat's numbers: 1 fist, 2 open hand, 3 pointing, 4 victory, 5 rock'n'roll, 6 gun, 7 thumbs up)
FACES = (('happy', '喜び', (4, 7)), ('angry', '怒り', (1,)), ('sad', '悲しみ', (3,)), ('relaxed', '楽しみ', (5,)), ('surprised', '驚き', (2,)), ('blinkLeft', 'ウインク', (6,)))

def twist_bones(fig):
    """The realistic arms bend in one long chain with extra joints for the twist. Unity wants shoulder - elbow - wrist: the extra joints of the forearm become side branches
    that follow the turn of the hand, the one of the upper arm goes into the arm itself. -> [(bone, follows, share)]"""
    B = fig['bones']; ix = {b['name']: i for i, b in enumerate(B)}; into = {}; follow = []
    for s in ('.L', '.R'):
        for up, low in (('upperarm', 'forearm'), ('forearm', 'hand')):
            t = [ix[f'{up}_twist{k}{s}'] for k in range(1, 9) if f'{up}_twist{k}{s}' in ix]
            if not t: continue
            B[ix[low + s]]['parent'] = ix[up + s]
            for n, i in enumerate(t):
                if up == 'upperarm': into[i] = ix[up + s]
                else: B[i]['parent'] = ix[up + s]; follow.append((B[i]['name'], B[ix[low + s]]['name'], round((n + 1) / (len(t) + 1), 3)))
    keep = [i for i in range(len(B)) if i not in into]; new = np.array([keep.index(into.get(i, i)) for i in range(len(B))])
    fig['bones'] = [dict(B[i], parent=None if B[i]['parent'] is None else int(new[B[i]['parent']])) for i in keep]
    for p in fig['parts']: p['J'] = new[p['J']]
    return follow


def armpits(fig, steep=3., middle=.6):
    """A realistic jacket gives way over a wide stretch from the ribs to the elbow. That is right for an arm that hangs or waves, but held straight out or higher it stands
    like a bat's wing. Let the change from body to arm happen on a shorter way, below the shoulder only."""
    B = fig['bones']; ix = {b['human']: i for i, b in enumerate(B) if b['human']}
    if fig['kind'] != 'real' or 'LeftUpperArm' not in ix: return
    below = lambda i: [i] + [x for k, b in enumerate(B) if b['parent'] == i for x in below(k)]; arm = np.isin(np.arange(len(B)), below(ix['LeftUpperArm']) + below(ix['RightUpperArm'])); top = B[ix['LeftUpperArm']]['at'][1]
    for p in fig['parts']:
        A = arm[p['J']]; a = (p['W'] * A).sum(1); m = ((top - p['V'][:, 1] - .02) / .07).clip(0, 1); m = m * m * (3 - 2 * m); k = (a > 1e-4) & (a < 1 - 1e-4) & (m > 0)
        if not k.any(): continue
        x, y = (a[k] / middle) ** steep, ((1 - a[k]) / (1 - middle)) ** steep; n = a[k] + (x / (x + y) - a[k]) * m[k]; W = p['W'].copy(); W[k] *= np.where(A[k], (n / a[k])[:, None], ((1 - n) / (1 - a[k]))[:, None]); p['W'] = W


def tuck(fig):
    """The top of the legs under an anime skirt gets slimmer, so that it does not come through the cloth at the hip when a leg is raised. It cannot be seen there."""
    B = fig['bones']; ix = {b['human']: i for i, b in enumerate(B) if b['human']}
    if fig['kind'] != 'anime' or not any(c['name'].startswith('skirt') for c in (fig['sway'] or {}).get('chains', [])): return
    for p in fig['parts']:
        if not p['mat']['name'].startswith(('tights', 'skin')) or p['name'] != 'Body': continue
        V = p['V'].copy()
        for s in ('Left', 'Right'):
            a, b = B[ix[s + 'UpperLeg']]['at'], B[ix[s + 'LowerLeg']]['at']; low = a[1] - .45 * (a[1] - b[1]); t = ((V[:, 1] - low) / (a[1] - .08 - low)).clip(0, 1); t = t * t * (3 - 2 * t) * (V[:, 1] < a[1] + .12) * (V[:, 0] * a[0] >= 0)
            axis = a + (b - a) * ((V[:, 1] - a[1]) / (b[1] - a[1]))[:, None]; V[:, [0, 2]] += ((axis - V) * (.5 * t)[:, None])[:, [0, 2]]
        p['V'] = V


def prepare(fig):
    """Everything that changes how the figure bends -> what twist_bones says"""
    follow = twist_bones(fig); armpits(fig); tuck(fig); return follow


def _smooth(V, F):
    """Even normals; points at the same place count as one"""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); at = np.unique(np.round(V, 6), axis=0, return_inverse=True)[1].ravel(); o = np.zeros((at.max() + 1, 3))
    for k in range(3): np.add.at(o, at[F[:, k]], n)
    o = o[at]; return o / np.linalg.norm(o, axis=1, keepdims=True).clip(1e-15)


def lids(fig, blur=9.):
    """A realistic upper lid is a narrow strip while the eye is open. When it closes, the picture on it is drawn out into streaks, and it keeps the light of the open eye.
    Give the strip the even colour of the skin around it, and the normals of the closed lid."""
    from scipy.ndimage import gaussian_filter as soft
    from sheets import fill
    eyes = np.array([b['at'] for b in fig['bones'] if b['human'] in ('LeftEye', 'RightEye')])
    for p in fig['parts']:
        d = p['morphs'].get('blink'); m = p['mat']
        if fig['kind'] != 'real' or p['name'] != 'head' or d is None or m['image'] is None or not len(eyes): continue
        V, F = p['V'], p['F']; area = lambda V: np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1); a, b = area(V), area(V + d); was, now = np.zeros(len(V)), np.zeros(len(V))
        for k in range(3): np.add.at(was, F[:, k], a); np.add.at(now, F[:, k], b)
        shut = _smooth(V + d, F); front = shut[:, 2] - .1; new = ((now / was.clip(1e-15) - 1.15) / .5).clip(0, 1) * (np.linalg.norm(d, axis=1) > 3e-4)      # skin that shows only when the lid is down
        p['keep'] = new > 0      # no point fewer there: a coarser strip gets dents when it is drawn out
        n = p['N'] + (shut - _smooth(V, F)) * (new * (front / .3).clip(0, 1))[:, None]; p['N'] = n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
        im = np.asarray(fig['images'][m['image']].convert('RGB')).astype(float); H, W = im.shape[:2]; q = np.zeros((H, W, 2)); hit = np.zeros((H, W), 'u1'); near = np.abs(V[:, None] - eyes).max(2).min(1) < .03
        fill(p['uv'] * [W, H], F[near[F].all(1)], np.ascontiguousarray(np.c_[new * (front / .3).clip(0, 1), (front / .2).clip(0, 1)]), q, hit, False); s = W / 2048; skin = q[..., 1]; grey = im.mean(2)
        usual = soft(grey * skin, 20 * s) / soft(skin, 20 * s).clip(1e-3); K = skin * ((grey / usual.clip(1) - .72) / .12).clip(0, 1); have = soft(K, blur * s); even = np.stack([soft(im[..., k] * K, blur * s) for k in range(3)], -1) / have.clip(1e-4)[..., None]      # no lashes in the mean
        t = ((soft(q[..., 0], 2.5 * s) * 1.6).clip(0, 1) * (have / .02).clip(0, 1) * skin * .9)[..., None]; fig['images'][m['image']] = Image.fromarray((im * (1 - t) + even * t + .5).clip(0, 255).astype('u1'))


def shapes(fig):
    """The moves of the face under the names VRChat looks for -> how far the eyes turn, in degrees (up, down, side) for a full look"""
    B = fig['bones']; eye = [i for i, b in enumerate(B) if b['human'] in ('LeftEye', 'RightEye')]; anime = fig['kind'] == 'anime'; turn = dict(up=20., down=25., side=20.); mix = ANIME if anime else REAL
    if anime: turn = {n: _angle(fig, eye, m) for n, m in (('up', 'lookUp'), ('down', 'lookDown'), ('side', 'lookLeft'))}
    for p in fig['parts']:
        M = p['morphs']; has = M.keys(); o = {}
        if not M: continue
        ball = (p['W'] * np.isin(p['J'], eye)).sum(1) > .5; add = lambda w: sum((M[k] * v for k, v in w.items() if k in has), np.zeros_like(p['V']))
        if set(k for w in mix.values() for k in w) & has: o.update({'vrc.v_' + k: add(mix[k]) for k in MOUTHS[1:]})
        for n, k in (('blink', 'blink'), ('look_up', 'lookUp' if anime else 'look_up'), ('look_down', 'lookDown' if anime else 'look_down')):
            if k in has: o['vrc.' + n] = M[k] * (1 if n == 'blink' else ~ball[:, None])        # the bone turns the eye; the shape is only for the lids
        o.update({k: M[k] for k in EXPRESSIONS if k in has})
        if 'blink' in has and 'blinkLeft' not in has: o['blinkLeft'] = M['blink'] * (p['V'][:, :1] > 0)
        p['morphs'] = {k: d for k, d in o.items() if np.abs(d).max() > 1e-6}
    p = next((p for p in fig['parts'] if 'vrc.v_aa' in p['morphs']), None)
    if p:       # the closed mouth must be a shape of its own; Unity drops one that moves nothing
        d = np.zeros_like(p['V']); d[np.abs(p['morphs']['vrc.v_aa']).max(1).argmax()] = [0, 0, -5e-5]; p['morphs']['vrc.v_sil'] = d
    return {k: round(float(v), 1) for k, v in turn.items()}


def faces(fig):
    """The expressions of this figure, and how far each shuts the lids and opens the mouth. VRChat adds its own blink and mouth shapes on top: where an expression has already gone much of the
    same way, lids or lips would go through each other, so the eyes or the mouth are left to the expression alone (its lids then blink only as far as is left)."""
    out = []; P = [p for p in fig['parts'] if p['name'] in ('head', 'Face')]
    def lid(k):
        worst = 0.
        for p in P:
            if not {k, 'vrc.blink'} <= p['morphs'].keys(): continue
            V, B, D = p['V'], p['morphs']['vrc.blink'], p['morphs'][k]
            for on in (V[:, 0] > 0, V[:, 0] < 0):
                fall = -B[:, 1] * on; up = np.flatnonzero(fall > .75 * fall.max()); low = np.flatnonzero(on & (fall < .2 * fall.max()) & (np.abs(V - V[up].mean(0)).max(1) < .04)); end = V + B
                d = np.linalg.norm(end[up][:, None] - end[low][None], axis=2); i = d.argmin(1); q = d.min(1) < .0015      # the points of both lids that meet
                if q.sum() < 4: continue
                u, l = up[q], low[i[q]]; gap = V[u, 1] - V[l, 1]; m = gap > .5 * gap.max(); worst = max(worst, float(np.median(1 - (gap + D[u, 1] - D[l, 1])[m] / gap[m])))
        return worst
    def lips(k):
        most = 0.
        for p in P:
            if {k, 'vrc.v_aa'} <= p['morphs'].keys(): A = p['morphs']['vrc.v_aa']; n = np.linalg.norm(A, axis=1); q = n > .7 * n.max(); most = max(most, float(np.median((p['morphs'][k][q] * A[q]).sum(1) / n[q] ** 2)))
        return most
    for k, label, hands in FACES:
        if not any(k in p['morphs'] for p in P): continue
        shut, wide = lid(k), lips(k); out.append(dict(name=k, label=label, hands=list(hands), eyes=shut > .25, mouth=wide > .45, blink=round(min(max(1 - shut, 0), 1), 2) if .25 < shut < .85 else 0.)); print(f'{k}: lids {shut:.0%} shut, mouth {wide:.0%} open' + (', its own blinking' if out[-1]['blink'] else ', no blinking' if out[-1]['eyes'] else '') + (', no lip sync' if out[-1]['mouth'] else ''))
    return out


def dim_mouth(fig, clear=.005, deep=.024):
    """Games light the inside of the mouth as if the head were not there. Darken it towards the throat, in the colours themselves."""
    P = {p['name']: p for p in fig['parts'] if p['name'] in ('mouth_lining', 'teeth_tongue') and p['col'] is not None}
    if 'mouth_lining' not in P: return
    lips = P['mouth_lining']['V'][:, 2].max()
    for p in P.values(): c = p['col'].copy(); c[:, :3] *= ((1 - (lips - p['V'][:, 2] - clear) / deep).clip(0, 1) ** 2 * .94 + .06)[:, None]; p['col'] = c
    P['mouth_lining']['mat'] = dict(P['mouth_lining']['mat'], rough=1.)      # nor does the sky shine in there


def _angle(fig, eye, morph):
    """The turn of the eye bone that moves the painted iris about as far as the shape does"""
    best = []
    for p in fig['parts']:
        d = p['morphs'].get(morph)
        if d is None: continue
        for e in eye:
            k = (p['W'] * (p['J'] == e)).sum(1) > .5
            if not k.any(): continue
            v = p['V'][k] - fig['bones'][e]['at']; m = d[k]; axis = np.array([0, 1., 0]) if morph == 'lookLeft' else np.array([1., 0, 0]); s = -1 if morph == 'lookUp' else 1; a = np.radians(np.arange(0, 40, .25))
            flat = v - (v @ axis)[:, None] * axis; side = np.cross(axis, v); far = np.array([np.linalg.norm(flat * (np.cos(x) - 1) + side * np.sin(s * x) - m, axis=1).mean() for x in a]); best.append(np.degrees(a[far.argmin()]))
    return float(np.mean(best)) if best else 10.


def names(fig):
    """Give the bones Unity's names; the rest keep theirs, without dots."""
    for b in fig['bones']: b['old'] = b['name']; b['name'] = b['human'] or b['name'].replace('.', '_')
