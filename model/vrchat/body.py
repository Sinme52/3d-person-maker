"""What VRChat expects of the body: a skeleton Unity can read as a person, the 15 mouth shapes, lids and eyes that move on their own."""
import numpy as np

MOUTHS = ('sil', 'pp', 'ff', 'th', 'dd', 'kk', 'ch', 'ss', 'nn', 'rr', 'aa', 'e', 'ih', 'oh', 'ou')
# the mouth shapes of our figures that make each of them: the realistic heads have 22, the anime ones the five vowels
REAL = dict(pp={'M': 1}, ff={'F': 1}, th={'TH': 1}, dd={'T': 1}, kk={'K': 1}, ch={'SH': 1}, ss={'S': 1}, nn={'NN': 1}, rr={'R': 1}, aa={'A': 1}, e={'E': 1}, ih={'I': 1}, oh={'O': 1}, ou={'U': 1})
ANIME = dict(pp={'ou': .06}, ff={'ih': .22, 'aa': .05}, th={'aa': .28, 'ih': .15}, dd={'aa': .2, 'ih': .35}, kk={'aa': .38, 'ih': .2}, ch={'ou': .45, 'ih': .3}, ss={'ih': .55}, nn={'aa': .14, 'ih': .22}, rr={'ou': .3, 'ih': .3}, aa={'aa': 1}, e={'ee': 1}, ih={'ih': 1}, oh={'oh': 1}, ou={'ou': 1})
EXPRESSIONS = ('happy', 'angry', 'sad', 'relaxed', 'surprised', 'blinkLeft', 'blinkRight')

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
        o.update({k: M[k] for k in EXPRESSIONS if k in has}); p['morphs'] = {k: d for k, d in o.items() if np.abs(d).max() > 1e-6}
    p = next((p for p in fig['parts'] if 'vrc.v_aa' in p['morphs']), None)
    if p:       # the closed mouth must be a shape of its own; Unity drops one that moves nothing
        d = np.zeros_like(p['V']); d[np.abs(p['morphs']['vrc.v_aa']).max(1).argmax()] = [0, 0, -5e-5]; p['morphs']['vrc.v_sil'] = d
    return {k: round(float(v), 1) for k, v in turn.items()}


def dim_mouth(fig, clear=.005, deep=.03):
    """Games light the inside of the mouth as if the head were not there. Darken it towards the throat, in the colours themselves."""
    P = {p['name']: p for p in fig['parts'] if p['name'] in ('mouth_lining', 'teeth_tongue') and p['col'] is not None}
    if 'mouth_lining' not in P: return
    lips = P['mouth_lining']['V'][:, 2].max()
    for p in P.values(): c = p['col'].copy(); c[:, :3] *= ((1 - (lips - p['V'][:, 2] - clear) / deep).clip(0, 1) ** 2 * .84 + .16)[:, None]; p['col'] = c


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
