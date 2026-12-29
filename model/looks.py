"""What makes one character out of the shared head: hair style, clothes, colours, circlet.

look = {hair, outfit, circlet, colors: {hair, brow, skin, iris, cloth, trim}}; colours are '#rrggbb' or null for the default.
A character is {values, look}: values are the sliders of facekit. The styles themselves are in hairdos.py
and garments.py; the lists here name them.
"""
from kit import *
import kit, head, armor, hairdos, garments

HAIRS = [['bob', 'ボブ'], ['crop', '刈り上げ'], ['short', 'ショート'], ['spiky', 'ツンツン'], ['slick', 'オールバック'], ['long', 'ロング'], ['wave', 'ウェーブ'], ['tail', 'ポニーテール'], ['twin', 'ツインテール'], ['bun', 'お団子'], ['braid', '三つ編み'], ['updo', '編み込みアップ'], ['none', 'なし']]
OUTFITS = [['knight', '騎士服'], ['shirt', '丸首シャツ'], ['knit', 'タートルネック'], ['hoodie', 'パーカー'], ['suit', 'スーツ'], ['kimono', '着物'], ['coat', '立ち襟の上着'], ['cloak', 'マント'], ['mail', '板金鎧']]
WEAR = dict(                                                              # materials the two clothes colours change, with the outfit's own colours
    knight=dict(cloth=['crimson', '#7e2022'], trim=['cream', '#dcc6a8']), shirt=dict(cloth=['cloth', '#3f5573']), knit=dict(cloth=['cloth', '#7a3b36']),
    hoodie=dict(cloth=['cloth', '#6d7680'], trim=['cloth_trim', '#e8e4da']), suit=dict(cloth=['cloth', '#2f3a4c'], trim=['cloth_trim', '#8e2428']),
    kimono=dict(cloth=['cloth', '#34406b'], trim=['cloth_trim', '#c9a45c']), coat=dict(cloth=['cloth', '#3f5573'], trim=['cloth_trim', '#d8d2c4']),
    cloak=dict(cloth=['cloth', '#3f5a48'], trim=['cloth_trim', '#cbb894']), mail=dict(cloth=['plate', '#b9bdc4'], trim=['brass', '#c09a66']))
DEFAULT = dict(hair='bob', outfit='knight', circlet=True, colors={})

C = lambda hair, brow, iris, cloth=None, skin=None: {k: v for k, v in dict(hair=hair, brow=brow, iris=iris, cloth=cloth, skin=skin).items() if v}
STARTERS = [                                                              # characters to begin from
    ['騎士', dict(nose_z=-1.6, ala_w=.8, brow_z=-2, brow_h=15, jaw_w=-3, chin_w=-3, mouth_w=7, lip_l=.5), {}],      # fitted to reference/knight_b1_turnaround.png; the whole figure starts from it too
    ['女性', dict(lash_s=-35, brow_t=-3), dict(hair='long', outfit='coat', circlet=False, colors=C('#5a3524', '#452a1e', '#4f7fb5', '#6a4a6e'))],
    ['男性', dict(male=100), dict(hair='short', outfit='shirt', circlet=False, colors=C('#3a2a22', '#2c211b', '#6b4226', '#3f5573', '#dba27f'))],
    ['子ども', dict(child=100), dict(hair='short', outfit='shirt', circlet=False, colors=C('#7a4a28', '#5a3820', '#5b7a3a', '#d9a441'))],
    ['年配の女性', dict(old=100), dict(hair='tail', outfit='coat', circlet=False, colors=C('#b9b4ab', '#8f8a82', '#6d7f8c', '#4f6b57'))],
    ['年配の男性', dict(old=100, male=90), dict(hair='short', outfit='coat', circlet=False, colors=C('#b9b4ab', '#8f8a82', '#6b4226', '#5a4636', '#dba27f'))],
]
SWATCHES = dict(lash=['#1a1210', '#2e1c14', '#5a3a28', '#8a7a70', '#23304a'], liner=['#140d0c', '#3a2018', '#5b2a22', '#26324f', '#f0e6da'], shadow=['#6b4030', '#3a2a2a', '#a5604a', '#8a3b46', '#5b4a78', '#3f5f6a'], hair=['#dcb98b', '#1f1a1a', '#5a3524', '#a4552d', '#b9b4ab', '#8a9bc4'], brow=['#5a3d28', '#241c18', '#452a1e', '#8f8a82'],
                skin=['#f0ba9a', '#f7d2b8', '#dba27f', '#b97f5c', '#8a5a40', '#5c3b2b'], iris=['#ffa826', '#6b4226', '#4f7fb5', '#5b7a3a', '#7d5aa6', '#8c959c'],
                lip=['#da806e', '#b9635c', '#a8473f', '#8c3a44', '#c98a78', '#7a4a42'], lid=['#f0ba9a', '#c98f74', '#a87466', '#8f6a72', '#7d7a86', '#5f4a44'],
                cloth=['#7e2022', '#3f5573', '#4f6b57', '#6a4a6e', '#d9a441', '#d8d2c4'], trim=['#e8e4da', '#8e2428', '#c9a45c', '#2b2f38', '#5d7f8a'])


def full(look=None):
    look = look or {}
    q = {**DEFAULT, **{k: v for k, v in look.items() if k in DEFAULT and v is not None}}
    if q['hair'] not in dict(HAIRS) or q['outfit'] not in dict(OUTFITS):
        raise SystemExit(f'unknown hair or outfit: {q["hair"]}, {q["outfit"]}')
    return q


def hair(style, cast):
    n = len(kit.PARTS)
    if style == 'bob':
        head.hair(cast)
    elif style != 'none':
        head.cap(cast); getattr(hairdos, style)(cast)
    for p in kit.PARTS[n:]:
        p['style'] = style


def outfit(name):
    n = len(kit.PARTS)
    if name == 'knight':
        armor.torso()
    else:
        getattr(garments, name)()
    for p in kit.PARTS[n:]:
        p['kind'] = 'cloth'; p['outfit'] = name


OVER = dict(hair=['long', 'wave'], outfit=dict(hoodie=36, cloak=56))      # long hair lies over a hood: mm it is pushed back


def over(V, outfit):
    """Final points of long hair, laid over the hood of the outfit. The editor page does the same."""
    x, y, z = abs(V[:, 0]), V[:, 1], V[:, 2]
    return V + np.outer(OVER['outfit'].get(outfit, 0) * smoothstep(1505, 1440, z) * smoothstep(35, 80, y) * smoothstep(135, 95, x), [0, 1, 0])


def level(p, z):
    """Cut a garment off level at height z."""
    low = p['V'][:, 2] < z; p['F'] = [f for f in p['F'] if not low[list(f)].all()]
    p['V'] = np.where(low[:, None] * [False, False, True], z, p['V'])
    return p


# ------------------------------------------------------------------ colours

def linear(h):
    from scene import srgb
    return np.array(srgb(h.lstrip('#'))[:3])


def paint(parts, look):
    """Give the parts the look's colours. Hair and skin keep their own shading."""
    from scene import MATS
    c = look['colors']
    for p in parts:
        if p.get('col') is not None:
            if p['mat'] == 'hair' and c.get('hair'):
                p['col'] = p['col'] * linear(c['hair']) / head.HAIR
            if p['mat'] == 'skin' and c.get('skin'):
                p['col'] = p['col'] * linear(c['skin']) / head.SKIN
            if p.get('tone') is not None:
                lip, lid = p['tone'].T[..., None]; own = linear(c['skin']) / head.SKIN if c.get('skin') else np.ones(3)
                if c.get('lip'): p['col'] = p['col'] * (1 + lip * (linear(c['lip']) / head.LIP / own - 1))
                if c.get('lid'): p['col'] = p['col'] * (1 + lid * (linear(c['lid']) / head.SKIN - 1))
    if c.get('brow'):
        MATS['brow'] = (c['brow'].lstrip('#').upper(),) + MATS['brow'][1:]
    for k, (m, own) in WEAR[look['outfit']].items():
        MATS[m] = ((c.get(k) or own).lstrip('#').upper(),) + MATS[m][1:]


def iris(look):
    h = look['colors'].get('iris')
    return None if not h else np.array([int(h.lstrip('#')[i:i + 2], 16) / 255 for i in (0, 2, 4)])
