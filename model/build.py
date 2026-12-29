import os, tempfile
import kit

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out', 'knight', 'drawing')


def model(only=None, drawn=True):
    """All parts in the A-pose -> the pictures they use. drawn: lay the drawings of reference/ over them (picture.py)."""
    import bpy, armor, head, gear, picture, scene
    kit.PARTS.clear()
    armor.build()
    tex = head.build(os.path.join(tempfile.gettempdir(), 'knight_eyes.png'))
    gear.build()
    if only:
        kit.PARTS[:] = [p for p in kit.PARTS if p['group'] in only]
    if drawn and not only:
        tex.update(picture.lay(kit.PARTS, scene.MATS, CACHE))
    images = {k: bpy.data.images.load(v) for k, v in tex.items()}
    for i in images.values():
        i.pack()
    return images
