"""the body of Human Base Meshes that char.json names -> body0.npz (millimetres)"""
import bpy,sys,numpy as np
from util import CFG
bpy.ops.wm.open_mainfile(filepath=sys.argv[1],load_ui=False,use_scripts=False)
o=bpy.data.objects[CFG['body']]
s=bpy.data.scenes.new('x'); 
if o.name not in s.collection.objects: s.collection.objects.link(o)
bpy.context.window.scene=s if bpy.context.window else None
for m in o.modifiers:
    if m.type=='MULTIRES': m.levels=2; m.render_levels=2
dg=s.view_layers[0].depsgraph; dg.update(); e=o.evaluated_get(dg); me=e.to_mesh()
V=np.empty(len(me.vertices)*3,'f4'); me.vertices.foreach_get('co',V); V=V.reshape(-1,3); F=np.array([list(p.vertices) for p in me.polygons]); print(V.shape,F.shape,V.min(0),V.max(0))
np.savez('body0.npz',V=V*1000,F=F)
