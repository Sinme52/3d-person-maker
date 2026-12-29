"""thin out the meshes and give them texture coordinates (Blender)"""
import bpy,pickle,numpy as np
P=pickle.load(open('parts.pkl','rb')); bpy.ops.wm.read_factory_settings(use_empty=True)
KEEP=dict(coat=1,collar=.45,trousers=.5,skirt=.45,skirt_lining=.08,skirt_edge=1,piping=.5,boot=.28)
SET=lambda n: 'hand' if n.startswith('hand') else 'top' if n in('coat','collar') or n.startswith(('belt','loop','buckle','tongue','button','cuff','shirt')) else 'low'
objs=[]
for p in P:
    if p['name']=='hand.R' and 'N' not in p or 'uv' in p: continue      # the right hand is the left one mirrored; the bust's own cloth keeps its picture
    me=bpy.data.meshes.new(p['name']); me.from_pydata((p['V']*.001).tolist(),[],p['T'].tolist()); o=bpy.data.objects.new(p['name'],me); bpy.context.scene.collection.objects.link(o); k=p.get('keep') or KEEP.get(p['name'].split('.')[0],1); o['mat']=p['mat']; o['set']=p.get('set') or SET(p['name']); objs.append(o)
    if k<1:
        m=o.modifiers.new('d','DECIMATE'); m.ratio=k; dg=bpy.context.evaluated_depsgraph_get(); me2=bpy.data.meshes.new_from_object(o.evaluated_get(dg)); o.modifiers.clear(); o.data=me2
    if not o.data.uv_layers: o.data.uv_layers.new(name='UVMap')
for st,margin in (('top',.0012),('low',.0012),('hand',.004),('skin',.002),('cloth',.0015)):
    sel=[o for o in objs if o['set']==st]
    if not sel: continue
    for o in objs: o.select_set(o in sel)
    bpy.context.view_layer.objects.active=sel[0]; bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=np.radians(72),island_margin=margin,area_weight=.5); bpy.ops.object.mode_set(mode='OBJECT')
out=[]
for o in objs:
    me=o.data; me.calc_loop_triangles(); V=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',V); V=V.reshape(-1,3)*1000; T=np.empty(len(me.loop_triangles)*3,int); me.loop_triangles.foreach_get('vertices',T); T=T.reshape(-1,3); L=np.empty_like(T.ravel()); me.loop_triangles.foreach_get('loops',L); uv=np.empty(len(me.loops)*2); me.uv_layers[0].data.foreach_get('uv',uv); uv=uv.reshape(-1,2)[L]
    p=next(q for q in P if q['name']==o.name); out.append({**{k:v for k,v in p.items() if k not in('V','T')},'V':V,'T':T,'uv':uv.reshape(-1,3,2),'set':o['set']})
out+=[p for p in P if 'uv' in p]; pickle.dump(out,open('parts1.pkl','wb')); print('triangles',sum(len(p['T']) for p in out))
