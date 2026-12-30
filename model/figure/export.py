"""parts + head + skeleton + clips -> one GLB"""
import io, json, os, struct, sys, pickle, numpy as np
from PIL import Image
from util import *; import motion as mo; from scipy.spatial.transform import Rotation as Ro
NM=mo.NAMES; ss=lambda a,b,x: (lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def headw(name,V):
    w=np.zeros((len(V),len(NM))); i=NM.index
    if name in('face_picture','face'): q=V[:,2]-.4*V[:,1]; b=CFG['bust']-1558; k=ss(1468+b,1512+b,q); k[V[:,2]>1545+b]=1; w[:,i('head')]=k; w[:,i('neck')]=1-k
    elif name=='eye': w[:,i('eye.L')]=V[:,0]>0; w[:,i('eye.R')]=V[:,0]<=0
    else: w[:,i('head')]=1
    return w
def touch(c,pic,img,j):
    """what char.json asks for on top of the bust: "grade" the skin (Lab, added), "mouth" (colour of teeth and of flesh, factors), "hairfade" (mm over which the hair thins out into the skin)"""
    from skimage.color import rgb2lab,lab2rgb; from scipy.spatial import cKDTree
    f=c['face_picture']
    if 'grade' in CFG:
        d=np.array(CFG['grade'],float); im=pic['face_picture'] if 'face_picture' in pic else np.asarray(img(j['textures'][f['mat']['pbrMetallicRoughness']['baseColorTexture']['index']]['source']).convert('RGB')); g=lambda x: lab2rgb(rgb2lab(x)*[1,1,1]+d*np.stack([ss(8,45,rgb2lab(x)[...,0])]*3,-1)).clip(0,1); pic['face_picture']=(g(im/255.)*255+.5).astype('u1')
        q=c['face']; k=q['col'][:,:3].astype(float); s_=np.where(k<=.0031308,k*12.92,1.055*k.clip(1e-6)**(1/2.4)-.055); s_=g(s_[None])[0]; q['col']=np.c_[np.where(s_<=.04045,s_/12.92,((s_+.055)/1.055)**2.4),q['col'][:,3:]].astype('f4')
    if 'mouth' in CFG:
        m=c['mouth']; k=m['col'][:,:3].astype(float); hi=k.max(1); t=(1-ss(.42,.62,(hi-k.min(1))/hi.clip(1e-6)))[:,None]; lum=k.mean(1,keepdims=True); m['col']=(k**1.25*CFG['mouth']['teeth']*t+lum*CFG['mouth']['flesh']*(1-t)).astype('f4')
        q=c['lining']; q['col']=(q['col'][:,:3].mean(1,keepdims=True)*np.array(CFG['mouth']['flesh'])*1.3).astype('f4')
        # gums that come out through the skin of a lean chin as the jaw opens: push them back
        F=np.array(f['V'],float); o=f['names'].index('A') if 'A' in (f['names'] or []) else None; i=m['names'].index('A') if 'A' in (m['names'] or []) else None
        if o is not None and i is not None:
            near=(abs(F[:,0])<40)&(F[:,1]<np.percentile(F[:,1],45)); push=np.zeros(len(m['V']))
            for w in (0,.5,1.):
                S=(F+w*f['targets'][o])[near]; N=f['N'][near]/np.linalg.norm(f['N'][near],axis=1,keepdims=True); G=m['V']+w*m['targets'][i]; d,q=cKDTree(S).query(G,k=6); e=((G[:,None]-S[q])*N[q]).sum(-1).min(1); push=np.maximum(push,np.where((d[:,0]<4)&(t[:,0]<.5),(e+1.2).clip(0,5),0))
            _,b=np.unique(m['V'].round(3),axis=0,return_inverse=True); b=np.ravel(b); h=np.zeros(b.max()+1); np.maximum.at(h,b,push); dd,q=cKDTree(m['V']).query(m['V'],k=24); push=np.maximum(h[b],(push[q]*np.exp(-(dd/3)**2)).max(1)); m['V']=np.array(m['V'],float); m['V'][:,1]+=push*(t[:,0]<.5); print('gums pushed back',(push>.1).sum(),'at most %.1f mm'%push.max())
    if CFG.get('hairfade'):
        from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
        h=c['hair_picture']; w=CFG['hairfade']; V=np.array(h['V'],float); _,a,b=np.unique(V.round(3),axis=0,return_index=True,return_inverse=True); b=np.ravel(b); T=b[h['T']]; T=T[(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,0]!=T[:,2])]
        E,n=np.unique(np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1),axis=0,return_counts=True); _,l=connected_components(coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(a),)*2)); big=np.bincount(l).argmax(); E=E[(n==1)&(l[E[:,0]]==big)]      # the rim of the cap of hair
        P=V[a]; rim=np.vstack([P[E[:,0]],P[E].mean(1)]); d,_=cKDTree(rim).query(V); mid=V.mean(0); y=np.arctan2(V[:,0]-mid[0],V[:,2]-mid[2]+60)*110; rg=np.random.default_rng(3); no=sum(k*np.interp(y,np.arange(-400,400,p),rg.uniform(-1,1,len(np.arange(-400,400,p)))) for p,k in ((1.7,.5),(4.1,.5),(13.,.35)))
        al=ss(.08,.95,d/w+.38*no*ss(0,.3,d/w)); sk=np.vstack([f['V'],c['face']['V']]); ds,q=cKDTree(sk).query(V); k=(1-ss(0,1.1,d/w))*(ds<14); lift=.5+2.*d/w; n_=(V-sk[q])/ds.clip(.05)[:,None]; h['V']=V+n_*(np.minimum(ds,lift)-ds)[:,None]*k[:,None]; h['col']=np.c_[np.ones((len(V),3)),al].astype('f4'); print('hair rim',len(E),'thinned',(al<.99).sum())
def unfold(T,V,moves):
    """needles in the skin turn their dark side out when the face moves: gives such a needle and its neighbour the other diagonal. V in mm -> triangles"""
    _,ia,ib=np.unique(V.round(3),axis=0,return_index=True,return_inverse=True); ib=np.ravel(ib); S=np.array([V]+[V+m for m in moves]); M=np.array([vnorm(v[ia],ib[T])[ib] for v in S]); T=T.copy(); done=0
    def faces(t,v,n): c=np.cross(v[t[...,1]]-v[t[...,0]],v[t[...,2]]-v[t[...,0]]); m=n[t].sum(-2); return (c*m).sum(-1)/(np.linalg.norm(c,axis=-1)*np.linalg.norm(m,axis=-1)).clip(1e-9)      # 1: faces the way of the skin round it, below 0: turned over
    good=lambda t: np.array([faces(t,v,n) for v,n in zip(S,M)]); edge={(a,b):i for i,t in enumerate(T) for a,b in zip(t,np.roll(t,-1))}; busy=set()
    for i in np.flatnonzero(good(T).min(0)<.1):
        t=T[i]; k=np.argmax(np.linalg.norm(V[t]-V[np.roll(t,-1)],axis=1)); a,b,c=np.roll(t,-k); j=edge.get((b,a))
        if j is None or i in busy or j in busy: continue
        d=next(x for x in T[j] if x!=a and x!=b); new=np.array([[a,d,c],[d,b,c]]); u=np.cross(V[b]-V[a],V[c]-V[d]); off=abs((V[c]-V[a])@u)/max(np.linalg.norm(u),1e-9); was,now=good(T[[i,j]]),good(new)
        if off<.4 and now.min()>was.min()+.1 and now[0].min()>min(.5,was[0].min()): T[i],T[j]=new; busy|={i,j}; done+=1
    print('needles in the skin turned:',done); return T


def go(out,tex=4096,q=90,small=False):
    P=pickle.load(open('parts2.pkl','rb')); W=mo.R['W']; J,PAR,NAMES=mo.J,mo.PAR,mo.NAMES; c,j,img=bust(); eyes=pickle.load(open('eyes.pkl','rb')); low=min(p['V'][:,2].min() for p in P if p['name'].startswith(('sole','heel'))); print('sole at',round(low,1))
    up=lambda v: np.stack([v[:,0],v[:,2],-v[:,1]],1).astype('f4')*.001; at=lambda v: up(np.atleast_2d(np.asarray(v,float)-[0,0,low]))
    # the eyes of eyes.py in place of the painted slip of the bust; the lids' moves come after the mouth's
    pic={'eye':eyes['picture'],'eye_corner':eyes['corner_picture'],'eye_shade':eyes['shade_picture']}; look={n:json.loads(json.dumps(c['eye']['mat'])) for n in pic}; look['eye']['pbrMetallicRoughness']['roughnessFactor']=.16; look['eye_shade']['pbrMetallicRoughness']['roughnessFactor']=1; look['eye_shade']['alphaMode']='BLEND'
    for n,k in (('eye','ball'),('eye_corner','corner'),('eye_shade','shade')): c[n]=dict(eyes[k],mat=look[n])
    c['face_picture']['V']=c['face_picture']['V']+eyes['face_fix']
    if eyes['lash_fix'] is not None: c['lashes']['V']=c['lashes']['V']+eyes['lash_fix']
    fe=eyes['feel']; FE=list(fe); lid=lambda moves,k: dict(targets=list(moves)+[fe[n][k] for n in FE if k in fe[n]],names=eyes['names']+[n for n in FE if k in fe[n]])      # the expressions, as eyes.py fitted them to the ball
    f=c['face_picture']; f['targets']=[fe[n]['face'] if n in fe else t for n,t in zip(f['names'] or [],f['targets'])]+eyes['face']; f['names']=list(f['names'] or [])+eyes['names']; c['eye_shade'].update(lid(eyes['shade_moves'],'shade'))
    if eyes['lash_fix'] is not None: c['lashes'].update(lid(eyes['lashes'],'lashes'))
    if not FE: print('no expressions in this bust: write it again with "face.mjs glb --speech"')
    f['T']=unfold(f['T'],f['V'],f['targets'])
    own=eyes.get('own_lashes')
    if own: c['lashes']=dict(own,**lid(own['moves'],'lashes'),mat=dict(alphaMode='BLEND',doubleSided=True,pbrMetallicRoughness=dict(metallicFactor=0,roughnessFactor=1,baseColorTexture=dict(index=0)),extensions=dict(KHR_materials_specular=dict(specularFactor=.15)))); pic['lashes']=own['picture']
    if 'gown' in CFG:      # the bare skin goes on below: the head ends where it begins
        from cloth import clip; c['face']['col']=np.load('face_strip.npy'); pic['face_picture']=np.asarray(Image.open('tex_face.png').convert('RGB'))
        from scipy.spatial import cKDTree; sk=np.load('skin.npz'); tr=cKDTree(sk['headV'])
        if own: import lashes; pic['face_picture']=lashes.clean(pic['face_picture'],c['face_picture'],own['gap'])
        for n in ('face_picture','face'):
            d=c[n]; d['N']=np.array(d['N'],float)/(1000 if abs(d['N']).max()>2 else 1); q_,t=tr.query(d['V']); k=(q_<.1)&(d['V'][:,2]<CFG['neck']+30); d['N'][k]=sk['headN'][t[k]]; L=[d['V'],d['N']]+([d['uv']] if d['uv'] is not None else [])+([d['col'][:,:3]] if d['col'] is not None else [])+[np.asarray(t,float) for t in d['targets']]; o=np.cumsum([0]+[a.shape[1] for a in L]); q_,t=clip(np.hstack(L),d['T'],d['V'][:,2]-CFG['neck']); q_=[q_[:,a:b] for a,b in zip(o,o[1:])]; d['V'],d['N'],d['T']=q_[0],q_[1],t; q_=q_[2:]
            if d['uv'] is not None: d['uv']=q_.pop(0)
            if d['col'] is not None: d['col']=q_.pop(0)
            d['targets']=q_
    touch(c,pic,img,j)
    B=bytearray(); G=dict(asset=dict(version='2.0',generator='3d-person-maker figure'),scene=0,scenes=[dict(nodes=[])],nodes=[],meshes=[],materials=[],textures=[],images=[],samplers=[dict(magFilter=9729,minFilter=9987,wrapS=33071,wrapT=33071)],accessors=[],bufferViews=[],skins=[],animations=[])
    def bv(b,target=None,stride=False):
        while len(B)%4: B.append(0)
        G['bufferViews'].append(dict(buffer=0,byteOffset=len(B),byteLength=len(b),**({'target':target} if target else {}),**({'byteStride':4} if stride else {}))); B.extend(b); return len(G['bufferViews'])-1
    CT={'b':5120,'f':5126,'I':5125,'H':5123,'B':5121}
    def acc(a,target=None,norm=False,mm=False):
        a=np.ascontiguousarray(a); k={1:'SCALAR',2:'VEC2',3:'VEC3',4:'VEC4',16:'MAT4'}[1 if a.ndim==1 else a.shape[1]]; 
        if a.dtype.char=='b': k='VEC3'
        d=dict(bufferView=bv(a.tobytes(),target,a.dtype.char=='b'),componentType=CT[a.dtype.char if a.dtype.char!='L' else 'I'],count=len(a),type=k)
        if norm: d['normalized']=True
        if mm: d['min']=np.atleast_1d(a.min(0)).tolist(); d['max']=np.atleast_1d(a.max(0)).tolist()
        G['accessors'].append(d); return len(G['accessors'])-1
    def sparse(a,least=4e-5):
        k=np.flatnonzero(np.abs(a).max(1)>1e-5); k=k if len(k) else np.array([0]); v=a[k]
        if small or least>1e-3: k=k[np.abs(v).max(1)>least]; k=k if len(k) else np.array([0]); v=a[k]
        lo=np.minimum(v.min(0),0); hi=np.maximum(v.max(0),0)
        G['accessors'].append(dict(componentType=5126,count=len(a),type='VEC3',min=lo.tolist(),max=hi.tolist(),sparse=dict(count=len(k),indices=dict(bufferView=bv(k.astype('u4').tobytes()),componentType=5125),values=dict(bufferView=bv(v.tobytes()))))); return len(G['accessors'])-1
    def image(im,kind,**k):
        f=io.BytesIO(); im.save(f,kind,**k); G['images'].append(dict(mimeType='image/'+kind.lower(),bufferView=bv(f.getvalue()))); G['textures'].append(dict(sampler=0,source=len(G['images'])-1)); return len(G['textures'])-1
    T_={s:image(Image.open(f'tex_{s}.png').convert('RGB').resize((n,n),Image.LANCZOS),'JPEG',quality=q,subsampling=0) for s,n in(('top',tex),('low',tex),('hand',tex//2),('skin',tex),('cloth',tex)) if any(p['set']==s for p in P)}
    def mat(name,rough,metal=0,tex=None,color=None,**k):
        p=dict(roughnessFactor=rough,metallicFactor=metal); 
        if tex is not None: p['baseColorTexture']=dict(index=tex)
        if color is not None: p['baseColorFactor']=color
        G['materials'].append(dict(name=name,pbrMetallicRoughness=p,**k)); return len(G['materials'])-1
    T_['bust']=image(Image.open('tex_bust.png'),'JPEG',quality=94,subsampling=0) if os.path.exists('tex_bust.png') else None
    RM=dict(bustwear=(.95,0),cloth=(.92,0),navy=(.92,0),trouser=(.95,0),gold=(.5,.35),lining=(.85,0),leather=CFG.get('leather',(.85,0)),brass=(.42,.6),boot=(.5,0),sole=(.85,0),skin=(.6,0),linen=(.92,0),satin=(.7,0),shoe=(.5,0),petticoat=(.95,0)); RM.update({k:tuple(v) for k,v in CFG.get('rough',{}).items()}); ms={}
    # joints
    for n in NAMES: 
        t=at(J[n])[0] if PAR[n] is None else (at(J[n])-at(J[PAR[n]]))[0]; G['nodes'].append(dict(name=n,translation=t.astype(float).round(6).tolist()))
    ix={n:i for i,n in enumerate(NAMES)}
    for n in NAMES:
        if PAR[n] is not None: G['nodes'][ix[PAR[n]]].setdefault('children',[]).append(ix[n])
    I=np.tile(np.eye(4,dtype='f4'),(len(NAMES),1,1)); I[:,3,:3]=-np.vstack([at(J[n]) for n in NAMES]); G['skins'].append(dict(joints=list(range(len(NAMES))),skeleton=0,inverseBindMatrices=acc(I.reshape(-1,16)),name=CFG['name']))
    def top4(w):
        i=np.argsort(-w,1)[:,:4]; v=np.take_along_axis(w,i,1); v/=v.sum(1,keepdims=True); u=np.floor(v*65535+.5).astype(int); u[:,0]+=65535-u.sum(1); i=np.where(u>0,i,0); return i.astype('u1'),u.astype('u2')
    def prim(V,N,T,w,uv,m,col=None,targets=(),turns=None):
        a=dict(POSITION=acc(at(V),34962,mm=True),NORMAL=acc(np.c_[np.round(up(N*1000)*127),np.zeros(len(N))].astype('i1'),34962,True) if small else acc(up(N*1000),34962)); i,u=top4(w); a['JOINTS_0']=acc(i,34962); a['WEIGHTS_0']=acc(u,34962,True)
        if uv is not None: a['TEXCOORD_0']=acc(np.round(uv.clip(0,1)*65535).astype('u2'),34962,True) if small else acc(uv.astype('f4'),34962)
        if col is not None: a['COLOR_0']=acc(col.astype('f4'),34962)
        d=dict(attributes=a,indices=acc(T.astype('u4').ravel(),34963),material=m)
        if len(targets): d['targets']=[dict(POSITION=sparse(up(t)),**({'NORMAL':sparse(up(turns[i]*1000),.01)} if turns else {})) for i,t in enumerate(targets)]
        return d
    def node(name,prims,names=None):
        if not prims: return      # this figure wears none
        me=dict(name=name,primitives=prims)
        if names: me['extras']=dict(targetNames=names); me['weights']=[0]*len(names)
        G['meshes'].append(me); G['nodes'].append(dict(name=name,mesh=len(G['meshes'])-1,skin=0)); top.append(len(G['nodes'])-1)
    top=[0]; groups=dict(coat=lambda n:n in('coat','collar') or n.startswith('cuff'),belt=lambda n:n.startswith(('belt','buckle','tongue','loop')),buttons=lambda n:n.startswith('button'),coat_skirt=lambda n:n.startswith(('skirt','piping')),trousers=lambda n:n=='trousers',boots=lambda n:n.startswith(('boot','sole','heel','shoe')),skin=lambda n:n=='skin',dress=lambda n:n.startswith(('dress','strap','petticoat')),hands=lambda n:n.startswith(('hand','shirt')))
    tot=0; left={p['name'] for p in P}
    for g,f in groups.items():
        pr={}
        for p in P:
            if not f(p['name']): continue
            left.discard(p['name']); N=p['N'] if 'N' in p else vnorm(p['V'],p['T']); k=np.c_[p['T'].ravel(),np.round(p['uv'].reshape(-1,2)*65536)].astype(np.int64); _,a,b=np.unique(k,axis=0,return_index=True,return_inverse=True); v=k[a,0]; uv=p['uv'].reshape(-1,2)[a]*[1,-1]+[0,1]
            pr.setdefault((p['mat'],p['set']),[]).append((p['V'][v],N[v],b.reshape(-1,3),W[p['name']][v],uv))
        ps=[]
        for (m,s),L in pr.items():
            if (m,s) not in ms: ms[m,s]=mat(f'{m}',*RM[m],tex=T_[s],**(dict(doubleSided=True) if m in('satin','petticoat','shoe','navy','lining','bustwear','leather','cloth') else {}))
            o=np.cumsum([0]+[len(x[0]) for x in L]); ps.append(prim(*[np.vstack([x[i] for x in L]) for i in(0,1)],np.vstack([x[2]+a for x,a in zip(L,o)]),np.vstack([x[3] for x in L]),np.vstack([x[4] for x in L]),ms[m,s])); tot+=sum(len(x[2]) for x in L)
        node(g,ps)
    print('left out',left)
    # folds are too fine for the moves alone to show: the skin gets the light of each expression as well
    unit=lambda d: d['N']/1000 if abs(d['N']).max()>2 else d['N']; H=[c['face_picture'],c['face']]; o=len(H[0]['V']); hv=np.vstack([d['V'] for d in H]); ht=np.vstack([H[0]['T'],H[1]['T']+o]); _,ia,ib=np.unique(hv.round(3),axis=0,return_index=True,return_inverse=True); ib=np.ravel(ib); smooth=lambda v: vnorm(v[ia],ib[ht])[ib]; n0=smooth(hv); hn=np.vstack([unit(d) for d in H])
    for d in H: d['turns']=[np.zeros_like(d['V'],float) for _ in d['targets']] if FE else None
    for k in FE:
        a,b=(d['names'].index(k) for d in H); q=hn+smooth(hv+np.vstack([H[0]['targets'][a],H[1]['targets'][b]]))-n0; q=q/np.linalg.norm(q,axis=1,keepdims=True).clip(1e-9)-hn; H[0]['turns'][a],H[1]['turns'][b]=q[:o],q[o:]
    for n in ('face_picture','face','lining','eye','eye_corner','mouth','eye_shade','lashes','hair_picture'):
        if n=='lashes' and n not in c: continue      # look.lash "none"
        d=c[n]; b=json.loads(json.dumps(d['mat'])); pb=b['pbrMetallicRoughness']; b['name']=n
        if 'baseColorTexture' in pb:
            im=Image.fromarray(pic[n]) if n in pic else img(j['textures'][pb['baseColorTexture']['index']]['source']); pb['baseColorTexture']=dict(index=image(im if not small or n in('lashes','eye_shade') else im.quantize(256,method=Image.Quantize.FASTOCTREE),'PNG') if n in('hair_picture','eye_shade') or n=='lashes' else image(im.convert('RGB'),'JPEG',quality=94,subsampling=0))
        G['materials'].append(b); 
        if n=='hair_picture' and CFG.get('hairfade'):      # the thinning rim is drawn see-through, over the rest
            e=(d['col'][:,3][d['T']]<.99).any(1); N_=d['N']/1000 if abs(d['N']).max()>2 else d['N']; m_=len(G['materials'])-1; G['materials'].append(dict({k:v for k,v in b.items() if k!='alphaCutoff'},alphaMode='BLEND',name='hair_rim')); ps=[]
            for t,m,col in ((d['T'][~e],m_,None),(d['T'][e],m_+1,d['col'])): u=np.unique(t); q=np.zeros(len(d['V']),int); q[u]=np.arange(len(u)); ps.append(prim(d['V'][u],N_[u],q[t],headw(n,d['V'])[u],d['uv'][u],m,None if col is None else col[u],[x[u] for x in d['targets']]))
            node('hair',ps,d['names']); tot+=len(d['T']); continue
        node({'face_picture':'head','face':'head_bottom','lining':'mouth_lining','mouth':'teeth_tongue','eye':'eyes','eye_corner':'eye_corners','hair_picture':'hair'}.get(n,n),[prim(d['V'],d['N']/1000 if abs(d['N']).max()>2 else d['N'],d['T'],headw(n,d['V']),d['uv'],len(G['materials'])-1,d['col'],d['targets'],d.get('turns'))],d['names']); tot+=len(d['T'])
    # clips
    sole=[(p['V'][::3],W[p['name']][::3]) for p in P if p['name'].startswith(('sole','heel'))]
    def ground(q): return low-min(mo.deform(v,w,*q)[:,2].min() for v,w in sole)
    st=mo.stand(0); own=CFG.get('gesture','salute'); sal=mo.salute() if own=='salute' else None; e_=lambda x:(lambda k:k*k*(3-2*k))(np.clip(x,0,1))
    def wave_at(t): w=e_(t/.8)*(1-e_((t-3.1)/.9)); return mo.mix(mo.stand(t/4)[0],mo.wave((t-.7)/.8*e_((t-.5)/.4))[0],w),np.zeros(3)
    def reach_at(t): w=e_(t/1.2)*(1-e_((t-4.6)/1.3)); return mo.mix(mo.stand(t/6)[0],mo.reach((t-.6)/1.7)[0],w),np.zeros(3)
    def groan(name,t): return {'reach':{'A':.95*e_((t-.5)/.7)*(1-e_((t-3.9)/1.1))*(1-.18*np.sin(t*7)**2),'O':.0},'walk':{'A':.22+.1*np.sin(2*np.pi*t/mo.WALK)},'stand':{'A':.13+.05*np.sin(2*np.pi*t/4)}}.get(name,{}) if CFG.get('gait')=='shamble' else {}
    def sal_at(t): ease=lambda x:(lambda k:k*k*(3-2*k))(np.clip(x,0,1)); w=ease(t/.75)*(1-ease((t-2.7)/.8)); b=mo.stand(t/4)[0]; return mo.mix(b,sal[0],w),np.zeros(3)
    # the clip "look": left, right, up, down, a glance aside, with two blinks; degrees, + to the figure's left and up
    GK=np.array([[0,0,0],[.7,0,0],[.78,21,0],[1.6,21,0],[1.7,-21,0],[2.6,-21,0],[2.68,0,0],[3.1,0,0],[3.17,0,16],[4.,0,16],[4.09,0,-20],[4.9,0,-20],[4.98,0,0],[5.7,0,0],[5.76,14,-6],[6.5,14,-6],[6.56,0,0],[8,0,0]],float); GAZE=lambda t: [float(np.interp(t,GK[:,0],GK[:,i])) for i in (1,2)]
    def shut(t): return max(float(np.interp(t,[a,a+.10,a+.14,a+.30],[0,1,1,0])) for a in (2.72,5.1,6.9))
    def lidw(t): p=GAZE(t)[1]; b=shut(t); return [max(0,p)/20*(1-b),max(0,-p)/25*(1-b),min(2*b,2-2*b),max(0,2*b-1)]
    # the clip "feel": one expression after the other, with a blink in between
    FD=2.2; feelw=lambda t: [float(np.interp(t-.5-FD*i,[0,.28,1.55,1.85],[0,1,1,0])) for i in range(len(FE))]; between=lambda t: max(float(np.interp(t,[a,a+.10,a+.14,a+.30],[0,1,1,0])) for a in .5+FD*np.arange(1,len(FE)+1)-.33)
    for name,dur,f in (('stand',4.,lambda t:mo.stand(t/4)),('walk',mo.WALK,lambda t:mo.walk(t/mo.WALK)),(own,6. if own=='reach' else 4.,dict(salute=sal_at,reach=reach_at).get(own,wave_at)),('look',8.,lambda t:(dict(mo.stand(t/8)[0],**{e:mo.M(mo.Z,GAZE(t)[0])@mo.M(mo.X,-GAZE(t)[1]) for e in ('eye.L','eye.R')}),np.zeros(3))))+((('feel',.5+FD*len(FE)+.3,lambda t:mo.stand(t/8)),) if FE else ()):
        n=int(round(dur*30))+1; tm=np.linspace(0,dur,n); K=[(mo.split(k[0]),*k[1:]) for k in map(f,tm)]; h=np.zeros(n)
        if name=='walk':
            from scipy.ndimage import gaussian_filter1d as g1
            h=np.array([ground(k) for k in K]); h[:-1]=g1(h[:-1],1.,mode='wrap'); h[-1]=h[0]
        elif mo.STANCE[0]: h[:]=ground(K[0])
        ti=acc(tm.astype('f4'),mm=True); sa=[]; ch=[]
        for b in NAMES:
            R_=np.array([k[0].get(b,np.eye(3)) for k in K]); r=Ro.from_matrix(R_).as_quat(); 
            for i in range(1,n):
                if r[i]@r[i-1]<0: r[i]*=-1
            r=np.stack([r[:,0],r[:,2],-r[:,1],r[:,3]],1).astype('f4')
            if name!='stand' or True:
                if np.ptp(r,axis=0).max()<1e-6: 
                    sa.append(dict(input=acc(np.array([0,dur],'f4'),mm=True),output=acc(r[[0,-1]]),interpolation='LINEAR'))
                else: sa.append(dict(input=ti,output=acc(r),interpolation='LINEAR'))
                ch.append(dict(sampler=len(sa)-1,target=dict(node=ix[b],path='rotation')))
        if groan(name,0):      # the slack jaw of the undead
            for q in G['nodes']:
                nm=G['meshes'][q['mesh']].get('extras',{}).get('targetNames',[]) if 'mesh' in q else []
                if 'A' in nm: w=np.zeros((n,len(nm)),'f4'); w[:,nm.index('A')]=[groan(name,t)['A'] for t in tm]; sa.append(dict(input=ti,output=acc(w.ravel()),interpolation='LINEAR')); ch.append(dict(sampler=len(sa)-1,target=dict(node=G['nodes'].index(q),path='weights')))
        if name=='look':
            for q in G['nodes']:
                if 'mesh' not in q: continue
                nm=G['meshes'][q['mesh']].get('extras',{}).get('targetNames',[])
                if 'blink' in nm: k=[nm.index(x) for x in eyes['names']]; w=np.zeros((n,len(nm)),'f4'); w[:,k]=[lidw(t) for t in tm]; sa.append(dict(input=ti,output=acc(w.ravel()),interpolation='LINEAR')); ch.append(dict(sampler=len(sa)-1,target=dict(node=G['nodes'].index(q),path='weights')))
        if name=='feel':
            for q in G['nodes']:
                nm=G['meshes'][q['mesh']].get('extras',{}).get('targetNames',[]) if 'mesh' in q else []
                if not set(nm)&set(FE): continue
                w=np.zeros((n,len(nm)),'f4'); w[:,[nm.index(x) for x in FE if x in nm]]=[[v for x,v in zip(FE,feelw(t)) if x in nm] for t in tm]
                if 'blink' in nm: b=np.array([between(t) for t in tm]); w[:,nm.index('blink_half')]=np.minimum(2*b,2-2*b); w[:,nm.index('blink')]=(2*b-1).clip(0)
                sa.append(dict(input=ti,output=acc(w.ravel()),interpolation='LINEAR')); ch.append(dict(sampler=len(sa)-1,target=dict(node=G['nodes'].index(q),path='weights')))
        base=np.array(G['nodes'][0]['translation']); sa.append(dict(input=ti,output=acc((base+np.c_[0*h,h*.001,0*h]).astype('f4')),interpolation='LINEAR')); ch.append(dict(sampler=len(sa)-1,target=dict(node=0,path='translation'))); G['animations'].append(dict(name=name,samplers=sa,channels=ch)); print(name,n,'hip',h.min().round(),h.max().round())
    G['nodes'].append(dict(name=CFG['name'],children=top)); G['scenes'][0]['nodes']=[len(G['nodes'])-1]; G['buffers']=[dict(byteLength=len(B))]
    if small: G['extensionsUsed']=G['extensionsRequired']=['KHR_mesh_quantization']
    if eyes.get('own_lashes'): G['extensionsUsed']=G.get('extensionsUsed',[])+['KHR_materials_specular']
    s=json.dumps(G,separators=(',',':')).encode(); s+=b' '*(-len(s)%4); 
    while len(B)%4: B.append(0)
    open(out,'wb').write(struct.pack('<III',0x46546C67,2,28+len(s)+len(B))+struct.pack('<II',len(s),0x4E4F534A)+s+struct.pack('<II',len(B),0x004E4942)+B); print(out,'%.1f MB'%((len(s)+len(B))/1e6),'triangles',tot,'joints',len(NAMES))
if __name__=='__main__': go(CFG['name']+'_full.glb'); go(CFG['name']+'_web.glb',2048,86,True)
