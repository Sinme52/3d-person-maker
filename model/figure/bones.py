"""the skeleton, and how the bare body and the hands follow it; shared by rig.py and rig_suit.py"""
import bpy, pickle, numpy as np, time
from deform import *; from scipy.spatial import cKDTree
ss=lambda a,b,x: (lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); nz=lambda a: a/np.linalg.norm(a,axis=-1,keepdims=True).clip(1e-9)
F=pickle.load(open('fingers.pkl','rb')); hf=np.load('handframe.npz'); rs=np.load('rightshift.npy'); t0=time.time()
J={}; PAR={}
def j(n,p,q): J[n]=np.array(p,float); PAR[n]=q
AT=dict(hips=(0,30,985),spine=(0,26,1105),chest=(0,24,1235),neck=(0,38,1440),head=(0,22,1528),eye=(32,-34,1578),shoulder=(28,22,1408),upperarm=(168,28,1385),forearm=(266,38,1118),hand=(374,-6,900),thumb=(384,-24,880),thigh=(92,30,955),shin=(112,30,492),foot=(125,52,112),toe=(140,-75,38)); AT.update(CFG.get('joints',{})); H=CFG.get('hand',1.); SK=CFG.get('skirt',True)      # skirt: joints for a coat skirt
j('hips',AT['hips'],None); j('spine',AT['spine'],'hips'); j('chest',AT['chest'],'spine'); j('neck',AT['neck'],'chest'); j('head',AT['head'],'neck'); j('eye.L',AT['eye'],'head'); j('eye.R',np.array(AT['eye'])*[-1,1,1],'head')
if os.path.exists('eyes.pkl'):      # in the middle of the balls of eyes.py
    q_=pickle.load(open('eyes.pkl','rb'))['centre']; J['eye.L'],J['eye.R']=q_.copy(),q_*[-1,1,1]
FN=['thumb','index','middle','ring','little']; LEN=dict(thumb=(30,62),index=(25,49,93),middle=(27,54,102),ring=(26,51,94),little=(21,40,75)); LEN={n:tuple(a*H for a in l) for n,l in LEN.items()}; FJ={}
for n,(tip,c,web) in zip(FN,F['F']):
    d=(np.arange(len(c))*3+4.)*H; at=lambda t: np.array([np.interp(t,d,c[:,i]) for i in range(3)]); L=LEN[n]
    if n=='thumb': ip,mcp=at(L[0]),at(56*H); w=np.array(AT['thumb'],float); cmc=mcp+nz(w-mcp)*44*H; FJ[n]=[cmc,mcp,ip]
    else: dip,pip=at(L[0]),at(L[1]); u=nz(at(web-14*H)-at(L[0])); FJ[n]=[pip+u*(L[2]-L[1]),pip,dip]
HAND=dict(hand=np.array(AT['hand'],float)); print({k:np.round(v).tolist() for k,v in FJ.items()})
for s,S in ((1,'L'),(-1,'R')):
    m=np.array([s,1,1.]); g=rs if s<0 else 0; a_=lambda n: np.array(AT[n],float)*m
    j('shoulder.'+S,a_('shoulder'),'chest'); j('upperarm.'+S,a_('upperarm'),'shoulder.'+S); j('forearm.'+S,a_('forearm'),'upperarm.'+S); j('hand.'+S,HAND['hand']*m+g,'forearm.'+S)
    for n in FN:
        p='hand.'+S
        for k,q in enumerate(FJ[n]): j(f'{n}{k+1}.{S}',q*m+g,p); p=f'{n}{k+1}.{S}'
    j('thigh.'+S,a_('thigh'),'hips'); j('shin.'+S,a_('shin'),'thigh.'+S); j('foot.'+S,a_('foot'),'shin.'+S); j('toe.'+S,a_('toe'),'foot.'+S)
    for n,x,y in ((('front',75,-95),('side',150,30),('back',75,135)) if SK else ()): j(f'skirt_{n}.{S}',(x*s,y,1050),'hips')
NAMES=list(J); IX={n:i for i,n in enumerate(NAMES)}
# body with the hand where it is now
B,F_=dummy(); T=tri(F_)
# automatic weights on a thinned body (no fingers, no skirt)
bpy.ops.wm.read_factory_settings(use_empty=True); me=bpy.data.meshes.new('b'); me.from_pydata((B*.001).tolist(),[],T.tolist()); o=bpy.data.objects.new('b',me); bpy.context.scene.collection.objects.link(o); m=o.modifiers.new('d','DECIMATE'); m.ratio=.06; me2=bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear(); o.data=me2
ar=bpy.data.armatures.new('a'); A=bpy.data.objects.new('a',ar); bpy.context.scene.collection.objects.link(A); bpy.context.view_layer.objects.active=A; bpy.ops.object.mode_set(mode='EDIT')
TAIL=dict(hips='spine',spine='chest',chest='neck',neck='head'); 
for S in 'LR': TAIL.update({f'shoulder.{S}':f'upperarm.{S}',f'upperarm.{S}':f'forearm.{S}',f'forearm.{S}':f'hand.{S}',f'thigh.{S}':f'shin.{S}',f'shin.{S}':f'foot.{S}',f'foot.{S}':f'toe.{S}'})
use=[n for n in NAMES if not n.startswith(('eye','skirt')+tuple(FN))]
for n in use:
    e=ar.edit_bones.new(n); e.head=J[n]*.001; tail=J[TAIL[n]] if n in TAIL else J[n]+(np.array([0,0,170]) if n=='head' else np.array([0,-70,-10]) if n.startswith('toe') else np.array([60*(1 if n[-1]=='L' else -1),-45,-130])); e.tail=tail*.001
bpy.ops.object.mode_set(mode='OBJECT'); o.select_set(True); A.select_set(True); bpy.ops.object.parent_set(type='ARMATURE_AUTO')
v=np.empty(len(o.data.vertices)*3); o.data.vertices.foreach_get('co',v); v=v.reshape(-1,3)*1000; W=np.zeros((len(v),len(NAMES))); gi={g.index:IX[g.name] for g in o.vertex_groups if g.name in IX}
for i,x in enumerate(o.data.vertices):
    for g in x.groups:
        if g.group in gi: W[i,gi[g.group]]=g.weight
su=W.sum(1); print('heat',len(v),'unweighted',(su<.01).sum(),'%.0fs'%(time.time()-t0)); ok=su>.01; v,W=v[ok],W[ok]/su[ok][:,None]; tr=cKDTree(v)
def fromBody(P,k=10):
    d,i=tr.query(P,k); same=(np.sign(v[i][...,0])==np.sign(P[:,None,0]))|(abs(P[:,None,0])<12); w=np.where(same,1/(d+4)**2,1e-9); return norm((W[i]*w[...,None]).sum(1))
one=lambda n,m: np.eye(len(NAMES))[[IX[n]]].repeat(m,0)
norm=lambda w: w/w.sum(1,keepdims=True).clip(1e-9)
def smooth(w,T,n):
    e=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); a=coo_matrix((np.ones(len(e)*2),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(len(w),)*2).tocsr(); a.data[:]=1; a=diags(1/np.asarray(a.sum(1)).ravel().clip(1))@a
    for _ in range(n): w=.4*w+.6*(a@w)
    return w
def underarm(V,T,w,a,R_=160.):
    """under the arm sleeve and side are one curve of cloth: within R_ mm of the crotch (along the cloth) the weights run evenly from the arm to the body, so a raised arm draws the side up gently and leaves no fold hanging below it. a: 1 on the sleeve, 0 on the body"""
    from scipy.sparse.csgraph import dijkstra; from scipy.sparse.linalg import spsolve
    n=len(V); e=np.unique(np.sort(np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1),axis=0); l=np.linalg.norm(V[e[:,0]]-V[e[:,1]],axis=1).clip(.3); sym=lambda q: coo_matrix((np.r_[q,q],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(n,n)).tocsr(); A=sym(1/l); D=sym(l); g=np.asarray(A.sum(1)).ravel().clip(1e-9); L=diags(g)-A; B=(L@diags(1/g)@L).tocsr(); w=w.copy()
    for s in (1,-1):
        b=np.unique(e[((a[e[:,0]]>.5)!=(a[e[:,1]]>.5))&(s*V[e[:,0],0]>0)])
        if not len(b): continue
        d=dijkstra(D,indices=b[V[b,2]<V[b,2].min()+30],min_only=True); f=np.flatnonzero(d<R_); r=np.flatnonzero(~(d<R_)); w[f]=norm(np.asarray(spsolve(B[f][:,f].tocsc(),-(B[f][:,r]@w[r]))).clip(0)); print('underarm %.0f'%V[b,2].min(),len(f))
    return w
def move(w,src,dst,f=1.):
    for a in src: x=w[:,IX[a]]*f; w[:,IX[dst]]+=x; w[:,IX[a]]-=x
    return w
def handweights(q,S,s):
    V=q['V'] if s>0 else (q['V']-rs)*[-1,1,1]; hv=np.load('hand.npz')['V']+np.load('handshift.npy'); i=cKDTree(hv).query(V)[1]; e=F['E'][:,i]
    L=np.array([102*H if n=='middle' else LEN[n][-1] if n!='thumb' else 60*H for n in FN]); rel=e/L[:,None]; own=rel.argmin(0); w=np.zeros((len(V),len(NAMES)))
    for a,n in enumerate(FN):
        k=own==a; x=e[a,k]; d1,d2=(LEN[n][0],LEN[n][1]) if n!='thumb' else (30*H,56*H); web=F['F'][a][2]; r1=ss(d1-6,d1+6,x); r2=ss(d2-7,d2+7,x); r3=ss(web-24,web+16,x) if n!='thumb' else ss(70,112,x)
        w[k,IX[f'{n}3.{S}']]=1-r1; w[k,IX[f'{n}2.{S}']]=r1*(1-r2); w[k,IX[f'{n}1.{S}']]=r1*r2*(1-r3); w[k,IX['hand.'+S]]=r1*r2*r3
    w=smooth(w,q['T'],3); up=(V-HAND['hand'])@(lambda a: a/np.linalg.norm(a))(np.array(CFG.get('cuff',{}).get('axis',[.354,-.164,-.936]))); k=1-ss(-22,14,up); return norm(w*(1-k)[:,None]+one('forearm.'+S,len(k))*k[:,None])
def sleevehead(V,T,keep=1.5):
    """the seam of a stiff shoulder, as drawn, stands over the sleeve like a ledge, and folds are drawn into the upper arm: with the arm up they become dents. Shoulder and upper arm are evened out, folds shallower than `keep` mm stay"""
    e=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); A=coo_matrix((np.ones(len(e)*2),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(len(V),)*2).tocsr(); A.data[:]=1; A=diags(1/np.asarray(A.sum(1)).ravel().clip(1))@A; g=np.zeros(len(V)); V0=V; V=V.copy()
    def wide(P):
        for _ in range(60): P=.4*P+.6*(A@P)
        return P
    for S,s in (('L',1),('R',-1)):
        a,b=J['upperarm.'+S],J['forearm.'+S]; d=b-a; t=(V-a)@d/(d@d); q=np.linalg.norm(V-a-t.clip(0,1)[:,None]*d,axis=1); out=s*(V[:,0]-a[0]); g=np.maximum(g,ss(190,120,np.linalg.norm(V-a-[s*30,0,30],axis=1))*ss(-60,-10,out)); g=np.maximum(g,.6*ss(1.05,.85,t)*ss(-.05,.15,t)*ss(130,100,q)*ss(-60,-10,out-t*d[0]*s))
    for _ in range(3): P=wide(V); V=V+(2*P-wide(P)-V)*g[:,None]
    m=V-V0; l=np.linalg.norm(m,axis=1); u=ss(.5*keep,2*keep,l)
    for _ in range(4): u=.5*u+.5*(A@u)
    print('shoulder and upper arm evened out by up to %.0f mm'%l.max()); return V0+m*u[:,None]
# ---- a turn of the forearm or the upper arm about its own length is spread over joints along it, or the cloth is wrung at the elbow
TWIST=dict(upperarm=(1,'forearm'),forearm=(2,'hand'))
def four(w,N,PAR_):
    """leaves the four strongest joints of each point; what the others had goes to the nearest of these in the skeleton, not to all of them"""
    up=[]
    for m in N:
        c=[]; 
        while m is not None: c.append(m); m=PAR_[m]
        up.append(c)
    far=np.array([[len(set(a)^set(b)) for b in up] for a in up]); w=w.copy(); k=np.flatnonzero((w>1e-4).sum(1)>4)
    for r in k:
        o=np.argsort(-w[r]); keep=o[:4]
        for j in o[4:]:
            if w[r,j]>0: w[r,keep[far[j,keep].argmin()]]+=w[r,j]; w[r,j]=0
    return w
def save_rig(O,by):
    """adds the twist joints, shares the weights among them by the place along the arm -> rig.pkl"""
    J2,P2,N2=dict(J),dict(PAR),list(NAMES)
    for S in 'LR':
        for b,(n,c) in TWIST.items():
            p=f'{b}.{S}'
            for i in range(n): m=f'{b}_twist{i+1}.{S}'; J2[m]=J[f'{b}.{S}']+(J[f'{c}.{S}']-J[f'{b}.{S}'])*(i+1)/(n+1); P2[m]=p; N2.append(m); p=m
            P2[f'{c}.{S}']=p
    for q,w in list(O.items()):
        V=by[q]['V']; w=np.hstack([w,np.zeros((len(w),len(N2)-len(NAMES)))])
        for S in 'LR':
            for b,(n,c) in TWIST.items():
                a=J[f'{b}.{S}']; d=J[f'{c}.{S}']-a; t=((V-a)@d/(d@d)).clip(0,1); q_=np.linalg.norm(V-a-t[:,None]*d,axis=1); t=np.minimum(t,1-.5*ss(80,125,q_) if b=='upperarm' else 1.)*n;      # the side of the body, far from the arm, turns with the armpit and no further
                i0=IX[f'{b}.{S}']; x=w[:,i0].copy(); w[:,i0]=0
                for i,k in enumerate([i0]+[N2.index(f'{b}_twist{i+1}.{S}') for i in range(n)]): w[:,k]+=x*np.clip(1-abs(t-i),0,1)
        O[q]=w
    for q,w in O.items():      # a glTF point follows four joints at most: on the side of the body the shoulder joins chest and arm, the hips join the spine
        V=by[q]['V']; i=lambda m: N2.index(m)
        for S in 'LR':
            z=J['upperarm.'+S][2]; u,t,h=i('upperarm.'+S),i('upperarm_twist1.'+S),i('shoulder.'+S); x=w[:,h]*ss(z-30,z-120,V[:,2]); g=w[:,u]+w[:,t]; f=np.minimum(g/w[:,i('chest')].clip(1e-6),1)*.5; w[:,h]-=x; w[:,i('chest')]+=x*(1-f); w[:,u]+=x*f*w[:,u]/g.clip(1e-6); w[:,t]+=x*f*w[:,t]/g.clip(1e-6); w[:,i('chest')]+=x*f*(g<1e-6); x=w[:,i('hips')]*ss(.0,.06,g); w[:,i('hips')]-=x; w[:,i('spine')]+=x
        O[q]=w
    order=[]
    def put(m):
        if m not in order: P2[m] is None or put(P2[m]); order.append(m)
    for m in N2: put(m)
    at=[N2.index(m) for m in order]; O={q:w[:,at] for q,w in O.items()}; N2=order; J2={m:J2[m] for m in order}      # parents first
    for q,w in O.items(): O[q]=four(w,N2,P2)
    pickle.dump(dict(J=J2,PAR=P2,NAMES=N2,W=O,twist=TWIST),open('rig.pkl','wb')); print('%.0fs'%(time.time()-t0),len(N2),'joints')
