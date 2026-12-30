"""parts of a figure in jacket and trousers (after suit.py, boot2.py, hand.py) -> parts.pkl; the collar is the bust's own, with its own picture"""
from cloth import *; import json
from scipy.ndimage import gaussian_filter1d as g1
from scipy.sparse.csgraph import connected_components as cc
L=np.load('l1b.npz'); P,T0,arm=L['P'].copy(),L['T'],L['arm']; M_=np.array([-1,1,1]); AX=nz(np.array(CFG['cuff']['axis'],float)); CP=np.array(CFG['cuff']['at'],float)
Em=np.vstack([T0[:,[0,1]],T0[:,[1,2]],T0[:,[2,0]]]); Ad=coo_matrix((np.ones(len(Em)*2),(np.r_[Em[:,0],Em[:,1]],np.r_[Em[:,1],Em[:,0]])),(len(P),)*2).tocsr(); Ad.data[:]=1; Ad=diags(1/np.asarray(Ad.sum(1)).ravel())@Ad
# ---- collar and scarf: what is not leather in the bust's clothes
c,j,img=bust(); w=c['clothes_picture']; im=img(j['textures'][w['mat']['pbrMetallicRoughness']['baseColorTexture']['index']]['source']).convert('RGB'); im=np.asarray(im,float)/255; lb=rgb2lab(im); gr=(np.hypot(lb[...,1],lb[...,2])<9)&(lb[...,1]>-2.2)&(lb[...,0]>CFG['wear'].get('grey',200)); from scipy.ndimage import binary_dilation; gr=binary_dilation(binary_opening(gr,iterations=2),iterations=3); _,ix=edt(gr,return_indices=True); fl=im[ix[0],ix[1]]; im=np.where(gr[...,None],np.stack([gf(fl[...,i],1.5) for i in range(3)],-1),im); Image.fromarray((im*255).astype('u1')).save('tex_bust.png');      # bare background between scarf and fleece takes the colour beside it
h_,w_=im.shape[:2]
key=np.round(w['V'],3); _,i0,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=np.ravel(inv); V=key[i0]; T=inv[w['T']]; ok=(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,2]!=T[:,0]); TT=T[ok]; uvT=w['uv'][w['T'][ok]]
E=np.vstack([TT[:,[0,1]],TT[:,[1,2]],TT[:,[2,0]]]); A=coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(len(V),)*2).tocsr(); A.data[:]=1; A=diags(1/np.asarray(A.sum(1)).ravel().clip(1))@A
# its edge, read off the picture of the bust: height over the width in front and behind, and how far it reaches out on the shoulders (millimetres above or inside it)
C=CFG['wear']
def edge(V):
    if 'ring' in C: a,z=np.array(C['ring'],float).T[:2]; return V[:,2]-np.interp(np.degrees(np.arctan2(abs(V[:,0]),C['middle']-V[:,1])),a,z)      # a line round the neck: angle (0 in front, 180 behind), height
    ln=lambda q: np.interp(abs(V[:,0]),*np.array(q,float).T); fr=ss(5,-25,V[:,1]); bk=ss(40,75,V[:,1]); return np.minimum(V[:,2]-(ln(C['front'])*fr+ln(C['back'])*bk+C['side']*(1-fr-bk)),C['half']-abs(V[:,0]))
f=edge(V); WN=vnorm(V,TT)
# cut with the picture coordinates of every corner carried along
def cutuv(V,T,uv,f):
    Q=[];U=[]; p=f[T]>0
    for t,u,q in zip(T,uv,p):
        n=q.sum()
        if n==0: continue
        if n==3: Q.append(V[t]); U.append(u); continue
        i=int(np.argmax(q)) if n==1 else int(np.argmin(q)); r=[i,(i+1)%3,(i+2)%3]; a,b,d=V[t[r]]; ua,ub,ud=u[r]; fa,fb,fd=f[t[r]]; s1,s2=fa/(fa-fb),fa/(fa-fd); x,y=a+(b-a)*s1,a+(d-a)*s2; ux,uy=ua+(ub-ua)*s1,ua+(ud-ua)*s2
        if n==1: Q.append(np.array([a,x,y])); U.append(np.array([ua,ux,uy]))
        else: Q+=[np.array([x,b,d]),np.array([x,d,y])]; U+=[np.array([ux,ub,ud]),np.array([ux,ud,uy])]
    Q=np.array(Q).reshape(-1,3); v,b=np.unique(np.round(Q,3),axis=0,return_inverse=True); t=np.ravel(b).reshape(-1,3); U=np.array(U); ok=(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,2]!=t[:,0]); return v,t[ok],U[ok]
CV,CT,CU=cutuv(V,TT,uvT,f); g=coo_matrix((np.ones(len(CT)*2),(np.r_[CT[:,0],CT[:,1]],np.r_[CT[:,1],CT[:,2]])),(len(CV),)*2); _,l=cc(g,directed=False); q=np.bincount(l[CT[:,0]]).argmax(); q=l[CT[:,0]]==q; CT,CU=CT[q],CU[q]
# its edge is turned under, in the colour of the edge
el=[l_ for l_ in loops(CT) if len(l_)>60]; print('collar',len(CT),[(len(l_),CV[l_].mean(0).round()) for l_ in el]); cn=vnorm(CV,CT); eu={}
for t,u in zip(CT,CU):
    for i in range(3): eu[t[i],t[(i+1)%3]]=(u[i],u[(i+1)%3])
for l_ in el:
    if CV[l_][:,2].mean()>C['neck']: continue      # the edge at the neck stays
    l_=l_ if (l_[0],l_[1]) in eu else l_[::-1]; m=len(l_); n0=len(CV); inn=-cn[l_]*C.get('thick',7.); CV=np.vstack([CV,CV[l_]+inn*.55,CV[l_]+inn]); i=np.arange(m); jn=(i+1)%m; prev=l_
    for r in (0,1):
        cur=n0+r*m+i; CT=np.vstack([CT,np.stack([prev[jn],prev[i],cur[i]],1),np.stack([prev[jn],cur[i],cur[jn]],1)]); e_=np.array([eu.get((l_[a],l_[b]),((0,0),(0,0))) for a,b in zip(i,jn)]); CU=np.concatenate([CU,np.stack([e_[:,1],e_[:,0],e_[:,0]],1),np.stack([e_[:,1],e_[:,0],e_[:,1]],1)]); prev=cur
put('collar','bustwear',CV,CT,'neck',uv=np.stack([CU[...,0],1-CU[...,1]],-1),set='bust')
# ---- the leather under it: it follows the bust's leather near the collar, and lies below the collar
on=np.arange(len(V))
if 'ring' in C: q=V[:,:2]-[0,C['middle']]; on=np.flatnonzero((WN[:,:2]*q).sum(1)>-.2*np.hypot(*q.T))      # not the inside of a standing collar, which is nearer to the neck
tr=cKDTree(V[on])
for _ in range(4 if 'ring' in C else 1):      # the neck of the body may be far inside a wide collar: smoothing keeps back part of the way, so it goes again from where it got to
    pn=vnorm(P,T0); near=np.flatnonzero((P[:,2]>CFG['hem']-30)&(abs(P[:,0])<C['half']+45)); d,q=tr.query(P[near],32); q=on[q]; ok=np.einsum('ijk,ik->ij',WN[q],pn[near])>.3; d=np.where(ok,d,1e3); b=q[np.arange(len(near)),d.argmin(1)]; g_=d.min(1)<45; near,b=near[g_],b[g_]
    under=ss(-3,9,f[b])*C.get('under',7.)/7; low=ss(CFG['hem']+4,CFG['hem']+14,V[b][:,2]); side=ss(-48,-14,f[b]); D=np.zeros_like(P); al=((V[b]-P[near])*WN[b]).sum(1); D[near]=WN[b]*((al-1.-7.*under)*low*side)[:,None]
    for _ in range(10): D=.4*D+.6*(Ad@D)
    P=P+D
if 'ring' in C:      # just under the edge of the collar the cloth lies against it: behind, the crook between neck and back would leave a slit there
    cyl=lambda V: (lambda x,y: (np.hypot(x,y),np.stack([np.arctan2(x,-y)*55,V[:,2]],1)))(V[:,0],V[:,1]-C['middle']); r_,a_=cyl(V[on]); k_=(abs(f[on])<45)&(r_<140); k=np.flatnonzero((edge(P)>-24)&(edge(P)<40)&(np.hypot(P[:,0],P[:,1]-C['middle'])<135)); r0,a0=cyl(P[k]); d,q=cKDTree(a_[k_]).query(a0,60); R=np.where(d<np.maximum(4.,d[:,:1]+1),r_[k_][q],0); w_=np.where(R>R.max(1)[:,None]-9,np.exp(-(d/1.8)**2),0)+1e-9*(R>=R.max(1)[:,None]); aim=(R*w_).sum(1)/w_.sum(1)-1.-C.get('under',7.)*ss(-3,9,edge(P[k]))
    w_=np.zeros(len(P)); w_[k]=ss(-24,-10,edge(P[k]))*(d[:,0]<6)*ss(95,125,np.degrees(abs(a0[:,0]/55))); R_=np.zeros(len(P)); R_[k]=(aim/r0.clip(5)-1)*w_[k]; P=P+np.c_[P[:,0]*R_,(P[:,1]-C['middle'])*R_,0*R_]
# ---- worn-out edges: "tatter" in char.json is how deep the jacket's and the trousers' edges are frayed (mm)
TA=CFG.get('tatter',[0,0]); rg=np.random.default_rng(5); WV=[(p,rg.uniform(0,6.3,2),w) for p,w in ((7.3,.25),(11.9,.35),(19.,.4),(43.,.45))]
def frayed(P,centre,amp):
    if not amp: return 0.
    q=P[:,:2]-centre; s=np.arctan2(q[:,0],-q[:,1])*np.median(np.linalg.norm(q,axis=1)); v=sum(w*(2/np.pi*np.arcsin(np.sin(2*np.pi*s/p+f[0]+1.1*np.sin(s/61+f[1])))) for p,f,w in WV); return amp*v
# ---- jacket
zh=lambda V: np.interp(V[:,1],*np.array(CFG['waist'],float).T); cut=lambda P: np.where(arm,np.where(P[:,0]>0,-(P-CP)@AX,-(P*M_-CP)@AX),1e3)
Pj=P.copy(); q=np.flatnonzero(~arm&(P[:,2]>zh(P)-26)&(P[:,2]<zh(P)+CFG.get('band',30))); wb=ss(-26,-6,P[:,2]-zh(P))*ss(CFG.get('band',30),CFG.get('band',30)*.5,P[:,2]-zh(P))*~arm      # the waistband hangs straight down; the drawn step to the trousers is none of its own
for _ in range(4):
    a_=np.arctan2(Pj[:,0],-(Pj[:,1]-10)); r_=np.hypot(Pj[:,0],Pj[:,1]-10); up_=np.flatnonzero(~arm&(abs(P[:,2]-zh(P)-CFG.get('band',30)*.8)<7)); o_=np.argsort(a_[up_]); th_=np.linspace(-np.pi,np.pi,91); R_=np.array([np.median(r_[up_][abs((a_[up_]-t+np.pi)%(2*np.pi)-np.pi)<.09]) for t in th_]); r2=np.interp(a_,th_,g1(R_,1.5,mode='wrap')); k_=wb*.8; f_=1+(r2/r_.clip(1)-1)*k_; Pj[:,0]*=f_; Pj[:,1]=10+(Pj[:,1]-10)*f_
top_=CFG['suit']['top']-8; V1,T1=clip(Pj,T0,np.minimum(cut(P),np.where(arm,1e3,np.minimum(P[:,2]-zh(P)-frayed(P,[0,10],TA[0]),np.minimum(top_-P[:,2],C.get('tuck',1e3)-edge(P)))))); V1,T1=biggest(V1,T1); ls=loops(T1); print('jacket',len(V1),[(len(l_),V1[l_].mean(0).round()) for l_ in ls[:5]]); SL={}
for l_ in ls[:5]:
    q=V1[l_].mean(0); r=V1[l_]-q
    if q[2]>1300: continue
    if abs(q[0])>250: a=AX if q[0]>0 else AX*M_; SL['L' if q[0]>0 else 'R']=V1[l_]
    else: a=-Z; WA=V1[l_]
    r=nz(r-(r@a)[:,None]*a); V1,T1=hem(V1,T1,l_,[a*1.3-r*.8,a*1.4-r*3.,a*.2-r*4.4,-a*14-r*(4.4 if abs(q[0])>250 else 4.),-a*30-r*(3.5 if abs(q[0])>250 else 3.)])
put('coat','leather',V1,T1,'body')
# ---- trousers
leg=~arm; z=P[:,2]; n_=vnorm(P,T0); dz=z-zh(P); P2=P-n_*(6.5*ss(-6,14,dz))[:,None]; hm=CFG['suit']['hem']; hm=np.interp(P[:,1],*np.array(CFG['suit'].get('hemline',[[0,hm],[1,hm]]),float).T)      # hemline: lower behind than in front
lc=np.abs(P[leg&(abs(P[:,2]-CFG['suit']['hem']-10)<8)]).mean(0); hm=hm+frayed(P,np.where(P[:,:1]>0,1,-1)*[[lc[0],0]]+[[0,P[leg&(abs(P[:,2]-CFG['suit']['hem']-10)<8)][:,1].mean()]],TA[1]); V2,T2=clip(P2,T0,np.where(leg,np.minimum(zh(P)+34-z,z-hm),-1)); V2,T2=biggest(V2,T2); ls=loops(T2); print('trousers',[(len(l_),V2[l_].mean(0).round()) for l_ in ls[:5]])
for l_ in ls[:4]:
    q=V2[l_].mean(0)
    if q[2]>400: continue
    r=nz((V2[l_]-q)*[1,1,0]); V2,T2=hem(V2,T2,l_,[-Z*1.2-r*1.2,-Z*1.2-r*3.4,-r*6,Z*10-r*11])
put('trousers','cloth',V2,T2,'body')
# ---- boots
B=np.load('boot.npz'); nb=int(B['n']); so=np.load('soles.npz')
for s,nm in ((1,'L'),(-1,'R')):
    V=B['P'][:nb] if s>0 else B['P'][nb:]; T=B['T'][:len(B['T'])//2] if s>0 else B['T'][len(B['T'])//2:]-nb; V,T=clip(V,T,CFG['boot']['height']-3-V[:,2]); put('boot.'+nm,'boot',*biggest(V,T),'boot')
    for n in ('sole','heel'): put(f'{n}.{nm}','sole',so[n+'V']*(s,1,1),so[n+'T'] if s>0 else so[n+'T'][:,::-1],'boot')
# ---- hands: the wrist in the middle of the cuff
h=np.load('hand.npz'); V,T=h['V'],h['T']; w=V[abs((V-CP)@AX)<4].mean(0); q=(SL['L'].min(0)+SL['L'].max(0))/2; sh=q-w; sh-=AX*(sh@AX); sR=(SL['R'].min(0)+SL['R'].max(0))/2*M_-q; sR-=AX*(sR@AX); print('wrist to sleeve',sh.round(1),'right against left',sR.round(1)); V=V+sh; np.save('handshift.npy',sh); np.save('rightshift.npy',sR*M_); V,T=clip(V,T,(V-CP)@AX+34); V,T=biggest(V,T)
for s,nm in ((1,'L'),(-1,'R')): put('hand.'+nm,'skin',V*(s,1,1)+(0 if s>0 else sR*M_),T if s>0 else T[:,::-1],'hand')
pickle.dump(PARTS,open('parts.pkl','wb')); print(len(PARTS),sum(len(p['T']) for p in PARTS))
if __name__=='__main__':
    col=dict(bustwear=(.85,.78,.6),leather=(.45,.33,.27),cloth=(.68,.6,.48),boot=(.35,.27,.23),sole=(.2,.18,.17),skin=(.8,.62,.52)); ms=[(p['V'],p['T'],col[p['mat']]) for p in PARTS]+[(c[k]['V'],c[k]['T'],(.8,.62,.52) if k!='hair_picture' else (.2,.15,.12)) for k in ('face_picture','hair_picture','eye')]
    save(np.hstack([view(ms,s,1.,(-560,560,-10,1830))[0] for s in VS]),'parts.png'); save(np.hstack([view(ms,s,.4,(-300,300,1330,1700))[0] for s in ('front','left','back')]),'neck.png')
