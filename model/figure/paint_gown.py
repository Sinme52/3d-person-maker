"""the drawings on skin, dress and shoes: python paint_gown.py [texture size]
the light that is painted into the pictures is taken out (fitted on the directions of the model's surface), skin is one function of the place on the body for all of its pictures, matched to the face at the neck and to the arm at the wrist"""
import sys, bake; from paint import *; from skimage.color import lab2rgb
q_=CFG['cuff']; AX=np.array(q_['axis'],float); AX/=np.linalg.norm(AX); AT_=np.array(q_['at'],float); n_=int(sys.argv[1]) if len(sys.argv)>1 else 4096; bake.SZ.update(skin=n_,cloth=n_,hand=n_); t0=time.time(); say=lambda *a: print('%.0fs'%(time.time()-t0),*a,flush=True)
SK=lambda n: n.startswith(('skin','hand'))
P=pickle.load(open('parts1.pkl','rb'))
for p in P: p['Ns']=p['N'] if 'N' in p else smoothn(p['V'],p['T'],3)
def basis(n): x,y=n[...,0],n[...,1]; return np.stack([np.ones_like(x),x,y,x*x,y*y,x*y,x**3,y**3,x*x*y,x*y*y],-1)
def delight(im,c,parts,ok,strength,what):
    """im as Lab; the share of light and shade that the direction of the surface explains is removed"""
    V=np.vstack([p['V'] for p in parts]); N=np.vstack([p['Ns'] for p in parts]); o=np.cumsum([0]+[len(p['V']) for p in parts]); T=np.vstack([p['T']+a for p,a in zip(parts,o)]); h,w=im.shape[:2]; I,B=raster(c.at(V),T,w,h,V@c.d); on=I>=0; n=np.zeros((h,w,3)); n[on]=(N[T[I[on]]]*B[on][...,None]).sum(1); z=np.where(on,((V@c.d)[T[I]]*B).sum(-1),-1e9); hid=z<np.kron(c.D0,np.ones((c.q,)*2))[:h,:w]-3; m=on&~hid&ok&(edt(on&~hid)>3); q=np.stack([n@c.r,n@c.u],-1); A=basis(q[m]); W=np.ones(len(A)); y=im[m]
    for _ in range(4):
        M=np.linalg.lstsq(A*W[:,None],y*W[:,None],rcond=None)[0]; r=y[:,0]-A@M[:,0]; s=np.median(abs(r))*1.5+.3; W=1/np.sqrt(1+(r/(2*s))**2)
    F=basis(q)@M; mid=np.median(A@M,0); F=F.clip(*np.percentile(A@M,[1.5,98.5],0)); out=im.copy(); k=on; out[k]-=(F[k]-mid)*np.array(strength); print('   light in',c.name,what,'L %.1f..%.1f'%tuple(np.percentile(A@M[:,0],[3,97])),'left over sd %.1f'%out[m][:,0].std()); return out
im=np.asarray(Image.open('img/design.jpg').convert('RGB'),'f4')/255; D=dict(front=im[:,:1280],left=im[:,1280:2560],back=im[:,2560:]); side=np.asarray(Image.open('img/side.jpg').convert('RGB').resize((600,1080),Image.LANCZOS),'f4')/255; f=D['left'].copy(); f[300:1380,340:940]=side; D['bare']=f
def is_skin(l): return (l[...,1]>5)&(l[...,2]>9)&(l[...,0]>38)
def is_green(l): return (l[...,1]<-3)&(l[...,0]<62)|(l[...,1]<2)&(l[...,0]<14)
def soft(m,k=2): m=~binary_opening(~m,iterations=3); return binary_opening(m,iterations=1)&~binary_dilation(~m,iterations=k)
noarm=[]
for p in P:
    if p['name'].startswith('hand'): continue
    q=dict(p)
    if p['name']=='skin': q['T']=p['T'][~is_arm(p['V'])[p['T']].any(1)]
    noarm.append(q)
cams=[]
for name,img in list(D.items())+[('right',D['left'][:,::-1]),('bare_r',D['bare'][:,::-1])]:
    s='left' if name=='bare' else 'right' if name=='bare_r' else name; ps=noarm if name.startswith('bare') else P; l=rgb2lab(img); m=~((l[...,0]>76)&(np.hypot(l[...,1],l[...,2])<6)); c=Cam(np.ascontiguousarray(img),R4[s],Z,DD[s],(-C0[s],ZT+DZ),PX,lambda n:True,1.,m,ps,name); c.ok=dict(skin=soft(is_skin(l)),cloth=soft(is_green(l),1)); c.pic={}
    c.pic['skin']=delight(l,c,[p for p in ps if SK(p['name'])],c.ok['skin'],(.92,.85,.85),'skin'); c.pic['cloth']=delight(l,c,[p for p in ps if p['name']=='dress'],c.ok['cloth'],(.6,.6,.6),'dress'); c.lab=l; cams.append(c)
say('pictures')
hand=[p for p in P if p['name']=='hand.L']; hc=hand_cams(hand)
for c in hc: l=rgb2lab(c.img); c.ok=dict(skin=soft((l[...,1]>4)&(l[...,2]>4))); c.pic=dict(skin=delight(l,c,hand,c.ok['skin'],(.9,.5,.5),'hand'))
say('hand pictures')
def G(g,p): i=np.floor(p).astype(int); h,w=g.shape; i=i.clip(0,[w-1,h-1]); return g[i[:,1],i[:,0]]
def look(c,kind,X_,N,pic=None):
    p=c.at(X_); _,w=c.look(X_,N); return samp(c.pic[kind] if pic is None else pic,p),w*G(c.ok[kind],p),p
def skin(X_,N):
    """Lab colour and how well it was seen"""
    C=np.zeros((len(X_),3)); W=np.zeros(len(X_)); arm=ss(-14,14,abs(X_[:,0])-np.interp(X_[:,2],*np.array(CFG['arm'],float).T)); leg=X_[:,2]<700
    for c in cams:
        col,w,p=look(c,'skin',X_,N); bare=c.name.startswith('bare')
        if bare: w=w*(1-arm)*~leg*ss(1372,1335,X_[:,2])*.5
        elif c.name in('left','right'):      # the inner side of arm and leg: the outer picture seen through
            s=1 if c.name=='left' else -1; i=np.floor(p/c.q).astype(int); h,wd=c.rim.shape; i=i.clip(0,[wd-1,h-1]); r=np.clip((c.rim[i[:,1],i[:,0]]-1.2)/3,0,1); w=w+.15*np.clip(-(N@c.d),0,1)**4*r*(X_[:,0]*s>0)*np.maximum(arm>.9,leg)*G(c.ok['skin'],p)
        C+=col*w[:,None]; W+=w
    return C/W.clip(1e-9)[:,None],W
def handskin(X_,N):
    s=np.where(X_[:,:1]>0,1,-1)*[[1,0,0]]+[[0,1,1]]; X_,N=X_*s,N*s; C=np.zeros((len(X_),3)); W=np.zeros(len(X_))
    for c in hc: col,w,_=look(c,'skin',X_,N); C+=col*w[:,None]; W+=w
    return C/W.clip(1e-9)[:,None],W
T_={st:bake.texels(P,st) for st in ('skin','hand','cloth')}; say('texels',{k:len(v[1]) for k,v in T_.items()})
def fill(X_,C,W,lim=.02,step=60000):
    good=np.flatnonzero(W>lim); bad=np.flatnonzero(W<=lim); g=good[::max(1,len(good)//step)]; tr=cKDTree(X_[g]); d,j=tr.query(X_[bad],24,workers=-1); w=1/(d+8)**2; C[bad]=np.einsum('ij,ijk->ik',w,C[g][j])/w.sum(1)[:,None]; return C
Xs=np.vstack([T_[s][2] for s in('skin','hand')]); Ns=np.vstack([T_[s][3] for s in('skin','hand')]); C,W=skin(Xs,Ns); say('skin seen %.2f'%(W>.02).mean()); along=((Xs*np.where(Xs[:,:1]>0,1,-1)**np.array([1,0,0])-AT_)@AX); arm=is_arm(Xs); k=np.flatnonzero(arm&(along>-60)); Ch,Wh=handskin(Xs[k],Ns[k])
down=hc[0].at(Xs[k]*np.where(Xs[k][:,:1]>0,[[1,1,1]],[[-1,1,1]]))[:,1]      # pixels below the upper edge of the hand's picture: there it takes over from the arm's
wr=(down>10)&(down<130)&(W[k]>.1)&(Wh>.1); off=np.median(C[k][wr],0)-np.median(Ch[wr],0); print('hand -> arm',off.round(1),'from',along[k][down>0].min().round()); far=ss(120,420,down)[:,None]; Ch+=off*(1-far*.35); m=ss(8,125,down); seen=Wh>.02; Ch[~seen]=0; w1=W[k].clip(0,1)*(1-m)+1e-6; w2=np.where(seen,Wh.clip(0,1),0)*m; C[k]=(C[k]*w1[:,None]+Ch*w2[:,None])/(w1+w2)[:,None]; W[k]=np.where(m>.98,np.where(seen,Wh,0),w1+w2)
C=fill(Xs,C,W); say('filled')
# ---- the face's tone: its picture just above the join, by the direction around the neck
c,j,img=bust(); fp=c['face_picture']; fi=np.asarray(img(j['textures'][fp['mat']['pbrMetallicRoughness']['baseColorTexture']['index']]['source']).convert('RGB'),'f4')/255; zc=CFG['neck']; F=rgb2lab(fi); uv=fp['uv']; H,Wd=fi.shape[:2]; tz=fp['V'][fp['T']]; k=(tz[:,:,2].mean(1)>zc-3)&(tz[:,:,2].mean(1)<zc+9); b=np.random.default_rng(0).dirichlet((1,1,1),40); pt=np.einsum('bi,tij->tbj',b,tz[k]).reshape(-1,3); pu=np.einsum('bi,tij->tbj',b,uv[fp['T'][k]]).reshape(-1,2); face=samp(F,np.c_[pu[:,0]*Wd,pu[:,1]*H]); cy=np.median(pt[:,1]); a1=np.arctan2(pt[:,0],-(pt[:,1]-cy)); a0=np.arctan2(Xs[:,0],-(Xs[:,1]-cy)); near=(Xs[:,2]>zc-12)&~arm; bins=np.linspace(-np.pi,np.pi,49); mid=(bins[1:]+bins[:-1])/2
def ring(a,v): 
    i=np.digitize(a,bins)-1; o=np.array([np.median(v[i==n],0) if (i==n).sum()>20 else [np.nan]*3 for n in range(48)]); g=~np.isnan(o[:,0]); return np.stack([np.interp(mid,np.r_[mid[g]-2*np.pi,mid[g],mid[g]+2*np.pi],np.tile(o[g,k],3)) for k in range(3)],-1)
from scipy.ndimage import gaussian_filter1d as g1
Rf=ring(a1,face); Rs=ring(a0[near],C[near]); d=g1(Rf-Rs,2.,axis=0,mode='wrap'); skin_=samp(F,np.stack([uv[:,0]*Wd,uv[:,1]*H],-1)); q=(fp['V'][:,1]<np.percentile(fp['V'][:,1],35))&(skin_[:,1]>5)&(skin_[:,2]>9)&(skin_[:,0]>45)&(fp['V'][:,2]>zc+40); tone=np.median(skin_[q],0); body=np.median(C,0); g_=np.array(CFG.get('tone',(tone-body)*[.6,.7,.7])); print('face',tone.round(1),'at the neck',np.median(Rf,0).round(1),'body',body.round(1),'at the neck',np.median(Rs,0).round(1),'body moves by',g_.round(1))
# face and body meet halfway at the join, each gives way over a few centimetres
meet=g1(.4*Rf+.6*(Rs+g_),2.,axis=0,mode='wrap'); at_=lambda a,t: np.stack([np.interp(a,mid,t[:,k]) for k in range(3)],-1); fade=ss(zc-CFG.get('tonefade',85),zc,Xs[:,2])*~arm; C+=g_+at_(a0,meet-Rs-g_)*fade[:,None]; last=(ss(zc-11,zc-1,Xs[:,2])*~arm)[:,None]; C=C*(1-last)+at_(a0,meet)*last      # and are the same at the join itself
pf=dict(V=fp['V'],T=fp['T'],Ns=fp['V'],uv=(uv*[1,-1]+[0,1])[fp['T']],set='face'); bake.SZ['face']=H; on,_,Xf,_=bake.texels([pf],'face'); af=np.arctan2(Xf[:,0],-(Xf[:,1]-cy)); fd=ss(zc+30,zc,Xf[:,2]); q=F[on]+at_(af,meet-Rf)*fd[:,None]; last=ss(zc+11,zc+1,Xf[:,2])[:,None]; F[on]=q*(1-last)+at_(af,meet)*last; out=lab2rgb(F.astype('f8')); ch=np.zeros((H,Wd),bool); ch[on]=fd>0; ch=binary_dilation(ch,iterations=3); out=np.where(ch[...,None],out,fi); 
low=np.flatnonzero(on&ch); _,ix=edt(~on,return_indices=True); m_=ch&~on; out[m_]=out[ix[0],ix[1]][m_]; Image.fromarray((out.clip(0,1)*255+.5).astype('u1')).save('tex_face.png')
back=c['face']['V']; ps=samp(out.astype('f4'),np.stack([uv[:,0]*Wd,uv[:,1]*H],-1)); d_,i_=cKDTree(fp['V']).query(back,14); w=1/(d_+4)**2; rgb=np.einsum('ij,ijk->ik',w,ps[i_])/w.sum(1)[:,None]; ab=np.arctan2(back[:,0],-(back[:,1]-cy)); t=ss(zc+22,zc,back[:,2])[:,None]; rgb=rgb*(1-t)+lab2rgb(at_(ab,meet)[None])[0]*t; np.save('face_strip.npy',np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4))
def store(st,C,W):
    on=T_[st][0]; O=np.zeros((n_,n_,3),'f4'); O[on]=lab2rgb(C[None].astype('f8'))[0]; _,i=edt(~on,return_indices=True); O=O[i[0],i[1]]; Image.fromarray((O.clip(0,1)*255+.5).astype('u1')).save(f'tex_{st}.png',compress_level=1); M=np.zeros((n_,n_),'f2'); M[on]=W; np.save(f'seen_{st}.npy',M); say(st,'seen %.2f'%(W>.02).mean())
n=len(T_['skin'][1]); store('skin',C[:n],W[:n]); store('hand',C[n:],W[n:])
# ---- dress and shoes
on,k,X_,N=T_['cloth']; C=np.zeros((len(k),3)); W=np.zeros(len(k)); FIXED=dict(petticoat=(13,-9,3),sole=(27,4,8))
for i,p in enumerate(P):
    a=np.flatnonzero(k==i)
    if not len(a): continue
    if p['mat'] in FIXED: C[a]=np.array(FIXED[p['mat']])+2.5*noise(X_[a],1.3)[:,None]*[1,0,0]; W[a]=1; continue
    c_=np.zeros((len(a),3)); w_=np.zeros(len(a)); dress=p['name']=='dress'
    for c in cams:
        bare=c.name.startswith('bare')
        if dress and c.name in('left','right'): continue      # behind the arm the armless picture
        if not dress and bare: continue
        col,w,_=look(c,'cloth',X_[a],N[a],None if dress else c.lab); c_+=col*w[:,None]; w_+=w
    C[a]=c_/w_.clip(1e-9)[:,None]; W[a]=w_; C[a]=fill(X_[a],C[a].copy(),w_)
    if p['mat']=='shoe': m_=np.array(CFG['shoe'].get('tone',(17,-13,3))); C[a]=m_+(C[a]-np.median(C[a],0))*[.3,.4,.4]      # the drawn light of so small a thing would only look like stains
store('cloth',C,W)
