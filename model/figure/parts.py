"""cut the layers to pieces and add belt, buttons, piping, soles, shirt cuffs -> parts.pkl"""
from cloth import *
from scipy.interpolate import PchipInterpolator
L=np.load('l1b.npz'); P,T0=L['P'],L['T']
# ---- collar and neckcloth of the bust
cap,_,_=bust(); w=cap['clothes_picture']; WV,WT=w['V'],w['T']; key=np.round(WV,3); _,i0,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); WV2=WV[i0]; WT2=np.ravel(inv)[WT]; WT2=WT2[(WT2[:,0]!=WT2[:,1])&(WT2[:,1]!=WT2[:,2])&(WT2[:,2]!=WT2[:,0])]
ell=lambda V: np.sqrt((V[:,0]/112)**2+((V[:,1]-15)/108)**2+(np.maximum(1470-V[:,2],0)/92)**2)
WN=vnorm(WV2,WT2); WNo=WN
CV,CT=clip(WV2,WT2,1-ell(WV2)); CV,CT=biggest(CV,CT); put('collar','navy',CV,CT,'neck')
# ---- coat: bodice and sleeves
AX=nz(np.array([.354,-.164,-.936])); CP=np.array([365,-45,897.]); CC=CP-AX*42
P=P.copy(); mirror=np.array([-1,1,1])
f=np.minimum(P[:,2]-1078,1448-P[:,2]); f=np.where(is_arm(P),np.where(P[:,0]>0,-(P-CC)@AX,-(P*mirror-CC)@AX),f); f=np.where(is_arm(P)&(P[:,2]>1050),np.where(P[:,0]>0,-(P-CC)@AX,-(P*mirror-CC)@AX),f)
kt=cKDTree(WV2); pn=vnorm(P,T0); e=ell(P); near=np.flatnonzero((e<1.45)&(P[:,2]>1300)&~is_arm(P)); d,j=kt.query(P[near],24); ok=np.einsum('ijk,ik->ij',WNo[j],pn[near])>.35; d=np.where(ok,d,1e3); b=j[np.arange(len(near)),d.argmin(1)]; good=d.min(1)<28; near,b=near[good],b[good]
mv=np.zeros(len(P)); D_=np.zeros_like(P); al=((WV2[b]-P[near])*WNo[b]).sum(1); D_[near]=WNo[b]*(al-(4.5*ss(1.03,.93,e[near])+.25))[:,None]; mv[near]=ss(1.42,1.12,e[near])
D_=D_*mv[:,None]; Em=np.vstack([T0[:,[0,1]],T0[:,[1,2]],T0[:,[2,0]]]); Ad=coo_matrix((np.ones(len(Em)*2),(np.r_[Em[:,0],Em[:,1]],np.r_[Em[:,1],Em[:,0]])),(len(P),)*2).tocsr(); Ad.data[:]=1; Ad=diags(1/np.asarray(Ad.sum(1)).ravel())@Ad
for _ in range(3): D_=.5*D_+.5*(Ad@D_)
P=P+D_; f=np.where(is_arm(P),f,np.minimum(f,(e-.86)*100))
V,T=clip(P,T0,f); V,T=biggest(V,T); ls=loops(T); print('coat',len(V),[(len(l),V[l].mean(0).round()) for l in ls[:6]])
for l in ls[:6]:
    c=V[l].mean(0)
    if abs(c[0])>250:
        a=AX*(1,1,1) if c[0]>0 else AX*mirror; r=c-V[l]; r=nz(r-(r@a)[:,None]*a); 
        e1_=nz(np.cross(a,X)); e2_=np.cross(a,e1_); print('sleeve end',c.round(),'across %.0f x %.0f'%(np.ptp(V[l]@e1_),np.ptp(V[l]@e2_)))
        if c[0]>0: SL=V[l]+a*42
        V,T=hem(V,T,l,[a*d-r*.05*d for d in np.arange(3.5,41,3.5)]+[a*42-r*1.5,a*43-r*.4,a*43+r*1.6,a*41.5+r*2.6,-a*10+r*4])
put('coat','navy',V,T,'body')
# ---- trousers
P2=L['P'].copy(); N2=vnorm(P2,T0); z=P2[:,2]; P2-=N2*(5*ss(640,700,z)+13*ss(930,1010,z)+8*ss(456,444,z))[:,None]
ax_=abs(P2[:,0]); leg=~is_arm(P2); bz=np.arange(560,835,5.); inn=np.array([ax_[leg&(abs(z-q)<5)].min() for q in bz]); outr=np.array([ax_[leg&(abs(z-q)<5)].max() for q in bz]); ci,co=np.interp(z,bz,inn),np.interp(z,bz,outr); tg=np.interp(z,[600,621,705,788,815],[46,42,20,7,2]); tg=np.minimum(tg,ci); k=ss(600,635,z)*ss(835,800,z)*leg; nx_=tg+(ax_-ci)*(co-tg)/(co-ci); P2[:,0]=np.sign(P2[:,0])*(ax_*(1-k)+nx_*k)
from kit import laplace as lp
for _ in range(40):
    q=lp(P2,T0,.6); k=(ss(612,640,z)*ss(1050,1000,z)*leg)[:,None]; P2=P2*(1-k)+q*k
V,T=clip(P2,T0,np.where(is_arm(P2),-1,np.minimum(1062-z,z-398))); V,T=biggest(V,T); put('trousers','trouser',V,T,'body')
BT=np.load('boot.npz'); BV=BT['P'][:int(BT['n'])]; bq=BV[(BV[:,2]>424)&(BV[:,2]<438)]; bc=(bq[:,:2].min(0)+bq[:,:2].max(0))/2; ba=np.arctan2(bq[:,1]-bc[1],bq[:,0]-bc[0]); br=np.hypot(*(bq[:,:2]-bc).T); at=np.linspace(-np.pi,np.pi,49); R_=np.array([np.percentile(br[abs((ba-t+np.pi)%(2*np.pi)-np.pi)<.2],50) for t in at])
tv=PARTS[-1]['V']; u=np.stack([abs(tv[:,0])-bc[0],tv[:,1]-bc[1]],1); rr=np.hypot(*u.T); lim=np.interp(np.arctan2(u[:,1],u[:,0]),at,R_); kk=ss(510,446,tv[:,2]); cap_=np.where(tv[:,2]<446,lim*.91,lim*(.91+.22*ss(446,480,tv[:,2])+.002*(tv[:,2]-446))); nr=np.where(kk>0,np.minimum(rr,cap_),rr); u*=(nr/rr.clip(1))[:,None]; tv[:,0]=np.sign(tv[:,0])*(u[:,0]+bc[0]); tv[:,1]=u[:,1]+bc[1]
# ---- skirt
K=np.load('skirt.npz'); nu,nv=int(K['nu']),int(K['nv']); n=nu*nv; q=np.arange(n).reshape(nu,nv)
for s,nm in ((0,'L'),(1,'R')):
    V=K['P'][s*n:(s+1)*n]; T=K['T'][(K['T']//n==s).all(1)]-s*n; N=vnorm(V,T); rim=np.r_[q[0,::-1],q[1:,0],q[-1,1:],q[-2:0:-1,-1]]
    e=(rim[0],rim[1]); have=set(map(tuple,np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]))); rim=rim if e in have else rim[::-1]
    m=len(rim); Vi=V-N*3.; i=np.arange(m); j=(i+1)%m; W=np.vstack([V,V[rim],Vi[rim]]); a,b=n+i,n+m+i
    put('skirt.'+nm,'navy',V,T,'skirt'); put('skirt_edge.'+nm,'gold',W[n:],np.vstack([np.stack([j,i,m+i],1),np.stack([j,m+i,m+j],1)]),'skirt'); put('skirt_lining.'+nm,'lining',Vi,T[:,::-1],'skirt')
    # piping along the open edges
    path=np.r_[q[0,int(nv*.115):],q[1:,-1],q[-1,::-1][:int(nv*.60)]]; C=V[path]-N[path]*1.5; tan=nz(np.gradient(C,axis=0)); b1=N[path]; b2=np.cross(tan,b1); a=np.arange(8)*np.pi/4; R=2.7
    G=C[:,None]+R*(b1[:,None]*np.cos(a)[None,:,None]+b2[:,None]*np.sin(a)[None,:,None]); g=np.arange(len(C)*8).reshape(-1,8); g2=np.roll(g,-1,1); t=np.vstack([np.stack([g[:-1],g[1:],g2[1:]],-1).reshape(-1,3),np.stack([g[:-1],g2[1:],g2[:-1]],-1).reshape(-1,3)])
    Vv=G.reshape(-1,3); 
    if ((vnorm(Vv,t))*(Vv-np.repeat(C,8,0))).sum()<0: t=t[:,::-1]
    put('piping.'+nm,'gold',Vv,t,'skirt')
# ---- belt: round everything it lies on
Q=np.vstack([p['V'] for p in PARTS if p['name']=='coat']+[K['P']]); th=np.linspace(-np.pi,np.pi,361)[:-1]; rows=[]
from scipy.ndimage import gaussian_filter1d as g1, maximum_filter1d
zs=np.array([1067,1069,1078,1090,1102,1111,1113.]); c=np.array([0,-8.])
k=Q[(Q[:,2]>1064)&(Q[:,2]<1118)&(abs(Q[:,0])<165)]; ka=np.arctan2(k[:,0]-c[0],-(k[:,1]-c[1])); kr=np.hypot(k[:,0]-c[0],k[:,1]-c[1])
r=np.array([kr[abs((ka-t+np.pi)%(2*np.pi)-np.pi)<.05].max() for t in th]); r=g1(maximum_filter1d(r,5,mode='wrap'),5,mode='wrap')+1.5
bulge=np.array([1.2,3.6,4.2,4.4,4.2,3.6,1.2]); 
def ring(t,z,o): i=np.interp((t+np.pi)%(2*np.pi)-np.pi,np.r_[th,np.pi],np.r_[r,r[0]])+o; return np.stack(np.broadcast_arrays(c[0]+i*np.sin(t),c[1]-i*np.cos(t),z),-1)
G=ring(th[:,None],zs[None],bulge[None]); G=np.concatenate([ring(th[:,None],np.array([[1067.]]),-3.),G,ring(th[:,None],np.array([[1113.]]),-3.)],1); m=G.shape[1]; g=np.arange(len(th)*m).reshape(-1,m); g2=np.roll(g,-1,0); t=np.vstack([np.stack([g[:,:-1],g2[:,:-1],g2[:,1:]],-1).reshape(-1,3),np.stack([g[:,:-1],g2[:,1:],g[:,1:]],-1).reshape(-1,3)])
V=G.reshape(-1,3); 
if (vnorm(V,t)*(V-[0,-8,0])*[1,1,0]).sum()<0: t=t[:,::-1]
put('belt','leather',V,t,'belt')
a=np.linspace(0,2*np.pi,73)[:-1]; p=lambda q,e=.28:np.sign(q)*abs(q)**e; bx=31*p(np.cos(a)); bz=1089+27.5*p(np.sin(a)); C=ring(np.arcsin(bx/140),bz,8.)
N=np.tile([0,-1.,0],(72,1))+np.stack([bx/140,0*bx,0*bx],-1); put('buckle','brass',*tube(C,N,5.6,3.2),'belt')
C=np.array([ring(np.arcsin(x/140),1089.,o) for x,o in ((-30,9.5),(-20,10.5),(-10,9.),(0,7.),(6,5.5))]); V,t=tube(np.vstack([C,C[::-1]+[0,2,0]]),np.tile([0,0,1.],(10,1)),2.2,2.2,8); put('tongue','brass',V,t,'belt')
for x,w in ((-103/1.2,9),(103/1.2,9),(-60,9.),(60,9.)):      # belt loops: two in front, two behind
    t0=np.arcsin(x/140)*1.12; t0=t0 if w and abs(x)>70 else np.pi-t0*1.0; tt=t0+np.linspace(-1,1,5)*.034; zz=np.array([1062,1063,1068,1090,1112,1117,1118.]); o=np.array([-3,2.5,6.6,7,6.6,2.5,-3.]); G=ring(tt[:,None],zz[None],o[None]-np.array([2.5,0,0,0,2.5])[:,None]); g=np.arange(35).reshape(5,7); t=np.vstack([np.stack([g[:-1,:-1],g[1:,:-1],g[1:,1:]],-1).reshape(-1,3),np.stack([g[:-1,:-1],g[1:,1:],g[:-1,1:]],-1).reshape(-1,3)]); V=G.reshape(-1,3); t=t if (vnorm(V,t)*(V-[0,-8,1090])*[1,1,0]).sum()>0 else t[:,::-1]; put(f'loop{x:.0f}','leather',V,t,'belt')
# ---- buttons: where the drawing shows them
coat=[p for p in PARTS if p['name']=='coat'][0]; cn=vnorm(coat['V'],coat['T'])
def button(name,s,px,py,rad,at=None):       # on the cloth nearest to the drawn place: the outline may be a pixel off
    I,B=draw(coat['V'],coat['T'],s); yy,xx=np.nonzero(I>=0); k=np.hypot(yy+.5-py,xx+.5-px).argmin(); i=I[yy[k],xx[k]]; b=B[yy[k],xx[k]]; t=coat['T'][i]; q=(coat['V'][t]*b[:,None]).sum(0); q=q if at is None else coat['V'][np.linalg.norm(coat['V']-at,axis=1).argmin()]; near=np.linalg.norm(coat['V']-q,axis=1)<16; n=nz((cn[near]).sum(0)); near=near&((coat['V']-q)@n>-6)
    q=q+n*max(0,np.percentile((coat['V'][near]-q)@n,80)); u=nz(np.cross(Z,n)); v=np.cross(n,u); prof=[(0,2.9),(.35,2.8),(.7,2.4),(.84,2.6),(.95,2.2),(1,1.2),(.98,-2.)]; a=np.arange(28)*2*np.pi/28
    V=np.vstack([[q+n*prof[0][1]]]+[q+n*h+(u*np.cos(a)[:,None]+v*np.sin(a)[:,None])*rad*k for k,h in prof[1:]]); t=[(0,1+i,1+(i+1)%28) for i in range(28)]
    for j in range(len(prof)-2): o=1+28*j; t+=[(o+i,o+28+i,o+28+(i+1)%28) for i in range(28)]+[(o+i,o+28+(i+1)%28,o+(i+1)%28) for i in range(28)]
    put(name,'brass',V,t,'button',at=q,view=s)
for i,(x,y,r_) in enumerate(((554,441,13),(722,441,13),(554,496,13),(723,496,13),(558,566,13.5),(718,563,13.5),(565,654,13),(709,654,13),(575,744,12.5),(705,744,12.5))): button(f'button{i}','front',x,y,r_)
for i,(x,y) in enumerate(((701,917),(687,959),(673,997))): button(f'cuff{i}.L','left',x,y,9.5); button(f'cuff{i}.R','right',1280-x,y,9.5,PARTS[-1]['at']*[-1,1,1]+[10,0,0])
button('cuff3.L','front',1090,979,11); button('cuff3.R','front',197.6,978,11)
# ---- boots
B=np.load('boot.npz'); nb=int(B['n']); sole=lambda y: np.interp(y,[-155,-135,-100,-40,0,35,50,130],[33,24,21,21,27,34,37,38])
for s,nm in ((1,'L'),(-1,'R')):
    V=B['P'][:nb] if s>0 else B['P'][nb:]; T=B['T'][:len(B['T'])//2] if s>0 else B['T'][len(B['T'])//2:]-nb; V,T=clip(V,T,441-V[:,2]); V,T=biggest(V,T); l=loops(T)[0]; r=V[l].mean(0)-V[l]; r=nz(r*[1,1,0]); V,T=hem(V,T,l,[r*1.2+[0,0,1.2],r*3.6+[0,0,.6],r*4.5-[0,0,40]]); put('boot.'+nm,'boot',V,T,'boot')
    k=V[(V[:,2]<sole(V[:,1])+13)]; cc=np.array([s*np.interp(0,[-1,1],[150,150]),-10.]); from scipy.spatial import ConvexHull
    # outline of the foot from above, a little wider
    ys=np.linspace(k[:,1].min(),k[:,1].max(),60); lo=np.array([k[abs(k[:,1]-y)<5][:,0].min() for y in ys]); hi=np.array([k[abs(k[:,1]-y)<5][:,0].max() for y in ys]); lo,hi=g1(lo,2,mode='nearest'),g1(hi,2,mode='nearest'); O=np.vstack([np.c_[lo,ys],np.c_[hi,ys][::-1]]); 
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([O,O[:1]]),axis=0),axis=1))]; u=np.linspace(0,d[-1],161)[:-1]; O=np.stack([np.interp(u,d,np.r_[O[:,i],O[0,i]]) for i in (0,1)],1); O=g1(O,2,axis=0,mode='wrap'); t=np.roll(O,-1,0)-np.roll(O,1,0); nn=nz(np.stack([t[:,1],-t[:,0]],1)); nn*=np.sign((nn*(O-O.mean(0))).sum())
    def slab(O,top,bot,name,ins=0.):
        m=len(O); c=O.mean(0); rings=[(O*.0+O-nz(O-c)*3,top),(O,top-1.2),(O,bot+1.5),(O-nz(O-c)*(1.5+ins),bot)]; V=np.vstack([np.c_[o,z*np.ones(m)] for o,z in rings]+[np.r_[c,np.interp(c[1],[O[:,1].min(),O[:,1].max()],[bot[np.argmin(O[:,1])],bot[np.argmax(O[:,1])]])][None],]); i=np.arange(m); j=(i+1)%m; t=[]
        for a in range(3): t+=[np.stack([a*m+i,a*m+j,(a+1)*m+j],1),np.stack([a*m+i,(a+1)*m+j,(a+1)*m+i],1)]
        # bottom: across, not from one middle point
        h=m//2; o=3*m; t+=[np.array([(o+a,o+(m-1-a)%m,o+a+1) for a in range(h-1)]+[(o+a+1,o+(m-1-a)%m,o+(m-2-a)%m) for a in range(h-1)])]; t=np.vstack(t); V=V[:-1]; side=t[:4*m]; 
        if (vnorm(V,side)[m:3*m]*(V[m:3*m]-np.r_[c,0])*[1,1,0]).sum()<0: t[:len(side)+2*m]=t[:len(side)+2*m][:,::-1]
        b=t[6*m:]; n=np.cross(V[b[:,1]]-V[b[:,0]],V[b[:,2]]-V[b[:,0]])[:,2]; t[6*m:]=np.where(n[:,None]>0,b[:,::-1],b); put(name,'sole',V,t,'boot')
    O2=O+nn*3.2; slab(O2,sole(O2[:,1])+2.5,sole(O2[:,1])-np.interp(O2[:,1],[-150,-100,30,60],[8,9,8,8]),'sole.'+nm)
    ob=O+nn*2.2; ys2=np.clip(ob[:,1],44,None); H=ob.copy(); H[:,1]=ys2; H=H[(ob[:,1]>38)]; e=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([H,H[:1]]),axis=0),axis=1))]; u=np.linspace(0,e[-1],81)[:-1]; H=np.stack([np.interp(u,e,np.r_[H[:,i],H[0,i]]) for i in (0,1)],1); slab(H,sole(H[:,1])-7.,np.full(80,12.),'heel.'+nm,1.)
# ---- hands and shirt cuffs
h=np.load('hand.npz'); V,T=h['V'],h['T']; w=V[abs((V-CP)@AX)<4].mean(0); sc=SL.mean(0); sh=sc-w; sh-=AX*(sh@AX); print('wrist to sleeve',sh.round()); V=V+sh; np.save('handshift.npy',sh); V,T=clip(V,T,(V-CP)@AX+42); V,T=biggest(V,T)
for s,nm in ((1,'L'),(-1,'R')): put('hand.'+nm,'skin',V*(s,1,1),T if s>0 else T[:,::-1],'hand')
w=V[abs((V-CP)@AX+4)<5]; c=w.mean(0); e1=nz(np.cross(AX,X)); e2=np.cross(AX,e1); a=np.linspace(0,2*np.pi,49)[:-1]; q=w-c; ang=np.arctan2(q@e2,q@e1); rad=np.hypot(q@e2,q@e1); r=np.array([rad[abs((ang-t+np.pi)%(2*np.pi)-np.pi)<.25].max() for t in a]); r=g1(r,3,mode='wrap'); q=SL-c; sa=np.arctan2(q@e2,q@e1); sr=np.hypot(q@e2,q@e1); sr=g1(np.array([sr[abs((sa-t+np.pi)%(2*np.pi)-np.pi)<.2].min() for t in a]),2,mode='wrap'); r=np.minimum(r,sr-10); print('cuff room',(sr-r).min().round(1),r.min().round(1))
prof=[(-46,5),(-10,5.5),(5,6),(9,6),(10,5),(9.3,3.6),(-20,3.2)]; G=np.stack([c+AX*(d+4)+(e1*np.cos(a)[:,None]+e2*np.sin(a)[:,None])*(r+o)[:,None] for d,o in prof],1); m=len(prof); g=np.arange(48*m).reshape(48,m); g2=np.roll(g,-1,0); t=np.vstack([np.stack([g[:,:-1],g2[:,:-1],g2[:,1:]],-1).reshape(-1,3),np.stack([g[:,:-1],g2[:,1:],g[:,1:]],-1).reshape(-1,3)]); W=G.reshape(-1,3)
o=vnorm(W,t).reshape(48,m,3)[:,1]; t=t if (o*(G[:,1]-c)).sum()>0 else t[:,::-1]
for s,nm in ((1,'L'),(-1,'R')): put('shirt_cuff.'+nm,'linen',W*(s,1,1),t if s>0 else t[:,::-1],'hand')
pickle.dump(PARTS,open('parts.pkl','wb')); print(len(PARTS),sum(len(p['T']) for p in PARTS))
