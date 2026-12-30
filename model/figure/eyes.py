"""eyeballs that turn: a ball in each socket behind the lids, with the iris of the drawing, and lids that follow it and close -> eyes.pkl
The bust comes with the visible slip of each eye only, painted as one picture with it; its corner by the nose stays, the rest becomes a ball."""
import pickle
from util import *; from scipy.ndimage import gaussian_filter as gf, gaussian_filter1d as g1, label, map_coordinates; from skimage.color import rgb2lab
ss=lambda a,b,x: (lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
SIZE=1024; BULGE=1.0; END=np.radians(112)      # picture of the ball; how far the cornea stands out; how far round the ball goes
if __name__=='__main__':
    c,j,img=bust(); E=c['eye']; F=c['face_picture']; O=CFG.get('eyes',{}); BULGE=O.get('bulge',BULGE); tx=np.asarray(img(j['textures'][E['mat']['pbrMetallicRoughness']['baseColorTexture']['index']]['source']).convert('RGB'),float)/255; H,W=tx.shape[:2]; L_=gf(rgb2lab(tx)[...,0],2)
    # ---- the slip of the eye as pictures from the front, 0.1 mm to a pixel: colours, depth, what the lids leave free
    zm=np.median(E['V'][np.unique(E['T'])][:,2]); PX=.1; got={}
    for S,s in (('L',1),('R',-1)):
        box=(6,62,zm-22,zm+24) if s>0 else (-62,-6,zm-22,zm+24); near=lambda d: d['T'][(d['V'][d['T']].mean(1)[:,0]*s>4)&(abs(d['V'][d['T']].mean(1)[:,0])<66)&(abs(d['V'][d['T']].mean(1)[:,2]-zm)<30)&(d['V'][d['T']].mean(1)[:,1]<-25)]
        w_,h_=int(round((box[1]-box[0])/PX)),int(round((box[3]-box[2])/PX)); t=near(E); r_=lambda d,t: raster(np.stack([(d['V'][:,0]-box[0])/PX,(box[3]-d['V'][:,2])/PX],-1),t,w_,h_,-d['V'][:,1])
        I,B=r_(E,t); on=I>=0; uv=(E['uv'][t[I]]*B[...,None]).sum(2)*[W,H]; col=np.stack([map_coordinates(tx[...,k],[uv[...,1],uv[...,0]],order=1,mode='nearest') for k in range(3)],-1); y=np.where(on,(E['V'][t[I]][...,1]*B).sum(-1),np.nan); dark=np.where(on,map_coordinates(L_,[uv[...,1],uv[...,0]],order=1,mode='nearest'),99)
        tf=near(F); If,Bf=r_(F,tf); yf=np.where(If>=0,(F['V'][tf[If]][...,1]*Bf).sum(-1),1e3); free=on&(y<yf)
        l,n=label((dark<13)&free); a=np.bincount(l.ravel()); a[0]=0; q=np.nonzero(l==a.argmax()); got[S]=dict(box=box,col=col,y=y,yf=yf,free=free,pupil=np.array([abs(box[0]+(q[1].mean()+.5)*PX),box[3]-(q[0].mean()+.5)*PX]))
    pupil=np.array(O.get('pupil',(got['L']['pupil']+got['R']['pupil'])/2))      # both look straight ahead
    # ---- the iris: its size and its colours from the middle outwards, of both eyes, without the light in it
    prof=[]; whites=[]
    for S,s in (('L',1),('R',-1)):
        g=got[S]; b=g['box']; h_,w_=g['y'].shape; x=b[0]+(np.arange(w_)+.5)*PX; z=b[3]-(np.arange(h_)+.5)*PX; p=g['pupil']*[s,1]; r=np.hypot(x[None]-p[0],z[:,None]-p[1]); g['x'],g['z']=x,z; lum=g['col'].max(-1); side=abs(z[:,None]-p[1])<abs(x[None]-p[0])      # to the left and right of the pupil, away from the lids
        ok=g['free']&side; k=(r/.1).astype(int); prof.append([np.median(g['col'][ok&(k==i)&(lum<np.percentile(lum[ok&(k==i)],85)+1e-6)],0) if (ok&(k==i)).sum()>8 else [np.nan]*3 for i in range(110)])
    prof=np.array(prof,float); bad=np.isnan(prof).all(0)[:,0]; prof[:,bad]=0; prof=np.nanmean(prof,0); prof[bad]=np.nan; bad=np.isnan(prof[:,0]); prof[bad]=np.stack([np.interp(np.flatnonzero(bad),np.flatnonzero(~bad),prof[~bad,k]) for k in range(3)],-1); lum=g1(prof.max(1),2.); edge=np.gradient(lum); RI=O.get('iris') or (np.argmax(edge[45:75])+45)*.1+.05
    for S in 'LR':
        g=got[S]; p=g['pupil']*[1 if S=='L' else -1,1]; r=np.hypot(g['x'][None]-p[0],g['z'][:,None]-p[1]); m=g['free']&(r>RI+.8)&(r<RI+4); q=g['col'][m]; sat=1-q.min(1)/q.max(1).clip(.02); whites.append(q[(sat<.32)&(q.max(1)>np.percentile(q.max(1),50))])
    white=np.array(O.get('white',np.median(np.vstack(whites),0))); shade=white; white=(white*.6+white.max()*.4)*max(1,.76/white.max());      # the drawing shows it in the shade of the lids
    print('pupils',{S:got[S]['pupil'].round(1) for S in got},'iris radius %.2f'%RI,'white',white.round(2))
    # ---- the ball: as large as fits, straight behind the pupil, against the slip on the outer side and clear of the skin
    def front(C,r,x,z): d=r*r-(x-C[0])**2-(z-C[2])**2; return np.where(d>0,C[1]-np.sqrt(d.clip(0)),np.nan)
    best=None
    for r in ([O['r']] if 'r' in O else np.arange(12,14.6,.25)):
        yp=np.mean([np.nanmedian(g['y'][(np.hypot(abs(g['x'])[None]-pupil[0],g['z'][:,None]-pupil[1])<3)&g['free']]) for g in got.values()])
        for cy in yp+r+np.arange(-.4,2.6,.1):
            e=0; hit=0
            for g in got.values():
                X_,Z_=np.meshgrid(abs(g['x']),g['z']); f=front((pupil[0],cy,pupil[1]),r,X_,Z_); m=g['free']&(X_>pupil[0]-5); d=f-g['y']; e+=np.nanmean(np.minimum(abs(np.where(m,d,np.nan)),3)); q=(g['yf']<cy)&~g['free']&np.isfinite(f); hit+=np.nanmean(np.where(q,np.maximum(0,g['yf']+.7-f),0))
            q=e+40*hit
            if best is None or q<best[0]: best=(q,r,cy,e/2,hit/2)
    _,r0,cy,e,hit=best; print('ball r %.2f'%r0,'centre',np.r_[pupil[0],cy,pupil[1]].round(1),'off the slip %.2f mm, into the skin %.4f'%(e,hit)); CC={s:np.array([s*pupil[0],cy,pupil[1]]) for s in (1,-1)}
    ti=np.arcsin(RI/(r0+BULGE*.3)); bulge=lambda t: BULGE*(1-ss(0,ti*1.3,t))
    # ---- its mesh, front pole towards -Y; the picture runs outwards from the pole and gives the iris more room
    n,m=56,64; th=np.r_[np.linspace(0,ti*1.25,26),np.linspace(ti*1.25,END,n-25)[1:]]; rho=lambda t: np.where(t<ti*1.25,.62*t/(ti*1.25),.62+.36*(t-ti*1.25)/(END-ti*1.25)); ph=np.linspace(0,2*np.pi,m+1); A,Q=np.meshgrid(th,ph,indexing='ij'); rr=r0+bulge(A); V0=np.stack([rr*np.sin(A)*np.cos(Q),-rr*np.cos(A),rr*np.sin(A)*np.sin(Q)],-1).reshape(-1,3); uv=np.stack([.5+.5*rho(A)*np.cos(Q),.5-.5*rho(A)*np.sin(Q)],-1).reshape(-1,2)
    i=np.arange(len(th)-1)[:,None]*(m+1)+np.arange(m)[None]; i=i.ravel(); T0=np.vstack([np.stack([i,i+m+1,i+m+2],1),np.stack([i,i+m+2,i+1],1)]); a=V0[T0]; T0=T0[np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)>1e-9]
    fl=(np.cross(V0[T0][:,1]-V0[T0][:,0],V0[T0][:,2]-V0[T0][:,0])*V0[T0].mean(1)).sum(1)<0; T0[fl]=T0[fl][:,::-1]; _,ia,ib=np.unique(V0.round(4),axis=0,return_index=True,return_inverse=True); N0=vnorm(V0[ia],np.ravel(ib)[T0])[np.ravel(ib)]
    ball=dict(V=np.vstack([V0+CC[1],V0+CC[-1]]),T=np.vstack([T0,T0+len(V0)]),N=np.vstack([N0,N0]),uv=np.vstack([uv,uv]),col=None,targets=[],names=None)
    # ---- its picture
    v,u=(np.indices((SIZE,SIZE))+.5)/SIZE*2-1; q=np.hypot(u,v); a=np.arctan2(-v,u); t=np.where(q<.62,q/.62*ti*1.25,ti*1.25+(q-.62)/.36*(END-ti*1.25)); mm=t/ti*RI      # millimetres from the pupil's middle
    R_=np.random.default_rng(7); wrap=lambda s,n_: g1(R_.standard_normal(n_),s,mode='wrap')*np.sqrt(s*3.5)
    ang=(a/(2*np.pi)%1); ray=lambda s,f: np.interp(ang*2048,np.arange(2049),np.r_[(k:=wrap(s,2048)),k[0]]) if f is None else map_coordinates(gf(R_.standard_normal((90,2048)),(9,s),mode=('nearest','wrap'))*np.sqrt(s*9)*3.3,[mm/RI*70,ang*2048],order=1,mode='grid-wrap')
    rp=O.get('pupil_r',RI*.34); mid=prof[int((rp+.6)/.1):int((RI-.7)/.1)]; tone=np.median(mid,0); own=np.stack([g1(np.interp(np.arange(0,9,.1),np.arange(110)*.1,prof[:,k]),3.) for k in range(3)],-1); own=np.where((own.max(1)<tone.max()*.55)[:,None],tone*.55,own)
    ir=np.stack([np.interp(mm,np.arange(0,9,.1),own[:,k]) for k in range(3)],-1)*.5+tone*.5; fib=ray(3.,1)*.6+ray(9.,1)*.5+ray(1.6,1)*.35; band=ss(rp+.9,rp+1.7,mm)
    ir=ir*(1+.17*fib*ss(rp,rp+.7,mm))[...,None]*(1.0+.22*(1-band)*ss(rp,rp+.5,mm)+.12*band*(1-ss(RI-1.6,RI-.4,mm)))[...,None]*(1-.55*ss(RI-1.15,RI-.05,mm))[...,None]; ir=ir*(1+np.array([.10,.02,-.10])*((1-band)[...,None]))
    pu=1-ss(rp-.18+.05*fib,rp+.22+.05*fib,mm); ir=ir*(1-pu[...,None])+np.array([.018,.015,.014])*pu[...,None]
    vein=np.zeros((SIZE,SIZE))      # fine vessels from behind, thinning out towards the iris
    for _ in range(46):
        p0=R_.uniform(0,2*np.pi); far=R_.uniform(ti+.24,ti+.75); path=np.cumsum(R_.standard_normal(260))*.006; tt=np.linspace(END,far,260); pp=p0+path; k=.62+.36*(tt-ti*1.25)/(END-ti*1.25); xx,yy=(k*np.cos(pp)+1)*SIZE/2,(1-k*np.sin(pp))*SIZE/2; ix=(xx.astype(int).clip(0,SIZE-1),yy.astype(int).clip(0,SIZE-1)); np.maximum.at(vein,(ix[1],ix[0]),np.linspace(1,.15,260)*R_.uniform(.4,1))
    vein=np.maximum(gf(vein,1.1)*2.2,gf(vein,2.6)*2.4).clip(0,1); sc=np.ones((SIZE,SIZE,3))*white; sc=sc*(1+.012*gf(R_.standard_normal((SIZE,SIZE)),14)[...,None]*30); back=ss(ti+.35,ti+1.1,t)[...,None]; sc=sc*(1-back*np.array([.02,.08,.09])); sc=sc*(1-vein[...,None]*np.array([.10,.38,.36])*.55)
    lim=ss(RI-.30,RI+.38,mm)[...,None]; ir=ir if 'cloud' not in O else ir*(1-O['cloud'][3])+np.array(O['cloud'][:3])*(.55+.45*ss(0,RI*.9,mm))[...,None]*O['cloud'][3]; pic=(ir*(1-lim)+sc*lim).clip(0,1);      # cloud: a milky eye, [r, g, b, how much]
    pic[q>1]=white
    # ---- the slip that stays: the corner by the nose; elsewhere it lies behind the ball
    K=dict(V=E['V'].copy(),T=E['T'],N=E['N'],uv=E['uv'],col=None,targets=[],names=None); sg=np.where(K['V'][:,0]>0,1,-1); C_=np.array([CC[1] if s>0 else CC[-1] for s in sg]); d=K['V']-C_; l_=np.linalg.norm(d,axis=1); out=(K['V'][:,0]*sg-pupil[0])      # + is away from the nose
    nose=np.mean([abs(g['x'])[g['free'].sum(0)>2].min() for g in got.values()])-pupil[0]      # where the gap begins
    n_=K['N']/np.linalg.norm(K['N'],axis=1,keepdims=True).clip(1e-9); k_=ss(nose+1.5,nose+4.4,out)[:,None]; n_=n_*(1-k_)+d/l_[:,None]*k_; K['N']=n_/np.linalg.norm(n_,axis=1,keepdims=True)      # lit like the ball where it meets it
    join=max(-9.2,nose+4.4)      # where it meets the ball: beyond the reach of the iris
    def corner(ax,z,y): b=cy-np.sqrt((r0**2-np.minimum(ax-pupil[0],0).clip(join)**2-(z-pupil[1])**2).clip(1)); k=ss(nose+.8,join+.4,ax-pupil[0]); return y*(1-k)+b*k+1.2*ss(join,join+2.5,ax-pupil[0])      # sinks from the corner of the lids back to the ball, and goes under it
    k_=ss(join+1.,join+3.,out)[:,None]; hid=C_+d/l_[:,None]*np.minimum(l_,r0-1.6)[:,None]
    K['V'][:,1]=corner(K['V'][:,0]*sg,K['V'][:,2],K['V'][:,1])
    K['V']=K['V']*(1-k_)+hid*k_      # everywhere else inside the ball, out of sight
    pt=tx.copy()      # no iris on what stays
    for S,s in (('L',1),('R',-1)):
        use=np.unique(E['T']); use=use[E['V'][use][:,0]*s>0]; from_=np.c_[E['V'][use][:,0],E['V'][use][:,2]]; from scipy.interpolate import LinearNDInterpolator as LI; f=LI(E['uv'][use]*[W,H],from_); x0=0 if E['uv'][use][:,0].mean()<.5 else W//2; yy,xx=np.mgrid[0:H:4,x0:x0+W//2:4]; q=f(np.c_[xx.ravel(),yy.ravel()]).reshape(xx.shape+(2,)); d=np.hypot(q[...,0]-s*got[S]['pupil'][0],q[...,1]-got[S]['pupil'][1]); d=np.where(np.isfinite(d),d,99); aside=np.where(np.isfinite(q[...,0]),q[...,0]*s-pupil[0],-99); w=np.kron(np.maximum(1-ss(RI+.3,RI+1.4,d),ss(nose+1.8,nose+4.2,aside)),np.ones((4,4)))[:H,:W//2]; w=gf(w,3)[...,None]; pt[:,x0:x0+W//2]=pt[:,x0:x0+W//2]*(1-w)+white*w
    # ---- the lids: the free gap between them, column by column, in millimetres
    gap={}; HIGH=O.get('lid',7.)      # how far above its edge the upper lid still moves: up to the brow
    for s,g in ((1,got['L']),(-1,got['R'])):
        f=g['free']; cols=np.flatnonzero(f.sum(0)>2); x=abs(g['x'][cols]); up=g['z'][f[:,cols].argmax(0)]; lo=g['z'][f.shape[0]-1-f[::-1][:,cols].argmax(0)]; o=np.argsort(x); gap[s]=(x[o],g1(up[o],6),g1(lo[o],6)); print('gap',x.min().round(1),x.max().round(1),'%.1f mm high'%(up-lo).max())
    arc=lambda x,z: cy-np.sqrt(((r0+2)**2-(.8*(x-pupil[0]))**2-(z-pupil[1])**2).clip(9))      # the way of a lid over the ball
    over=lambda x,z,h: cy-np.sqrt(((r0+h)**2-(x-pupil[0])**2-(z-pupil[1])**2).clip(0))
    def lids(V,kind,N=None,upper=None):
        """where the points of the skin (or, with upper given, of the lashes) go"""
        o=V.copy()
        for s in (1,-1):
            x,U,Lo=gap[s]; i=np.flatnonzero((V[:,0]*s>pupil[0]-24)&(V[:,0]*s<pupil[0]+26)&(V[:,1]<cy+3)&(abs(V[:,2]-pupil[1])<26)); P=V[i]; ax=P[:,0]*s; z=P[:,2]; u=np.interp(ax,x,U); w=np.interp(ax,x,Lo)
            near=ss(x.min()-2.5,x.min()+.5,ax)*ss(x.max()+2.5,x.max()-.5,ax); fade=ss(x.min()-5,x.min()+4,ax)*ss(x.max()+6,x.max()-3,ax); wide=(u-w)*near; is_up=(z>(u+w)/2) if upper is None else upper[i]
            wu=1-ss(-.5,HIGH,z-u) if upper is None else np.ones(len(z)); wl=1-ss(-.5,6.5,w-z) if upper is None else np.ones(len(z))
            if kind in('blink_half','blink'): b=.5 if kind=='blink_half' else 1.; dz=np.where(is_up,-(wide*.9+.35*near)*b*wu,wide*.1*b*wl)
            elif kind=='look_down': dz=np.where(is_up,-np.minimum(2.8*fade,wide*.5)*wu,-.9*fade*wl)
            else: dz=np.where(is_up,1.3*fade*wu,.5*fade*wl)
            q=P.copy(); q[:,2]+=dz; q[:,1]+=arc(ax,q[:,2])-arc(ax,z)
            if N is not None:      # the lid slides over the cornea, not through it
                k=ss(.02,.5,abs(dz))*(N[i][:,1]<-.05)*near*(P[:,1]<over(ax,z,0)+1.5); y=over(ax,q[:,2],BULGE+.5); q[:,1]+=np.minimum(0,y-q[:,1])*k*(y<cy-3)
            o[i]=q
        return o
    # ---- the shade of the lids on the ball: a clear skin before it, dark along the lids
    SV=[];ST=[];SU=[]; shade_=np.zeros((256,1024),'f4')
    for n_,(s,g) in enumerate(((1,got['L']),(-1,got['R']))):
        x,U,Lo=gap[s]; xs=np.linspace(x.min()-.2,x.max()+.2,70); tt=np.linspace(0,1,24); X_,T_=np.meshgrid(xs,tt); u=np.interp(X_,x,U)+.3; w=np.interp(X_,x,Lo)-.25; Z_=u+(w-u)*T_; Y_=over(X_,Z_,BULGE+.12); inner=X_<pupil[0]+join+1.5
        from scipy.interpolate import RegularGridInterpolator as RG; gx=abs(g['x']); od=np.argsort(gx); yy=np.where(g['free'],g['y'],np.nan); fill=np.nanmean(yy); q=RG((g['z'][::-1],gx[od]),np.where(np.isnan(yy),fill,yy)[::-1][:,od],bounds_error=False,fill_value=fill)(np.stack([Z_,X_],-1)); Y_=np.where(inner,np.minimum(Y_,corner(X_,Z_,q)-.15-1.2*ss(join,join+2.5,X_-pupil[0])),Y_)
        k=len(SV) and len(SV[0]); SV.append(np.stack([X_*s,Y_,Z_],-1).reshape(-1,3)); i=(np.arange(23)[:,None]*70+np.arange(69)[None]).ravel(); t=np.vstack([np.stack([i,i+70,i+71],1),np.stack([i,i+71,i+1],1)]); ST.append((t if s>0 else t[:,::-1])+k); SU.append(np.stack([(n_+(X_-xs[0])/(xs[-1]-xs[0])*.98+.01)/2,T_*.98+.01],-1).reshape(-1,2))
        fx=np.linspace(xs[0],xs[-1],512); hu=np.interp(fx,x,U)-np.interp(fx,x,Lo); dt=np.linspace(0,1,256)[:,None]*(hu+.55)[None]-.3; end=np.minimum(fx-xs[0],xs[-1]-fx)[None]; shade_[:,n_*512:(n_+1)*512]=(.60*np.exp(-dt.clip(0)/1.5)+.24*np.exp(-(hu[None]-dt).clip(0)/.8)+.30*np.exp(-end/2.2)).clip(0,.78)
    SV,ST,SU=np.vstack(SV),np.vstack(ST),np.vstack(SU); fn_=np.cross(SV[ST][:,1]-SV[ST][:,0],SV[ST][:,2]-SV[ST][:,0]); ST=np.where((fn_[:,1]>0)[:,None],ST[:,::-1],ST)
    rgba=np.dstack([np.full(shade_.shape,v) for v in (.10,.045,.035)]+[shade_]); back_=lambda k: np.zeros_like(SV)+([0,12,0] if k.startswith('blink') else 0)
    dark_=dict(V=SV,T=ST,N=vnorm(SV,ST),uv=SU,col=None)
    def clear(V,N):
        """the skin round the gap stands clear of the cornea wherever the eye turns"""
        o=V.copy()
        for s in (1,-1):
            x,U,Lo=gap[s]; ax=V[:,0]*s; z=V[:,2]; u=np.interp(ax,x,U); w=np.interp(ax,x,Lo); y=over(ax,z,BULGE+.4); k=ss(x.min()+4,x.min()+9,ax)*ss(x.max()+4,x.max()+1,ax)*(1-ss(1.5,5,z-u))*(1-ss(1.5,5,w-z))*(y<cy-1)*(V[:,1]<over(ax,z,0)+1.2)*(1 if N is None else N[:,1]<-.05); o[:,1]+=np.minimum(0,y-V[:,1])*k
        return o
    NAMES_=['look_up','look_down','blink_half','blink']; fn=F['N']/1000 if abs(F['N']).max()>2 else F['N']; La=c.get('lashes'); q=clear(F['V'],fn); face_=q-F['V']; F['V']=q; print('lid skin lifted at most %.2f mm'%abs(face_).max())
    lash_,upper=None,None
    if La is not None:      # a bust with look.lash "none" has none
        q=clear(La['V'],None); lash_=q-La['V']; La['V']=q
        from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
        _,ib=np.unique(La['V'].round(3),axis=0,return_inverse=True); ib=np.ravel(ib); t=ib[La['T']]; _,l=connected_components(coo_matrix((np.ones(2*len(t)),(np.r_[t[:,0],t[:,1]],np.r_[t[:,1],t[:,2]])),(ib.max()+1,)*2),directed=False); l=l[ib]; mz=np.bincount(l,La['V'][:,2])/np.bincount(l); mx=np.bincount(l,abs(La['V'][:,0]))/np.bincount(l); midz=np.interp(mx,gap[1][0],(gap[1][1]+gap[1][2])/2); upper=(mz>midz)[l]
    # ---- the expressions of the bust: skin and lashes stay clear of the ball, and the shade goes with the lids
    from scipy.spatial import cKDTree
    FE=[k for k in (F['names'] or []) if k.islower()]; feel={k:{} for k in FE}
    def free_of(V,D,N=None):
        q=V+D
        for s in (1,-1):
            x,U,Lo=gap[s]; ax=q[:,0]*s; z=q[:,2]; k=ss(x.min()-2.5,x.min()+.5,ax)*ss(x.max()+2.5,x.max()-.5,ax)*ss(.02,.5,np.linalg.norm(D,axis=1))*(V[:,1]<over(V[:,0]*s,V[:,2],0)+1.5)*(1 if N is None else N[:,1]<-.05); y=over(ax,z,BULGE+.45); q[:,1]+=np.minimum(0,y-q[:,1])*k*(y<cy-3)
        return q-V
    for k in FE:
        D=free_of(F['V'],F['targets'][F['names'].index(k)],fn); feel[k]['face']=D
        if La is not None and k in (La['names'] or []): feel[k]['lashes']=free_of(La['V'],La['targets'][La['names'].index(k)])
        m=np.zeros_like(SV)
        for s in (1,-1):      # how far the edges of the lids go, along the gap
            x,U,Lo=gap[s]; i=np.flatnonzero((SV[:,0]*s>0)); X_=SV[i,0]*s; t=(SU[i,1]-.01)/.98; f=np.flatnonzero((F['V'][:,0]*s>x.min()-4)&(F['V'][:,0]*s<x.max()+4)&(fn[:,1]<-.05)&(F['V'][:,1]<cy)&(abs(F['V'][:,2]-pupil[1])<22)); P=F['V'][f]; e=[]
            for line,up in ((U,1),(Lo,-1)): z=np.interp(P[:,0]*s,x,line); g=f[((P[:,2]-z)*up>-.3)&((P[:,2]-z)*up<1.6)]; r=np.linspace(x.min(),x.max(),60); w=np.exp(-((r[:,None]-F['V'][g,0]*s)/1.2)**2)+1e-9; e.append(np.interp(X_,r,(w*D[g,2]).sum(1)/w.sum(1)))
            dz=e[0]*(1-t)+e[1]*t; m[i,2]=dz; m[i,1]=over(X_,SV[i,2]+dz,0)-over(X_,SV[i,2],0)
        feel[k]['shade']=m
    out=dict(feel=feel,shade=dark_,shade_picture=(rgba*255+.5).astype('u1'),shade_moves=[(lids(SV,k)-SV)*(SU[:,1:]<.5) if k=='look_down' else back_(k) for k in NAMES_],ball=ball,picture=(pic*255+.5).astype('u1'),corner=K,corner_picture=(pt.clip(0,1)*255+.5).astype('u1'),names=NAMES_,face_fix=face_,lash_fix=lash_,face=[lids(F['V'],k,fn)-F['V'] for k in NAMES_],lashes=None if La is None else [lids(La['V'],k,None,upper)-La['V'] for k in NAMES_],centre=CC[1],r=r0,iris=RI)
    if 'lashes' in CFG:      # strips with a picture of fine hairs in place of the bust's hairs
        import lashes
        def edge(s_,x,z): g=got['L' if s_>0 else 'R']; gx=abs(g['x']); od=np.argsort(gx); q=np.where(g['yf']<900,g['yf'],np.nan); i=np.searchsorted(gx[od],x).clip(0,len(gx)-1); r=((g['z'][0]-z)/PX).round().astype(int).clip(0,len(g['z'])-1); y=np.array([np.nanmedian(q[max(0,b-3):b+4,od][:,max(0,a-3):a+4]) for a,b in zip(i,r)]); return np.fmin(y,over(x,z,BULGE+.4))
        near_=np.flatnonzero((fn[:,1]<-.05)&(F['V'][:,1]<cy)&(abs(F['V'][:,2]-pupil[1])<26)); tree=cKDTree(F['V'][near_])
        def moves(V,kind,N=None,upper=None):
            if kind not in feel: return lids(V,kind,N,upper)
            d,i=tree.query(V,6); w=1/(d+.3); return V+(feel[kind]['face'][near_][i]*(w/w.sum(1,keepdims=True))[...,None]).sum(1)
        own_=lashes.make(gap,edge,moves,NAMES_+FE,CFG['lashes']); out['own_lashes']=own_
        for k,d in zip(FE,own_['moves'][len(NAMES_):]): feel[k]['lashes']=d
        own_['moves']=own_['moves'][:len(NAMES_)]; out['own_lashes']['gap']=gap; Image.fromarray(out['own_lashes']['picture']).save('tex_lashes.png')
    pickle.dump(out,open('eyes.pkl','wb')); Image.fromarray(out['picture']).save('tex_eye.png'); print('lids move at most',{k:round(float(np.linalg.norm(d,axis=1).max()),1) for k,d in zip(NAMES_,out['face'])},'mm;','no lashes' if upper is None else 'upper lashes %.2f'%upper.mean())
