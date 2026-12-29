"""an evening dress as one tube round the body (bodice and flared skirt), two straps and a pair of pumps, all from the measures "gown" and "shoe" in char.json -> gown.pkl
the body shape under the bodice is bridged, as firm cloth does; the skirt never lies closer than the hips above it"""
from cloth import *; from scipy.ndimage import gaussian_filter1d as g1, map_coordinates as mc; from skimage.measure import marching_cubes
G=CFG['gown']; V,F=dummy(); T=tri(F); arm=is_arm(V); NU,NV=G.get('grid',[480,340])
ln=lambda q,x: np.interp(x,*np.array(q,float).T)
# ---- distance of the torso from an upright axis, by direction and height
YC=lambda z: ln(G['axis'],z); zs=np.arange(G['hem']-40,G['top']+60,3.); th=np.linspace(0,2*np.pi,NU,endpoint=False)      # 0 in front, a quarter turn is her left side
def polar(P,T,zs):
    """largest distance in every direction, slice by slice"""
    a=P[T]; R=np.full((len(zs),NU),np.nan); lo,hi=a[...,2].min(1),a[...,2].max(1)
    for k,z in enumerate(zs):
        t=a[(lo<z)&(hi>=z)]; 
        if len(t)<3: continue
        s=[]
        for i in range(3):
            p,q=t[:,i],t[:,(i+1)%3]; m=(p[:,2]<z)!=(q[:,2]<z); f=((z-p[:,2])/(q[:,2]-p[:,2]+1e-12))[:,None]; s.append(np.where(m[:,None],p+(q-p)*f,np.nan))
        s=np.stack(s,1); ok=~np.isnan(s[...,0]); seg=s[ok].reshape(-1,2,3); u=np.linspace(0,1,6)[:,None,None]; w=(seg[:,0]*(1-u)+seg[:,1]*u).reshape(-1,3); d=w[:,:2]-[0,YC(z)]; an=np.arctan2(d[:,0],-d[:,1])%(2*np.pi); r=np.hypot(*d.T); b=(an/(2*np.pi)*NU).round().astype(int)%NU; o=np.argsort(r); row=np.full(NU,np.nan); row[b[o]]=r[o]
        g=~np.isnan(row); x=np.arange(NU); R[k]=np.interp(x,np.r_[x[g]-NU,x[g],x[g]+NU],np.tile(row[g],3))
    return R
body=~arm&(V[:,2]>G['hem']-60); R=polar(V,T[body[T].all(1)],zs)
def bridge(R,z0,w):
    """the cloth spans the hollows of every slice: its convex hull, seen from the axis"""
    from scipy.spatial import ConvexHull
    O=R.copy()
    for k,z in enumerate(zs):
        if np.isnan(R[k]).any(): continue
        p=np.c_[R[k]*np.sin(th),-R[k]*np.cos(th)]; h=p[ConvexHull(p).vertices]; h2=np.roll(h,-1,0); e=h2-h; d=np.c_[np.sin(th),-np.cos(th)]; den=d[:,:1]*e[:,1]-d[:,1:]*e[:,0]; t=(h[:,0]*e[:,1]-h[:,1]*e[:,0])/np.where(abs(den)<1e-9,1e-9,den); t=np.where(t>0,t,1e9).min(1); O[k]=np.maximum(R[k],R[k]*(1-w(z))+t*w(z))
    return O
H=bridge(R,None,lambda z: G.get('bridge',.8)); H=np.where(np.isnan(H),np.nanmin(H),H); H=np.stack([g1(H[:,i],4.) for i in range(NU)],1); H=np.maximum(g1(H,3.,axis=1,mode='wrap'),R)      # firm cloth, but never inside the body
ease=G.get('ease',2.2); S=H+ease; zw=G['waist']
# ---- the skirt falls from the hips and flares
D=np.empty_like(S); D[-1]=S[-1]; fl=lambda z: ln(G['flare'],z)      # millimetres outwards for each millimetre down
for k in range(len(zs)-2,-1,-1): D[k]=np.maximum(S[k],D[k+1]+fl(zs[k])*3.) if zs[k]<zw else S[k]
D=g1(D,5.,axis=0); D=np.where((zs<zw)[:,None],g1(D,9.,axis=1,mode='wrap'),D); D=np.maximum(D,R+ease*.8)
rng=np.random.default_rng(G.get('seed',4)); n=G['folds'][0]; c=(np.arange(n)+rng.uniform(-.22,.22,n))/n*2*np.pi; wd=rng.uniform(.75,1.2,n)*np.pi/n; am=rng.uniform(.55,1.,n); z0=rng.uniform(zw-190,zw-90,n); f=np.zeros_like(D)
for c_,w_,a_,q in zip(c,wd,am,z0):
    d=(th-c_+np.pi)%(2*np.pi)-np.pi; f+=a_*np.exp(-(d/(w_*.62))**2)*(np.clip((q-zs)/(q-G['hem']),0,1)**1.25)[:,None]
f-=f.mean(1,keepdims=True); D=D+f*G['folds'][1]; D=np.maximum(D,H*(zs[:,None]>G['hem']+60)+ease*.8)
# ---- the tube: rows from the neckline to the hem
top=ln([[0,G['neck'][0]-2],[.4,G['neck'][0]],[.78,G['neck'][0]-1],[1.0,G['neck'][0]-12],[.5*np.pi-.3,G['neck'][1]+7],[.5*np.pi,G['neck'][1]],[.5*np.pi+.35,G['neck'][1]-4],[np.pi,G['neck'][2]]],np.minimum(th,2*np.pi-th)); top=g1(top,6.,mode='wrap')
t=np.linspace(0,1,NV); ZG=top[None]*(1-t[:,None])+G['hem']*t[:,None]; at=lambda A,z,i: mc(A,[(z-zs[0])/3.,i],order=1,mode='nearest'); I=np.tile(np.arange(NU),(NV,1)); RG=at(D,ZG.ravel(),I.ravel()).reshape(NV,NU)
P=np.stack([RG*np.sin(th),YC(ZG)-RG*np.cos(th),ZG],-1); g=np.arange(NV*NU).reshape(NV,NU); q=np.roll(g,-1,1); TG=np.vstack([np.stack([g[:-1],g[1:],q[1:]],-1).reshape(-1,3),np.stack([g[:-1],q[1:],q[:-1]],-1).reshape(-1,3)]); W=P.reshape(-1,3)
if (vnorm(W,TG)*(W-np.c_[0*W[:,0],YC(W[:,2]),W[:,2]])).sum()<0: TG=TG[:,::-1]
UV=np.stack([I/NU,1-np.repeat(t[:,None],NU,1)],-1)
# ---- straps over the shoulders, on the skin
def strap(x0,x1,w=G['strap'][2]/2):
    """ribbon from the front edge at x0 over the shoulder to the back edge at x1; as points of the middle line with the skin's direction"""
    B=V[~arm|(V[:,2]>1300)]; BN=vnorm(V,T)[~arm|(V[:,2]>1300)]; tr=cKDTree(B); zf,zb=G['neck'][0]-6,G['neck'][2]-6; k=(B[:,0]>min(x0,x1)-30)&(B[:,0]<max(x0,x1)+30)&(B[:,2]>min(zf,zb)-20); K=B[k]; cy,cz=YC(1330)+8,G['neck'][2]-60.; an=np.arctan2(K[:,2]-cz,-(K[:,1]-cy)); a=np.linspace(np.arctan2(zf-cz,cy-K[abs(K[:,2]-zf)<8][:,1].min()),np.arctan2(zb-cz,cy-K[abs(K[:,2]-zb)<8][:,1].max()),90); x=x0+(x1-x0)*ss(0,1,np.linspace(0,1,90)); C=[]
    for a_,x_ in zip(a,x):
        d=np.hypot((an-a_)*150,(K[:,0]-x_)*1.); m=np.argsort(d)[:14]; r=np.hypot(K[m,1]-cy,K[m,2]-cz).mean(); C.append([x_,cy-r*np.cos(a_),cz+r*np.sin(a_)])
    C=np.array(C)
    for _ in range(6): C[1:-1]=.5*C[1:-1]+.25*(C[2:]+C[:-2])
    d,i=tr.query(C,12); N=nz(BN[i].mean(1)); 
    for _ in range(8): N[1:-1]=nz(.5*N[1:-1]+.25*(N[2:]+N[:-2]))
    C=C+N*np.maximum(0,1.3-np.einsum('ijk,ik->ij',C[:,None]-B[i],N).min(1))[:,None]*1.; tn=nz(np.gradient(C,axis=0)); S_=nz(np.cross(tn,N)); h=.8; prof=[(-w,-h),(-w,h*.6),(-w*.92,h),(0,h*1.25),(w*.92,h),(w,h*.6),(w,-h),(0,-h)]; V_=np.concatenate([C+S_*a_+N*(b_+h) for a_,b_ in prof]); m=len(C); T_=[]
    for r in range(len(prof)):
        a_=np.arange(m-1)+r*m; b_=np.arange(m-1)+(r+1)%len(prof)*m; T_+=[np.stack([a_,a_+1,b_+1],1),np.stack([a_,b_+1,b_],1)]
    T_=np.vstack(T_); o=V_-np.tile(C+N*h,(len(prof),1)); return V_,(T_ if (vnorm(V_,T_)*o).sum()>0 else T_[:,::-1])
SL=strap(*G['strap'][:2])
# ---- pumps: the foot, its toes run together, a little larger, cut out for the instep
Q=CFG['shoe']; J=json.load(open('pose.json'))['joints']; fo=(V[:,0]>0)&(V[:,2]<J['foot'][2]+60)&~arm; P_=V[fo]; an,ba=np.array(J['foot']),np.array(J['toe']); e=nz((ba-an)*[1,1,0]); side=np.cross(Z,e); side=side*np.sign(side[0]); tip=(P_@e).max(); loc=lambda P: np.stack([tip-P@e,(P-ba)@side,P[...,2]],-1)      # s from the tip of the toes back, c outwards, z
h=1.6; L=loc(P_); lo=L.min(0)-[Q['point']+14,14,12]; hi=L.max(0)+14; hi[2]=J['foot'][2]+40; gr=[np.arange(a,b,h) for a,b in zip(lo,hi)]; A3=np.meshgrid(*gr,indexing='ij'); tt=T[fo[T].all(1)]; mp=-np.ones(len(V),int); mp[fo]=np.arange(fo.sum()); tt=mp[tt]
occ=np.zeros(A3[0].shape,bool); LT=L[tt]      # solid foot: columns across, between the outermost skin on each z, s
from util import raster
def fill():
    # height of top and underside of the foot seen from above
    p=np.stack([(L[:,1]-lo[1])/h,(L[:,0]-lo[0])/h],-1); n_,m_=occ.shape[0],occ.shape[1]; I1,B1=raster(p,tt,m_,n_,L[:,2]); I2,B2=raster(p,tt,m_,n_,-L[:,2]); zt=np.where(I1>=0,(L[:,2][tt[I1]]*B1).sum(-1),-1e9); zb=np.where(I2>=0,(L[:,2][tt[I2]]*B2).sum(-1),1e9); return zt,zb
zt,zb=fill(); occ=(A3[2]<=zt[...,None])&(A3[2]>=zb[...,None]); sd=(edt(occ)-edt(~occ))*h
from scipy.ndimage import grey_closing, binary_closing
pad=12; oc=np.pad(occ,pad); oc=binary_closing(oc,iterations=8)[pad:-pad,pad:-pad,pad:-pad]; s_,c_,z_=A3; near=ss(95,55,s_); solid=np.where(near>.5,oc,occ)
# a soft almond point in front of the toes
to=L[(L[:,0]<26)]; cm=to[:,1].mean(); zm=to[:,2].max()*.52; hw=(to[:,1].max()-to[:,1].min())/2; pt=Q['point']; u=(24-s_)/(24+pt); w_=hw*np.sqrt((1-u.clip(0,1)**1.7).clip(0)); ht=(to[:,2].max()*.60)*np.sqrt((1-u.clip(0,1)**2.2).clip(0)); cone=(u>=0)&(u<1)&((abs((c_-cm*(1-u*.35))/w_.clip(.1))**2.2+abs((z_-zm)/ht.clip(.1))**2.2)<1); solid=solid|cone; rd=Q.get('round',18)/h; pad=int(rd)+3; big=np.pad(solid,pad); big=edt(edt(~big)<=rd)>rd; big=big[pad:-pad,pad:-pad,pad:-pad]; solid=np.where(s_<Q['throat'][0]+45,big|solid,solid)      # leather lies tight over the hollows between the toes
sd=gf((edt(solid)-edt(~solid)).astype('f4')*h,1.7); vv,ff,_,_=marching_cubes(-sd,Q.get('leather',2.0)); vv=vv*h+lo; TS=ff; back=lambda q: (tip-q[:,:1])*e+q[:,1:2]*side+(ba@side)*side*0+q[:,2:]*Z+((ba@side)*side)
VS_=back(vv); 
if (vnorm(VS_,TS)*(VS_-VS_.mean(0))).sum()<0: TS=TS[:,::-1]
under=lambda s: np.interp(s,sg,ug); sg=np.arange(-pt,L[:,0].max()+3,4.); ug=np.array([np.min(vv[abs(vv[:,0]-s)<4][:,2]) if (abs(vv[:,0]-s)<4).any() else np.nan for s in sg]); ug=np.interp(sg,sg[~np.isnan(ug)],ug[~np.isnan(ug)]); ug=g1(ug,4.); cs_=g1(np.array([vv[abs(vv[:,0]-s)<4][:,1].mean() if (abs(vv[:,0]-s)<4).any() else cm for s in sg]),3.); end=L[:,0].max()
edge=lambda s: under(s)+np.interp(s,*np.array(Q['side'],float).T); a_=edge(vv[:,0])-vv[:,2]; c0=np.interp(vv[:,0],sg,cs_); b_=Q['throat'][0]+Q['throat'][1]*((vv[:,1]-c0)/36)**2-vv[:,0]; k_=9.; m_=np.clip(.5+.5*(a_-b_)/k_,0,1); keep=b_*(1-m_)+a_*m_+k_*m_*(1-m_); U,TU=clip(VS_,TS,keep); U,TU=biggest(U,TU)
lp=[l for l in loops(TU) if len(l)>40][0]; nU=vnorm(U,TU); U,TU=hem(U,TU,lp,[-nU[lp]*.9+[0,0,.5],-nU[lp]*1.9+[0,0,-.4],-nU[lp]*2.2+[0,0,-9.]])
# the sole follows the underside, 3 mm thick; the heel runs from the seat to the ground
SV,ST=[],[]; sw=[]
for s in sg:
    k=(abs(vv[:,0]-s)<4)&(vv[:,2]<under(s)+12); c1=vv[k][:,1] if k.any() else np.array([cm,cm]); sw.append((c1.min()+3.2,c1.max()-3.2))
sw=np.array(sw); sw=np.stack([g1(sw[:,0],3.),g1(sw[:,1],3.)],1); en=lambda a: np.sqrt(np.clip(1-(1-np.clip(a/20,0,1))**2,0,1)); f_=np.minimum(en(sg-sg[0]+.5),en(sg[-1]-sg+.5))[:,None]; sw=sw.mean(1,keepdims=True)*(1-f_)+sw*f_; thick=Q.get('sole',3.2); m=17; uu=np.linspace(-1,1,m); rows=[]
for s,(a,b) in zip(sg,sw): c1=(a+b)/2+(b-a)/2*np.sign(uu)*abs(uu)**.8; rows.append(np.stack([np.full(m,s),c1,np.full(m,under(s))+1.2+2.6*abs(uu)**4],-1))
A_=np.array(rows); lowr=A_.copy(); lowr[...,2]-=thick+1.2*(1-abs(uu)**6); n_=len(sg); gg=np.arange(n_*m).reshape(n_,m); quad=lambda g_: np.vstack([np.stack([g_[:-1,:-1],g_[1:,:-1],g_[1:,1:]],-1).reshape(-1,3),np.stack([g_[:-1,:-1],g_[1:,1:],g_[:-1,1:]],-1).reshape(-1,3)]); top_,bot=quad(gg),quad(gg)[:,::-1]+n_*m; rim=np.r_[gg[0],gg[1:,-1],gg[-1,::-1][1:],gg[1:-1,0][::-1]]; r2=np.roll(rim,-1); sidef=np.vstack([np.stack([rim,r2,r2+n_*m],1),np.stack([rim,r2+n_*m,rim+n_*m],1)]); SO=back(np.vstack([A_.reshape(-1,3),lowr.reshape(-1,3)])); TSO=np.vstack([top_,bot,sidef])
def out(Vx,Tx):
    a=Vx[Tx]; return Tx if np.einsum('ij,ij->i',a[:,0],np.cross(a[:,1],a[:,2])).sum()>0 else Tx[:,::-1]
TSO=out(SO-SO.mean(0),TSO)
ground=min(SO[:,2].min(),0.); hs,hc=Q['heel'],None; k=(sg>end-46)&(sg<end-4); cc=sw[k].mean(); rr=np.linspace(0,1,26); ring=np.linspace(0,2*np.pi,28,endpoint=False); HV=[]; base=under(end-22)-1.
for r in rr:
    a=hs[0]*(1-r)**1.6+hs[1]*(1-(1-r)**1.6); b=hs[2]*(1-r)**1.6+hs[3]*(1-(1-r)**1.6); s0=end-Q.get('set',21)+ (Q.get('lean',4))*r*0; z=base*(1-r)+ground*r; cs,sn=np.cos(ring),np.sin(ring); px=np.sign(cs)*abs(cs)**.8*a/2; py=np.sign(sn)*abs(sn)**.8*b/2; zz_=z+(under(s0+px)-under(end-22))*(1-r)**2; HV.append(np.stack([s0+px,cc+py,zz_],-1))
HV=np.array(HV); m=len(ring); gg=np.arange(len(rr)*m).reshape(len(rr),m); q2=np.roll(gg,-1,1); TH=np.vstack([np.stack([gg[:-1],gg[1:],q2[1:]],-1).reshape(-1,3),np.stack([gg[:-1],q2[1:],q2[:-1]],-1).reshape(-1,3)]); cap=gg[-1]; TH=np.vstack([TH,np.stack([np.full(m-2,cap[0]),cap[1:-1],cap[2:]],1)]); HE=back(HV.reshape(-1,3)); TH=out(HE-HE.mean(0),TH)
# ---- what cloth and leather hide of the skin: millimetres inside, point by point
az=np.arctan2(V[:,0],-(V[:,1]-YC(V[:,2])))%(2*np.pi); tz=np.interp(az,np.r_[th,2*np.pi],np.r_[top,top[0]]); hid=np.where(arm,-50,np.minimum(tz-V[:,2]-15,V[:,2]-G['hem']-95)); q_=loc(V*[1,1,1]*np.c_[np.where(V[:,0]<0,-1,1),np.ones((len(V),2))]); a_=edge(q_[:,0])-q_[:,2]; b_=Q['throat'][0]+Q['throat'][1]*((q_[:,1]-np.interp(q_[:,0],sg,cs_))/36)**2-q_[:,0]; hs_=np.where((V[:,2]<J['foot'][2]+60)&~arm,np.maximum(a_,b_)-7,-50); hid=np.maximum(hid,hs_)
# edges turned in, and a petticoat that closes the skirt round the knees
ls=[g[0],g[-1]]; r_=nz((W-np.c_[0*W[:,0],YC(W[:,2]),W[:,2]])*[1,1,0]); W2,T2=W,TG
for l,z_ in ((g[0],-1),(g[-1],1)):
    el=set(map(tuple,np.vstack([TG[:,[0,1]],TG[:,[1,2]],TG[:,[2,0]]]))); l=l if (l[0],l[1]) in el else l[::-1]; col=l%NU
    def row(dz,inset): z=W[l][:,2]+dz; r=at(D,z,col.astype(float))-inset; return np.stack([r*np.sin(th[col]),YC(z)-r*np.cos(th[col]),z],-1)-W[l]
    W2,T2=hem(W2,T2,l,[row(.35*-z_,.5),row(0,1.2)]+[row(z_*a,1.7 if z_<0 else 2.2) for a in ((5,13) if z_<0 else (8,17,26))])
pr=[]; hz=G['hem']
for z_,k in ((30,.955),(70,.95),(96,.90),(106,.7),(109,.4),(110,.02)): i=np.arange(0,NU,4); rr_=at(D,np.full(len(i),hz+z_*1.),i.astype(float))*k; pr.append(np.stack([rr_*np.sin(th[i]),YC(hz+z_)-rr_*np.cos(th[i]),np.full(len(i),hz+z_)],-1))
pr=np.array(pr); a_,b_=pr.shape[:2]; gp=np.arange(a_*b_).reshape(a_,b_); qp=np.roll(gp,-1,1); TP=np.vstack([np.stack([gp[:-1],gp[1:],qp[1:]],-1).reshape(-1,3),np.stack([gp[:-1],qp[1:],qp[:-1]],-1).reshape(-1,3)]); PV=pr.reshape(-1,3); TP=TP if (vnorm(PV,TP)[:,2]).sum()<0 else TP[:,::-1]      # seen from below
print('dress',W.shape,'half width at the hem %.0f'%RG[-1].mean(),'shoe',len(TU),'ground %.1f'%ground)
pickle.dump(dict(dress=(W2,T2),petticoat=(PV,TP),hidden=hid,grid=(NV,NU),axis=G['axis'],strap=SL,foot=dict(e=e,side=side,ba=ba,tip=tip,sg=sg,ug=ug,cs=cs_),shoe=(U,TU),sole=(SO,TSO),heel=(HE,TH)),open('gown.pkl','wb'))
if __name__=='__main__':
    from gownparts import PC
    skin=(V,T[(V[T][:,:,2]<CFG['neck']).all(1)],(.8,.62,.52)); ms=[skin]+PC(); save(np.hstack([view(ms,s,1.,(-560,560,-10,1760))[0] for s in ('front','left','back')]),'gown.png'); save(np.hstack([view(ms,s,.25,b)[0] for s,b in (('front',(-160,160,-10,200)),('left',(-150,220,-10,200)),('back',(-160,160,-10,200)))]),'shoe.png'); save(np.hstack([view(ms,s,.5,(-300,300,1080,1500))[0] for s in ('front','left','back')]),'bodice.png')
