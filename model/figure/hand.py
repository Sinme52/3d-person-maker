"""lay the hand of the body over the drawn hand"""
from deform import *
from scipy.optimize import minimize
V,F=dummy(); T=tri(F); D=panels('img/design.jpg')
sk={}
for s in ('front','left','back'):
    l=rgb2lab(D[s]); g_=CFG.get('handlab',[22,85,9,99,10,99]); m=(fg(D[s]) if 'handlab' in CFG else True)&(l[...,0]>g_[0])&(l[...,0]<g_[1])&(l[...,1]>g_[2])&(l[...,1]<g_[3])&(l[...,2]>g_[4])&(l[...,2]<g_[5]); m[:1010]=0; m[1240:]=0; m=binary_opening(m,iterations=2)
    if s=='front': m[:,:900]=0      # her left hand
    if s=='back': m[:,420:]=0
    n,_=label(m); c=np.bincount(n.ravel()); c[0]=0; sk[s]=binary_fill_holes(n==c.argmax()); r=np.argwhere(sk[s]); print(s,r.min(0),r.max(0))
i=np.flatnonzero((V[:,0]>0)&is_arm(V)&(V[:,2]<960*CFG['k'])); H=V[i]; c0=np.array([370,0,870.])*CFG['k']; low=H[:,2]<872*CFG['k']+CFG.get('handlow',0)
Tn=-np.ones(len(V),int); Tn[i]=np.arange(len(i)); TH=Tn[T[(Tn[T]>=0).all(1)]]
from scipy.spatial.transform import Rotation as Ro
def move(p,Q): return (Q-c0)@Ro.from_rotvec(p[3:6]).as_matrix().T*p[6]+c0+p[:3]
f={s:gf((edt(~m)-edt(m)).astype('f4'),1) for s,m in sk.items()}
def cost(p,full=False):
    P=move(p,H); e=0; q_={}
    for s in sk:
        q=pix(P[low],s); v=samp(f[s],q); e+=np.mean(np.maximum(v,0).clip(0,30)**1)      # nothing outside
        # every drawn outline pixel is reached
        m=sk[s]; 
        if s not in ed: ed[s]=np.argwhere(m&(edt(m)<1.6)&(np.arange(m.shape[0])[:,None]>1075))[::4][:,::-1]+.5
        from scipy.spatial import cKDTree
        d=cKDTree(q).query(ed[s])[0]; e+=np.minimum(d,30).mean(); q_[s]=(np.maximum(v,0).mean(),d.mean())
    return q_ if full else e
ed={}; p=np.r_[0,0,0,0,0,0,1.]; print(cost(p,True))
best=None
for z0 in (0,):
    r=minimize(cost,p,method='Powell',options=dict(maxiter=6,xtol=1e-3,ftol=1e-4),bounds=[(-60,60)]*3+[(-.15,.15)]*3+[tuple(CFG.get('handscale',(1.,1.0001)))]); print(r.fun,r.x.round(3)); p=r.x
print(cost(p,True)); np.savez('hand.npz',V=move(p,H),T=TH,p=p,ids=i)
o=[]
for s in ('front','left','back'):
    im=D[s].copy(); I,_=draw(move(p,H),TH,s); m=I>=0; e=m^binary_opening(m,iterations=0)|(m&(edt(m)<1.5)); im[m]=im[m]*.7+np.array([0,.3,0]); y,x=np.argwhere(sk[s]).mean(0).astype(int); o.append(im[y-170:y+130,x-150:x+150])
save(np.kron(np.hstack(o),np.ones((2,2,1))),'a.png')
