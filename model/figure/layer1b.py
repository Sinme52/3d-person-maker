"""then its folds follow the drawn surface directions"""
from deform import *
z=np.load('l1a.npz'); P,T,arm=z['P'],z['T'],z['arm']; S=load()
def use(V,s):
    zz=V[:,2]; ok=(zz<np.where(abs(V[:,0])>75,1450,1395))&(zz>100)
    if s in('left','right'): return ok&~arm&((zz>1095)|(zz<632))
    return ok&(arm|(zz>1095)|(zz<632))
def tm(mid,s):
    a=is_arm(mid); zz=mid[:,2]; body=ss(1092,1100,zz)+ss(640,630,zz)*ss(90,110,zz)
    if s in ('left','right'):      # body behind the arm is not seen, skirt region is another layer
        return np.where(a,1.,body)
    return np.where(a,ss(868,874,zz),body)
t=time.time()
for it in range(5):
    E=aim(P,T,S,.9 if it<4 else 1,tm); K,D=rims(P,T,S,use,reach=12); tie=2.5e-3*np.ones(len(P)); tie[P[:,2]>1440]=.05; dia=tie+K*.15; P=solver(P,T,dia,tie[:,None]*P+.15*(K[:,None]*P+D),E); print(it,'%.0fs'%(time.time()-t),flush=True)
np.savez('l1b.npz',P=P,T=T,F=z['F'],V0=z['V0'],arm=arm,ids=z['ids'])
