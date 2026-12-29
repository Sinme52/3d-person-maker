"""jacket and trousers as one layer: the body is puffed up, pulled over the drawn outlines, then its folds follow the drawn surface directions -> l1b.npz"""
from deform import *; import time
V,F=dummy(); k=CFG['k']; C=CFG['suit']; z=V[:,2]; arm=is_arm(V); keep=(z<C['top'])&(z>C['hem']-22)&~(arm&(z<C['wrist'])); f=keep[F].all(1); ids=np.unique(F[f]); new=-np.ones(len(V),int); new[ids]=np.arange(len(ids)); F1=new[F[f]]; T=tri(F1); V1=V[ids]; a=arm[ids]; n=len(V1); z=V1[:,2]; print(n,'points')
E=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); A=coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(n,n)).tocsr(); A.data[:]=1; A=diags(1/np.asarray(A.sum(1)).ravel())@A
u,c=np.unique(np.sort(E,1),axis=0,return_counts=True); bd=np.zeros(n,bool); bd[u[c==1].ravel()]=1
def smooth(P,m,lam=.9):
    for _ in range(m): Q=P+lam*(A@P-P); Q[bd]=P[bd]; P=Q
    return P
P=smooth(V1,40); Q=smooth(P,200); x=abs(V1[:,0]); w=(ss(600*k,760*k,z)*ss(1420*k,1360*k,z)*(1-ss(90*k,170*k,x)))[:,None]; P=P*(1-w)+Q*w
puff=np.interp(z,[C['hem'],C['hem']+120,500*k,760*k,900*k,1100*k,1400*k,C['top']],C['puff']); puff=np.where(a,C['sleeve'],puff)
d=smooth(vnorm(P,T)*puff[:,None],60); P=P+d; P=smooth(P,10)
S=load(); t=time.time()
def use(V,s): return (V[:,2]<np.where(abs(V[:,0])>C['shoulder'],C['top']-10,C['collar']))&(V[:,2]>C['hem']-4)
B=coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(n,n)).tocsc(); B.data[:]=1; L=diags(np.asarray(B.sum(1)).ravel())-B; D1=diags(1/L.diagonal())@L; LL=(D1.T@D1).tocsc()
for it in range(6):
    K,D=rims(P,T,S,use,arm=a); h=np.where(z>C['top']-12,5.,2e-7)+K*.02; P=P+splu((LL+diags(h)+1e-5*L).tocsc(),permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True),diag_pivot_thresh=0.).solve(D*.02); q=K>0; print(it,'rim',q.sum(),'off mm %.2f'%np.linalg.norm(D[q]/K[q,None],axis=1).mean(),'%.0fs'%(time.time()-t),flush=True)
P0=P.copy(); np.savez('l1a.npz',P=P,T=T,F=F1,V0=V1,arm=a,ids=ids)
def tm(mid,s): return ss(C['hem']-2,C['hem']+6,mid[:,2])*np.where(np.abs(mid[:,0])>C['shoulder'],1,ss(C['collar']+20,C['collar']-10,mid[:,2]))
for it in range(5):
    E_=aim(P,T,S,.9 if it<4 else 1,tm,arm=a); K,D=rims(P,T,S,use,reach=14,arm=a); tie=2.5e-3*np.ones(n); tie[z>C['top']-12]=.05; P=solver(P,T,tie+K*.15,tie[:,None]*P+.15*(K[:,None]*P+D),E_); print(it,'%.0fs'%(time.time()-t),flush=True)
np.savez('l1b.npz',P=P,T=T,F=F1,V0=V1,arm=a,ids=ids)
for nm,p in (('l1a',P0),('l1b',P)):
    o=np.hstack([view([(p,T,(.75,.72,.7))],s,1.,(-560,560,100,1580))[0] for s in VS]); save(o,nm+'.png')
