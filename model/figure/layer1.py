"""the body moves onto the drawn outlines: coat, trousers and feet as one layer"""
from deform import *
from concurrent.futures import ThreadPoolExecutor
b=np.load('body0.npz'); V=b['V'].astype(float); F=b['F']; V=V*1.02+[0,20,18]
z=V[:,2]; arm=is_arm(V); hand=arm&(z<850); keep=(z<1462)&~hand
f=keep[F].all(1); F1=F[f]; ids=np.unique(F1); new=-np.ones(len(V),int); new[ids]=np.arange(len(ids)); F1=new[F1]; V1=V[ids]; T=tri(F1); print(len(V1))
def smooth(P,T,n,lam=.9):
    E=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); E=np.vstack([E,E[:,::-1]]); A=coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),(len(P),)*2).tocsr(); A.data[:]=1; d=np.asarray(A.sum(1)).ravel(); A=diags(1/d)@A
    bd=np.zeros(len(P),bool); k,c=np.unique(np.sort(np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1),axis=0,return_counts=True); bd[k[c==1].ravel()]=1
    for _ in range(n): Q=P+lam*(A@P-P); Q[bd]=P[bd]; P=Q
    return P
z=V1[:,2]; a=is_arm(V1); Q=smooth(V1,T,500); Q8=smooth(V1,T,60)
x=abs(V1[:,0]); trunk=ss(560,720,z)*ss(1420,1370,z)*(1-ss(70,150,x-ss(1280,1200,z)*100))
P=V1*(1-trunk[:,None])+Q*trunk[:,None]
w=np.maximum(ss(100,60,z),ss(-60,-90,V1[:,1])*ss(150,100,z))[:,None]; P=P*(1-w)+Q*w
w=(~a*ss(720,560,z)*ss(60,100,z)*.8+a*.8)[:,None]; P=P*(1-w)+Q8*w
P=smooth(P,T,8); P=P+vnorm(P,T)*(8*ss(1465,1420,z))[:,None]
S=load(); V0=P.copy()
def use(V,s):
    zz=V[:,2]; ok=(zz<np.where(abs(V[:,0])>75,1450,1395))&(zz>100)
    if s in('left','right'): return ok&~a&((zz>1095)|(zz<632))
    return ok&(a|(zz>1095)|(zz<632))
t=time.time()
rr,cc,ww=cot(P,T); r,c,w_=map(np.concatenate,(rr,cc,ww)); n=len(P); w_=np.ones(len(w_)); L=coo_matrix((np.r_[w_,w_,-w_,-w_],(np.r_[r,c,r,c],np.r_[r,c,c,r])),(n,n)).tocsc(); L=diags(1/L.diagonal())@L; LL=(L.T@L).tocsc()
for it in range(5):
    K,D=rims(P,T,S,use); h=np.where(z>1455,5.,2e-7)+K*.02
    lu=splu(LL+L.T@L*0+diags(h).tocsc()+ 1e-5*coo_matrix((np.r_[w_,w_,-w_,-w_],(np.r_[r,c,r,c],np.r_[r,c,c,r])),(n,n)).tocsc(),permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True),diag_pivot_thresh=0.); P=P+lu.solve(D*.02)
    k=K>0; print(it,'rim',k.sum(),'off mm %.2f'%np.linalg.norm(D[k]/K[k,None],axis=1).mean(),'%.0fs'%(time.time()-t),flush=True)
np.savez('l1a.npz',P=P,T=T,F=F1,V0=V1,arm=a,ids=ids)
