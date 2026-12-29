"""first layer: the dummy pulled over the outlines and the surface directions of the drawing"""
from align import *
from kit import laplace, smoothstep as ss
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.ndimage import gaussian_filter as gf
import time
VS=('front','left','back','right')
DZ,DYL=CFG.get('shift',(-5.,-5.))      # drawing -> figure, from what masks.py prints
def load(design='img/design.jpg',nrm='nrm.npz'):
    z=np.load(nrm); D=panels(design); S={}
    for i,s in enumerate(('front','left','back')):
        m=np.load(f'mask_{s}.npy') if design=='img/design.jpg' else fg(D[s]); S[s]=dict(img=D[s],mask=m,N=z['N'][i].transpose(1,2,0),f=gf((edt(~m)-edt(m)).astype('f4'),1.))
    S['right']={k:(v[:,::-1]*([-1,1,1] if k=='N' else 1)).astype(v.dtype) if v.dtype!=bool else v[:,::-1] for k,v in S['left'].items()}
    if os.path.exists('nrmb.npz'):      # the side without the arm: what lies behind it
        a=np.asarray(Image.open('img/bare.jpg').convert('RGB'),'f4')/255; m=fg(a); n_=np.load('nrmb.npz')['N'][0].transpose(1,2,0).copy(); n_[1340:]=S['left']['N'][1340:]; b=dict(N=n_,f=gf((edt(~m)-edt(m)).astype('f4'),1.)); S['left']['bare']=b; S['right']['bare']=dict(N=b['N'][:,::-1]*[-1,1,1],f=b['f'][:,::-1])
    return S
R4=dict(front=X,left=Y,back=-X,right=-Y); DD=dict(front=-Y,left=X,back=Y,right=-X)
C0=dict(front=HW,left=HW-20-DYL,back=HW,right=HW+20+DYL)
def pix(V,s): return np.stack([(V@R4[s]+C0[s])/PX,(ZT+DZ-V[:,2])/PX],-1)      # pixel edges coordinates
def draw(V,T,s): return raster(pix(V,s),T,1280,2160,V@DD[s])
def samp(I,p,o=1):
    at=(p[:,1]-.5,p[:,0]-.5); return map_coordinates(I,at,order=o,mode='nearest') if I.ndim==2 else np.stack([map_coordinates(I[...,k],at,order=o,mode='nearest') for k in range(I.shape[2])],-1)
def cot(V,T):
    r,c,w=[],[],[]
    for i,j,o in ((0,1,2),(1,2,0),(2,0,1)):
        u,v=V[T[:,i]]-V[T[:,o]],V[T[:,j]]-V[T[:,o]]; k=((u*v).sum(1)/np.linalg.norm(np.cross(u,v),axis=1).clip(1e-6)).clip(.05,3)/2; r+=[T[:,i]]; c+=[T[:,j]]; w+=[k]
    return r,c,w
def solver(V,T,dia,B,E=None):
    """min sum w|(pi-pj)-e|^2 + dia|p-B/dia|^2"""
    n=len(V); rr,cc,ww=cot(V,T); r=np.concatenate(rr); c=np.concatenate(cc); w=np.concatenate(ww)
    A=coo_matrix((np.r_[w,w,-w,-w],(np.r_[r,c,r,c],np.r_[r,c,c,r])),(n,n)).tocsc()+diags(dia).tocsc()
    b=B.copy()
    if E is not None:
        e=np.vstack(E)*w[:,None]
        for k in range(3): b[:,k]+=np.bincount(r,e[:,k],n)-np.bincount(c,e[:,k],n)
    return splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True),diag_pivot_thresh=0.).solve(b)
def rims(V,T,S,use,reach=45,extra=None,arm=None):
    """displacement asked by the outlines: sum of weights, weighted displacement; arm: points of the arms, which the armless side picture lacks"""
    N=vnorm(V,T); K=np.zeros(len(V)); D=np.zeros_like(V)
    for s in VS:
        bare=S[s].get('bare') if arm is not None else None; F_=S[s]['f'] if bare is None else bare['f']
        I,_=draw(V,T if bare is None else T[~arm[T].any(1)],s); m=I>=0
        if extra is not None: m|=extra[s]
        fm=edt(~m)-edt(m); p=pix(V,s); q=samp(fm.astype('f4'),p); rim=(abs(q)<1.6)&(abs(N@DD[s])<.45)&use(V,s)
        if bare is not None: rim&=~arm
        i=np.flatnonzero(rim); f=samp(F_,p[i]); gy,gx=np.gradient(F_); g=np.stack([samp(gx,p[i]),samp(gy,p[i])],-1); g/=np.linalg.norm(g,axis=1,keepdims=True).clip(1e-6)
        n2=np.stack([N[i]@R4[s],-N[i][:,2]],-1); ok=(abs(f)<reach)&((g*n2).sum(1)>.6*np.linalg.norm(n2,axis=1)); i,f,g=i[ok],f[ok],g[ok]
        d=-(f*PX)[:,None]*(g[:,:1]*R4[s]-g[:,1:]*Z); K[i]+=1; D[i]+=d
    return K,D
def aim(V,T,S,strength,tmask=None,arm=None):
    """rotated edges that turn every triangle to the drawn direction"""
    P=V[T]; m=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); M=m/np.linalg.norm(m,axis=1,keepdims=True).clip(1e-9); mid=P.mean(1); a=np.zeros_like(M); tot=np.zeros(len(T))
    def add(s,T_,N_,f_,on):
        nonlocal a,tot
        I,B=draw(V,T_,s); D=np.where(I>=0,((V@DD[s])[T_[I]]*B).sum(-1),-1e9); p=pix(mid,s); i=np.floor(p).astype(int).clip(0,[1279,2159]); dz=D[i[:,1],i[:,0]]; see=(mid@DD[s]>dz-4)
        n=samp(N_,p); inn=np.clip((-samp(f_,p)-1.5)/3,0,1); w=see*inn*ss(.1,.5,n[:,2])*n[:,2].clip(0)**2*ss(.05,.35,M@DD[s])*on
        if tmask is not None: w=w*tmask(mid,s)
        g=n[:,:1]*R4[s]+n[:,1:2]*Z+n[:,2:]*DD[s]; a+=w[:,None]*g; tot+=w
    for s in VS:
        if arm is not None and 'bare' in S[s]: at=arm[T].any(1); add(s,T,S[s]['N'],S[s]['f'],at); add(s,T[~at],S[s]['bare']['N'],S[s]['bare']['f'],~at)
        else: add(s,T,S[s]['N'],S[s]['f'],1.)
    k=(ss(.02,.25,tot)*strength)[:,None]; A=a/tot[:,None].clip(1e-6); A=A*k+M*(1-k); A/=np.linalg.norm(A,axis=1,keepdims=True).clip(1e-9)
    x=np.cross(M,A); si=np.linalg.norm(x,axis=1); t=np.minimum(np.arctan2(si,(M*A).sum(1)),.9)[:,None]; x=x/si[:,None].clip(1e-9)
    turn=lambda e: e*np.cos(t)+np.cross(x,e)*np.sin(t)+x*(x*e).sum(1)[:,None]*(1-np.cos(t))
    return [turn(P[:,i]-P[:,j]) for i,j in ((0,1),(1,2),(2,0))]
def is_arm(V):
    """arm or hand, not body; "arm" in char.json gives the dividing line of a slimmer or broader figure as [height, distance from the middle]"""
    if 'arm' in CFG: return abs(V[:,0])>np.interp(V[:,2],*np.array(CFG['arm'],float).T)
    x,z=abs(V[:,0])/CFG['k'],V[:,2]/CFG['k']; return x>np.where(z>1264,np.interp(z,[1264,1424],[147,171]),147+(1264-z)*.45)
