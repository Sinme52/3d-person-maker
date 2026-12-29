"""cutting, hemming and joining of meshes, shared by the scripts that make the parts"""
from deform import *
from scipy.spatial import cKDTree
import pickle
PARTS=[]
def put(name,mat,V,T,like=None,**k): PARTS.append(dict(name=name,mat=mat,V=np.asarray(V,float),T=np.asarray(T,int),like=like,**k))
def clip(V,T,f):
    """keep f>0, cutting the triangles on f=0"""
    V=np.asarray(V,float); pos=f>0; k=pos[T].sum(1); out=[T[k==3]]; new={}; VV=[]
    def cut(a,b):
        key=(min(a,b),max(a,b))
        if key not in new: t=f[a]/(f[a]-f[b]); new[key]=len(V)+len(VV); VV.append(V[a]+(V[b]-V[a])*t)
        return new[key]
    F=[]
    for t in T[k==1]:
        i=int(np.argmax(pos[t])); a,b,c=t[i],t[(i+1)%3],t[(i+2)%3]; F.append((a,cut(a,b),cut(a,c)))
    for t in T[k==2]:
        i=int(np.argmin(pos[t])); a,b,c=t[i],t[(i+1)%3],t[(i+2)%3]; p,q=cut(a,b),cut(a,c); F+=[(p,b,c),(p,c,q)]
    V=np.vstack([V]+([np.array(VV)] if VV else [])); T=np.vstack(out+([np.array(F)] if F else [])); return tidy(V,T)
def tidy(V,T):
    # points that all but coincide after a cut are one
    u=np.unique(T); n=-np.ones(len(V),int); n[u]=np.arange(len(u)); return V[u],n[T]
def biggest(V,T,n=1):
    from scipy.sparse.csgraph import connected_components as cc
    g=coo_matrix((np.ones(len(T)*2),(np.r_[T[:,0],T[:,1]],np.r_[T[:,1],T[:,2]])),(len(V),)*2); _,l=cc(g,directed=False); s=np.bincount(l[T[:,0]]); keep=np.argsort(-s)[:n]; return tidy(V,T[np.isin(l[T[:,0]],keep)])
def loops(T):
    E=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); S_=set(map(tuple,E)); B=[(a,b) for a,b in S_ if (b,a) not in S_]; nx=dict(B); out=[]
    while nx:
        a,b=next(iter(nx.items())); l=[a]; del nx[a]
        while b in nx: l.append(b); b=nx.pop(b)
        out.append(np.array(l))
    return sorted(out,key=len,reverse=True)
def hem(V,T,loop,steps):
    """turn the cloth in at an edge: rows of points at V[loop]+step"""
    m=len(loop); V=[V]; T=[T]; prev=loop; off=len(V[0])
    for st in steps:
        V.append(V[0][loop]+st); cur=np.arange(off,off+m); off+=m; i=np.arange(m); j=(i+1)%m; T+= [np.stack([prev[j],prev[i],cur[i]],1),np.stack([prev[j],cur[i],cur[j]],1)]; prev=cur
    return np.vstack(V),np.vstack(T)
nz=lambda a: a/np.linalg.norm(a,axis=-1,keepdims=True).clip(1e-9)
def tube(C,N,rx,ry,seg=10,closed=True,pw=.6):
    C=np.asarray(C,float); tan=nz(np.roll(C,-1,0)-np.roll(C,1,0)); N=nz(N-tan*(N*tan).sum(1)[:,None]); B=np.cross(tan,N); a=np.arange(seg)*2*np.pi/seg; p=lambda q:np.sign(q)*abs(q)**pw
    G=C[:,None]+B[:,None]*(rx*p(np.cos(a)))[None,:,None]+N[:,None]*(ry*p(np.sin(a)))[None,:,None]; g=np.arange(len(C)*seg).reshape(-1,seg); g2=np.roll(g,-1,1); h,h2=np.roll(g,-1,0),np.roll(g2,-1,0); t=np.vstack([np.stack([g,h,h2],-1).reshape(-1,3),np.stack([g,h2,g2],-1).reshape(-1,3)]); V=G.reshape(-1,3)
    return V,(t if (vnorm(V,t)*(V-np.repeat(C,seg,0))).sum()>0 else t[:,::-1])
