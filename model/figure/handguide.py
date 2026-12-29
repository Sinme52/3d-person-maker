"""four views of the hand to paint on, and its axes"""
from util import *
h=np.load('hand.npz'); V,T=h['V'],h['T']; lo=V[V[:,2]<900*CFG['k']]; c=lo.mean(0); w,U=np.linalg.eigh(np.cov((lo-c).T)); i=1+int(abs(U[2,2])>=abs(U[2,1])); L=U[:,i]; L=L*np.sign(-L[2]); Wd=U[:,3-i];      # along the fingers, across them: a spread hand is wider than long
Wd=Wd*1.; Wd=Wd*np.sign(-Wd[1]); Nn=np.cross(L,Wd); Nn=Nn*np.sign(Nn[0]); print(L,Wd,Nn)
fr=dict(back=(Wd,Nn),palm=(-Wd,-Nn),thumb=(-Nn,Wd),little=(Nn,-Wd))   # picture-right, toward viewer; picture-up = -L
def view2(k,px=.25,n=1024,C=.7):
    r,d=fr[k]; P=np.stack([((V-c)@r)/px+n/2,((V-c)@L)/px+n/2-30],-1); I,B=raster(P,T,n,n,V@d); on=I>=0; N=vnorm(V,T); q=(N[T[I]]*B[...,None]).sum(2); q/=np.linalg.norm(q,axis=-1,keepdims=True).clip(1e-9)
    l=.3+.7*np.clip(q@((d*.8-L*.45-r*.3)/np.linalg.norm(d*.8-L*.45-r*.3)),0,1); return np.where(on[...,None],np.array([.8,.72,.68])*l[...,None],.88),P,I,B
if __name__=='__main__':
    save(np.vstack([np.hstack([view2('back')[0],view2('palm')[0]]),np.hstack([view2('thumb')[0],view2('little')[0]])]),'hg.png'); np.savez('handframe.npz',c=c,L=L,Wd=Wd,Nn=Nn)
