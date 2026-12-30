"""an ankle boot along the axis of the foot, from the tables of "boot" in char.json; s: millimetres from the tip of the toe to the back of the heel, c: across"""
from util import *
from kit import laplace, smin
from skimage.measure import marching_cubes
from scipy.ndimage import gaussian_filter as gf
class Shoe:
    def __init__(o,B):
        o.B=B; o.toe,o.heel=np.array(B['toe'],float),np.array(B['heel'],float); o.long=np.linalg.norm(o.heel-o.toe); o.e=(o.heel-o.toe)/o.long; q=np.array([-o.e[1],o.e[0]]); o.q=q if q[0]>0 else -q
        o.half,o.top,o.sole,o.under,o.mid=(o.tab(n) for n in ('half','top','sole','under','mid'))
    def tab(o,n): return lambda s: np.interp(s,*np.array(o.B[n],float).T)
    def world(o,c,s,z): return np.stack([o.toe[0]+o.e[0]*s+o.q[0]*c,o.toe[1]+o.e[1]*s+o.q[1]*c,z],-1)
    def local(o,V): return (V[:,:2]-o.toe)@o.q,(V[:,:2]-o.toe)@o.e
    def mesh(o):
        """the upper of the left one, without its sole"""
        B=o.B; hw,top,sole,mid=o.half,o.top,o.sole,o.mid; LN=o.long; sx,sy,rx,ry=B['shaft']; TOP=B['height']
        ax=[np.arange(-75,75,2.),np.arange(-10,LN+14,2.),np.arange(0,TOP+12,2.)]; c,s,z=np.meshgrid(*ax,indexing='ij')
        u=(c-mid(s))/hw(s).clip(3); h=(top(s)-sole(s)).clip(6); v=(z-sole(s))/h; foot=(abs(u)**2.5+np.where(v>0,v,-v*8)**2.2)**(1/2.3)-1; foot=foot*np.minimum(hw(s),h*.8); foot=np.maximum(foot,np.maximum(1.5-s,s-LN+1.5))
        W=o.world(c,s,z); lean=(1-z/TOP).clip(0)*B.get('lean',0); shaft=(np.sqrt(((W[...,0]-sx)/rx)**2+((W[...,1]-sy-lean)/ry)**2)-1)*min(rx,ry); shaft=np.maximum(shaft,np.maximum(70-z,0)+np.maximum(z-TOP-4,0)*3)
        d=smin(foot,shaft,18.); d=np.maximum(d,sole(s)-z); d=gf(d,.8); V,F,_,_=marching_cubes(np.pad(d,1,constant_values=20),0,spacing=(2.,)*3); V=V-2+[a[0] for a in ax]; V=o.world(*V.T)
        F=F if (V[F[:,0]]*np.cross(V[F[:,1]],V[F[:,2]])).sum()>0 else F[:,::-1]
        for _ in range(6): V=laplace(V,F,.5)
        return V,F
