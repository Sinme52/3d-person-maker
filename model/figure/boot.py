"""the boots"""
from deform import *
from skimage.measure import marching_cubes
L=np.load('l1b.npz'); P,T=L['P'],L['T']; S=load(); G0=12.   # sole of the drawing at z=G0 
k=(~L['arm'])&(P[:,0]>0)&(P[:,2]<560)&(P[:,2]>90); Q=P[k]
TOP=446
# shaft: centre and radius by angle, from the first layer
zs=np.arange(125,TOP+16,5.); th=np.linspace(-np.pi,np.pi,73)[:-1]; C=[];R=[]
for z in zs:
    q=Q[abs(Q[:,2]-z)<6]; c=(q[:,:2].min(0)+q[:,:2].max(0))/2; a=np.arctan2(q[:,1]-c[1],q[:,0]-c[0]); r=np.hypot(*(q[:,:2]-c).T); C.append(c); R.append([np.median(r[abs((a-t+np.pi)%(2*np.pi)-np.pi)<.16]) if (abs((a-t+np.pi)%(2*np.pi)-np.pi)<.16).any() else np.nan for t in th])
C,R=np.array(C),np.array(R); R=np.where(np.isnan(R),np.nanmean(R,1)[:,None],R); C=gf(C,(3,0)); R=gf(R,(2,4),mode=('nearest','wrap')); print('shaft',C[::12].round(),R.mean(1)[::12].round())
# foot: height over the sole and half width along the axis
m=S['left']['mask']
lo=np.array([-1,-1,0.])*[0,175,0]+[40,0,0]; ax=[np.arange(50,265,2.5),np.arange(-172,140,2.5),np.arange(0,TOP+12,2.5)]
gx,gy,gz=np.meshgrid(*ax,indexing='ij')
sole=lambda y: np.interp(y,[-155,-135,-100,-40,0,35,50,130],[33,24,21,21,27,34,37,38])        # top of the sole
top=lambda y: np.interp(y,[-152,-146,-135,-118,-101,-85,-68,-51,-35,-18,-1,15,40,80,110,125],[44,53,62,66,69,72,80,92,106,119,140,160,170,150,110,95])
hw=lambda y: np.interp(y,[-154,-150,-140,-125,-100,-75,-40,0,40,80,100,112,119,123],[13,20,32,41,47.5,49,45,38,33,33,31,26,19,12])
cx=lambda y: np.interp(y,[-150,-80,0,60,120],[172,163,146,138,134])
y=gy; u=(gx-cx(y))/hw(y).clip(2); mid=sole(y); h=(top(y)-mid); v=((gz-mid)/h.clip(5))
foot=(abs(u)**2.6+np.where(v>0,v,-v*8).clip(0)**2.1)**(1/2.2)-1; foot=foot*np.minimum(hw(y).clip(6),h.clip(8)*.8)
i=np.clip((gz-zs[0])/5,0,len(zs)-1.001); cc=[np.interp(gz,zs,C[:,j]) for j in (0,1)]; a=np.arctan2(gy-cc[1],gx-cc[0]); r=map_coordinates(np.c_[R,R[:,:1]],[i,(a+np.pi)/(2*np.pi)*72],order=1)
shaft=np.hypot(gx-cc[0],gy-cc[1])-r; shaft=np.maximum(shaft,np.maximum(112-gz,0)+np.maximum(gz-TOP-6,0)*3)
foot=np.maximum(foot,np.maximum(gy-119,-150-gy))
from kit import smin
d=smin(foot,shaft,22.); d=np.maximum(d,sole(gy)-gz); d=gf(d,.7)
V,F,_,_=marching_cubes(np.pad(d,1,constant_values=20),0,spacing=(2.5,)*3); V=V-2.5+[ax[0][0],ax[1][0],ax[2][0]]
if (V[F[:,0]]*np.cross(V[F[:,1]],V[F[:,2]])).sum()<0: F=F[:,::-1]
for _ in range(6): V=laplace(V,F,.5)
other=lambda V: np.vstack([V,V*[-1,1,1]])
n=len(V); T2=np.vstack([F,F[:,::-1]+n])
def use(V,s): z=V[:,2]; return (z>46)&(z<TOP-8)
def tm(mid,s): z=mid[:,2]; return ss(24,34,z-sole(mid[:,1])+22)*ss(TOP-2,TOP-10,z)
A=other(V); A0=A.copy(); t=time.time()
for it in range(5):
    K,D=rims(A,T2,S,use,reach=25); tie=np.where((A[:,2]<sole(A[:,1])+3)|(A[:,2]>TOP),.03,3e-3); Kk=K*.12; A=solver(A,T2,tie+Kk,tie[:,None]*A+.12*(K[:,None]*A+D),aim(A,T2,S,.85,tm)); print(it,'%.0fs'%(time.time()-t),len(A))
np.savez("boot.npz",P=A,T=T2,n=n,A0=A0)
