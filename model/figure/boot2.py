"""ankle boots along the axis of the foot, from the tables in char.json, then pulled over the drawing -> boot.npz, soles.npz
s: millimetres from the tip of the toe to the back of the heel, c: across"""
from deform import *; from kit import laplace, smin; from skimage.measure import marching_cubes; from scipy.ndimage import gaussian_filter1d as g1
B=CFG['boot']; toe,heel=np.array(B['toe'],float),np.array(B['heel'],float); LN=np.linalg.norm(heel-toe); e=(heel-toe)/LN; q=np.array([-e[1],e[0]]); q=q if q[0]>0 else -q; tab=lambda n: (lambda s: np.interp(s,*np.array(B[n],float).T))
world=lambda c,s,z: np.stack([toe[0]+e[0]*s+q[0]*c,toe[1]+e[1]*s+q[1]*c,z],-1); local=lambda V: (((V[:,:2]-toe)@q),((V[:,:2]-toe)@e))
hw,top,sole,under,mid=(tab(n) for n in ('half','top','sole','under','mid')); sx,sy,rx,ry=B['shaft']; TOP=B['height']
ax=[np.arange(-75,75,2.),np.arange(-10,LN+14,2.),np.arange(0,TOP+12,2.)]; c,s,z=np.meshgrid(*ax,indexing='ij')
u=(c-mid(s))/hw(s).clip(3); h=(top(s)-sole(s)).clip(6); v=(z-sole(s))/h; foot=(abs(u)**2.5+np.where(v>0,v,-v*8)**2.2)**(1/2.3)-1; foot=foot*np.minimum(hw(s),h*.8); foot=np.maximum(foot,np.maximum(1.5-s,s-LN+1.5))
W=world(c,s,z); lean=(1-z/TOP).clip(0)*B.get('lean',0); shaft=(np.sqrt(((W[...,0]-sx)/rx)**2+((W[...,1]-sy-lean)/ry)**2)-1)*min(rx,ry); shaft=np.maximum(shaft,np.maximum(70-z,0)+np.maximum(z-TOP-4,0)*3)
d=smin(foot,shaft,18.); d=np.maximum(d,sole(s)-z); d=gf(d,.8); V,F,_,_=marching_cubes(np.pad(d,1,constant_values=20),0,spacing=(2.,)*3); V=V-2+[a[0] for a in ax]; V=world(*V.T)
F=F if (V[F[:,0]]*np.cross(V[F[:,1]],V[F[:,2]])).sum()>0 else F[:,::-1]
for _ in range(6): V=laplace(V,F,.5)
n=len(V); T2=np.vstack([F,F[:,::-1]+n]); A=np.vstack([V,V*[-1,1,1]]); S=load(); th=lambda V: sole(local(V*np.where(V[:,:1]<0,[-1,1,1],[1,1,1]))[1])
def use(V,s): z=V[:,2]; ok=(z>th(V)+12)&(z<B['hem']); return ok&((V[:,1]>-10)|(z<44)) if s in('left','right') else ok
def tm(m,s): return ss(6,14,m[:,2]-th(m))*ss(B['hem']+4,B['hem']-8,m[:,2])
for it in range(5):
    K,D=rims(A,T2,S,use,reach=22); tie=np.where((A[:,2]<th(A)+3)|(A[:,2]>B['hem']+15),.03,3e-3); Kk=K*.1; k=K>0; print(it,'rim off %.2f'%np.linalg.norm(D[k]/K[k,None],axis=1).mean()); A=solver(A,T2,tie+Kk,tie[:,None]*A+.1*(K[:,None]*A+D),aim(A,T2,S,B.get('folds',.6),tm))
for _ in range(B.get('even',8)): A=laplace(A,T2,.4)
z=A[:,2]; k=ss(B['hem']+2,B['hem']+22,z)*.14; c0=np.where(A[:,:1]>0,[[sx,sy]],[[-sx,sy]]); A[:,:2]+=(c0-A[:,:2])*k[:,None]      # narrower where the trousers hide it
np.savez('boot.npz',P=A,T=T2,n=n)
# the sole: the outline of the shoe from above, a little wider; the heel under its back
def slab(O,tp,bt,ins):
    m=len(O); c=O.mean(0); o_=(O-c)/np.linalg.norm(O-c,axis=1,keepdims=True); R=[(O-o_*24,tp-1.),(O-o_*1.2,tp),(O,tp-1.6),(O-o_*ins*.5,(tp+bt)/2),(O-o_*ins,bt+1.6),(O-o_*(ins+1.8),bt)]; V=np.vstack([np.c_[a,b] for a,b in R]); i=np.arange(m); j=(i+1)%m; t=[]
    for a in range(len(R)-1): t+=[np.stack([a*m+i,a*m+j,(a+1)*m+j],1),np.stack([a*m+i,(a+1)*m+j,(a+1)*m+i],1)]
    t=np.vstack(t); n_=vnorm(V,t)[2*m:4*m]; t=t if (n_*np.r_[np.c_[o_,0*i],np.c_[o_,0*i]]).sum()>0 else t[:,::-1]; o=(len(R)-1)*m; h=m//2; b=np.array([(o+a,o+(m-1-a)%m,o+a+1) for a in range(h-1)]+[(o+a+1,o+(m-1-a)%m,o+(m-2-a)%m) for a in range(h-1)]); nz_=np.cross(V[b[:,1]]-V[b[:,0]],V[b[:,2]]-V[b[:,0]])[:,2]; return V,np.vstack([t,np.where(nz_[:,None]>0,b[:,::-1],b)])
def even(O,m): d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([O,O[:1]]),axis=0),axis=1))]; a=np.linspace(0,d[-1],m+1)[:-1]; return np.stack([np.interp(a,d,np.r_[O[:,i],O[0,i]]) for i in (0,1)],1)
P=A[:n]; k=P[P[:,2]<th(P)+16]; c_,s_=local(k); t=np.linspace(0,np.pi,46); ys=s_.min()+(s_.max()-s_.min())*(1-np.cos(t))/2; lo=np.array([c_[abs(s_-y)<4].min() for y in ys]); hi=np.array([c_[abs(s_-y)<4].max() for y in ys]); O=even(np.r_[np.c_[lo,ys],np.c_[hi,ys][::-1]],160); O=g1(O,2.5,axis=0,mode='wrap'); t_=np.roll(O,-1,0)-np.roll(O,1,0); N=np.stack([t_[:,1],-t_[:,0]],1); N/=np.linalg.norm(N,axis=1,keepdims=True); N*=np.sign((N*(O-O.mean(0))).sum()); O=O+N*B.get('welt',4.5)
out={}; tp=sole(O[:,1])+2.; bt=np.where(O[:,1]>B['breast'],tp-9,under(O[:,1])); bt=g1(bt,1.2,mode='wrap'); Vs,Ts=slab(O,tp,bt,1.); H=O-N*1.5; k=H[:,1]>B['breast']; H[:,1]=np.maximum(H[:,1],B['breast']); H=even(H[k],80); Vh,Th=slab(H,sole(H[:,1])-6.5,under(H[:,1]),1.5)
for nm,V,T in (('sole',Vs,Ts),('heel',Vh,Th)): out[nm+'V']=world(*V.T); out[nm+'T']=T
np.savez('soles.npz',**out); L=np.load('l1b.npz'); ms=[(A,T2,(.45,.36,.3)),(L['P'],L['T'],(.75,.7,.6))]
for V,T in ((out['soleV'],Ts),(out['heelV'],Th)): ms+=[(V,T if (q:=1) and np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]])[-5:,2].mean()<0 else T[:,::-1],(.3,.25,.22)),(V*[-1,1,1],T[:,::-1],(.3,.25,.22))]
o=[]
for sd,b in (('front',(60,340)),('left',(-170,190)),('back',(-340,-60))):
    im,_,_=view(ms,sd,.5,(*b,-10,220)); C=C0[sd]; x0=int((b[0]+C)/PX); x1=int((b[1]+C)/PX); y0=int((ZT+DZ-220)/PX); y1=int((ZT+DZ+10)/PX); d=Image.fromarray((S[sd]['img'][y0:y1,x0:x1]*255).astype('u1')).resize((im.shape[1],im.shape[0])); o.append(np.vstack([im,np.asarray(d)/255.]))
save(np.hstack(o),'a.png')
