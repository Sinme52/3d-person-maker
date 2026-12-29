"""the skirts of the coat"""
from deform import *
from scipy.interpolate import PchipInterpolator
S=load(); L=np.load('l1b.npz')
# outlines of the skirt by height: half width (front, back views), front and back (side view)
zz=np.arange(660,1066,6.); row=lambda z: int((ZT+DZ-z)/PX)
def runs(m,c):
    i=np.flatnonzero(~m); a=i[i<c].max(initial=-1)+1; b=i[i>c].min(initial=len(m)); return a,b
W=[];Yf=[];Yb=[]
for z in zz:
    a,b=runs(S['front']['mask'][row(z)],760); a2,_=runs(S['front']['mask'][row(z)],520); w=[(b*PX-C0['front']),-(a2*PX-C0['front'])]
    a,b=runs(S['back']['mask'][row(z)],560) ; w+=[-(a*PX-C0['back'])]; a,b=runs(S['back']['mask'][row(z)],720); w+=[b*PX-C0['back']]; W.append(np.median(w))
    a,b=runs(S['left']['mask'][row(z)],600); Yf.append(a*PX-C0['left']); Yb.append(b*PX-C0['left'])
W,Yf,Yb=map(np.array,(W,Yf,Yb)); print(np.c_[zz,W,Yf,Yb][::8].round())
from scipy.ndimage import median_filter,gaussian_filter1d as g1
sm=lambda q:g1(median_filter(q,5,mode='nearest'),3,mode='nearest')
k=zz<1050; k2=zz<1050
ex=lambda q,top: PchipInterpolator(np.r_[600,zz[k],1066,1100],np.r_[sm(q)[0]-10*(sm(q)[4]-sm(q)[0])/4,sm(q)[k],top[0],top[1]],extrapolate=True)
w=ex(W,(136,134)); yf=ex(Yf,(-118,-116)); yb=ex(Yb,(100,96)); 
def sec(phi,z,out=0):      # phi 0 front .. pi back, x>0
    c,s=np.cos(phi),np.sin(phi); f,b=yf(z),yb(z); m=(f+b)/2; d=np.where(c>0,m-f,b-m)+out; ww=w(z)+out; e=2.35; r=(abs(s/ww)**e+abs(c/d)**e)**(-1/e); return r*s,m-r*c
PH=np.linspace(0,np.pi,1441)
def at_x(x,z,back):
    X_,_=sec(PH,z); h=PH<np.pi/2 if not back else PH>=np.pi/2; p,q=PH[h],X_[h]; o=np.argsort(q); return np.interp(x,q[o],p[o])
nu,nv=165,112; out=[]
for s in (1,-1):
    G=np.zeros((nu,nv,3))
    for j,t in enumerate(np.linspace(0,1,nv)):
        hem=lambda p: np.interp(p,[0,.5,1.35,2.2,2.9,np.pi],[623,626,640,640,628,626])
        # rows run from the waist to the hem
        for it in range(1):
            zr=1098-(1098-630)*t
            fx=max(0.,(1038-zr)/(1038-622))*(103 if s>0 else 96); fx=fx if zr<1038 else 0.
            bx=max(0.,(903-zr)/(903-622))*(26 if s>0 else 20)
            a,b=at_x(fx,zr,False),at_x(bx,zr,True); u=np.linspace(0,1,nu); L_=np.linspace(a,b,400); xx,yy=sec(L_,zr); l=np.r_[0,np.cumsum(np.hypot(np.diff(xx),np.diff(yy)))]; ph=np.interp(u*l[-1],l,L_)
            z=1098-(1098-hem(ph))*t; x,y=sec(ph,z)
        G[:,j]=np.stack([s*x+(-4 if zr>1038 else -4*(t<2))*np.exp(-(ph/.5)**2),y,z],-1)
    q=np.arange(nu*nv).reshape(nu,nv); F=np.stack([q[:-1,:-1],q[1:,:-1],q[1:,1:],q[:-1,1:]],-1).reshape(-1,4); V=G.reshape(-1,3)
    n=vnorm(V,tri(F)); 
    if (n*(V-[0,0,1]*V-[0,10,0])).sum()<0: F=F[:,::-1]
    out.append((V,F))
n=len(out[0][0]); V=np.vstack([o[0] for o in out]); F=np.vstack([out[0][1],out[1][1]+n]); T=tri(F)
# directions; the arm hides part of the side
arm=L['arm']; TA=L['T'][arm[L['T']].all(1)]; hide={}
hv,hF=dummy(); hT=tri(hF); hT=hT[(is_arm(hv)&(hv[:,2]<960))[hT].all(1)]
for s in VS:
    I=(draw(L['P'],TA,s)[0]>=0)|(draw(hv,hT,s)[0]>=0); hide[s]=edt(~I)<14 if s in('left','right') else edt(~I)<3
def tm(mid,s):
    p=np.floor(pix(mid,s)).astype(int).clip(0,[1279,2159]); return (s in('front','back'))*np.where(hide[s][p[:,1],p[:,0]],0,1)*ss(1052,1045,mid[:,2])*ss(0,8,mid[:,2]-632)
gi=np.arange(2*n)%n; iu,iv=gi//nv,gi%nv; edge=np.minimum(np.minimum(iu,nu-1-iu),nv-1-iv)
P=V.copy(); 
for s_ in S: S[s_]['N']=gf(S[s_]['N'],(6,6,0))
for it in range(3):
    E=aim(P,T,S,.4,tm); tie=np.where(edge==0,.2,np.where(iv<10,.1,1.5e-2)); P=solver(P,T,tie,tie[:,None]*P,E)
np.savez('skirt.npz',P=P,T=T,F=F,nu=nu,nv=nv)
