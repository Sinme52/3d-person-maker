"""outlines of the drawn figure -> mask_*.npy, and how well the drawing sits on the guide"""
from align import *
from scipy.optimize import minimize
import sys
D=panels('img/design.jpg'); G=panels('guide1.png'); out={}
for s in D:
    m=fg(D[s]); np.save(f'mask_{s}.npy',m); g=fg(G[s]); lo=330; m,g=m[:lo+20],g[:lo+20]; f=edt(~g)-edt(g); y,x=np.nonzero(m&(edt(m)<1.5)); k=y<lo; y,x=y[k][::2].astype(float),x[k][::2].astype(float)
    cost=lambda p: np.minimum(abs(map_coordinates(f,[(y-200)*p[0]+200+p[2],(x-640)*p[0]+640+p[1]],order=1,mode='nearest')),12).mean()
    best=min((minimize(cost,[1+a,dx,dy],method='Nelder-Mead',options=dict(initial_simplex=[[1+a,dx,dy],[1.02+a,dx,dy],[1+a,dx+6,dy],[1+a,dx,dy+6]])) for a in (0,.02) for dx in (-8,8) for dy in (0,8)),key=lambda r:r.fun)
    print(s,best.fun,best.x)
def far_shoe(a,m):
    """what the side view shows of the other foot above and before the near one -> mask. On one shoe the surface turns from facing up to facing the viewer on the way down from its outline; where it faces up a second time, a second shoe begins."""
    sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'../..',d) for d in('.claude/skills/3d-person-maker/scripts','scripts')]; import views; from scipy.ndimage import gaussian_filter, median_filter; none=np.zeros_like(m)
    r=np.flatnonzero(m.any(1)).max(); c=np.flatnonzero(m[max(r-45,0):r].any(0)); w=int(np.ptp(c)*.62); x=int(c.min()+c.max())//2; b=(x-w,r+20-2*w,x+w,r+20); N=512; k=6
    n=views.predict({0:Image.fromarray((a*255).astype('u1')).crop(b).resize((N,N),Image.LANCZOS)})[0][1]; g=np.asarray(Image.fromarray(m).crop(b).resize((N,N))); up=-gaussian_filter(np.asarray(n)[1],1); r=np.flatnonzero(g.any(1)).max(); c=np.flatnonzero(g[r-60:r].any(0)); c0,L=c.min(),np.ptp(c)
    if np.median(up[g&~np.roll(g,6,0)])<0: up=-up
    turn=np.where(g&np.roll(g,k,0)&np.roll(g,-k,0),np.roll(up,-k,0)-np.roll(up,k,0),0); cols=np.arange(c0+int(.11*L),c0+int(.42*L)); top=np.array([np.argmax(g[:,x]) if g[:,x].any() else N-1 for x in cols]); V=np.full((N,len(cols)),-9.)
    for i,x in enumerate(cols): t=slice(top[i]+5,min(top[i]+int(.22*L),r-int(.12*L))); V[t,i]=turn[t,x]
    A=V[:,0].copy(); B=[]      # the line on which it turns most, from the toe backwards
    for i in range(1,len(cols)):
        q=np.full((9,N),-1e9)
        for j,s in enumerate(range(-4,5)): q[j,max(0,s):N+min(0,s)]=A[max(0,-s):N-max(0,s)]-.02*abs(s)
        j=q.argmax(0); B.append(j-4); A=q.max(0)+V[:,i]
    y=[int(A.argmax())]
    for d in B[::-1]: y.append(y[-1]-d[y[-1]])
    y=np.array(y[::-1]); v=V[y,np.arange(len(cols))]; toe=int(.2*L)
    if np.percentile(v[:toe],25)<.2: return none
    low=np.flatnonzero(median_filter(v,int(.06*L)|1)[toe:]<.15); end=toe+low[0] if len(low) else len(cols)-1; gap=float(np.median((y-top)[max(0,end-12):end])); line=np.zeros(N); t=((cols[0]-np.arange(cols[0]))/(cols[0]-c0)).clip(0,1); line[:cols[0]]=y[0]+max(r-.13*L-y[0],0)*(1-np.sqrt(1-t*t)); line[cols[:end]]=y[:end]      # before the start of the line the toe is round
    x=np.arange(cols[end-1]+1,c0+int(.6*L)); t=np.array([np.argmax(g[:,i]) for i in x]); line[x]=np.where(t>3,t+gap*np.linspace(1,0,len(x)),0)      # further back the two outlines come together
    far=g&(np.arange(N)[:,None]<line); far[:,x[-1]:]=False; q=np.asarray(Image.fromarray(far).resize((2*w,2*w))); o=none.copy(); y0,x0=max(b[1],0),max(b[0],0); y1,x1=min(b[3],m.shape[0]),min(b[2],m.shape[1]); o[y0:y1,x0:x1]=q[y0-b[1]:y1-b[1],x0-b[0]:x1-b[0]]; return o&m
def far_leg(a,m):
    """where the other foot is seen, its trouser leg may stick out before the near one too: the depth jumps from one to the other -> mask"""
    import views; from scipy.ndimage import median_filter; none=np.zeros_like(m); r=np.flatnonzero(m.any(1)).max(); N=512; k=5; h=int(500/PX); y0=r-int(70/PX)-h; c=np.flatnonzero(m[y0+h//2:y0+int(.85*h)].any(0)); x0=int(c.min()+c.max())//2-h//2; b=(x0,y0,x0+h,y0+h)
    d=views.predict({0:Image.fromarray((a*255).astype('u1')).crop(b).resize((N,N),Image.LANCZOS)})[0][0]; g=np.asarray(Image.fromarray(m).crop(b).resize((N,N))); d=median_filter(np.asarray(d),5); step=np.where(g&np.roll(g,k,1)&np.roll(g,-k,1),(np.roll(d,k,1)-np.roll(d,-k,1))/np.median(d[g]),0); rows=np.arange(int(.93*N),int(.3*N),-1); V=np.full((len(rows),N),-9.)
    for i,y in enumerate(rows):
        e=np.flatnonzero(g[y])
        if len(e): V[i,e[0]+4:e[0]+int(.45*np.ptp(e))+5]=step[y,e[0]+4:e[0]+int(.45*np.ptp(e))+5]
    A=V[0].copy(); B=[]
    for i in range(1,len(rows)):
        q=np.full((5,N),-1e9)
        for j,s in enumerate(range(-2,3)): q[j,max(0,s):N+min(0,s)]=A[max(0,-s):N-max(0,s)]-.01*abs(s)
        j=q.argmax(0); B.append(j-2); A=q.max(0)+V[i]
    x=[int(A.argmax())]
    for j in B[::-1]: x.append(x[-1]-j[x[-1]])
    x=np.array(x[::-1]); v=V[np.arange(len(rows)),x]; n=int(.25*N)
    if np.median(v[:n])<.15: return none
    low=np.flatnonzero(median_filter(v,int(.05*N)|1)[n//2:]<.08); end=n//2+low[0] if len(low) else len(rows); line=np.zeros(N); line[rows[:end]]=x[:end]; far=np.arange(N)[None]<line[:,None]; far[:rows[end-1]]=False
    q=np.asarray(Image.fromarray(far).resize((h,h))); o=none.copy(); o[y0:y0+h,x0:x0+h]=q; return o&m
if 'far' in sys.argv[1:]:
    m=np.load('mask_left.npy'); f=far_shoe(D['left'],m)
    if f.any(): f|=far_leg(D["left"],m)
    np.save('far.npy',f)
    if f.any(): m=binary_opening(m&~f,iterations=2); n,_=label(m); s=np.bincount(n.ravel()); s[0]=0; np.save('mask_left.npy',n==s.argmax())
    print('far shoe: %d pixels beside the near one'%f.sum())
