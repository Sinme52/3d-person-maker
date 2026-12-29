"""lay the drawings on the unwrapped parts"""
from deform import *; import pickle
from scipy.ndimage import maximum_filter, binary_dilation
from scipy.spatial import cKDTree
SZ=dict(top=4096,low=4096,hand=2048)
def world():
    P=pickle.load(open('parts2.pkl','rb')); return P
def smoothn(V,T,n=25):
    N=vnorm(V,T); E=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); A=coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(len(V),)*2).tocsr(); A=diags(1/np.asarray(A.sum(1)).ravel().clip(1))@A
    for _ in range(n): N=.5*N+.5*(A@N)
    return N/np.linalg.norm(N,axis=1,keepdims=True).clip(1e-9)
class Cam:
    """flat picture: r,u,d axes; origin: world coordinates (along r, along u) of the upper left corner; px mm per pixel; pick(names) which parts it shows"""
    def __init__(s,img,r,u,d,o,px,shows,trust=1.,mask=None,parts=None,name=''):
        s.img,s.r,s.u,s.d,s.o,s.px,s.trust,s.shows,s.name=img,r,u,d,o,px,trust,shows,name; h,w=img.shape[:2]; k=[p for p in parts if shows(p['name'])]
        off=np.cumsum([0]+[len(p['V']) for p in k]); V=np.vstack([p['V'] for p in k]); T=np.vstack([p['T']+a for p,a in zip(k,off)]); q=2 if px<.6 else 1; s.q=q
        I,B=raster(s.at(V)/q,T,w//q,h//q,V@d); D=np.where(I>=0,((V@d)[T[I]]*B).sum(-1),-1e9).astype('f4'); s.D=maximum_filter(D,int(6/(px*q))|1); s.D0=D; on=I>=0
        m=on if mask is None else mask[::q,::q][:h//q,:w//q]; s.rim=edt(m&on).astype('f4')*q*px
    def at(s,V): return np.stack([(V@s.r-s.o[0])/s.px,(s.o[1]-V@s.u)/s.px],-1)
    def look(s,P,N):
        p=s.at(P); dep=P@s.d; i=np.floor(p/s.q).astype(int); h,w=s.D.shape; ok=(i>=0).all(1)&(i[:,0]<w)&(i[:,1]<h); i=i.clip(0,[w-1,h-1]); f=N@s.d
        see=ok&(dep>s.D[i[:,1],i[:,0]]-14)&(dep>s.D0[i[:,1],i[:,0]]-4); W=s.trust*np.clip(f,0,1)**4*np.clip((s.rim[i[:,1],i[:,0]]-1.2)/3,0,1)*see
        return samp(s.img,p),W
def texels(P,st):
    n=SZ[st]; out=[]; uv=[];ow=[];ti=[]
    for k,p in enumerate(P):
        if p['set']==st: uv.append(p['uv'].reshape(-1,2)); ow.append(np.full(len(p['T']),k)); ti.append(np.arange(len(p['T'])))
    q=np.vstack(uv); ow=np.concatenate(ow); ti=np.concatenate(ti); I,B=raster(np.stack([q[:,0]*n,(1-q[:,1])*n],-1),np.arange(len(q)).reshape(-1,3),n,n); on=I>=0; t=I[on]; b=B[on]; k=ow[t]; Pn=np.empty((len(t),3)); Nn=np.empty((len(t),3))
    for j in np.unique(k):
        a=k==j; T=P[j]['T'][ti[t[a]]]; Pn[a]=(P[j]['V'][T]*b[a][...,None]).sum(1); Nn[a]=(P[j]['Ns'][T]*b[a][...,None]).sum(1)
    Nn/=np.linalg.norm(Nn,axis=1,keepdims=True).clip(1e-9); return on,k,Pn,Nn
FIX=dict(gold=(.60,.45,.22),lining=(.055,.06,.085),linen=(.86,.85,.82))
def noise(P,s): return np.sin(P[:,0]*s+1.3*np.sin(P[:,1]*s*.7))*np.sin(P[:,1]*s*1.1+P[:,2]*s*.3)*np.sin(P[:,2]*s+.9*np.sin(P[:,0]*s*.9))
def paint(P,st,cams,only=None):
    on,k,X_,N=texels(P,st); C=np.zeros((len(k),3)); Wt=np.zeros(len(k))
    from concurrent.futures import ThreadPoolExecutor
    def one(j):
        a=np.flatnonzero(k==j); p=P[j]; c=np.zeros((len(a),3)); w=np.zeros(len(a)); nm=p['name']
        for q in cams:
            if not q.shows(nm) or (p.get('view') and getattr(q,'view',None) not in (None,p['view'])): continue
            col,ww=q.look(X_[a],N[a]); 
            if p.get('view'): ww=np.where(np.ones(len(a),bool),q.trust,0.)
            c+=col*ww[:,None]; w+=ww
        return a,c/w.clip(1e-9)[:,None],w
    with ThreadPoolExecutor(4) as ex:
        for a,c,w in ex.map(one,np.unique(k)): C[a]=c; Wt[a]=w
    raw=Wt.copy()
    for m in np.unique([P[j]['mat'] for j in np.unique(k)]):
        a=np.flatnonzero(np.isin(k,[j for j in range(len(P)) if P[j]['mat']==m]))
        if m in FIX:
            f=np.array(FIX[m]); s=1+.10*noise(X_[a],.9)+.08*noise(X_[a],2.3); 
            if m=='gold': s=1+.28*np.sin((X_[a]@np.array([.8,1.1,1.6]))*2.2)
            C[a]=f*s[:,None]; Wt[a]=1; continue
        good=a[Wt[a]>.02]; bad=a[Wt[a]<=.02]
        if len(good)==0: continue
        if len(bad):
            g=good[::max(1,len(good)//50000)]; tr=cKDTree(X_[g]); d,j=tr.query(X_[bad],16,workers=4); w=1/(d+6)**2; C[bad]=(C[g][j]*w[...,None]).sum(1)/w.sum(1)[:,None]*(1+.10*noise(X_[bad],1.7)+.07*noise(X_[bad],4.1))[:,None]
        # a soft step from seen to unseen
    n=SZ[st]; O=np.zeros((n,n,3),'f4'); O[on]=C; M=np.zeros((n,n),'f4'); M[on]=raw; d,i=edt(~on,return_indices=True); O=O[i[0],i[1]]; return O,M,on
def main_cams(P):
    im=np.asarray(Image.open('design2.png').convert('RGB'),'f4')/255; D=dict(front=im[:,:2560],left=im[:,2560:5120],back=im[:,5120:]); D['right']=D['left'][:,::-1]; S=load(); out=[]
    for s in VS:
        m=np.kron(S[s]['mask'],np.ones((2,2),bool)); c=Cam(D[s].copy(),R4[s],Z,DD[s],(-C0[s],ZT+DZ),PX/2,lambda n:True,1.,m,P,s); c.view=s; out.append(c)
    return out
def prepare():
    P=world(); 
    for p in P: p['Ns']=vnorm(p['V'],p['T']) if p.get('view') or p['set']=='hand' else smoothn(p['V'],p['T'],8 if p['set']=='top' else 12)
    return P
if __name__=='__main__':
    t=time.time(); P=prepare(); cams=main_cams(P); print('cams %.0f'%(time.time()-t))
    for st in ('top','low'):
        O,M,on=paint(P,st,cams); Image.fromarray((O.clip(0,1)*255+.5).astype('u1')).save(f'tex_{st}.png',compress_level=1); np.save(f'seen_{st}.npy',M.astype('f2')); print(st,'%.0fs'%(time.time()-t),'filled %.2f'%on.mean(),'seen %.2f'%(M[on]>.02).mean())
