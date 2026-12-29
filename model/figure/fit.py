"""corrections after unwrapping: right hand, shirt cuffs, round toes, soles, belt"""
import pickle,numpy as np
P=pickle.load(open('parts1.pkl','rb')); AX=np.array([.354,-.164,-.936]);AX/=np.linalg.norm(AX);CP=np.array([365,-45,897.])
for p in P:
    if p['name'].startswith('shirt'):
        s=1 if p['name'].endswith('L') else -1; Q=p['V']*[s,1,1]; d=(Q-CP)@AX; d=d-d.max()+14; print(np.unique(d.round(0)))
        c=Q[d>4].mean(0); ax=c+((Q-c)@AX)[:,None]*AX; k=np.clip((2-d)/14,0,1)*.22; Q=Q+(ax-Q)*k[:,None]; p['V']=Q*[s,1,1]
pickle.dump(P,open('parts2.pkl','wb'))
import sys
c=next(p for p in P if p['name']=='coat'); V,T=c['V'],c['T']; C=V[T].mean(1); A=np.linalg.norm(np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]]),axis=1); m=[]
for s in (1,-1):
    Q=C*[s,1,1]; d=(Q-CP)@AX; k=(Q[:,0]>250)&(abs(d+15)<20); m.append((Q[k]*A[k][:,None]).sum(0)/A[k].sum())
sh=m[1]-m[0]; sh-=AX*(sh@AX); print('right sleeve against the left',sh.round(1)); np.save('rightshift.npy',sh*[-1,1,1])
for p in P:
    if p['name']=='shirt_cuff.R': p['V']=p['V']+sh*[-1,1,1]
P=[p for p in P if p['name']!='hand.R']; h=next(p for p in P if p['name']=='hand.L'); r=dict(h); r['name']='hand.R'; r['V']=h['V']*[-1,1,1]+sh*[-1,1,1]; r['T']=h['T'][:,::-1].copy(); r['uv']=h['uv'][:,::-1].copy(); P.append(r); pickle.dump(P,open('parts2.pkl','wb'))
from util import vnorm
ss=lambda a,b,x: (lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); D={p['name']:p for p in P}
for S,s in (('L',1),('R',-1)):          # a round toe, and the sole under it
    B=D['boot.'+S]; O=D['sole.'+S]; o=O['V'][160:320].copy(); q=o[abs(o[:,1]+95)<4]; x0,x1=q[:,0].min(),q[:,0].max(); xt=o[o[:,1].argmin(),0]; mid=(x0+x1)/2; w=(x1-x0)/2; e=2.35
    xc=lambda y: mid+(xt-mid)*np.clip((-95-y)/62,0,1); fr=o[o[:,1]<-60]; oy=np.argsort(fr[:,1]); zb=lambda y: np.interp(y,fr[oy,1],fr[oy,2])
    def cap(V,w,L,h):
        y=V[:,1]; a=np.stack([(V[:,0]-xc(y))/w,np.maximum(-95-y,0)/L,np.maximum(V[:,2]-zb(y),0)/h if h else 0*y],1); r=(np.abs(a)**e).sum(1)**(1/e); a=a/np.maximum(r,.05)[:,None]; Y=-95-a[:,1]*L; Y=np.where(y>-95,y,Y); return np.stack([xc(Y)+a[:,0]*w,Y,(zb(Y)+a[:,2]*h) if h else V[:,2]],1)
    V=B['V'].copy(); t=ss(-86,-112,V[:,1])*ss(16,26,V[:,2]-zb(V[:,1])+20); V=V+(cap(V,w-3.2,59,47.)-V)*t[:,None]; B['V']=V
    t=ss(-86,-108,o[:,1]); d=(cap(o,w,62.5,0)-o)*t[:,None]; O['V']=O['V'].copy(); k=len(O['V'])//160; O['V'][:160*k]+=np.tile(d,(k,1)); O['V'][160*3:160*4,2]+=0
for p in P:
    n=p['name']; V=p['V']=p['V'].copy()
    if n.startswith(('sole','heel')):
        m=160 if n.startswith('sole') else 80; c=V[:m].mean(0); d=V[:m]-c; d[:,2]=0; V[:m]-=d/np.linalg.norm(d,axis=1,keepdims=True)*7; V[:m,2]+=9 if m==160 else 4
    if n=='belt':
        r=V-[0,-8,0]; r[:,2]=0; r/=np.linalg.norm(r,axis=1,keepdims=True); k=np.isin(np.arange(len(V))%9,(0,8)); V[k]-=r[k]*14
pickle.dump(P,open('parts2.pkl','wb'))
