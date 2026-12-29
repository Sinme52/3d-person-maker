"""skin, dress and shoes of a bare-armed figure as parts for unwrap.py -> parts.pkl; the hands are cut off the skin only for their finer picture, points and normals stay shared"""
from cloth import *
d=np.load('skin.npz'); V,N,T=d['V'],d['N'],d['T']; g=pickle.load(open('gown.pkl','rb')); q=CFG['cuff']; ax=np.array(q['axis'],float); ax/=np.linalg.norm(ax); P=[]
def below(s): return ((V[T].mean(1)*[s,1,1]-np.array(q['at'],float))@ax>0)&(V[T].mean(1)[:,0]*s>0)&is_arm(V[T].mean(1))
def skin(name,st,k):
    u=np.unique(T[k]); n=-np.ones(len(V),int); n[u]=np.arange(len(u)); P.append(dict(name=name,mat='skin',set=st,keep=1,V=V[u],N=N[u],T=n[T[k]],ids=u))
l,r=below(1),below(-1); skin('skin','skin',~(l|r)); skin('hand.L','hand',l); skin('hand.R','hand',r)
m=lambda q:(q[0]*[-1,1,1],q[1][:,::-1])
def add(name,mat,q,keep): P.append(dict(name=name,mat=mat,set='cloth',keep=keep,V=np.asarray(q[0],float),T=np.asarray(q[1],int)))
add('dress','satin',g['dress'],.3); add('petticoat','petticoat',g['petticoat'],1)
for n,mat,k in (('strap','satin',1),('shoe','shoe',.25),('sole','sole',.5),('heel','shoe',1)): add(n+'.L',mat,g[n],k); add(n+'.R',mat,m(g[n]),k)
pickle.dump(P,open('parts.pkl','wb')); print([(p['name'],len(p['T'])) for p in P])
