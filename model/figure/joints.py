"""joints of the hand from its shape, the rest from the body"""
from deform import *; from scipy.sparse.csgraph import dijkstra; import json
h=np.load('hand.npz'); V=h['V']+np.load('handshift.npy'); T=h['T']; f=np.load('handframe.npz'); L,Wd,Nn=f['L'],f['Wd'],f['Nn']
AX=np.array(CFG.get('cuff',{}).get('axis',[.354,-.164,-.936]));AX/=np.linalg.norm(AX)
E=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); w=np.linalg.norm(V[E[:,0]]-V[E[:,1]],axis=1); G=coo_matrix((w,(E[:,0],E[:,1])),(len(V),)*2).tocsr(); G=G.maximum(G.T)
H=CFG.get('hand',1.)      # size of the hand against the captain's
wr=np.argmin(V@AX); D0=dijkstra(G,indices=wr); D0[np.isinf(D0)]=0; tips=[]; d=D0.copy()
for _ in range(40):
    i=int(d.argmax()); e=dijkstra(G,indices=i); k=(e>13*H)&(e<17*H); r=np.linalg.norm(V[k]-V[k].mean(0),axis=1).max(); None
    d=np.where(e<30*H,0,d)
    if r<CFG.get('fingertip',12.5)*H: tips.append((i,e))
    if len(tips)==5: break
print([V[i].round() for i,_ in tips]); J={}
fing=[]
for i,e in tips:
    c=[];s=[]
    for t in np.arange(4,95,3.)*H:
        k=(e>t-2*H)&(e<t+2*H); c.append(V[k].mean(0)); q=V[k]-V[k].mean(0); s.append(np.sqrt((q**2).sum(1)).max())
    c,s=np.array(c),np.array(s); m=np.median(s[3:9]); web=next((k for k in range(5,len(s)) if s[k]>1.75*m),len(s)-1); fing.append((V[i]@Wd,V[i],c,(web*3+4)*H,e)); 
fing.sort(key=lambda a:-a[0]); print('order by width',[(round(a[0]),a[3],a[1].round().tolist()) for a in fing])
pickle_=dict(F=[(a[1],a[2],a[3]) for a in fing],E=np.array([a[4] for a in fing]))
import pickle; pickle.dump(pickle_,open('fingers.pkl','wb'))
