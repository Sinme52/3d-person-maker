"""the bare skin as one mesh: the body's neck bends onto the neck of the bust, what the dress and the shoes hide is cut away -> skin.npz"""
from cloth import *
V,F=dummy(); T=tri(F); hid=pickle.load(open('gown.pkl','rb'))['hidden']; c,j,img=bust(); zc=CFG['neck']; arm=is_arm(V)
def welded():
    """head of the bust, with and without picture, as one surface"""
    A=[c['face_picture'],c['face']]; P=np.vstack([a['V'] for a in A]); t=np.vstack([A[0]['T'],A[1]['T']+len(A[0]['V'])]); k,i,b=np.unique(np.round(P,2),axis=0,return_index=True,return_inverse=True); return P[i],np.ravel(b)[t]
HV,HT=welded(); HN=vnorm(HV,HT)
def calm(n=8):
    """the head's mesh is coarse at the neck: its shading there is evened out, so that the skin can go on with it"""
    E=np.vstack([HT[:,[0,1]],HT[:,[1,2]],HT[:,[2,0]]]); A=coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(len(HV),)*2).tocsr(); A.data[:]=1; A=diags(1/np.asarray(A.sum(1)).ravel().clip(1))@A; N=HN.copy(); k=ss(zc+30,zc+8,HV[:,2])[:,None]
    for _ in range(n): N=nz(N*(1-.7*k)+(A@N)*.7*k)
    return N
HN=calm(); n0=len(V)
# ---- the neck: every point near the cut goes to the bust's surface straight in front of or behind it
reach=CFG.get('neckreach',62.); band=np.flatnonzero((V[:,2]>zc-reach)&(V[:,2]<zc+16)&(abs(V[:,0])<130)&~arm); t=HT[(HV[HT][:,:,2]<zc+45).any(1)&(HV[HT][:,:,2]>zc-65).any(1)]; rg=np.random.default_rng(1); ar_=np.linalg.norm(np.cross(HV[t[:,1]]-HV[t[:,0]],HV[t[:,2]]-HV[t[:,0]]),axis=1); f=rg.choice(len(t),60000,p=ar_/ar_.sum()); u=rg.random((60000,2)); u=np.where(u.sum(1,keepdims=True)>1,1-u,u); b=np.c_[1-u.sum(1),u]; S=(HV[t[f]]*b[...,None]).sum(1); SN=nz((HN[t[f]]*b[...,None]).sum(1)); k=(S[:,2]<zc+40)&(S[:,2]>zc-60); S,SN=S[k],SN[k]; ok=(SN[:,2]>-.75); S,SN=S[ok],SN[ok]
yc=np.array([np.r_[S[abs(S[:,2]-z)<5][:,1].min(),S[abs(S[:,2]-z)<5][:,1].max()].mean() if (abs(S[:,2]-z)<5).sum()>9 else np.nan for z in np.arange(zc-70,zc+45,5)]); zz=np.arange(zc-70,zc+45,5); g_=~np.isnan(yc); yc=np.interp(zz,zz[g_],yc[g_]); C=lambda z: np.interp(z,zz,yc)
an=lambda P: np.arctan2(P[:,0],-(P[:,1]-C(P[:,2]))); rad=lambda P: np.hypot(P[:,0],P[:,1]-C(P[:,2]))
key=lambda P: np.c_[np.cos(an(P))*50,np.sin(an(P))*50,P[:,2].clip(zc-28,zc+16)*1.]; tr=cKDTree(key(S)); d,i=tr.query(key(V[band]),24); w=1/(d+1.)**2; w/=w.sum(1,keepdims=True); R=(rad(S)[i]*w).sum(1); N2=nz((SN[i]*w[...,None]).sum(1)); a=an(V[band]); z=V[band][:,2]
P=V.copy(); goal=np.stack([R*np.sin(a),C(z)-R*np.cos(a),z],-1); q=ss(zc-reach,zc-6,z)[:,None]; P[band]=V[band]*(1-q)+goal*q
E_=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); A=coo_matrix((np.ones(len(E_)*2),(np.r_[E_[:,0],E_[:,1]],np.r_[E_[:,1],E_[:,0]])),(n0,n0)).tocsr(); A.data[:]=1; A=diags(1/np.asarray(A.sum(1)).ravel().clip(1))@A; 
# between the shoulders and the head's neck a surface as smooth as possible; a part of the body's own relief (tendons, collarbones) stays, less of it higher up
near=(abs(V[:,0])<150)&(V[:,2]>zc-reach-60)&(V[:,2]<zc+16)&~arm; near[band]=1; ids=np.flatnonzero(near); mp=-np.ones(n0,int); mp[ids]=np.arange(len(ids)); t=mp[T[near[T].all(1)]]; e=np.unique(np.sort(np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1),axis=0); n=len(ids); B=coo_matrix((np.ones(len(e)*2),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(n,n)).tocsr(); L=diags(1/np.asarray(B.sum(1)).ravel().clip(1))@B-diags(np.ones(n))
x=V[ids]; z=x[:,2]; up=np.flatnonzero(z>zc-5); fix=np.zeros(n); goal_=x.copy(); inv=-np.ones(n0,int); inv[band]=np.arange(len(band)); ok=inv[ids]>=0; hi=ok&(z>zc-1.5); goal_[hi]=goal[inv[ids[hi]]]; dist=np.hypot(x[:,0]/1.35,x[:,1]-yc.mean()); low=(z<zc-reach)|(dist>98); rim=np.zeros(n,bool); u_,c_=np.unique(np.sort(np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1),axis=0,return_counts=True); rim[u_[c_==1].ravel()]=1; w_=np.where(hi|low|rim,1e3,0.); keepd=ss(zc-26,zc-reach-22,z)[:,None]*CFG.get('neckrelief',.85)
M=(L.T@L+diags(w_)).tocsc(); rhs=L.T@((L@x)*keepd)+w_[:,None]*goal_; P=V.copy(); P[ids]=splu(M).solve(rhs)
N=vnorm(P,T); m=np.zeros(n0); m[band]=ss(zc-9,zc-2,V[band][:,2]); G_=np.zeros((n0,3)); G_[band]=N2; N=nz(N*(1-m[:,None])+G_*m[:,None]); P=P-N*(.9*ss(zc-.5,zc+2.5,V[:,2])*~arm)[:,None]
# ---- cut: above the join, under the dress, in the shoes; the normals go with the points
def clipn(V,N,T,f):
    X6,T2=clip(np.c_[V,N],T,f); return X6[:,:3],nz(X6[:,3:]),T2
P,N,T=clipn(P,N,T,np.minimum(zc+2.5-P[:,2],-hid)); u=np.unique(T); 
from scipy.sparse.csgraph import connected_components as cc
_,l=cc(coo_matrix((np.ones(len(T)*2),(np.r_[T[:,0],T[:,1]],np.r_[T[:,1],T[:,2]])),(len(P),)*2),directed=False); s=np.bincount(l[T[:,0]]); print('pieces',np.sort(s)[::-1][:5]); keep=np.isin(l[T[:,0]],np.flatnonzero(s>4000)); Q,T=tidy(np.c_[P,N],T[keep]); P,N=Q[:,:3],Q[:,3:]
e=loops(T); print('skin',len(P),len(T),[(len(x),P[x].mean(0).round().tolist()) for x in e[:6]]); ring=[x for x in e if P[x][:,2].mean()>zc-5][0]; f=HV[abs(HV[:,2]-zc)<9]; print('off the head at the join: %.2f mm'%np.median(cKDTree(HV).query(P[ring])[0]))
k=HV[:,2]<zc+34; np.savez('skin.npz',V=P,N=N,T=T,zc=zc,headV=HV[k],headN=HN[k])
if __name__=='__main__':
    ms=[(P,T,(.80,.62,.52)),(*clip(HV,HT,HV[:,2]-zc),(.80,.62,.52))]; save(np.vstack([np.hstack([view(ms,s,.35,(-220,220,1330,1620))[0] for s in ('front','left','back')])]),'neck.png')
