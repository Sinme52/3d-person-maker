"""how bare skin, dress and shoes follow the skeleton -> rig.pkl"""
from bones import *
P=pickle.load(open('parts1.pkl','rb')); by={p['name']:p for p in P}; O={}; g=CFG['gown']; zc=CFG['neck']; q_=CFG['cuff']; ax=nz(np.array(q_['axis'],float)); at=np.array(q_['at'],float)
# ---- the dress: the bodice goes with the body under it, the skirt with its own joints all round
BN=[(np.radians(a),f'skirt_{n}.{S}') for a,n,S in ((38,'front','L'),(90,'side','L'),(142,'back','L'),(-142,'back','R'),(-90,'side','R'),(-38,'front','R'))]; A_=np.array(g['axis'],float)
def gownw(V):
    w=fromBody(V)
    for S in 'LR':
        for n in ('upperarm.','forearm.','hand.','shoulder.'): w=move(w,[n+S],'chest')
        w=move(w,['thigh.'+S,'shin.'+S,'foot.'+S,'toe.'+S],'hips')
    w=move(w,['neck','head'],'chest'); z=V[:,2]; y=np.interp(z,*A_.T); a=np.arctan2(V[:,0],-(V[:,1]-y)); r=np.hypot(V[:,0],V[:,1]-y); an=np.array([b[0] for b in BN]); da=abs((a[:,None]-an+np.pi)%(2*np.pi)-np.pi); f=np.exp(-(da/np.radians(34))**2*(np.minimum(r/60,1)[:,None])); f/=f.sum(1,keepdims=True); K=np.zeros_like(w)
    for i,(_,n) in enumerate(BN): K[:,IX[n]]+=f[:,i]
    low=ss(1090,930,z)[:,None]; return norm(w*(1-low)+K*low)
# ---- the skin as one: heat weights, the hands by the distance from the finger tips, the neck as the head's own mesh has it
d=np.load('skin.npz'); V,T=d['V'],d['T']; arm=is_arm(V); w=fromBody(V)
for S in 'LR': w=move(w,['thigh.'+S],'hips') if 0 else w
w=smooth(w,T,16)
for s,S in ((1,'L'),(-1,'R')):
    al=(V*[s,1,1]-at)@ax; u=np.flatnonzero(arm&(V[:,0]*s>0)&(al>-52)); n=-np.ones(len(V),int); n[u]=np.arange(len(u)); t=n[T]; t=t[(t>=0).all(1)]; k=ss(-50,-18,al[u])[:,None]; w[u]=w[u]*(1-k)+handweights(dict(V=V[u],T=t),S,s)*k
DW=gownw(by['dress']['V']); DW=smooth(DW,by['dress']['T'],10); dt=cKDTree(by['dress']['V']); e,i=dt.query(V,6); k=(ss(60,12,e[:,0])*ss(6,-10,abs(V[:,0])-np.interp(V[:,2],*np.array(CFG['arm'],float).T))*(V[:,2]>1000))[:,None]; w=w*(1-k)+DW[i].mean(1)*k      # by the edge of the dress the skin moves with it
b=CFG['bust']-1558; q=V[:,2]-.4*V[:,1]; h=ss(1468+b,1512+b,q); k=(ss(zc-70,zc-4,V[:,2])*~arm)[:,None]; w=move(w,['head'],'neck'); w=norm(w*(1-k)+(one('head',len(V))*h[:,None]+one('neck',len(V))*(1-h)[:,None])*k)
for S in 'LR':      # shoulder blade and chest, inward of the armpit, go with the trunk and the shoulder, not with the upper arm: a strap lies there and would fold
    x=w[:,IX['upperarm.'+S]]*ss(140,100,abs(V[:,0])); g=ss(1330+b,1400+b,V[:,2]); w[:,IX['upperarm.'+S]]-=x; w[:,IX['shoulder.'+S]]+=x*g; w[:,IX['chest']]+=x*(1-g)
for n in ('skin','hand.L','hand.R'): O[n]=w[by[n]['ids']]
st=cKDTree(V)
for n in ('dress','petticoat'): O[n]=gownw(by[n]['V'])
O['dress']=DW
for S in 'LR':
    q=by['strap.'+S]; W1=w[st.query(q['V'],8)[1]].mean(1); W2=O['dress'][dt.query(q['V'],8)[1]].mean(1); k=ss(35,5,dt.query(q['V'])[0])[:,None]; O['strap.'+S]=smooth(norm(W1*(1-k)+W2*k),q['T'],6)
# ---- shoes: stiff up to the ball of the foot
tp,he=np.array(AT['toe'],float),np.array(AT['foot'],float); e=nz((tp-he)*[1,1,0])
for S,s in (('L',1),('R',-1)):
    for n in ('shoe.','sole.','heel.'): t=ss(-16,20,(by[n+S]['V']*[s,1,1]-tp)@e)*(n!='heel.'); O[n+S]=one('foot.'+S,len(t))*(1-t)[:,None]+one('toe.'+S,len(t))*t[:,None]
assert set(O)==set(by),set(by)^set(O)
pickle.dump(P,open('parts2.pkl','wb')); save_rig(O,by)
