"""how the parts of the captain follow the skeleton -> rig.pkl"""
from bones import *
P=pickle.load(open('parts2.pkl','rb')); by={p['name']:p for p in P}; O={}
c=by['coat']; c.setdefault('V0',c['V']); c['V']=sleevehead(c['V0'],c['T']); X_=c['V']; w=fromBody(X_); sk_=1-ss(60,150,np.abs(X_[:,0]))
for S in 'LR': x=w[:,IX['shoulder.'+S]]*sk_; w[:,IX['chest']]+=x; w[:,IX['shoulder.'+S]]-=x
for S in 'LR': w=move(w,['hand.'+S],'forearm.'+S); w=move(w,['thigh.'+S],'hips')
side_=(1-np.clip((np.abs(X_[:,0])-168)/16,0,1))*ss(1345,1275,X_[:,2])
for S in 'LR':
    for a in ('upperarm.','forearm.'):
        x=w[:,IX[a+S]]*side_; u=ss(1120,1240,X_[:,2]); w[:,IX['chest']]+=x*u; w[:,IX['spine']]+=x*(1-u); w[:,IX[a+S]]-=x
w=move(w,['head'],'neck'); w=move(w,['neck'],'chest',.8); w=smooth(w,c['T'],14); w=underarm(X_,c['T'],w,np.clip((np.abs(X_[:,0])-168)/16,0,1))
torso=1-w[:,[IX[n+'.'+S] for n in('upperarm','forearm') for S in 'LR']].sum(1); low=(1-ss(1095,1165,X_[:,2]))*torso; h=one('hips',len(X_)); w=norm(w*(1-low)[:,None]+h*low[:,None]*1.); O['coat']=w; ct=cKDTree(X_)
q=by['collar']; w=O['coat'][ct.query(q['V'],6)[1]].mean(1); k=ss(1448,1490,q['V'][:,2])*.35; O['collar']=smooth(norm(w*(1-k)[:,None]+one('neck',len(k))*k[:,None]),q['T'],4)
q=by['trousers']; w=fromBody(q['V']); 
for S in 'LR': w=move(w,['foot.'+S,'toe.'+S],'shin.'+S)
O['trousers']=smooth(w,q['T'],10)
for S,s in (('L',1),('R',-1)):
    q=by['boot.'+S]; w=fromBody(q['V']); w=move(w,['thigh.'+S],'shin.'+S); w=smooth(w,q['T'],8); 
    z=q['V'][:,2]; y=q['V'][:,1]; t=ss(-52,-98,y); f=w[:,[IX['foot.'+S],IX['toe.'+S]]].sum(1); w[:,IX['foot.'+S]]=f*(1-t); w[:,IX['toe.'+S]]=f*t; O['boot.'+S]=norm(w)
    for n in('sole.','heel.'):
        q=by[n+S]; t=ss(-52,-98,q['V'][:,1]); O[n+S]=one('foot.'+S,len(t))*(1-t)[:,None]+one('toe.'+S,len(t))*t[:,None]
    O['hand.'+S]=handweights(by['hand.'+S],S,s)
    O['shirt_cuff.'+S]=one('forearm.'+S,len(by['shirt_cuff.'+S]['V']))
def skirt(X_):
    a=np.arctan2(X_[:,1]-25,np.abs(X_[:,0])); fr=ss(np.radians(-5),np.radians(-50),a); bk=ss(np.radians(5),np.radians(50),a); sd=1-fr-bk; w=np.zeros((len(X_),len(NAMES))); L=ss(-14,14,X_[:,0]); t=ss(1062,985,X_[:,2])
    for S,g in(('L',L),('R',1-L)):
        for n,k in(('front',fr),('side',sd),('back',bk)): w[:,IX[f'skirt_{n}.{S}']]=g*k*t
    w[:,IX['hips']]=1-t; return w
for p in P:
    n=p['name']
    if n in O: continue
    if n.startswith(('skirt','piping')):
        X_=p['V'].copy(); s=1 if '.L' in n else -1 if '.R' in n else 0
        if s: X_[:,0]=np.maximum(X_[:,0]*s,14.1)*s       # the halves part at the slits
        O[n]=skirt(X_)
    elif p['like']=='belt' or n.startswith(('belt','loop','buckle','tongue')): O[n]=one('hips',len(p['V']))
    else: w=O['coat'][ct.query(p['V'],8)[1]].mean((0,1)); O[n]=np.tile(w/w.sum(),(len(p['V']),1)); print(n,[(NAMES[i],round(w[i],2)) for i in w.argsort()[::-1][:3] if w[i]>.05])
pickle.dump(P,open('parts2.pkl','wb')); save_rig(O,by)
