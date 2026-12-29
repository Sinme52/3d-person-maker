"""how jacket, trousers, boots and hands follow the skeleton -> rig.pkl"""
from bones import *; from paint_suit import ARMS
P=pickle.load(open('parts2.pkl','rb')); by={p['name']:p for p in P}; O={}; k=CFG['k']; pit=CFG['armpit']; zh=CFG['waist'][0][1]
c=by['coat']; c.setdefault('V0',c['V']); c['V']=sleevehead(c['V0'],c['T'],CFG.get('folds',1.5)) if CFG.get('sleevehead',1) else c['V0']; X_=c['V']; w=fromBody(X_); a=ARMS(X_); x_=np.abs(X_[:,0])
for S in 'LR': q=w[:,IX['shoulder.'+S]]*(1-ss(60*k,150*k,x_)); w[:,IX['chest']]+=q; w[:,IX['shoulder.'+S]]-=q; w=move(w,['hand.'+S],'forearm.'+S); w=move(w,['thigh.'+S],'hips')
side=(1-a)*ss(pit+75,pit+5,X_[:,2])
for S in 'LR':
    for n in ('upperarm.','forearm.'): q=w[:,IX[n+S]]*side; u=ss(AT['spine'][2]+10,AT['spine'][2]+130,X_[:,2]); w[:,IX['chest']]+=q*u; w[:,IX['spine']]+=q*(1-u); w[:,IX[n+S]]-=q
# the lower sleeve belongs to the forearm, not to the hip beside it
for n in ('hips','spine','chest'):
    q=w[:,IX[n]]*a*ss(pit-20,pit-110,X_[:,2]); 
    for S,s in (('L',1),('R',-1)): w[:,IX['forearm.'+S]]+=q*(X_[:,0]*s>0)
    w[:,IX[n]]-=q
w=move(w,['head'],'neck'); w=move(w,['neck'],'chest',.8); w=smooth(w,c['T'],14); R_=CFG.get('underarm',160.); w=underarm(X_,c['T'],w,a,R_) if R_ else w; torso=1-a; low=(1-ss(zh+15,zh+110,X_[:,2]))*torso; w=norm(w*(1-low)[:,None]+one('hips',len(X_))*low[:,None]); O['coat']=w; ct=cKDTree(X_)
q=by['collar']; V=q['V']; w=O['coat'][ct.query(V,6)[1]].mean(1); arm_=[IX[f'{n}.{S}'] for n in('upperarm','forearm') for S in 'LR']; t=w[:,arm_].sum(1); w[:,arm_]*=.35; w[:,IX['chest']]+=t*.65; t=ss(AT['neck'][2]-30,AT['neck'][2]+45,V[:,2])*.4; O['collar']=smooth(norm(w*(1-t)[:,None]+one('neck',len(t))*t[:,None]),q['T'],6)
q=by['trousers']; V=q['V']; w=fromBody(V); up=ss(min(AT['thigh'][2]-45,zh-80),min(AT['thigh'][2]+45,zh+5),V[:,2])      # under the jacket they hang from the hips, or a raised knee would push them out through its hem
for S in 'LR': w=move(w,['foot.'+S,'toe.'+S],'shin.'+S); w=move(w,['hand.'+S,'forearm.'+S,'upperarm.'+S],'hips'); t=w[:,IX['thigh.'+S]]*up; w[:,IX['hips']]+=t; w[:,IX['thigh.'+S]]-=t
w=move(w,['spine','chest'],'hips'); O['trousers']=smooth(w,q['T'],10)
B=CFG['boot']; tp,he=np.array(B['toe'],float),np.array(B['heel'],float); e=(he-tp)/np.linalg.norm(he-tp); s0=(np.array(AT['toe'][:2])-tp)@e
for S,s in (('L',1),('R',-1)):
    al=lambda V: (V[:,:2]*[s,1]-tp)@e; bend=lambda V: ss(s0+22,s0-22,al(V))
    q=by['boot.'+S]; V=q['V']; t=bend(V); sh=ss(AT['foot'][2]-15,AT['foot'][2]+45,V[:,2]); O['boot.'+S]=one('foot.'+S,len(V))*((1-t)*(1-sh))[:,None]+one('toe.'+S,len(V))*(t*(1-sh))[:,None]+one('shin.'+S,len(V))*sh[:,None]
    for n in('sole.','heel.'): t=bend(by[n+S]['V'])*(n=='sole.'); O[n+S]=one('foot.'+S,len(t))*(1-t)[:,None]+one('toe.'+S,len(t))*t[:,None]
    O['hand.'+S]=handweights(by['hand.'+S],S,s)
assert set(O)==set(by),set(by)-set(O)
pickle.dump(P,open('parts2.pkl','wb'))
save_rig(O,by)
