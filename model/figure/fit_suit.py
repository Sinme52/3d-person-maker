"""after unwrapping: the right hand is the left one mirrored -> parts2.pkl"""
import pickle,numpy as np
P=pickle.load(open('parts1.pkl','rb')); h=next(p for p in P if p['name']=='hand.L'); r=dict(h); r['name']='hand.R'; r['V']=h['V']*[-1,1,1]+np.load('rightshift.npy'); r['T']=h['T'][:,::-1].copy(); r['uv']=h['uv'][:,::-1].copy(); P.append(r); pickle.dump(P,open('parts2.pkl','wb')); print([(p['name'],len(p['T']),p['set']) for p in P])
