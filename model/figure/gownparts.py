"""the parts that gown.py made, with plain colours, for previews and for the guide picture"""
import pickle, numpy as np
def PC():
    g=pickle.load(open('gown.pkl','rb')); m=lambda q:(q[0]*[-1,1,1],q[1][:,::-1]); green,dark,sole=(.10,.36,.27),(.09,.12,.11),(.5,.4,.3)
    return [(*g['dress'],green),(*g['petticoat'],(.05,.14,.11)),(*g['strap'],green),(*m(g['strap']),green)]+[(*f(g[n]),c) for n,c in (('shoe',dark),('sole',sole),('heel',dark)) for f in (lambda q:q,m)]
