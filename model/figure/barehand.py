"""the hand of a bare arm is the body's own: hand.npz as hand.py would leave it, without laying it over a drawing"""
from deform import *
V,F=dummy(); T=tri(F); up=CFG['cuff']['at'][2]+62; i=np.flatnonzero((V[:,0]>0)&is_arm(V)&(V[:,2]<up)); n=-np.ones(len(V),int); n[i]=np.arange(len(i)); np.savez('hand.npz',V=V[i],T=n[T[(n[T]>=0).all(1)]],p=np.r_[0,0,0,0,0,0,1.],ids=i); np.save('handshift.npy',np.zeros(3)); np.save('rightshift.npy',np.zeros(3)); print(len(i),'points')
