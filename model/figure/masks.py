"""outlines of the drawn figure -> mask_*.npy, and how well the drawing sits on the guide"""
from align import *
from scipy.optimize import minimize
D=panels('img/design.jpg'); G=panels('guide1.png'); out={}
for s in D:
    m=fg(D[s]); np.save(f'mask_{s}.npy',m); g=fg(G[s]); lo=330; m,g=m[:lo+20],g[:lo+20]; f=edt(~g)-edt(g); y,x=np.nonzero(m&(edt(m)<1.5)); k=y<lo; y,x=y[k][::2].astype(float),x[k][::2].astype(float)
    cost=lambda p: np.minimum(abs(map_coordinates(f,[(y-200)*p[0]+200+p[2],(x-640)*p[0]+640+p[1]],order=1,mode='nearest')),12).mean()
    best=min((minimize(cost,[1+a,dx,dy],method='Nelder-Mead',options=dict(initial_simplex=[[1+a,dx,dy],[1.02+a,dx,dy],[1+a,dx+6,dy],[1+a,dx,dy+6]])) for a in (0,.02) for dx in (-8,8) for dy in (0,8)),key=lambda r:r.fun)
    print(s,best.fun,best.x)
