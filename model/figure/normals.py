"""surface directions seen in the drawing (DAViD), in overlapping tiles"""
import sys,numpy as np
import os; sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'../..',d) for d in('.claude/skills/3d-person-maker/scripts','scripts')]      # in the repository, in the packed plugin
import views
from PIL import Image
from scipy.ndimage import gaussian_filter as gf
im=Image.open(sys.argv[1]).convert('RGB'); out=sys.argv[2]; W0=1280; S=800   # tile: 667 mm
a=np.asarray(im,float)/255; np_=im.width//W0; YS=(0,340,680,1020,1360) if len(sys.argv)<4 else tuple(range(0,1361,170))      # a third argument: more tiles, each counting by how sure it is
ask={}
for p in range(np_):
    pan=im.crop((p*W0,0,(p+1)*W0,2160))
    for y in YS:
        for x in (0,240,480): ask[p,y,x]=pan.crop((x,y,x+S,y+S))
got=views.predict(ask)
ramp=np.minimum(np.arange(S)+1,S-np.arange(S)).clip(0,200)/200.; w=np.minimum.outer(ramp,ramp)**2+1e-4
res=[]
for p in range(np_):
    N=np.zeros((3,2160,W0)); K=np.zeros((2160,W0)); M=np.zeros((2160,W0))
    for y in YS:
        for x in (0,240,480):
            d,n,f=got[p,y,x]
            up=lambda c: np.asarray(Image.fromarray(np.asarray(c,'f4')).resize((S,S),Image.BICUBIC))
            sure=w if len(sys.argv)<4 else w*(up(f).clip(0,1)+.01)
            for c in range(3): N[c,y:y+S,x:x+S]+=up(n[c])*sure
            M[y:y+S,x:x+S]+=up(f)*w; K[y:y+S,x:x+S]+=w
    N/=np.linalg.norm(N,axis=0)+1e-9; res.append((N.astype('f4'),(M/K).astype('f4')))
np.savez(out,N=np.stack([r[0] for r in res]),M=np.stack([r[1] for r in res]))
v=np.hstack([np.where((r[1]>.5)[...,None],(r[0].transpose(1,2,0)+1)/2,.9) for r in res]); Image.fromarray((v*255).clip(0,255).astype('u1')).resize((640*np_,1080)).save(out+'.jpg')
