"""the drawing: panels, what is figure and what is ground"""
from util import *
from scipy.ndimage import binary_opening, binary_fill_holes, label, distance_transform_edt as edt, map_coordinates
from skimage.color import rgb2lab
PX=CFG['px']; ZT=CFG['top']; HW=640*PX
def panels(f):
    a=np.asarray(Image.open(f).convert('RGB'),'f4')/255; return dict(front=a[:,:1280],left=a[:,1280:2560],back=a[:,2560:])
def fg(a):
    l=rgb2lab(a); bg=np.median(l[:60].reshape(-1,3),0); m=np.linalg.norm(l-bg,axis=-1)>7; m=binary_opening(m,iterations=1); n,_=label(m); s=np.bincount(n.ravel()); s[0]=0; m=n==s.argmax()
    h,_=label(~m); s=np.bincount(h.ravel()); return m|((s<150)[h]&~m)
