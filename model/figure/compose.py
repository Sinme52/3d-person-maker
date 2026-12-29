"""the retouched patches go into the drawing at twice its size -> design2.png"""
from align import *
im=Image.open('img/design.jpg').convert('RGB'); A=np.asarray(im.resize((7680,4320),Image.LANCZOS),'f4')/255
for f,(x0,y0,x1,y1) in dict(c1f=(400,560,912,1072),c2f=(130,850,330,1050),c3f=(950,850,1150,1050),c4f=(1700,850,2000,1050)).items():
    b=np.asarray(Image.open(f'img/{f}.jpg').convert('RGB').resize((2*(x1-x0),2*(y1-y0)),Image.LANCZOS),'f4')/255; o=A[2*y0:2*y1,2*x0:2*x1]
    l=rgb2lab(o); navy=(l[...,0]<30)&(l[...,2]<2); g=np.median(o[navy],0)/np.median(rgb if (rgb:=b[navy]).size else 1,0); print(f,g)
    k=(rgb2lab(b)[...,2]<0)&(rgb2lab(b)[...,0]<45); b=np.where(k[...,None],b*g,b)
    h,w=b.shape[:2]; e=np.minimum(np.minimum.outer(np.arange(h),np.full(w,9999)),np.minimum.outer(np.arange(h)[::-1],np.full(w,9999))); e=np.minimum(e,np.minimum(np.arange(w),np.arange(w)[::-1])[None]); 
    m=np.clip(e/50.,0,1)[...,None]; A[2*y0:2*y1,2*x0:2*x1]=o*(1-m)+b*m
Image.fromarray((A.clip(0,1)*255).astype('u1')).save('design2.png'); 
