"""the armless side goes into the side view -> img/bare.jpg (its own size: a crop of the side view, 600 x 1080 at 340,300, painted at twice the size); the drawing at twice its size -> design2.png"""
from util import *
im=np.asarray(Image.open('img/design.jpg').convert('RGB').crop((1280,0,2560,2160)),float); b=np.asarray(Image.open('img/side.jpg').convert('RGB').resize((600,1080),Image.LANCZOS),float); o=im[300:1380,340:940]
w=np.minimum(np.minimum.outer(np.arange(1080),np.full(600,999)),np.minimum.outer(np.arange(1080)[::-1],np.full(600,999))); w=np.clip(w/24.,0,1)[...,None]; im[300:1380,340:940]=o*(1-w)+b*w
Image.fromarray(im.clip(0,255).astype('u1')).save('img/bare.jpg',quality=95,subsampling=0)
Image.open('img/design.jpg').convert('RGB').resize((7680,4320),Image.LANCZOS).save('design2.png',compress_level=3)
