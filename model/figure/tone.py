"""the hands take the skin tone of the face"""
from bake import *; from skimage.color import lab2rgb
c,j,img=bust(); f=c['face_picture']; im=np.asarray(img(0).convert('RGB'),'f4')/255; V=f['V']; z=V[:,2]-CFG['bust']+1558; k=(z>1530)&(z<1640)&(V[:,1]<-20); uv=f['uv'][k]; H,W=im.shape[:2]; q=rgb2lab(im[(uv[:,1]*H).astype(int).clip(0,H-1),(uv[:,0]*W).astype(int).clip(0,W-1)][None])[0]
h=np.asarray(Image.open('tex_hand_drawn.png').convert('RGB'),'f4')/255; l=rgb2lab(h); on=np.load('seen_hand.npy')>.02; print('face',np.median(q,0).round(1),'hand',np.median(l[on],0).round(1)); d=np.median(q,0)+np.array(CFG.get('grade',[0,0,0]))-np.median(l[on],0); l+=d*[.6,.9,.9]; Image.fromarray((lab2rgb(l).clip(0,1)*255+.5).astype('u1')).save('tex_hand.png')
if 'ring' in CFG.get('wear',{}) and os.path.exists('tex_bust.png'):      # the collar comes from the bust, the jacket below from the design: the same cloth on both sides of the seam tells how the two pictures differ in colour
    import pickle; C=CFG['wear']; a_,z_=np.array(C['ring'],float).T[:2]; f_=lambda V: V[:,2]-np.interp(np.degrees(np.arctan2(abs(V[:,0]),C['middle']-V[:,1])),a_,z_)
    def sample(im,uv,m): H,W=im.shape[:2]; return np.median(rgb2lab(im[(uv[m,1]*H).astype(int).clip(0,H-1),(uv[m,0]*W).astype(int).clip(0,W-1)][None])[0],0)
    w=c['clothes_picture']; b=np.asarray(Image.open('tex_bust.png').convert('RGB'),'f4')/255; e=f_(w['V']); below=lambda e,V: (e<-12)&(e>-45)&(V[:,1]<60)
    p=next(p for p in pickle.load(open('parts2.pkl','rb')) if p['name']=='coat'); Q=p['V'][p['T']].reshape(-1,3); t=np.asarray(Image.open('tex_top.png').convert('RGB'),'f4')/255; u=np.asarray(p['uv'],float).reshape(-1,2)*[1,-1]+[0,1]
    x,y=sample(b,w['uv'],below(e,w['V'])),sample(t,u,below(f_(Q),Q)); print('cloth of the bust',x.round(1),'of the design',y.round(1)); l=rgb2lab(b)+(y-x).clip(-14,14); Image.fromarray((lab2rgb(l).clip(0,1)*255+.5).astype('u1')).save('tex_bust.png')
