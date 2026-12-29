"""second version: armless side picture, the inner sides from the outer pictures, colour gates, the hand"""
from bake import *; import sys, threading
def lab_ok(img,kind):
    l=rgb2lab(img[::2,::2]); b=l[...,2]; a=l[...,1]
    if kind=='skin': bad=(a>11.5)&(a>.62*b)&(l[...,0]>22)|(l[...,0]>62)&(b<14)
    if kind=='cloth': bad=(gf(b,2)>0)         # navy: no brass, no leather, no skin
    if kind=='trouser': bad=(b>9)|(l[...,0]>48)
    bad=binary_dilation(bad,iterations=3); return np.kron(~bad,np.ones((2,2),bool))
def armside(P,x): return np.clip((np.abs(P[:,0])-172)/14,0,1)*(P[:,2]<1470)
def cams2(P):
    base=main_cams(P); by={c.name:c for c in base}; side=np.asarray(Image.open('img/side.jpg').convert('RGB'),'f4')/255
    full=by['left'].img.copy(); full[600:2760,680:1880]=side; im=dict(left=full,right=full[:,::-1].copy())
    body=[]                                   # the parts without arms and hands
    for p in P:
        if p['name'].startswith(('hand','cuff','shirt_cuff')): continue
        q=dict(p)
        if p['name']=='coat': q['T']=p['T'][(np.abs(p['V'][p['T'],0])<182).all(1)]
        body.append(q)
    out=[]
    for s in ('left','right'):
        c=by[s]; l=rgb2lab(im[s]); m=binary_fill_holes(~((l[...,0]>68)&(np.abs(l[...,1])<6)&(np.abs(l[...,2])<8))); m=binary_opening(m,iterations=3)
        n=Cam(im[s],c.r,Z,c.d,c.o,c.px,lambda n:True,1.,m,body,s+'_bare'); n.view='bare'; out.append(n)
    gate={s:lab_ok(by[s].img,'cloth') for s in ('front','back')}; gate.update({s+'_bare':lab_ok(im[s],'cloth') for s in ('left','right')}); tg={s:lab_ok(by[s].img,'trouser') for s in by}; sk={s:lab_ok(by[s].img,'skin') for s in by}
    def G(g,p): i=np.floor(p).astype(int); h,w=g.shape; i=i.clip(0,[w-1,h-1]); return g[i[:,1],i[:,0]]
    def look(q,name,X_,N):
        nm=q.name; bare=nm.endswith('_bare'); col,w=q.look(X_,N); pix_=q.at(X_)
        if name=='coat':
            a=armside(X_,0); w=w*((1-a) if bare else a if nm in('left','right') else 1)
            if not bare: w=w*np.where((X_[:,2]<1010)&(a>.5),G(sk[nm],pix_),1)
            if nm=='front': w=w*np.where((X_[:,2]<1075)&(a<.5),G(gate[nm],pix_),1)
        elif name.startswith(('skirt','belt','loop','tongue','collar')):
            if nm in ('left','right'): w=w*0
            if name.startswith('skirt') and nm in gate: w=w*G(gate[nm],pix_)
        elif bare: w=w*0
        if name.startswith('belt'): w=w*(np.abs(N[:,2])<.5)*(X_[:,2]<1111)*(X_[:,2]>1068.5)
        if name.startswith('trouser') or name=='trousers': w=w*G(tg[nm],pix_) if not bare else w*0
        # inner sides: the outer picture seen through
        if nm in ('left','right') and (name.startswith(('boot','sole','heel','trousers','shirt')) or name=='coat'):
            sg=1 if nm=='left' else -1; f=-(N@q.d); on=(X_[:,0]*sg>0); 
            if name=='trousers': on&=X_[:,2]<585; 
            if name=='coat': on=on&(armside(X_,0)>.9)
            i=np.floor(pix_/q.q).astype(int); h,wd=q.rim.shape; i=i.clip(0,[wd-1,h-1]); r=np.clip((q.rim[i[:,1],i[:,0]]-1.2)/3,0,1)
            g=G(tg[nm],pix_) if name=='trousers' else 1
            g=g*(G(sk[nm],pix_) if name=='coat' else 1); w=w+(.12 if name=='coat' else .9)*np.clip(f,0,1)**4*r*on*g
        return col,w
    return base+out,look
def hand_cams(P):
    f=np.load('handframe.npz'); c,L,Wd,Nn=(f[k] for k in('c','L','Wd','Nn')); sh=np.load('handshift.npy'); c=c+sh; H=np.asarray(Image.open('img/hand.jpg').convert('RGB'),'f4')/255; hp=[p for p in P if p['name']=='hand.L']; out=[]
    for (y,x),r,d,n in (((0,0),Wd,Nn,'back'),((0,1),-Wd,-Nn,'palm'),((1,0),-Nn,Wd,'thumb'),((1,1),Nn,-Wd,'little')):
        im=H[y*1024:(y+1)*1024,x*1024:(x+1)*1024]; l=rgb2lab(im); m=fg(im) if 'handlab' in CFG else binary_fill_holes(binary_opening((l[...,1]>5)&(l[...,2]>5),iterations=2)); u=-L
        o=(c@r-512*.25,c@u+(512-30)*.25); q=Cam(im.copy(),r,u,d,o,.25,lambda n:True,1.,m,hp,n); on=np.kron(q.D0>-1e8,np.ones((q.q,)*2,bool)); print(n,'mask overlap IoU %.3f'%((on&m).sum()/(on|m).sum())); out.append(q)
    return out
def paint2(P,st,cams,look=None):
    import bake
    if look:
        cur=threading.local()
        class Q:
            def __init__(s,c): s.c=c; s.trust=c.trust; s.view=getattr(c,'view',None)
            def shows(s,n): cur.n=n; return True
            def look(s,X_,N): return look(s.c,cur.n,X_,N)
        cams=[Q(c) for c in cams]
    return bake.paint(P,st,cams)
if __name__=='__main__':
    st=sys.argv[1]; t=time.time(); P=prepare()
    if st=='hand': P=[p for p in P if p['name']!='hand.R']; O,M,on=paint2(P,st,hand_cams(P))       # the right hand shares the left one's picture
    else: c,l=cams2(P); O,M,on=paint2(P,st,c,l)
    Image.fromarray((O.clip(0,1)*255+.5).astype('u1')).save('tex_hand_drawn.png' if st=='hand' else f'tex_{st}.png',compress_level=1); np.save(f'seen_{st}.npy',M.astype('f2')); print(st,'%.0fs'%(time.time()-t),'seen %.2f'%(M[on]>.02).mean())
