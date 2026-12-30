"""the drawings on jacket, trousers, boots and hands: as paint.py, with the colour gates of this costume: python paint_suit.py top|low|hand"""
from paint import *
def gates(img):
    """places of the picture that may serve for a part, at half its size"""
    l=rgb2lab(img[::2,::2]); L_,a,b=(gf(l[...,i],1.) for i in range(3)); c=[float(np.median(q[2:30,2:60])) for q in (L_,a,b)]
    sky=(abs(L_-c[0])<9)&(np.hypot(a-c[1],b-c[2])<9) if np.hypot(*c[1:])>8 else (L_>76)&(np.hypot(a,b)<7)      # on a coloured background white shoes and zips are cloth
    skin=(a>11)&(L_>38)&(b>8)
    if 'tell' in CFG: far=lambda q: np.hypot(a/L_.clip(8)-q[1]/q[0],b/L_.clip(8)-q[2]/q[0]); skin&=far(CFG['tell']['skin'])<far(CFG['tell']['coat'])      # a vermilion jacket lies within those limits: whichever is nearer in colour, in light and shade alike
    fleece=(L_>50)&(b>6)&~skin; khaki=(L_>42)&(b>7)&(a<9); out={}
    for n,bad,w in (('sky',sky,2),('skin',binary_opening(skin,iterations=5),4),('light',binary_opening(L_>47,iterations=6),4),('khaki',binary_opening((L_>40)&(a<7.5)&(b>9),iterations=3),4),('dark',L_<34,3),('black',L_<22,3)): out[n]=~binary_dilation(bad,iterations=w)
    for i,g in enumerate(q for r in CFG.get('not',{}).values() for q in r): l0,l1,a0,a1,b0,b1=g['lab']; m=(L_>l0)&(L_<l1)&(a>a0)&(a<a1)&(b>b0)&(b<b1); out['no%d'%i]=~binary_dilation(binary_opening(m,iterations=g.get('open',4)),iterations=g.get('grow',4))
    return {k:np.kron(v,np.ones((2,2),bool)) for k,v in out.items()}
SIDE=CFG.get('side',[760,840])      # above these heights the trousers' side comes from the picture without the arm
def cams_suit(P):
    P=[p for p in P if p['set']!='bust']+[dict(p) for p in P if p['set']=='bust']; base=main_cams(P); im={}; b=np.asarray(Image.open('img/bare.jpg').convert('RGB').resize((2560,4320),Image.LANCZOS),'f4')/255; s_=np.asarray(Image.open('img/side.jpg').convert('RGB'),'f4')/255; w=np.minimum(np.minimum.outer(np.arange(2160),np.full(1200,9999)),np.minimum.outer(np.arange(2160)[::-1],np.full(1200,9999))); w=np.minimum(w,np.minimum(np.arange(1200),np.arange(1200)[::-1])[None]); w=np.clip(w/40.,0,1)[...,None]; b[600:2760,680:1880]=b[600:2760,680:1880]*(1-w)+s_*w; im=dict(left=b,right=b[:,::-1].copy())
    L=np.load('l1b.npz'); at=cKDTree(L['P']); body=[]; out=[]
    for p in P:
        if p['name'].startswith('hand'): continue
        q=dict(p)
        if p['name']=='coat': q['T']=p['T'][~ARM(p['V'])[p['T']].any(1)]
        body.append(q)
    for s in ('left','right'):
        c=next(c for c in base if c.name==s); m=fg(im[s][::2,::2]); n=Cam(im[s],c.r,Z,c.d,c.o,c.px,lambda n:True,1.,np.kron(m,np.ones((2,2),bool)),body,s+'_bare'); out.append(n)
    if 'whole_right' in CFG:      # what only the left side of the trousers has, a hole: its mirror picture on the right gets the cloth from beside it. [y0, y1, z0, z1, step in y, step in z] in mm
        y0,y1,z0,z1,dy,dz=CFG['whole_right']
        for c in base+out:
            if not c.name.startswith('right'): continue
            h,w_=c.img.shape[:2]; r_,q_=np.mgrid[:h,:w_]; Y_=-(q_*c.px+c.o[0]); Z_=c.o[1]-r_*c.px; k=ss(y0-12,y0,Y_)*ss(y1+12,y1,Y_)*ss(z0-12,z0,Z_)*ss(z1+12,z1,Z_); src=np.stack([map_coordinates(c.img[...,i],[r_-dz/c.px,q_-dy/c.px],order=1,mode='nearest') for i in range(3)],-1); c.img=c.img*(1-k[...,None])+src*k[...,None]
    cams=base+out; G={c.name:gates(c.img) for c in cams}; plain={}
    if 'inner' in CFG.get('not',{}):      # the side pictures without what those colours mark, the cloth beside it in its place
        no=[f'no{i}' for i,r in enumerate(r for r,gs in CFG['not'].items() for _ in gs) if r=='inner']
        for c in cams:
            if c.name.split('_')[0] in ('left','right'): m=np.all([G[c.name][n] for n in no],0); k=(m&G[c.name]['sky'])[::2,::2].astype(float); plain[c.name]=(np.stack([gf(c.img[::2,::2,j]*k,12) for j in range(3)],-1)/gf(k,12)[...,None].clip(1e-4),m)
    def look(q,name,X_,N):
        nm=q.name; col,w=q.look(X_,N); p=q.at(X_); i=np.floor(p).astype(int); z=X_[:,2]; g=G[nm]; h,wd=g['sky'].shape; i=i.clip(0,[wd-1,h-1]); free=lambda n: g[n][i[:,1],i[:,0]]; ok=free('sky'); bare=nm.endswith('_bare')
        zh=CFG['waist'][0][1]; hm=CFG['suit']['hem']; part=name.split('.')[0]; part='boot' if part in('sole','heel') else part
        if 'not' in CFG:      # the colours that this character's parts do not have, between two heights: char.json
            ok=ok&(free('skin')|(name!='coat')&((z<700)|(z>zh))); i_=0
            for r,gs in CFG['not'].items():
                for g_ in gs:
                    if r==part: ok=ok&(free('no%d'%i_)|(z<g_.get('from',-1e9))|(z>g_.get('to',1e9)))
                    i_+=1
        elif name=='coat': ok=ok&(free('skin')|(z>zh+40))&(free('light')|(z<CFG['hem']-20))&(free('khaki')|(z>zh+60)|(nm in('front','back')))
        elif name=='trousers': ok=ok&(free('skin')|(z<700)|(z>zh))&(free('dark')|(z>hm+14)&(z<zh-25))&free('black')
        else: ok=ok&free('light')
        if name=='coat': a=ARMS(X_); w=w*((1-a) if bare else a if nm in('left','right') else 1)
        elif bare: w=w*(name=='trousers')*ss(*SIDE,X_[:,2])
        elif name=='trousers' and nm in ('left','right'): w=w*(1-ss(*SIDE,X_[:,2]))
        if name=='coat' and nm=='front': near=(X_[:,2]>CFG['hem']+4)&(np.abs(X_[:,0])<120); l=rgb2lab(col[None])[0]; w=w*~(near&(l[:,2]>max(19,CFG['tell']['coat'][2]+15 if 'tell' in CFG else 0))&(l[:,0]>30))      # the brass zip up there belongs to the bust
        w=w*ok
        up=bare and name=='trousers' and (CFG.get('inside') or 'inner' in CFG.get('not',{}))
        if (nm in ('left','right') or up) and (name.startswith(('boot','sole','heel','trousers')) or name=='coat'):      # the inner sides: the outer picture seen through
            sg=1 if nm.startswith('left') else -1; on=X_[:,0]*sg>0; on=on*ss(*SIDE,z)*(z<zh-30) if up else on&(z<SIDE[0]+20) if name=='trousers' else on&(ARMS(X_)>.9) if name=='coat' else on; j=np.floor(p/q.q).astype(int); h,wd=q.rim.shape; j=j.clip(0,[wd-1,h-1]); r=np.clip((q.rim[j[:,1],j[:,0]]-1.2)/3,0,1)
            if name=='trousers' and 'inner' in CFG.get('not',{}):      # what only the outer side has, a pocket's zip, is not on the inner one
                hole=~plain[nm][1][i[:,1],i[:,0]]; col=np.where((hole&(on>0)&(np.clip(-(N@q.d),0,1)>0))[:,None],plain[nm][0][i[:,1]//2,i[:,0]//2],col)
            w=w+(.12 if name=='coat' else .9)*np.clip(-(N@q.d),0,1)**4*r*on*ok
        return col,w
    return cams,look
_t=None
def ARMS(X_):
    """1 on the sleeves, 0 on the body, soft between"""
    global _t
    if _t is None: L=np.load('l1b.npz'); _t=(cKDTree(L['P']),L['arm'].astype(float))
    d,i=_t[0].query(X_,12,workers=4); return ss(.2,.8,_t[1][i].mean(1))
ARM=lambda V: ARMS(V)>.5
def inner_sleeve(P,O,floor):
    """the drawing's deep shade between arm and body looks like a stain once the arm is raised: the inner side of the sleeve is lifted to `floor` times the lightness of the rest of it, folds and weave stay, black cracks and specks of the background in the crotch go"""
    from skimage.color import lab2rgb
    on,k,X_,N=texels(P,'top'); j=next(i for i,p in enumerate(P) if p['name']=='coat'); V,T=P[j]['V'],P[j]['T']; a=np.flatnonzero(k==j); s=a[(np.abs(X_[a,0])>90)]; A_=ARMS(V)>.5; e=np.vstack([T[:,[0,1]],T[:,[1,2]]]); b=np.unique(e[A_[e[:,0]]!=A_[e[:,1]]]); b=np.vstack([V[q][V[q,2]<V[q,2].min()+30] for q in (b[V[b,0]>0],b[V[b,0]<0])]); near=ss(90,50,cKDTree(b).query(X_[s],distance_upper_bound=100,workers=4)[0].clip(0,100)); u=(ARMS(X_[s])>.02)|(near>0); s,near=s[u],near[u]; l=rgb2lab(O[on][s][None].clip(0,1))[0]; X_,N=X_[s],N[s]; d,i=cKDTree(V).query(X_,4,workers=4)
    m=np.bincount(i[:,0],minlength=len(V)).astype(float); q=np.stack([np.bincount(i[:,0],l[:,c],len(V)) for c in range(3)],1); e=np.vstack([e,T[:,[2,0]]]); A=coo_matrix((np.ones(len(e)*2),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(len(V),)*2).tocsr(); A.data[:]=1; A=diags(1/np.asarray(A.sum(1)).ravel().clip(1))@A
    for _ in range(12): m=.4*m+.6*(A@m); q=.4*q+.6*(A@q)
    low=q/m[:,None].clip(1e-6); out=N[:,0]*np.sign(X_[:,0]); z_=X_[:,2]; zb=np.arange(z_.min(),z_.max()+25,25.); o_=out>.2; R_=[np.median(l[o_&(abs(z_-q)<20)],0) if (o_&(abs(z_-q)<20)).sum()>200 else np.full(3,np.nan) for q in zb]; R_=np.array(R_); ok=np.isfinite(R_[:,0]); ref=np.stack([np.interp(z_,zb[ok],R_[ok,c]) for c in range(3)],1);      # the outer side at the same height: a dark cuff stays dark
    w=1/(d+2)**2; low=(low[i]*w[...,None]).sum(1)/w.sum(1)[:,None]; goal=np.maximum(low[:,0],floor*ref[:,0]); g=np.maximum(ss(.35,-.1,out)*ss(.02,.6,ARMS(X_)),near); t=((goal-low[:,0])/ref[:,0]/floor).clip(0,1)
    new=np.c_[goal+((l[:,0]-low[:,0])*(goal/low[:,0].clip(3)).clip(1,2)).clip(-6-30*(1-t),6+40*(1-near)),l[:,1:]+(ref[:,1:]-low[:,1:])*t[:,None]]; dark=(ss(.85,.55,l[:,0]/ref[:,0])*np.maximum(ss(.1,.35,t),near))[:,None]; new=new*(1-dark)+dark*(ref*[floor,.95,.95]+(l-ref*.5)*[.15,.1,.1]);  l=l+(new-l)*g[:,None]; print('inner sleeve: lifted %.2f of the texels, most by %.0f'%((t*g>.05).mean(),((goal-low[:,0])*g).max())); C=O[on]; C[s]=lab2rgb(l[None])[0]; O=O.copy(); O[on]=C; return O
if __name__=='__main__':
    st=sys.argv[1]; t=time.time(); P=prepare()
    if st=='hand': P=[p for p in P if p['name']!='hand.R']; O,M,on=paint2(P,st,hand_cams(P))
    else: c,l=cams_suit(P); O,M,on=paint2(P,st,c,l)
    if st=='top' and CFG.get('inner_sleeve',.86): O=inner_sleeve(P,O,CFG.get('inner_sleeve',.86)); d_,i_=edt(~on,return_indices=True); O=O[i_[0],i_[1]]
    Image.fromarray((O.clip(0,1)*255+.5).astype('u1')).save('tex_hand_drawn.png' if st=='hand' else f'tex_{st}.png',compress_level=1); np.save(f'seen_{st}.npy',M.astype('f2')); print(st,'%.0fs'%(time.time()-t),'seen %.2f'%(M[on]>.02).mean())
