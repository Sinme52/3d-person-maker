"""a three-view drawing that somebody gave us becomes the design: every limb is laid over that of the grey figure -> ref/design.jpg, ref/side.jpg

  lay.py REF      in the output folder, after "plain.py base"

ref/views.json: {"front": {"image": "three.png", "box": [left, top, width, height], "points": {…}}, "left": {…}, "back": {…}}; "flip": true mirrors a side view that looks to the right.
Points in pixels of the picture (before mirroring), _l and _r are left and right IN THE PICTURE; a missing one is the mirror image of the other:
  shoulder (middle of the top of the arm), elbow, sleeve (middle of its end), crotch (at the side: middle of the hip at that height), knee, ankle, sole (its lower edge)
The arms of the figure stand away from the body; those of the drawing may hang down, as long as background shows between arm and body from the elbow down.
"""
from deform import *; from scipy.ndimage import gaussian_filter, binary_dilation, binary_closing, binary_erosion
sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'../..',d) for d in('.claude/skills/3d-person-maker/scripts','scripts')]; import ground
ref=sys.argv[1]; W=json.load(open(os.path.join(ref,'views.json'),encoding='utf8')); J={k:np.array(v,float) for k,v in CFG['joints'].items()}; k=CFG['k']; B=json.load(open('base.json')); SKY=np.array(B['sky']); cuff=np.array(B['cuff'])
base=np.asarray(Image.open('base.png').convert('RGB'),float)/255; bare=np.asarray(Image.open('bare.png').convert('RGB'),float)/255; V,F=dummy(); mid=V[(abs(V[:,0])<6)&(V[:,2]>600*k)&(V[:,2]<1100*k)]; CROTCH=np.array([0,J['thigh'][1],mid[:,2].min()])
at=lambda p,s: pix(np.asarray(p,float)[None],s)[0]; mir=lambda p: np.asarray(p)*[-1,1,1]
def given(s):
    q=W[s]; f=q['image'] if os.path.isabs(q['image']) else os.path.join(ref,q['image']); im=Image.open(f).convert('RGB'); l,t,w,h=q.get('box',(0,0,*im.size)); im=im.crop((l,t,l+w,t+h)); P={n:np.array(p,float)-[l,t] for n,p in q['points'].items()}
    if q.get('flip'): im=im.transpose(Image.FLIP_LEFT_RIGHT); P={n:np.array([w-1-p[0],p[1]]) for n,p in P.items()}
    if s!='left':
        x=P['crotch'][0]
        for n in ('shoulder','elbow','sleeve','knee','ankle'):
            a,b=n+'_l',n+'_r'
            if a not in P and b not in P: sys.exit(f'views.json: {s} lacks {a} or {b}')
            P.setdefault(a,[2*x,0]+P.get(b,0)*np.array([-1,1])); P.setdefault(b,[2*x,0]+P[a]*np.array([-1,1]))
        if P['shoulder_l'][0]>P['shoulder_r'][0]: sys.exit(f'views.json: {s}: _l is the left side of the picture')
    miss=[n for n in (('shoulder','elbow','sleeve','knee','ankle') if s=='left' else ())+('crotch','sole') if n not in P]
    if miss: sys.exit(f'views.json: {s} lacks '+', '.join(miss))
    a=np.asarray(im,float)/255; m,_=ground.figure(a); return a,m,P
def bones(s,P):
    """pairs of segments, in the drawing and on the figure: those of the body, those of each arm"""
    foot=J['foot']*[1,1,0]; 
    if s=='left': return [((P['shoulder'],P['crotch']),(at(J['upperarm'],s),at(CROTCH,s))),((P['crotch'],P['knee']),(at(CROTCH,s),at(J['shin'],s))),((P['knee'],P['ankle']),(at(J['shin'],s),at(J['foot'],s))),((P['ankle'],[P['ankle'][0],P['sole'][1]]),(at(J['foot'],s),at(foot,s)))],[[((P['shoulder'],P['elbow']),(at(J['upperarm'],s),at(J['forearm'],s))),((P['elbow'],P['sleeve']),(at(J['forearm'],s),at(cuff,s)))]]
    o=[(((P['shoulder_l']+P['shoulder_r'])/2,P['crotch']),(at(J['upperarm']*[0,1,1],s),at(CROTCH,s)))]; A=[]; hip=J['thigh'][0]*.92
    wide=abs(P['shoulder_r'][0]-P['shoulder_l'][0])/(2*J['upperarm'][0])*hip      # the legs begin beside the crotch
    for e,g in (('_l',-1),('_r',1)):
        t=lambda p: at(p if (g>0)==(s=='front') else mir(p),s); top=P['crotch']+[g*wide,0]; o+=[((top,P['knee'+e]),(t(CROTCH+[hip,0,0]),t(J['shin']))),((P['knee'+e],P['ankle'+e]),(t(J['shin']),t(J['foot']))),((P['ankle'+e],[P['ankle'+e][0],P['sole'][1]]),(t(J['foot']),t(foot)))]; A.append([((P['shoulder'+e],P['elbow'+e]),(t(J['upperarm']),t(J['forearm']))),((P['elbow'+e],P['sleeve'+e]),(t(J['forearm']),t(cuff)))])
    return o,A
def along(p,a,b): d=b-a; L=np.linalg.norm(d); d=d/L; q=p-a; return q@d/L,q@np.array([-d[1],d[0]]),L      # share of the way, distance to the side
def carry(X,pairs,g,power=4.):
    """places on the figure -> places in the drawing; lengths follow the bones, widths the common scale g"""
    o=np.zeros(X.shape); w=np.zeros(len(X)); best=np.full(len(X),1e9)
    for (a,b),(c,d) in pairs:
        a,b,c,d=(np.asarray(v,float) for v in (a,b,c,d)); t,n,L=along(X,c,d); e=(b-a)/np.linalg.norm(b-a); y=a+(b-a)*t[:,None]+np.array([-e[1],e[0]])*(n*g)[:,None]; r=np.hypot((t-t.clip(0,1))*L,n); k_=1/(r+6)**power; o+=y*k_[:,None]; w+=k_
    return o/w[:,None]
def rows(im,ok,hole):
    """each row of the hole goes from the usual colour left of it to that right of it"""
    o=im.copy()
    for y in np.flatnonzero(hole.any(1)):
        h=np.flatnonzero(hole[y])
        for r in np.split(h,np.flatnonzero(np.diff(h)>1)+1):
            l,q=(np.flatnonzero(ok[y,a:b])+a for a,b in ((max(r[0]-60,0),r[0]),(r[-1]+1,r[-1]+61))); e=[np.median(im[y,j],axis=0) for j in (l,q) if len(j)>5]
            if e: t=ss(0,1,(np.arange(len(r))+.5)/len(r))[:,None]; o[y,r]=e[0]*(1-t)+e[-1]*t
    f=np.stack([gaussian_filter(o[...,c]*(ok|hole),3)/np.maximum(gaussian_filter((ok|hole).astype(float),3),1e-3) for c in range(3)],-1); w=gaussian_filter(hole.astype(float),1.5)[...,None]*hole[...,None]
    return o*(1-w)+f*w
def meet(o,b,both,hem):
    """the clothes of the drawing take on the brightness of those of the bust where the two meet, less and less downwards"""
    y=int(hem); t=slice(y-34,y-4); q=np.log((b[t]+.02)/(o[t]+.02)); w=both[t]
    if w.sum()<200: return o
    mid=np.median(q[w],axis=0); w=(w&(abs(q-mid).max(-1)<.3)).astype(float); n=gaussian_filter(w.sum(0),40)[:,None]; G=np.exp((np.stack([gaussian_filter((q[...,c]*w).sum(0),40) for c in range(3)],-1)+mid*.5)/(n+.5))
    f=np.exp(-np.maximum(np.arange(len(o))-hem,0)/170)[:,None,None]
    return (o*(1+(G[None]-1)*f)).clip(0,1)
yy,xx=np.mgrid[:2160,:1280]; X=np.stack([xx.ravel()+.5,yy.ravel()+.5],1).astype(float); get=lambda I,Q: np.stack([map_coordinates(I[...,i],[Q[:,1]-.5,Q[:,0]-.5],order=1,mode='nearest') for i in range(I.shape[2])],-1); done=[]; sleeve=None; side=None; worst=[]
for i,s in enumerate(('front','left','back')):
    a,m,P=given(s); body,arms=bones(s,P); g=np.linalg.norm(np.subtract(*body[0][0]))/np.linalg.norm(np.subtract(*body[0][1])); leg=body[1:4]; gl=sum(np.linalg.norm(np.subtract(*q[0])) for q in leg)/sum(np.linalg.norm(np.subtract(*q[1])) for q in leg); worst.append(abs(gl/g-1)); g=(g+gl)/2; print(f'{s}: {g:.3f} pixels of the drawing for one of the design; its legs are {gl/g-1:+.0%} long against the figure')
    yx=np.stack(np.mgrid[:m.shape[0],:m.shape[1]][::-1],-1).reshape(-1,2)+.5; far=edt(m)      # in the drawing: which pixels belong to an arm or its hand
    if s=='front':      # how wide a sleeve is, from its free outer side
        sleeve=[]
        for (p,q) in [z[0] for z in arms[1]]:
            p,q=np.asarray(p),np.asarray(q); e=(q-p)/np.linalg.norm(q-p); n=np.array([-e[1],e[0]]); n=n if n[0]>0 else -n; r=[]
            for t in np.linspace(0,1,24): c=p+(q-p)*t; j=c+n*np.arange(0,140*g/PX*k)[:,None]; j=j.astype(int); ok=m[j[:,1].clip(0,m.shape[0]-1),j[:,0].clip(0,m.shape[1]-1)]; r.append((np.argmin(ok) if not ok.all() else len(ok))/g)
            sleeve.append(gaussian_filter(np.array(r,float),1.5))
    H=lambda t,n: np.interp(t.clip(0,1),np.linspace(0,1,24),sleeve[n]); lone=np.zeros(m.shape,bool)
    for z in arms:
        for n,((p,q),_) in enumerate(z):
            t,c,L=along(yx,np.asarray(p,float),np.asarray(q,float)); lone|=((abs(c)<(H(t,n)+(16 if s=='left' else 3))*g)&(t>((.05 if s=='left' else .42) if n==0 else -.02))&(t<1.02)).reshape(m.shape)
            if n: lone|=((abs(c)<(125 if s=='left' else 75)*k/PX*g)&(t>.98)&((t-1)*L<215*k/PX*g)).reshape(m.shape)
    if s!='left':      # where background shows between arm and body, all that is beyond it is arm
        x0=int(P['crotch'][0])
        for e,g_ in (('_l',-1),('_r',1)):
            y0=int(P['shoulder'+e][1]); y1=int(P['crotch'][1]-4); edge=np.full(y1-y0,-1)
            for y in range(y0,y1):
                j=np.flatnonzero(~m[y,x0::g_])[:1]      # background, and beyond it something again: the arm
                if len(j) and g_>0: lone[y,x0+j[0]:]=True
                if len(j) and g_<0: lone[y,:x0-j[0]+1]=True
                q=m[y,x0::g_]
                if len(j) and q[j[0]:].any() and np.argmax(q[j[0]:])>3: edge[y-y0]=j[0]
            seen=np.flatnonzero(edge>=0)
            if len(seen)<.3*(y1-y0): print(f'Note: {s}: hardly any background shows between body and arm{e}; the arm cannot be told from the body there. Look at ref/design.jpg.'); continue
            w=int(np.median(edge[seen[:12]]))      # above the gap the body widens towards the shoulder in a curve
            for y in range(int(y0+.12*(P['elbow'+e][1]-y0)),y0+seen[0]+1):
                v=int(w+max(abs(P['shoulder'+e][0]-x0)-w,0)*(1-(y-y0)/max(seen[0],1))**1.6)
                if g_>0: lone[y,x0+v:]=True
                else: lone[y,:x0-v+1]=True
    own=m&~lone; own=binary_erosion(own,iterations=2); clean=np.dstack([a,own.astype(float)]); hole=~own; clean[...,:3]=np.where(hole[...,None],a[tuple(edt(hole,return_distances=False,return_indices=True))],a)      # beyond its edge a part goes on in its own colour
    Q=carry(X,body,g); c=get(clean,Q); im=c[:,:3].reshape(2160,1280,3); on=gf(c[:,3].reshape(2160,1280),.7)
    solid=on>.5; near=(yy<at(CROTCH,s)[1]+230*k/PX)&(yy>at(J['upperarm'],s)[1])      # what arm and hand hid: each row goes on from what shows beside it, inside the outline
    if s=='left':
        gap=solid|(abs(bare-SKY).max(-1)>.01); gap=(np.maximum.accumulate(gap,1)&np.maximum.accumulate(gap[:,::-1],1)[:,::-1])&~solid&near
    else: gap=binary_closing(np.pad(solid,60),np.ones((3,3)),iterations=45)[60:-60,60:-60]&~solid&near&(abs(xx-640)>25)&(yy<at(CROTCH,s)[1]+60)
    im=rows(im,binary_erosion(solid,iterations=3),gap|(binary_dilation(gap,iterations=5)&solid)); on=gf((solid|gap).astype(float),.7)
    if s=='left': side=im*on[...,None]+SKY*(1-on[...,None])
    out=im*on[...,None]+SKY*(1-on[...,None])
    in_=binary_erosion(m,iterations=2); free=np.where(in_[...,None],a,a[tuple(edt(~in_,return_distances=False,return_indices=True))])
    for z in arms:
        Q=carry(X,z,g); D=[along(X,np.asarray(q[1][0]),np.asarray(q[1][1])) for q in z]; r=[np.hypot((t-t.clip(0,1))*L,c)-H(t,n) for n,(t,c,L) in enumerate(D)]; d=np.minimum(*r); d=np.maximum(d,(D[1][0]-1)*D[1][2]); w=np.clip(.5-d,0,1).reshape(2160,1280,1); top=ss(-.02,.16,D[0][0]).reshape(2160,1280,1); c=get(free,Q).reshape(2160,1280,3); edge=np.clip((-d-1)/5,0,1).reshape(2160,1280,1)*.12+.88
        out=out*(1-w*top)+c*edge*w*top
    b=base[:,i*1280:i*1280+1280]; bm=gf((abs(b-SKY).max(-1)>.01).astype(float),.7); hem=(ZT-CFG['hem'])/PX; up=np.clip((hem+2-yy)/28,0,1); on_=(abs(out-SKY).max(-1)>.03); low=np.arange(2160)[:,None]>hem+40
    # head and shoulders are those of the bust; the hands go under the sleeves
    armw=np.zeros((2160,1280))
    for z in arms: t,c,L=along(X,np.asarray(z[1][1][0]),np.asarray(z[1][1][1])); armw=np.maximum(armw,((t<1)&(abs(c)<H(t,1)+1)).reshape(2160,1280))
    both=on_&(bm>.99); out=np.where(on_[...,None],meet(out,b,both,hem),out)
    if s=='left': side=np.where((abs(side-SKY).max(-1)>.03)[...,None],meet(side,b,both,hem),side)
    h=bm*low*(1-gf(armw,.7)); u=up*np.ones_like(bm); out=out*(1-h[...,None])+b*h[...,None]; out=out*(1-u[...,None])+b*u[...,None]; done.append(out)
    if s=='left': u=u[...,None]; side=side*(1-u)+b*u
im=np.hstack(done); Image.fromarray((im.clip(0,1)*255+.5).astype('u1')).save(os.path.join(ref,'design.jpg'),quality=95,subsampling=0); Image.fromarray((side[300:1380,340:940].clip(0,1)*255+.5).astype('u1')).resize((1200,2160),Image.LANCZOS).save(os.path.join(ref,'side.jpg'),quality=95,subsampling=0)
if max(worst)>.12: print('Note: body and legs of the drawing have other proportions than the figure; it gets those of the figure. Check the points; a stylised drawing (large head, long legs) loses its proportions.')
