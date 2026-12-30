"""plain clothes drawn by the program itself, for want of a picture: ref/clothes.json -> ref/design.jpg, ref/side.jpg, and after hand.py ref/hand.jpg

  plain.py design|base|hand REF      in the output folder, after guide.py (hand: after handguide.py)
                                base: only what lay.py cannot take from pictures that somebody gave us (head, hands; the side without the arm) -> base.png, bare.png

The body is dressed in 3D and seen from the three sides of the guide, so all views agree. clothes.json (heights in mm, colours #rrggbb; everything may be left out):
  {"jacket":   {"colour": …, "hem": 940, "cuff": 900, "band": true, "front": "zip" | "buttons" | "none", "front_colour": …, "pockets": "slant" | "patch" | "none", "pocket_colour": …, "seams": true},
   "trousers": {"colour": …, "hem": 120, "pockets": true, "crease": false},
   "shoes":    {"colour": …, "sole": …, "laces": …}, "skin": …, "folds": 1.0}
Without a colour the jacket takes that of the clothes on the bust, the hands that of the neck.
"""
from cloth import *
from shoe import Shoe
from scipy.ndimage import gaussian_filter, map_coordinates, binary_dilation, binary_fill_holes
from skimage.color import rgb2lab, lab2rgb
what,ref=sys.argv[1:3]; f=os.path.join(ref,'clothes.json'); W=json.load(open(f,encoding='utf8')) if os.path.exists(f) else {}; k=CFG['k']; J=CFG['joints']
hexa=lambda s: np.array([int(s.lstrip('#')[i:i+2],16) for i in (0,2,4)])/255
c,j,img=bust()
def texture(n):
    q=np.asarray(img(j['textures'][c[n]['mat']['pbrMetallicRoughness']['baseColorTexture']['index']]['source']).convert('RGB'),float)/255; h,w=q.shape[:2]; uv=c[n]['uv']; return q[(uv[:,1]*h).astype(int).clip(0,h-1),(uv[:,0]*w).astype(int).clip(0,w-1)]
def common(col,k_):      # the colour that the places k_ have in the light
    q=rgb2lab(col[k_][None])[0]; q=q[q[:,0]>np.percentile(q[:,0],40)]; return lab2rgb(np.median(q,0)[None,None])[0,0]
def skin():
    if W.get('skin'): return hexa(W['skin'])
    n='face_picture' if 'face_picture' in c else None
    if not n: return np.array([.78,.60,.49])
    V=c[n]['V']; z=V[:,2]-CFG['bust']; return common(texture(n),(z>-60)&(z<20)&(V[:,1]<np.percentile(V[:,1],35))&(abs(V[:,0])>22))      # the cheeks
SKY=np.array([112,134,164])/255
def side_picture(im,ref): Image.fromarray((im[300:1380,340:940].clip(0,1)*255+.5).astype('u1')).resize((1200,2160),Image.LANCZOS).save(os.path.join(ref,'side.jpg'),quality=95,subsampling=0)      # the crop that person.py hand makes
def noise(P,size,seed):
    """smooth random numbers in space, about -1..1"""
    r=np.random.default_rng(seed); g=gaussian_filter(r.normal(size=(48,48,48)),1.,mode='wrap'); g/=g.std()*2; return map_coordinates(g,(P/np.asarray(size,float)).T%48,order=1,mode='grid-wrap')
if what in('design','base'):
    A=dict(W.get('jacket') or {}); B=dict(W.get('trousers') or {}); S_=dict(W.get('shoes') or {}); cw=c.get('clothes_picture'); assert cw is not None,'the bust has no clothes made from a picture: run "face wear" first'
    jack=hexa(A['colour']) if A.get('colour') else common(texture('clothes_picture'),cw['V'][:,2]<CFG['hem']+60); trou=hexa(B.get('colour','#3c4048')); boot=hexa(S_.get('colour','#4a3a30')); sole=hexa(S_.get('sole','#2a2624')); lace=hexa(S_['laces']) if S_.get('laces') else boot*.6
    hip=J['hips'][2]; zj=A.get('hem',hip-55*k); zt=B.get('hem',118*k); H,E=np.array(J['hand'],float),np.array(J['forearm'],float); ax=(H-E)/np.linalg.norm(H-E); zc=A.get('cuff',E[2]+ax[2]*np.linalg.norm(H-E)*.93); at=E+ax*(zc-E[2])/ax[2]; fold=W.get('folds',1.)
    if not hip-260*k<zj<hip+120*k: sys.exit(f'jacket hem {zj}: between {hip-260*k:.0f} and {hip+120*k:.0f} mm')
    if not 60*k<zt<230*k: sys.exit(f'trouser hem {zt}: between {60*k:.0f} and {230*k:.0f} mm')
    V,F=dummy(); T=tri(F); arm=is_arm(V); z=V[:,2]; n=vnorm(V,T)
    e=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); M=coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(len(V),)*2).tocsr(); M.data[:]=1; M=diags(1/np.asarray(M.sum(1)).ravel().clip(1))@M
    def smooth(P,m,lam=.9):
        for _ in range(m): P=P+lam*(M@P-P)
        return P
    # cloth hangs over the hollows of the body: the smoothed body, blown up; sleeves and legs fall wider towards their ends
    w=np.repeat(((~arm)&(z>zt-60)&(z<J['chest'][2]+170*k)).astype(float)[:,None],3,1); w=smooth(w,60)[:,:1]; Q=smooth(V,260); P0=V*(1-w)+Q*w; C=CFG['suit']; n=smooth(vnorm(P0,T),40); n/=np.linalg.norm(n,axis=1,keepdims=True).clip(1e-9)
    # trousers fall straight from the knee: around the middle of the leg nowhere narrower than there
    for g in (1,-1):
        i=np.flatnonzero((~arm)&(z<J['shin'][2]+70*k)&(V[:,0]*g>0)); zs=np.arange(zt-30,J['shin'][2]+71*k,12.); q=P0[i]; mid=np.array([[(e.min()+e.max())/2 for e in q[abs(q[:,2]-t)<14][:,:2].T] for t in zs]); mid=np.stack([gaussian_filter(e,2) for e in mid.T],1); u=q[:,:2]-np.stack([np.interp(q[:,2],zs,mid[:,e]) for e in (0,1)],1); r=np.hypot(*u.T); a=np.arctan2(u[:,1],u[:,0]); m=abs(q[:,2]-J['shin'][2]-30*k)<25*k; o=np.argsort(a[m]); R=np.interp(a,a[m][o],r[m][o],period=2*np.pi)*np.interp(q[:,2],[zt,J['shin'][2]],[.93,1.]); P0[i,:2]+=u*((R/r.clip(5)-1).clip(0,1.5)*ss(zt-60,zt-20,q[:,2])*ss(J['shin'][2]+68*k,J['shin'][2]-60*k,q[:,2]))[:,None]
    m=((~arm)&(z<J['shin'][2]+190*k)&(z>zt-50))[:,None]; m=smooth(np.repeat(m.astype(float),3,1),12); P0=P0+(smooth(P0,45)-P0)*m
    legs=np.interp(z,[zt-10,zt+130*k,500*k,760*k,900*k,1100*k,1400*k,C['top']],[13,12,13,13,13,14,8,3]); coat=np.interp(z,[zj-10,zj+60*k,1100*k,1330*k,1400*k,C['top']],[20,20,17,12,6,2]); sleeve=np.interp(z,[zc,zc+60*k,E[2],1300*k,1400*k],[12,14,15,11,5])
    def dress(d,seed):
        P=P0+smooth(n*d[:,None],25); a=np.exp(-((z-E[2])/(90*k))**2)*arm; b=(np.exp(-((z-J['shin'][2])/(110*k))**2)+1.2*np.exp(-((z-zt-45*k)/(60*k))**2))*(~arm)*(z<hip); t=.8*np.exp(-((z-zj-70*k)/(80*k))**2)*(~arm); r=noise(P,(46*k,46*k,25*k),seed)*(.5+1.6*a+1.6*b+t)+.7*noise(P,(70*k,70*k,55*k),seed+1); return P+smooth(vnorm(P,T),4)*(fold*3.4*r*ss(J['neck'][2]-10,J['neck'][2]-90*k,z))[:,None]
    Pj,Pt=dress(np.where(arm,sleeve,coat),3),dress(legs,8)
    # towards the shoulders the jacket goes over into the clothes of the bust
    zb=CFG['hem']; q=cw['V'][cw['V'][:,2]>zb-15]; e,i=cKDTree(q).query(Pj); hold=(Pj[:,2]>zb-8)&(e<45)&(abs(Pj[:,0])<abs(q[:,0]).max()-8); d=np.where(hold[:,None],q[i]-Pj,0.)-1.5*vnorm(Pj,T)*hold[:,None]; far=Pj[:,2]<zb-170*k; D=d.copy()
    for _ in range(300): D=smooth(D,1); D[hold]=d[hold]; D[far]=0
    Pj=Pj+D
    keepj=np.where(arm,(at-Pj*np.where(Pj[:,:1]<0,[-1,1,1],[1,1,1]))@ax,Pj[:,2]-zj)
    parts=[]; Vj,Tj=clip(Pj,T,np.minimum(keepj,CFG['hem']+30-Pj[:,2])); Vt,Tt=clip(Pt,T[~arm[T].any(1)],np.minimum(Pt[:,2]-zt,zj+14*k-Pt[:,2])); hnd=arm&(z<zc+60*k); Vh,Th=clip(V,T[hnd[T].all(1)],np.ones(len(V)))
    s=Shoe(CFG['boot']); q=P0[(~arm)&(P0[:,0]>0)&(abs(z-140*k)<12)]; s.toe=s.toe+(q[:,:2].min(0)+q[:,:2].max(0))/2-np.array(s.B['shaft'][:2]); s.B=dict(s.B,shaft=[*((q[:,:2].min(0)+q[:,:2].max(0))/2),*np.minimum(s.B['shaft'][2:],np.ptp(q[:,:2],axis=0)/2+6)]); Vs,Ts=s.mesh(); Vs,Ts=clip(Vs,Ts,zt+5-Vs[:,2]); G=[('coat',Vj,Tj),('trousers',Vt,Tt),('hand',Vh,Th),('shoe',Vs,Ts),('shoe',Vs*[-1,1,1],Ts[:,::-1])]
    for q in ('face_picture','eye','hair_picture','clothes_picture'):
        if q in c: t=c[q]['T']; t=t[(c[q]['V'][t][:,:,2]>CFG['hem']).all(1)] if q=='clothes_picture' else t; G.append((q,c[q]['V'],t))
    tx={q:texture(q) for q in ('face_picture','eye','hair_picture','clothes_picture') if q in c}; sk=skin(); print('jacket #%02x%02x%02x'%tuple((jack*255).round().astype(int)),'skin #%02x%02x%02x'%tuple((sk*255).round().astype(int)))
    L_=rgb2lab(sk[None,None])[0,0]; q=json.load(open(os.path.join(ref,'char.json'),encoding='utf8')); q['handlab']=[max(round(float(L_[0]))-45,4),99,*(round(float(v)) for v in (L_[1]-10,L_[1]+14,L_[2]-12,L_[2]+18))]; json.dump(q,open(os.path.join(ref,'char.json'),'w',encoding='utf8'),ensure_ascii=False,indent=1)
    line=lambda d,w: np.clip(w/2+.6-abs(d),0,1)      # a line w mm wide at the distance d
    def mix(col,to,a): return col*(1-a[:,None])+np.asarray(to)*a[:,None]
    def colour(part,P,N):
        x,y,z=P.T; ax_=abs(x); o=np.ones((len(P),3)); weave=1+.035*noise(P,(3.1,3.1,3.1),21)+.03*noise(P,(23,23,31),22)
        if part=='coat':
            arm_=is_arm(P); o=o*jack*weave[:,None]*1.04; dark=jack*.62; body=~arm_; front=body&(N[:,1]<-.2)
            if A.get('band',True): o=mix(o,dark,line(z-zj-22*k,1.4)*body*.8); d=-(P*np.where(x[:,None]<0,[-1,1,1],[1,1,1])-at)@ax; o=mix(o,dark,line(d-28*k,1.4)*arm_*.8)
            if A.get('seams',True): o=mix(o,dark,line(y-J['chest'][1]*1.,1.2)*body*(ax_>60*k)*(z<J['chest'][2]+40*k)*.6)
            fr=A.get('front','zip'); fc=hexa(A['front_colour']) if A.get('front_colour') else dark
            if fr=='zip': o=mix(o,dark,line(ax_-7,1.2)*front); o=mix(o,fc,line(x,9)*front)
            elif fr=='buttons':
                o=mix(o,dark,line(x+17,1.3)*front*.9); zb=np.arange(zj+45*k,CFG['hem']+60,88*k); r=np.min([np.hypot(x,z-q) for q in zb],0); o=mix(o,fc,np.clip(6.5-r,0,1)*front); o=mix(o,fc*.6,np.clip(1.3-abs(r-6.4),0,1)*front)
            pc=hexa(A['pocket_colour']) if A.get('pocket_colour') else dark; p=A.get('pockets','slant')
            if p=='slant': t=((z-zj-60*k)/(125*k)); u=ax_-(118-22*t)*k; o=mix(o,pc,line(u,6 if A.get('pocket_colour') else 3)*front*(t>0)*(t<1))
            elif p=='patch': u,v=abs(ax_-78*k)-50*k,abs(z-zj-105*k)-58*k; o=mix(o,pc,line(np.maximum(u,v),2)*front); o=mix(o,pc,line(z-zj-143*k,2)*(u<0)*front)
        elif part=='trousers':
            o=o*trou*weave[:,None]; dark=trou*.6; o=mix(o,dark,line(z-zt-24*k,1.4)*.8); o=mix(o,dark,line(y-np.interp(z,[0,480*k,940*k],[J['foot'][1]-25*k,J['shin'][1]-8*k,J['thigh'][1]]),1.2)*(ax_>J['shin'][0]*.75)*(abs(N[:,0])>.5)*.6); o=mix(o,dark,line(x,1.3)*(z>J['thigh'][2]-70*k)*.8)
            if B.get('pockets',True): o=mix(o,dark,line(ax_-(118-(z-J['hips'][2]+130*k)*.28),1.8)*(N[:,1]<0)*(z>J['hips'][2]-130*k))
            if B.get('crease'): o=mix(o,trou*1.25,line(ax_-np.interp(z,[100*k,480*k,900*k],[J['foot'][0],J['shin'][0],J['thigh'][0]]),2.)*(N[:,1]<0)*.6)
        elif part=='hand': o=o*sk*(1+.02*weave[:,None]-.02)
        elif part=='shoe':
            q=P*np.where(x[:,None]<0,[-1,1,1],[1,1,1]); cr,al=s.local(q); up=q[:,2]-s.sole(al); o=o*boot*(1+.02*noise(P,(9,9,9),5))[:,None]; o=mix(o,boot*.6,line(up-7,1.2)); o=mix(o,boot*.62,line(al-.27*s.long,1.4)*(up>12)*.7)
            tongue=(al>.3*s.long)&(al<.66*s.long)&(N[:,2]>.1); rows=np.abs((al-.32*s.long+10)%20-10); o=mix(o,lace,line(rows,4)*tongue*(abs(cr-s.mid(al))<17))
        return o
    def picture(G,side,box=None):
        """one panel of the guide at twice its size"""
        r,d=DIR[side]; q=PX/2; Vs_=np.vstack([g[1] for g in G]); off=np.cumsum([0]+[len(g[1]) for g in G]); T_=np.vstack([np.asarray(g[2])+o for g,o in zip(G,off)]); I_=np.concatenate([np.full(len(g[2]),i) for i,g in enumerate(G)]); N_=np.vstack([vnorm(np.asarray(g[1],float),np.asarray(g[2])) for g in G]); u0=-640*PX+(20 if side=='left' else 0)
        I,b=raster(np.stack([(Vs_@r-u0)/q,(ZT-Vs_[:,2])/q],-1),T_,2560,4320,Vs_@d); on=I>=0; I=I[on]; b=b[on][...,None]; P=(Vs_[T_[I]]*b).sum(1); N=(N_[T_[I]]*b).sum(1); N/=np.linalg.norm(N,axis=1,keepdims=True).clip(1e-9); o=np.zeros((len(I),3)); who=I_[I]
        for i,(name,V_,_) in enumerate(G):
            m=who==i
            if not m.any(): continue
            if name in tx: C_=np.zeros((len(Vs_),3)); C_[off[i]:off[i+1]]=tx[name]; o[m]=(C_[T_[I[m]]]*b[m]).sum(1)
            else:
                key=np.array(d)*.75+np.array([0,0,.62])-np.array(r)*.25; key/=np.linalg.norm(key); l=.52+.48*np.clip(N[m]@key,0,1)+.06*np.clip(N[m]@d,0,1); o[m]=colour(name,P[m],N[m])*l[:,None]
                if name=='shoe': al=s.local(P[m]*np.where(P[m][:,:1]<0,[-1,1,1],[1,1,1]))[1]; e=P[m][:,2]<s.sole(al)+3; o[np.flatnonzero(m)[e]]=sole*l[e][:,None]
        im=np.empty((4320,2560,3)); im[:]=SKY; im[on]=o; return im.reshape(2160,2,1280,2,3).mean((1,3))
    # under the shoe its sole, down to the floor
    def slab(g):
        a=np.linspace(0,s.long,60); h=s.half(a)+3; ring=np.r_[np.c_[s.mid(a)-h,a],np.c_[s.mid(a)+h,a][::-1]]; up,lo=s.sole(ring[:,1])+3,np.where(ring[:,1]<.2*s.long,s.under(ring[:,1]),0); n_=len(ring); V_=np.vstack([s.world(ring[:,0],ring[:,1],up),s.world(ring[:,0],ring[:,1],lo)]); i=np.arange(n_); e=(i+1)%n_; t=np.vstack([np.stack([i,e,e+n_],1),np.stack([i,e+n_,i+n_],1)]); m=np.arange(n_//2-1); t=np.vstack([t]+[np.vstack([np.stack([m,n_-1-m,m+1],1),np.stack([m+1,n_-1-m,n_-2-m],1)])+o for o in (0,n_)]); return ('shoe',V_*[g,1,1],t if g>0 else t[:,::-1])
    G+=[slab(1),slab(-1)]
    save_=lambda im,f: Image.fromarray((im.clip(0,1)*255+.5).astype('u1')).save(f,**(dict(quality=95,subsampling=0) if f.endswith('jpg') else {})); g=G if what=='design' else [q for q in G if q[0] not in('coat','trousers','shoe')]
    save_(np.hstack([picture(g,q) for q in ('front','left','back')]),os.path.join(ref,'design.jpg') if what=='design' else 'base.png')
    a_=is_arm(Vj); bare=[('coat',Vj,Tj[~a_[Tj].any(1)])]+[g for g in G if g[0] not in('coat','hand')]; im=picture(bare,'left'); m=abs(im-SKY).max(-1)>.004; hole=binary_fill_holes(m)&~m; hole=binary_dilation(hole,iterations=5)&binary_fill_holes(m); w=gaussian_filter((m&~hole).astype(float),22)[...,None]; im=np.where(hole[...,None],np.stack([gaussian_filter(im[...,i]*(m&~hole),22) for i in range(3)],-1)/w.clip(1e-6),im)      # closed where the arm was
    side_picture(im,ref) if what=='design' else (save_(im,'bare.png'),json.dump(dict(cuff=[float(v) for v in at],sky=SKY.tolist()),open('base.json','w')))
else:
    g=np.asarray(Image.open('hg.png').convert('RGB'),float)/255; on=abs(g-.88).max(-1)>.02; l=(g[...,0]/.8).clip(0,1); m=gaussian_filter(on.astype(float),1.)[...,None]; o=skin()*(.55+.5*l)[...,None]; palm=np.zeros(l.shape); palm[:1024,1024:]=1; o=o*(1+palm[...,None]*np.array([.06,.03,.03])); o=o*m+np.array([.88]*3)*(1-m); Image.fromarray((o.clip(0,1)*255+.5).astype('u1')).save(os.path.join(ref,'hand.jpg'),quality=95,subsampling=0)
