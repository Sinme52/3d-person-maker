"""grey dummy with the finished head: the picture that the costume is painted on"""
from util import *
c,j,img=bust(); Vb,Fb=dummy(); Tb=tri(Fb); k=CFG['k']
# keep body below the neck
keep=(Vb[Tb][:,:,2]<CFG.get('neck',1440)).all(1)
from kit import laplace, smoothstep
Q=Vb.copy(); 
for _ in range(CFG.get('smooth',700)): Q=laplace(Q,Tb,.9)
arm=smoothstep(200*k,235*k,abs(Vb[:,0])-(1300*k-Vb[:,2]).clip(0)*.12); w=(smoothstep(500*k,700*k,Vb[:,2])*smoothstep(1440*k,1400*k,Vb[:,2])*(1-arm))[:,None]; Vb=Vb*(1-w)+Q*w
ms=[(Vb,Tb[keep],(.72,.72,.72))]
if 'dress' in CFG:      # plain clothes on the dummy instead of a bare body: [height of the jacket's edge, of the wrist, of the trousers' hem, colours of jacket, trousers, shoes, hands]
    zj,zw,zh_,*col=CFG['dress']; from deform import is_arm; a_=is_arm(Vb); z=Vb[:,2]; n=vnorm(Vb,Tb)
    for _ in range(40): n=laplace(n,Tb,.9)
    d=np.where(a_,9*smoothstep(zw-4,zw+6,z),np.where(z>zj,16,13*smoothstep(zh_-4,zh_+6,z))); V_=Vb+n/np.linalg.norm(n,axis=1,keepdims=True).clip(1e-9)*d[:,None]; w=((~a_)&(z>zh_+40)&(z<zj+160)).astype(float); w=np.repeat(w[:,None],3,1)
    for _ in range(60): w=laplace(w,Tb,.9)
    Q=V_.copy()
    for _ in range(70): Q=laplace(Q,Tb,.9)
    V_=V_*(1-w)+Q*w; c_=np.array(col,float)[np.where(a_,np.where(z>zw,0,3),np.where(z>zj,0,np.where(z>zh_,1,2)))]; ms=[(V_,Tb[keep],c_)]
if 'gown' in CFG:      # the finished skin, dress and shoes instead of the grey dummy
    from gownparts import PC; d=np.load('skin.npz'); ms=[(d['V'],d['T'],(.80,.62,.52))]+PC()
def tex(k,i):
    im=np.asarray(img(i).convert('RGB'),float)/255; q=c[k]['uv']; h,w=im.shape[:2]; return im[(q[:,1]*h).astype(int).clip(0,h-1),(q[:,0]*w).astype(int).clip(0,w-1)]
src=lambda k: j['textures'][c[k]['mat']['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
for k in ('face_picture','eye','hair_picture','clothes_picture'):
    if k not in c: continue
    T=c[k]['T']; T=T[(c[k]['V'][T][:,:,2]>CFG['hem']).all(1)] if k=='clothes_picture' and 'hem' in CFG else T; m_=(c[k]['V'],T,tex(k,src(k))); ms.append(m_)
    if 'gown' in CFG and k=='face_picture':
        from cloth import clip; q,t=clip(np.c_[m_[0],m_[2]],T,m_[0][:,2]-CFG['neck']); ms[-1]=(q[:,:3],t,q[:,3:]); f=c['face']; ms.append((*clip(f['V'],f['T'],f['V'][:,2]-CFG['neck']),(.80,.62,.52)))
px=CFG['px']; h=640*px; o=np.hstack([view(ms,s,px,(-h+(20 if s=='left' else 0),h+(20 if s=='left' else 0),CFG['top']-2160*px,CFG['top']))[0] for s in ('front','left','back')]); print(o.shape); save(o,'guide1.png')
