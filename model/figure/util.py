"""small tools: preview pictures, reading a GLB, the bust"""
import os, sys, json, struct, io, numpy as np
from PIL import Image
sys.path.insert(1,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from picture import raster
X,Y,Z=np.eye(3)
# what differs from one character to the next: char.json in the working folder; without it, the captain
CFG=dict(name='captain',body='GEO-body_female_realistic',scale=1.02,offset=[0,20,18],bust=1558.,k=1.,px=.8333333,top=1760.)
if os.path.exists('char.json'): CFG.update(json.load(open('char.json')))
def dummy():
    """the bare body, where the figure stands: points, faces"""
    b=np.load('body0.npz'); V,F=b['V'].astype(float)*CFG['scale']+CFG['offset'],b['F']; return (leaner(V,F) if 'lean' in CFG else V),F
def leaner(V,F):
    """a thinner body: "lean" in char.json lists [height, mm off the trunk and legs, mm off the arms]; end the list with zeros above the feet, the hands and below the neck"""
    from kit import laplace; from deform import is_arm
    T=tri(F); h,b_,a_=np.array(CFG['lean'],float).T; n=vnorm(V,T)
    for _ in range(40): n=laplace(n,T,.9)
    n/=np.linalg.norm(n,axis=1,keepdims=True).clip(1e-9); a=np.repeat(is_arm(V).astype(float)[:,None],3,1)
    for _ in range(60): a=laplace(a,T,.9)
    d=np.interp(V[:,2],h,b_)*(1-a[:,0])+np.interp(V[:,2],h,a_)*a[:,0]; return V-n*d[:,None]
DIR=dict(front=(X,-Y),left=(Y,X),back=(-X,Y),right=(-Y,-X))
def tri(F):
    F=np.asarray(F); return F if F.shape[1]==3 else np.vstack([F[:,[0,1,2]],F[:,[0,2,3]]])
def vnorm(V,T):
    n=np.zeros_like(V); f=np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]])
    for i in range(3):
        for k in range(3): n[:,k]+=np.bincount(T[:,i],f[:,k],len(V))
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
def view(meshes,side,px,box):
    """meshes: [(V,T,color or per vertex colors)], box=(u0,u1,z0,z1) mm -> image float, depth, id"""
    r,d=DIR[side] if isinstance(side,str) else side
    u0,u1,z0,z1=box; w,h=int(round((u1-u0)/px)),int(round((z1-z0)/px))
    V=np.vstack([m[0] for m in meshes]); off=np.cumsum([0]+[len(m[0]) for m in meshes]); T=np.vstack([np.asarray(m[1])+o for m,o in zip(meshes,off)])
    C=np.vstack([np.broadcast_to(np.asarray(m[2],float),(len(m[0]),3)) for m in meshes]); N=np.vstack([vnorm(np.asarray(m[0],float),np.asarray(m[1])) for m in meshes]); I_=np.concatenate([np.full(len(m[1]),i) for i,m in enumerate(meshes)])
    P=np.stack([(V@r-u0)/px,(z1-V[:,2])/px],-1); D=V@d
    I,B=raster(P,T,w,h,D); on=I>=0
    n=(N[T[I]]*B[...,None]).sum(2); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9); c=(C[T[I]]*B[...,None]).sum(2)
    f=n@d; n=np.where(f[...,None]<0,-n,n); key=(np.array(d)*.8+np.array([0,0,.5])+np.array(r)*-.35); key/=np.linalg.norm(key)
    l=.28+.72*np.clip(n@key,0,1)
    im=np.where(on[...,None],c*l[...,None],.86); dep=np.where(on,(D[T[I]]*B).sum(-1),np.nan); idd=np.where(on,I_[I],-1)
    return im,dep,idd
def save(im,f): Image.fromarray((np.clip(im,0,1)*255).astype('u1')).save(f)
def glb(f):
    b=open(f,'rb').read(); n,=struct.unpack('<I',b[12:16]); j=json.loads(b[20:20+n]); B=b[28+n:]
    def acc(i):
        a=j['accessors'][i]; v=j['bufferViews'][a['bufferView']]; t={5126:'f4',5125:'u4',5123:'u2',5121:'u1'}[a['componentType']]; k={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
        o=v.get('byteOffset',0)+a.get('byteOffset',0); st=v.get('byteStride'); s=np.dtype(t).itemsize*k
        if st and st!=s: q=np.stack([np.frombuffer(B,t,k,o+i_*st) for i_ in range(a['count'])])
        else: q=np.frombuffer(B,t,k*a['count'],o).reshape(-1,k)
        return q/np.iinfo(t).max if a.get('normalized') else q
    img=lambda i: Image.open(io.BytesIO(B[(v:=j['bufferViews'][j['images'][i]['bufferView']])['byteOffset']:v['byteOffset']+v['byteLength']]))
    return j,acc,img
def bust():
    """name -> dict(V in figure space (mm, Z up), T, uv, col, material, targets)"""
    j,acc,img=glb('bust.glb'); out={}
    fix=lambda p: np.stack([p[:,0],-p[:,2],p[:,1]],1).astype(float)
    for n in j['nodes']:
        if 'mesh' not in n: continue
        m=j['meshes'][n['mesh']]; p=m['primitives'][0]; a=p['attributes']; V=fix(acc(a['POSITION'])); V[:,2]+=CFG['bust']
        t=acc(p['indices']).reshape(-1,3).astype(int) if 'indices' in p else np.arange(len(V)).reshape(-1,3)
        out[n['name']]=dict(V=V,T=t,N=fix(acc(a['NORMAL'])),uv=acc(a['TEXCOORD_0']) if 'TEXCOORD_0' in a else None,col=acc(a['COLOR_0']) if 'COLOR_0' in a else None,mat=j['materials'][p['material']],
            targets=[fix(acc(q['POSITION'])) for q in p.get('targets',[])],names=m.get('extras',{}).get('targetNames'))
    if 'neckflare' in CFG:      # a bare neck widens towards the shoulders: [mm outwards at the cut, height over which it fades]
        f,h=CFG['neckflare']; zc=CFG['neck']; ss=lambda a,b,x: (lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); q=np.vstack([out[n]['V'] for n in ('face_picture','face')]); q=q[abs(q[:,2]-zc)<14]; cy=(q[:,1].min()+q[:,1].max())/2
        for d in out.values():
            V=d['V']; a=abs(np.arctan2(V[:,0],-(V[:,1]-cy))); r=np.hypot(V[:,0],V[:,1]-cy).clip(1); k=f*ss(.45,1.35,a)*np.clip((zc+h-V[:,2])/h,0,1.3)**2; V[:,0]+=V[:,0]/r*k; V[:,1]+=(V[:,1]-cy)/r*k
    return out,j,img
