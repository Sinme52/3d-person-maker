"""eyelashes: curved strips along the edges of the lids that carry a picture of single, tapering hairs; they stay fine lines close up and melt into a soft dark edge from afar, where separate thin meshes flicker"""
import numpy as np
from scipy.ndimage import gaussian_filter as gf, gaussian_filter1d as g1
nz=lambda a: a/np.linalg.norm(a,axis=-1,keepdims=True).clip(1e-9)
W,H=2048,256; ROWS=4      # picture: three rows of upper lashes that lie over each other, one of lower ones
DEF=dict(length=9.,lower=4.6,hairs=(58,54,40),low=60,width=.19,colour=[.012,.008,.007])
def picture(o,span):
    """span: millimetres that a row is wide; every hair a line that bends and thins out, neighbours meeting at the tips here and there"""
    rg=np.random.default_rng(11); A=np.zeros((ROWS*H,W)); x=np.arange(W)+.5; pm=W/span
    for r in range(ROWS):
        n=o['hairs'][r] if r<3 else o['low']; u=np.sort((np.arange(n)+rg.uniform(.1,.9,n))/n)*W*.97+W*.015; grp=np.cumsum(rg.random(n)<(.42 if r<3 else .7)); mid=np.array([u[grp==g].mean() for g in grp]); pull=rg.uniform(.35,.8,n) if r<3 else rg.uniform(.1,.5,n); tip=u+(mid-u)*pull+rg.normal(0,.22,n)*pm; ln=rg.uniform(.72,.98,n) if r<3 else rg.uniform(.55,.98,n); w0=o['width']*pm*(rg.uniform(.8,1.1,n) if r<3 else rg.uniform(.5,.72,n))
        for i in range(n):
            v=(np.arange(H)+.5)/H/ln[i]; k=v<1; c=u[i]+(tip[i]-u[i])*v**1.6; hw=w0[i]/2*(1-v.clip(0,1))**.62*(1-.25*np.exp(-v*18)); cov=(hw[:,None]+.5-abs(x[None]-c[:,None])).clip(0,1)*np.minimum(1,2*hw+.25)[:,None]*k[:,None]; A[r*H:(r+1)*H]=np.maximum(A[r*H:(r+1)*H],cov)
        A[r*H+H-3:(r+1)*H]=0; A[r*H:(r+1)*H]*=1.
    P=np.zeros((ROWS*H,W,4)); P[...,:3]=np.array(o['colour'])**(1/2.2); P[...,3]=A; return (P*255+.5).astype('u1')
def make(gap,edge,lids,names,cfg=None):
    """gap: {side:(x,upper edge,lower edge)}, edge(side,x,z): depth of the skin there -> mesh, picture, the lids' moves"""
    o={**DEF,**(cfg or {})}; nu,nv=64,12; t=np.linspace(0,1,nu); s_=np.linspace(0,1,nv); out=dict(V=[],T=[],uv=[],N=[]); mv={k:[] for k in names}; span=1.
    TURN=dict(look_up=5,look_down=-13,blink_half=-24,blink=-46)      # degrees that the upper lashes tip with their lid
    for s in (1,-1):
        x,U,L=gap[s]; a,b=x.min(),x.max()
        for r in range(ROWS):
            up=r<3; q=a+3.2+(b-a-3.4)*t if up else a+7+(b-a-8.2)*t; z=np.interp(q,x,g1(U,14) if up else g1(L,14))+(.25+.12*r if up else -.45); y=g1(edge(s,q,z+(.5 if up else -.5)),2.5,mode='nearest')-(.05+.1*r if up else .05); R=np.stack([q,y,z],-1); span=max(span,np.linalg.norm(np.diff(R,axis=0),axis=1).sum())
            tan=nz(np.gradient(R,axis=0)); fw=nz(np.stack([tan[:,1],-tan[:,0],0*q],-1)); fw=nz(fw*[1,1,0]+[0,-.55,0]); fw=np.where(fw[:,1:2]>0,-fw,fw); side=np.interp(t,[0,.2,.5,.8,1],[-.42,-.22,.06,.48,.72])      # they fan out: to the nose at the inner end, outwards at the outer one
            if up: ln=o['length']*np.interp(t,[0,.12,.35,.6,.85,1],[.42,.62,.86,1,1.04,.74])*(1,.9,.72)[r]; a0,a1=(-14,-6,-24)[r],(66,74,48)[r]
            else: ln=o['lower']*np.interp(t,[0,.3,.7,.9,1],[.5,.75,1,.95,.6]); a0,a1=-34,-58
            ln=g1(ln,3,mode='nearest')
            def hairs(R,turn=0.):
                """the strip that grows from R; the hairs lean forward first and curl up"""
                P=[R]; d=[]
                for k in range(nv):
                    e=np.radians(a0+(a1-a0)*s_[k]**.85+turn*(1-.25*s_[k])); f=nz(fw+np.array([1,0,0])*(side*(.35+.65*s_[k]))[:,None]); d.append(f*np.cos(e)+np.array([0,0,1])*np.sin(e))
                for k in range(1,nv): P.append(P[-1]+(d[k]+d[k-1])/2*(ln/(nv-1))[:,None])
                return np.stack(P,0)
            m=np.array([s,1,1.]); G=hairs(R); base=sum(len(v) for v in out['V']); out['V'].append(G.reshape(-1,3)*m); i=(np.arange(nv-1)[:,None]*nu+np.arange(nu-1)[None]).ravel(); T=np.vstack([np.stack([i,i+1,i+nu+1],1),np.stack([i,i+nu+1,i+nu],1)]); out['T'].append((T if s>0 else T[:,::-1])+base); out['uv'].append(np.stack(np.broadcast_arrays(t[None],(r+.004+s_[:,None]*.99)/ROWS),-1).reshape(-1,2)); out['N'].append(np.tile(nz(fw*[1,1,0]+[0,0,.5])*m,(nv,1)))
            for k in names: D=lids(R*m,k,None,np.full(nu,up))*m; mv[k].append(((hairs(D,TURN.get(k,0) if up else 0)-G).reshape(-1,3))*m)
    return dict(V=np.vstack(out['V']),T=np.vstack(out['T']),uv=np.vstack(out['uv']),N=np.vstack(out['N']),col=None,picture=picture(o,span),moves=[np.vstack(mv[k]) for k in names])
def clean(img,face,gap):
    """the lashes that the drawing has on the lids go out of the face's picture: thin dark lines are filled up from beside them, a soft dark edge stays"""
    from picture import raster; from skimage.color import rgb2lab,lab2rgb; from scipy.ndimage import grey_closing,binary_dilation,distance_transform_edt as edt
    H_,W_=img.shape[:2]; f=1/3 if W_>3000 else 1/2 if W_>1500 else 1.; V,T,uv=face['V'],face['T'],face['uv']; t=T[(abs(V[T].mean(1)[:,0])<72)&(abs(V[T].mean(1)[:,0])>8)&(V[T].mean(1)[:,1]<20)&(abs(V[T].mean(1)[:,2]-np.median(gap[1][1]))<34)]; I,B=raster(uv*[W_,H_],t,W_,H_,np.zeros(len(V))); on=I>=0; y0,y1=np.flatnonzero(on.any(1))[[0,-1]]; x0,x1=np.flatnonzero(on.any(0))[[0,-1]]; on=on[y0:y1+1,x0:x1+1]; P=(V[t[I[y0:y1+1,x0:x1+1]]]*B[y0:y1+1,x0:x1+1][...,None]).sum(2)
    ax,z=abs(P[...,0]),P[...,2]; s=P[...,0]>0; g=lambda k: np.where(s,np.interp(ax,gap[1][0],gap[1][k]),np.interp(ax,gap[-1][0],gap[-1][k])); a=np.where(s,gap[1][0].min(),gap[-1][0].min()); b=np.where(s,gap[1][0].max(),gap[-1][0].max()); u,l=g(1),g(2); up=z>(u+l)/2; d=np.where(up,z-u,l-z); ss=lambda a,b,x: (lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); k=ss(12.5,8.5,np.where(up,d,d+2.5))*ss(a-1.,a+3.,ax)*ss(b+13,b+8.5,ax)*on; k=np.maximum(k,on*(d<.5)*(ax>a-1.)*(ax<b+1.5)); k=gf(k,1.5)
    q=np.gradient(P,axis=1); mm=np.median(np.linalg.norm(q,axis=-1)[on&(k>.5)]); im=img[y0:y1+1,x0:x1+1].astype(float)/255; _,ix=edt(~on,return_indices=True); im2=im[ix[0],ix[1]]; L=rgb2lab(im2); r=max(3,int(2.4/mm)|1); C=np.stack([gf(grey_closing(gf(L[...,0],.35/mm),(r,r)),.8/mm)]+[gf(L[...,i],1.8/mm) for i in (1,2)],-1); low=gf(L[...,0],3.2/mm); C[...,0]=np.maximum(C[...,0],low+.0); fine=np.random.default_rng(3).standard_normal(L.shape[:2]); C[...,0]+=gf(fine,.12/mm)*np.sqrt(4*np.pi)*(.12/mm)*.7; near=(k>.6)&(d>2)&(d<6)&up; tone=np.median(C[near],0) if near.any() else np.array([62,14,18.]); inn=ss(.7,-.1,d)*ss(a-1.,a+2.,ax)*ss(b+1.5,b-.5,ax); inn=gf(inn,1.)[...,None]; C=C*(1-inn)+(tone+[-5,4,0]+(C[...,:1]*0))*inn      # the rim and what lies behind it: skin, not the drawing's black band
    C[...,0]-=np.where(up,26,8)*np.exp(-(d/np.where(up,.55,.5))**2)*ss(a,a+6,ax)*ss(b+2.5,b,ax)
    o=im*(1-k[...,None])+lab2rgb(C)*k[...,None]; out=img.copy(); out[y0:y1+1,x0:x1+1]=(o.clip(0,1)*255+.5).astype('u1'); print('lids cleaned, %.3f mm to a pixel'%mm); return out
