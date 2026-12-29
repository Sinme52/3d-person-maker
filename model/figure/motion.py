"""stand, walk, salute: rotations in the axes of the rest pose, all joints start unrotated"""
import pickle, numpy as np
from util import CFG
from scipy.spatial.transform import Rotation as Ro, Slerp
R=pickle.load(open('rig.pkl','rb')); J,PAR,NAMES=R['J'],R['PAR'],R['NAMES']; hf=np.load('handframe.npz'); nz=lambda a: a/np.linalg.norm(a)
FN=['thumb','index','middle','ring','little']; X,Y,Z=np.eye(3); M=lambda a,d: Ro.from_rotvec(np.asarray(a)*np.radians(d)).as_matrix()
def world(L,hip=np.zeros(3)):
    G={}; P={}
    for n in NAMES:
        p=PAR[n]; r=L.get(n,np.eye(3)); G[n]=r if p is None else G[p]@r; P[n]=J[n]+hip if p is None else P[p]+G[p]@(J[n]-J[p])
    return G,P
def split(L):
    """the turn of upper arm and forearm about their own length goes to the twist joints, evenly; everything beyond stays where it was"""
    L=dict(L)
    for b,(n,c) in R.get('twist',{}).items():
        for S in 'LR':
            q=L.get(f'{b}.{S}')
            if q is None: continue
            r=nz(J[f'{c}.{S}']-J[f'{b}.{S}']); u=Ro.from_matrix(q).as_quat(); a=2*np.arctan2(u[:3]@r,u[3]); a=(a+np.pi)%(2*np.pi)-np.pi; L[f'{b}.{S}']=q@Ro.from_rotvec(-r*a).as_matrix()
            for i in range(n): L[f'{b}_twist{i+1}.{S}']=Ro.from_rotvec(r*a/n).as_matrix()
    return L
def deform(V,W,L,hip=np.zeros(3)):
    G,P=world(L,hip); o=np.zeros_like(V)
    for i,n in enumerate(NAMES):
        k=W[:,i]>1e-4
        if k.any(): o[k]+=W[k,i][:,None]*((V[k]-J[n])@G[n].T+P[n])
    return o/W.sum(1)[:,None]
def fingers(L,s,curl,thumb=(6,8,10),close=CFG.get('close',.35)):
    S='L' if s>0 else 'R'; m=np.array([s,1,1.])
    for a,n in enumerate(FN):
        c=curl[a] if np.ndim(curl) else curl
        for k in (1,2,3):
            d=J[f'{n}{k+1}.{S}']-J[f'{n}{k}.{S}'] if k<3 else J[f'{n}3.{S}']-J[f'{n}2.{S}']
            ax=np.cross(nz(d),-hf['Nn']*m); ax=nz(ax); g=(thumb[k-1] if n=='thumb' else c*(.7,1.1,.7)[k-1]); r=M(ax,g)
            if k==1 and n not in('thumb','middle') and close:      # beside the middle finger
                N_=nz(hf['Nn']*m); q=lambda e: nz(e-(e@N_)*N_); u=q(d); v=q(J[f'middle2.{S}']-J[f'middle1.{S}']); r=M(N_,close*np.degrees(np.arctan2(np.cross(u,v)@N_,u@v)))@r
            L[f'{n}{k}.{S}']=r
def arms(L,s,down=11,fwd=0,elbow=12,out=0):
    S='L' if s>0 else 'R'; L['upperarm.'+S]=M(X,-fwd)@M(Y,s*down); d=nz(J['hand.'+S]-J['forearm.'+S]); L['forearm.'+S]=M(nz(np.cross(d,-Y)),elbow); L['hand.'+S]=M(Y,s*4)
STANCE=CFG.get('stance',(0,3.))      # how far the legs turn in from the drawn stance: standing, walking
def skirt(L,fl):
    if 'skirt_front.L' not in NAMES: return
    if 'gown' in CFG:      # a wide skirt: the thigh has room before it takes the cloth along, and each side draws the other after it
        a,b,room=CFG['gown'].get('swing',[.62,.5,3])
        for s,S,Q in ((1,'L','R'),(-1,'R','L')):
            f=max(fl[S]-room,0)*a; o=max(fl[Q]-room,0)*a; r=max(-fl[S]-room,0)*b; r2=max(-fl[Q]-room,0)*b; L['skirt_front.'+S]=M(X,-(.75*f+.25*o)+.3*r); L['skirt_back.'+S]=M(X,.75*r+.25*r2); L['skirt_side.'+S]=M(X,-.45*f+.45*r)@M(Y,-s*.06*(f+r))
        return
    for s,S in ((1,'L'),(-1,'R')):
        f=fl[S]; L['skirt_front.'+S]=M(X,-max(f*.98+1,0)); L['skirt_back.'+S]=M(X,max(-f*.98+2,0)); L['skirt_side.'+S]=M(X,-f*.35)@M(Y,-s*abs(f)*.05)
def stand(t=0.):
    """t 0..1 of one breath"""
    b=np.sin(2*np.pi*t); q=np.sin(2*np.pi*t-.8); L={}; L['spine']=M(X,.5*b); L['chest']=M(X,-1.1*b); L['neck']=M(X,.4*b); L['head']=M(Z,1.2*np.sin(2*np.pi*t))@M(X,.3*q)
    for s in (1,-1): arms(L,s,10+.5*b,2+.6*q,13); fingers(L,s,[0,17,20,23,25]); L['shoulder.'+('L' if s>0 else 'R')]=M(Y,-s*.7*b)
    for s,S in ((1,'L'),(-1,'R')):
        if STANCE[0]: L['thigh.'+S]=M(Y,s*STANCE[0]); L['foot.'+S]=M(Y,-s*STANCE[0])
    skirt(L,dict(L=0,R=0)); return L,np.zeros(3)
per=lambda t,k,v: np.interp(t%1,np.linspace(0,1,241),_sm(k,v))
def _sm(k,v):
    from scipy.interpolate import CubicSpline
    return CubicSpline(np.r_[k]/100,np.r_[v],bc_type='periodic')(np.linspace(0,1,241))
def walk(t):
    L={}; fl={}
    for s,S,u in ((1,'L',t),(-1,'R',t+.5)):
        h=per(u,[0,10,30,50,60,75,87,100],[24,20,4,-12,-5,18,26,24]); k=per(u,[0,12,38,50,62,72,85,95,100],[4,14,5,10,38,55,28,5,4]); a=per(u,[0,7,30,45,62,75,88,100],[2,-4,6,9,-14,-1,3,2]); to=per(u,[0,35,48,58,66,80,100],[0,0,12,24,8,0,0])
        L['thigh.'+S]=M(X,-h)@M(Y,s*STANCE[1]); L['shin.'+S]=M(X,k); L['foot.'+S]=M(X,-a)@M(Y,-s*(STANCE[1]-3))@M(Z,-s*CFG.get('toein',0)); L['toe.'+S]=M(X,-to); fl[S]=h
    c=np.cos(2*np.pi*t); d=np.cos(4*np.pi*t)
    L['hips']=M(Z,-4*c)@M(Y,-1.6*np.sin(2*np.pi*t)); L['spine']=M(Z,4*c)@M(X,-1.5); L['chest']=M(Z,4.5*c)@M(Y,1.6*np.sin(2*np.pi*t)); L['neck']=M(Z,-2.5*c); L['head']=M(Z,-2*c)@M(X,1+.6*d)
    for s,S,u in ((1,'L',-c),(-1,'R',c)): arms(L,s,9,2+17*u,16+9*max(u,-.4)); fingers(L,s,[0,20,24,27,29])
    skirt(L,fl); return L,np.zeros(3)
def frame(d,h): d=nz(d); h=nz(h-(h@d)*d); return np.stack([d,h,np.cross(d,h)],1)
def salute():
    L,_=stand(0); s,S=-1,'R'; L['shoulder.R']=M(Y,13)@M(Z,4); L['head']=np.eye(3)
    G,P=world(L); sh=P['upperarm.R']; tip=np.array([-88,-62,1609.]); hd=nz(np.array([.60,-.12,.62])); m=np.array([-1,1,1.]); hl=np.linalg.norm(J['middle3.R']-J['hand.R'])+26; wr=tip-hd*hl
    a=np.linalg.norm(J['forearm.R']-J['upperarm.R']); b=np.linalg.norm(J['hand.R']-J['forearm.R']); v=wr-sh; D=min(np.linalg.norm(v),a+b-1); u=nz(v); x=(a*a-b*b+D*D)/(2*D); y=np.sqrt(max(a*a-x*x,0)); pole=np.array([-1,-.35,-.25]); pole=nz(pole-(pole@u)*u); el=sh+u*x+pole*y
    r1=J['forearm.R']-J['upperarm.R']; r2=J['hand.R']-J['forearm.R']; d1,d2=el-sh,wr-el; h0=lambda d: np.cross(nz(d),-Y); hp=np.cross(nz(d1),nz(d2))
    U=frame(d1,hp)@frame(r1,h0(r1)).T; F=frame(d2,hp)@frame(r2,h0(r2)).T
    r3=J['middle3.R']-J['hand.R']; H=frame(hd,np.array([.35,-.55,-.45])*-1)@frame(r3,hf['Nn']*m).T
    gp=G['shoulder.R']; L['upperarm.R']=gp.T@U; L['forearm.R']=U.T@F; L['hand.R']=F.T@H; fingers(L,-1,[0,3,3,3,4],thumb=(20,14,16),close=.92); print('elbow',el.round(),'wrist',wr.round(),'arm %.0f of %.0f'%(np.linalg.norm(v),a+b)); return L,np.zeros(3)
def wave(t):
    """the right hand beside the head, palm to the front; t: phase of the swing"""
    L,_=stand(0); L['shoulder.R']=M(Y,6); L['head']=M(Z,-4)@M(Y,-2); G,P=world(L); q=np.sin(2*np.pi*t); sh=P['upperarm.R']; k=CFG['k']; m=np.array([-1,1,1.])
    wr=sh+np.array([-135-34*q,-205,95-6*abs(q)])*k; a=np.linalg.norm(J['forearm.R']-J['upperarm.R']); b=np.linalg.norm(J['hand.R']-J['forearm.R']); v=wr-sh; D=min(np.linalg.norm(v),a+b-1); u=nz(v); x=(a*a-b*b+D*D)/(2*D); y=np.sqrt(max(a*a-x*x,0)); pole=np.array([-.35,.25,-1.]); pole=nz(pole-(pole@u)*u); el=sh+u*x+pole*y; wr=sh+u*D
    r1=J['forearm.R']-J['upperarm.R']; r2=J['hand.R']-J['forearm.R']; h0=lambda d: np.cross(nz(d),-Y); hp=np.cross(nz(el-sh),nz(wr-el)); U=frame(el-sh,hp)@frame(r1,h0(r1)).T
    r3=J['middle3.R']-J['hand.R']; hd=nz(np.array([-.12-.30*q,-.08,1.])); H=frame(hd,np.array([-.1,1.,.05]))@frame(r3,hf['Nn']*m).T
    F=frame(wr-el,hp)@frame(r2,h0(r2)).T; tw=Ro.from_matrix(F.T@H).as_rotvec(); ax=nz(r2); F=F@Ro.from_rotvec(ax*(tw@ax)*.6).as_matrix()      # the forearm takes part of the turn of the hand
    L['upperarm.R']=G['shoulder.R'].T@U; L['forearm.R']=U.T@F; L['hand.R']=F.T@H; fingers(L,-1,[0,6,5,6,8],thumb=(4,4,4),close=.3); return L,np.zeros(3)
def mix(A,B,w):
    o={}
    for n in set(A)|set(B): a,b=A.get(n,np.eye(3)),B.get(n,np.eye(3)); o[n]=a@Ro.from_rotvec(Ro.from_matrix(a.T@b).as_rotvec()*w).as_matrix()
    return o
# ---- a shambling gait: "gait": "shamble" in char.json gives a stooped stand, a limping walk with one dragged leg, and "reach"
def _wrist(L,s,droop=0,twist=0):
    S='L' if s>0 else 'R'; m=np.array([s,1,1.]); d=nz(J['middle1.'+S]-J['hand.'+S]); ax=nz(np.cross(d,-hf['Nn']*m)); L['hand.'+S]=M(ax,droop); r=nz(J['hand.'+S]-J['forearm.'+S]); L['forearm.'+S]=L['forearm.'+S]@M(r,s*twist)
def _stoop(L,q=0.,lean=0.,look=0.):
    L['spine']=M(Y,2+lean)@M(X,8+.6*q); L['chest']=M(Y,2+lean)@M(Z,5)@M(X,12+1.2*q); L['neck']=M(Y,-3)@M(X,11-.6*q); L['head']=M(Z,-6)@M(Y,11)@M(X,-17+look)
def _legs(L,S,s,h,k,tilt,toe=0.,out=0.,side=0.): L['thigh.'+S]=M(Z,s*out)@M(X,-h)@M(Y,s*side); L['shin.'+S]=M(X,k); L['foot.'+S]=M(X,tilt+h-k)@M(Y,-s*side); L['toe.'+S]=M(X,-toe)
def stand_shamble(t=0.):
    a=2*np.pi*t; L={}; _stoop(L,np.sin(a),.8*np.sin(a+.6),1.5*np.sin(a-.9)); L['hips']=M(Y,1.2*np.sin(a+.4))
    _legs(L,'L',1,13,20,0,side=STANCE[0]-1.2*np.sin(a+.4)); _legs(L,'R',-1,5,14,0,out=14,side=STANCE[0]+1.2*np.sin(a+.4))
    arms(L,1,12,33+2*np.sin(a-.7),30); arms(L,-1,13,24+1.5*np.sin(a-1.1),18); _wrist(L,1,14,25); _wrist(L,-1,8,10); fingers(L,1,[0,24,30,33,30],thumb=(10,14,18)); fingers(L,-1,[0,17,25,29,33]); return L,np.zeros(3)
def walk_shamble(t):
    L={}; a=2*np.pi*t; k_=[0,12,30,55,68,82,92,100]; h,k,g=(per(t,k_,v) for v in ([22,16,4,-8,4,24,25,22],[8,16,12,14,46,40,16,8],[-8,0,0,6,26,4,-8,-8]))
    k_=[0,15,35,60,75,90,100]; u=t+.5; h2,k2,g2=(per(u,k_,v) for v in ([8,4,-6,-20,-12,4,8],[14,16,14,18,26,20,14],[0,0,0,14,30,16,0])); sw=np.sin(a+.5)
    _stoop(L,2.2*np.cos(a-.8),-3.4*sw,-2*np.cos(a-1.4)); L['hips']=M(Z,-5*np.cos(a))@M(Y,2.6*sw)@M(X,3); L['spine']=M(Z,3*np.cos(a))@L['spine']; L['chest']=M(Z,4*np.cos(a-.4))@L['chest']; L['head']=M(Y,3*np.sin(a-.5))@L['head']
    _legs(L,'L',1,h+3,k,g,toe=max(g-6,0)*.8,side=STANCE[1]-2.6*sw); _legs(L,'R',-1,h2+3,k2,g2,toe=max(g2-6,0)*.9,out=24,side=STANCE[1]+2.6*sw)
    arms(L,1,8,66+5*np.cos(a-.9),38+5*np.cos(a-1.6)); arms(L,-1,14,25+9*np.cos(a-.6),17+4*np.cos(a-1.3)); _wrist(L,1,24+5*np.cos(a-2),60); _wrist(L,-1,9+4*np.cos(a-1.8),10); fingers(L,1,[0,20,28,30,24],thumb=(8,10,14)); fingers(L,-1,[0,17,25,29,33]); return L,np.zeros(3)
def reach(t):
    """both hands grope forward; t in turns of the groping"""
    a=2*np.pi*t; L,_=stand_shamble(0); _stoop(L,2+1.5*np.sin(a),1.5*np.sin(a+.5),-9); L['head']=M(Z,-4+5*np.sin(a*.5))@M(Y,9)@M(X,-26+2*np.sin(a))
    for s,p in ((1,0.),(-1,2.2)):
        q=np.sin(a+p); arms(L,s,4,86+7*q,24+9*np.cos(a+p)); _wrist(L,s,20-14*q,72); c=16+12*np.sin(a+p-.9); fingers(L,s,[0,c+4,c+9,c+12,c+7],thumb=(8,10,14),close=0)
    return L,np.zeros(3)
if CFG.get('gait')=='shamble': stand,walk,WALK=stand_shamble,walk_shamble,2.1
else: WALK=1.12
