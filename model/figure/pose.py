"""the body of body.py in the stance of this character: "pose" in char.json -> body0.npz (the untouched body stays in body_raw.npz)
in: how far the ankles come together, heel: height of the shoe's heel, slim: [waist, arms, legs] as shares of their thickness; millimetres of the figure"""
from util import *
P_=CFG['pose']; J_=CFG['joints0']; ss=lambda a,b,x: (lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
if not os.path.exists('body_raw.npz'): os.replace('body0.npz','body_raw.npz')
b=np.load('body_raw.npz'); F=b['F']; O_=np.array(P_.get('at',[0,25,2]),float); V=b['V'].astype(float)*CFG['scale']+O_; T=tri(F)      # joints0 is measured on this body: standing at pose.at
from scipy.spatial.transform import Rotation as Ro
R=lambda ax,d: Ro.from_rotvec(np.asarray(ax,float)*np.radians(d)).as_matrix()
A=lambda n: np.array(J_[n],float)
s=np.where(V[:,0]>0,1.,-1.); Q=V*np.c_[s,np.ones((len(V),2))]; x,y,z=Q.T; arm=x>np.interp(z,*np.array(CFG['arm'],float).T)
# ---- thinner: towards the axis of the limb
def axis(a,b): 
    t=((Q-a)@(b-a)/((b-a)@(b-a))).clip(0,1); return a+(b-a)*t[:,None]
wa,ar,le=P_['slim']; k=wa*np.exp(-((z-A('spine')[2]+10)/95)**2)*(~arm); c=np.c_[0*x,0*x+A('spine')[1]-14,z]; Q=Q+(c-Q)*[1,.7,0]*k[:,None]
for a,b_,w in (('upperarm','forearm',arm*ss(A('upperarm')[2]-60,A('upperarm')[2]-150,z)),('forearm','hand',arm*1.)):
    m=(z<A(a)[2])&(z>=A(b_)[2]) if a=='upperarm' else z<A(a)[2]; q=axis(A(a),A(b_)); hand=ss(A('hand')[2]+10,A('hand')[2]+50,z); Q=Q+(q-Q)*(ar*w*m*(hand if a=='forearm' else 1))[:,None]
m=~arm&(z<A('thigh')[2]-120); q=np.where((z>A('shin')[2])[:,None],axis(A('thigh'),A('shin')),axis(A('shin'),A('foot'))); Q=Q+(q-Q)*[1,1,0]*(le*m*ss(A('thigh')[2]-120,A('thigh')[2]-260,z)*ss(A('foot')[2]-5,A('foot')[2]+60,z))[:,None]
# ---- the foot stands on its ball, the toes stay flat
h=P_['heel']; an,ba=A('foot'),A('toe'); e=(ba-an)*[1,1,0]; e/=np.linalg.norm(e); ax=np.cross(e,Z); al=(Q-an)@e; ln=(ba-an)@e; hl=al[(z<30)&~arm].min(); th=np.degrees(np.arcsin(h/(ln-hl))); low=~arm&(z<an[2]+90)
def turn(P,c,d,w):      # by a share of the angle, point by point
    o=P.copy(); i=np.flatnonzero(w>1e-4); r=Ro.from_rotvec(ax[None]*np.radians(d*w[i])[:,None]); o[i]=r.apply(P[i]-c)+c; return o
sign=1 if (R(ax,5)@e)[2]<0 else -1; ball=np.array([*(an+e*ln)[:2],ba[2]*.75]); q1=turn(Q,ball,-sign*th,low*ss(ln-14,ln+16,al))
q1=turn(q1,an+Z*0,sign*th,low*ss(an[2]+45,an[2]-28,z)); Q=q1
# ---- legs together
hp=A('thigh'); dx=P_['in']; g=np.degrees(np.arctan2(dx,hp[2]-an[2])); w=~arm*ss(hp[2]+40,hp[2]-110,z); r=Ro.from_rotvec(np.c_[0*w,np.radians(g)*w,0*w]); t=r.apply(Q-hp)+hp; t2=Ro.from_rotvec(np.c_[0*w,-np.radians(g)*w,0*w]).apply(Q-hp)+hp; foot=low&(z<60); Q=t if t[foot][:,0].mean()<t2[foot][:,0].mean() else t2
Q[:,0]=np.where((x<1e-3),0,Q[:,0]); Q=Q*np.c_[s,np.ones((len(V),2))]
lift=P_.get('sole',4.)-Q[:,2].min(); print('heel turned %.1f degrees, lifted %.1f'%(th,lift)); Q[:,2]+=lift; 
from scipy.spatial import cKDTree
half=np.flatnonzero(V[:,0]>-1); tr=cKDTree(V[half]); jo={n:(np.array(p,float)+(Q-V)[half][tr.query(p,60)[1]].mean(0)*[abs(p[0])>1,1,1]+np.array(CFG['offset'])-O_).round(1).tolist() for n,p in J_.items()}      # the joints go with the points around them
json.dump(dict(lift=lift,angle=th,joints=jo),open('pose.json','w')); print(jo)
np.savez('body0.npz',V=((Q-O_)/CFG['scale']).astype('f4'),F=F)
