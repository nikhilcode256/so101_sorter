"""One SO-101 (models/so101: 5 joints, weak 5 V servos, one fixed + one hinged jaw) on the LeRobot tabletop, with the station interface of core/station.py.
A hand pose is 5 numbers: x y z of the grip point, pitch (90 = straight down) and turn (fingers' roll about the approach, relative to the arm's own vertical plane)."""
from .scenes import *
from .core.station import Arm,min_jerk; import threading; from types import SimpleNamespace as NS
ENV=MODELS/"so101_tabletop"; JN=("shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll"); REST=np.radians([100,-95,92,-40,0.])   # folded, swung to its right side, clear of the camera's view
JAW=np.array([[-.1745,1.5],[0,16],[.6,55],[1.,67],[1.5,80],[1.7453,85]])/[1,1e3]; gap=lambda q:float(np.interp(q,JAW[:,0],JAW[:,1])); ang=lambda g:float(np.interp(g,JAW[:,1],JAW[:,0])); REF=.012
class Station1(Station):
    def __init__(s,objects=(),cubes=None):
        w=mujoco.MjSpec.from_file(str(ENV/"so101_tabletop.xml"))
        if cubes is None: [w.delete(w.body(b)) for b in("red_cube","green_cube","blue_cube","yellow_cube","box")]
        a=mujoco.MjSpec.from_file(str(MODELS/"so101/so101.xml")); g=a.body("gripper"); g.add_camera(name="wrist_cam",pos=[-.00296,.05436,-.0531],quat=[.95828,-.285792,-.001556,.004547],fovy=61); g.add_site(name="pinch",pos=[-.0079,0,-.0965],quat=[0,.70710678,.70710678,0],group=4)
        o=w.option; o.timestep,o.integrator,o.cone,o.impratio=.002,mujoco.mjtIntegrator.mjINT_IMPLICIT,mujoco.mjtCone.mjCONE_ELLIPTIC,10; w.attach(a,site=w.site("so101_mount"),prefix="")
        for x in objects: b=mujoco.MjSpec.from_file(str(x["xml"])); w.attach(b,frame=w.worldbody.add_frame(pos=list(x["pos"]),quat=list(x.get("quat",(1,0,0,0)))),prefix=x["prefix"])
        c=np.array([.02,0,.78]); f=np.array([.225,0,0])-c; f/=np.linalg.norm(f); r=np.array([0,-1.,0])
        u=np.cross(r,f); q=np.zeros(4); mujoco.mju_mat2Quat(q,np.c_[r,u,-f].ravel()); w.worldbody.add_camera(name="top_cam",pos=c,quat=q,fovy=33)
        w.visual.global_.offwidth,w.visual.global_.offheight=1280,960; s.m=m=w.compile(); s.d=mujoco.MjData(m); s.dt=m.opt.timestep; s.substeps=10; s.control_dt=.02; s.image_hw=(720,1280); s.t=0.; s.world=None; s.rec=None; s._rend=None; s.lock=threading.RLock(); s._rd=mujoco.MjData(m); s.objects=list(objects); s.log=[]; s.init=cubes
        J=[m.joint(n).id for n in JN]; root={i for i in range(m.nbody) if m.body(m.body_rootid[i]).name=="base"}
        s.arms={"arm":Arm("arm",J,m.jnt_qposadr[J].copy(),m.jnt_dofadr[J].copy(),[m.actuator(n).id for n in JN],m.actuator("gripper").id,np.array([m.jnt_qposadr[m.joint("gripper").id]]),m.site("pinch").id,m.jnt_range[J,0].copy()+.01,m.jnt_range[J,1].copy()-.01,root,{g for g in range(m.ngeom) if m.geom_bodyid[g] in root},np.zeros(3))}
        s.A=s.arms["arm"]; s.robot_geoms=s.A.geoms; s.pan=np.array([.0388,0]); s.fd=mujoco.MjData(m); s.trim=np.zeros(5); s.kp=m.actuator_gainprm[s.A.act,0].copy()
    def ff(s,q):
        """gravity feed-forward from the arm model: the soft servos would otherwise hang 2-5 cm low"""
        s.fd.qpos[:]=s.d.qpos; s.fd.qpos[s.A.qadr]=q; s.fd.qvel[:]=0; mujoco.mj_kinematics(s.m,s.fd); mujoco.mj_comPos(s.m,s.fd); mujoco.mj_comVel(s.m,s.fd); b=np.zeros(s.m.nv); mujoco.mj_crb(s.m,s.fd); mujoco.mj_rne(s.m,s.fd,0,b); return b[s.A.vadr]/s.kp
    def reset(s):
        mujoco.mj_resetData(s.m,s.d); s.trim[:]=0; s.d.qpos[s.A.qadr]=REST; s.set_ctrl("arm",REST); s.d.qpos[s.A.finger_qadr]=ang(.04); s.d.ctrl[s.A.grip_act]=ang(.04)
        if s.init: s.init(s)
        mujoco.mj_forward(s.m,s.d); s.t=0.
    def ctrl(s,a="arm"): return s.qd.copy()
    def set_ctrl(s,a,q): s.qd=np.array(q,float); s.d.ctrl[s.A.act]=np.clip(s.qd+s.ff(s.qd)+s.trim,s.A.lo,s.A.hi)
    def opening(s,a="arm"): return gap(s.d.qpos[s.A.finger_qadr[0]])
    def set_grip(s,a,o,secs=.8,cb=None): s.d.ctrl[s.A.grip_act]=ang(o); s.hold(secs,cb)
    def execute(s,traj,callback=None,**k):
        blk=None
        for q in traj["arm"]:
            s.set_ctrl("arm",q); s.hold(s.control_dt,callback); e=np.abs(s.q("arm")-s.qd).max(); blk=(blk or s.t) if e>.28 else None
            if blk and s.t-blk>.5: s.set_ctrl("arm",s.q("arm")); return "the arm is blocked and pushing"
class IK5:
    def __init__(s,st): s.st=st; s.m=st.m; s.dd=mujoco.MjData(s.m); s.jp=np.zeros((3,s.m.nv)); s.jr=s.jp.copy(); s.rng=np.random.default_rng(0)
    def fk(s,q): s.dd.qpos[:]=s.st.d.qpos; s.dd.qpos[s.st.A.qadr]=q; mujoco.mj_kinematics(s.m,s.dd); return s.dd.site_xpos[s.st.A.tcp].copy(),s.dd.site_xmat[s.st.A.tcp].reshape(3,3).copy()
    def az(s,q): return -q[0]
    def R(s,pitch,turn,az):
        p,t=np.radians([pitch,turn]); h=np.array([np.cos(az),np.sin(az),0]); a=np.cos(p)*h-np.sin(p)*np.array([0,0,1.]); l=np.array([-h[1],h[0],0]); y=np.cos(t)*l+np.sin(t)*np.cross(a,l); return np.c_[np.cross(y,a),y,a]
    def pose(s,q=None):
        """(grip point, pitch, turn)"""
        q=s.st.q("arm") if q is None else q; P,R=s.fk(q); az=s.az(q); h=np.array([np.cos(az),np.sin(az),0]); a=R[:,2]; l=np.array([-h[1],h[0],0]); return P+R[:,1]*REF,float(np.degrees(np.arctan2(-a[2],a@h))),float(np.degrees(np.arctan2(R[:,1]@np.cross(a,l),R[:,1]@l)))
    def solve(s,P,pitch,turn,q0=None,seeds=6,iters=80):
        """grip point P + pitch + turn -> (q, mm error, deg error, ok)"""
        A=s.st.A; q0=s.st.q("arm") if q0 is None else q0; best=None; pan=-np.arctan2(P[1]-s.st.pan[1],P[0]-s.st.pan[0])
        for k in range(seeds+1):
            q=np.array(q0,float) if k==0 else np.r_[pan,s.rng.uniform(A.lo[1:],A.hi[1:])]
            for _ in range(iters):
                p,R=s.fk(q); T=s.R(pitch,turn,s.az(q)); ep=P-(p+R[:,1]*REF); er=.5*sum(np.cross(R[:,i],T[:,i]) for i in range(3))
                if np.linalg.norm(ep)<2e-4 and np.linalg.norm(er)<.004: break
                mujoco.mj_comPos(s.m,s.dd); mujoco.mj_jac(s.m,s.dd,s.jp,s.jr,p+R[:,1]*REF,s.m.site_bodyid[A.tcp]); Jr=s.jr[:,A.vadr].copy(); Jr[:,0]=0   # the wanted frame turns with the pan joint
                J=np.vstack([s.jp[:,A.vadr],.3*Jr]); q=np.clip(q+np.clip(J.T@np.linalg.solve(J@J.T+3e-5*np.eye(6),np.r_[ep,.3*er]),-.25,.25),A.lo,A.hi)
            p,R=s.fk(q); T=s.R(pitch,turn,s.az(q)); pe=1e3*np.linalg.norm(P-(p+R[:,1]*REF)); re=np.degrees(np.arccos(np.clip((np.trace(R.T@T)-1)/2,-1,1))); sc=pe+re/2+.1*np.abs(q-q0).sum()
            if best is None or sc<best[0]: best=(sc,q,pe,re)
            if best[2]<1 and best[3]<2 and k==0: break
        return best[1],best[2],best[3],best[2]<1.5 and best[3]<3
    def hits(s,q,jaw=None):
        """arm against table, box, walls (things that cannot move)"""
        m,d=s.m,s.dd; d.qpos[:]=s.st.d.qpos; d.qpos[s.st.A.qadr]=q
        if jaw is not None: d.qpos[s.st.A.finger_qadr]=jaw
        mujoco.mj_forward(m,d); n=0
        for c in d.contact[:d.ncon]:
            r=[g in s.st.robot_geoms for g in(c.geom1,c.geom2)]
            if r[0]==r[1] or c.dist>-1e-3: continue
            o=c.geom2 if r[0] else c.geom1; me=c.geom1 if r[0] else c.geom2; n+=m.body_weldid[m.geom_bodyid[o]]==0 and m.body(m.geom_bodyid[me]).name!="base"
        return n
    def line(s,T1,q0=None):
        q=s.st.ctrl() if q0 is None else q0; P0,p0,t0=s.pose(q); P1,p1,t1=T1; n=int(np.clip(max(np.linalg.norm(P1-P0)/.012,abs(p1-p0)/5,abs(t1-t0)/6),3,60)); out=[]; bad=0; last=q
        c=np.r_[s.st.pan,0]; a0,a1=[np.arctan2(*(P-c)[1::-1]) for P in(P0,P1)]; r0,r1=[np.linalg.norm((P-c)[:2]) for P in(P0,P1)]; arc=abs(a1-a0)>.35; n=max(n,int(abs(a1-a0)/.08))
        for k in range(1,n+1):
            f=k/n; A_=a0+(a1-a0)*f; Pk=np.array([*(c[:2]+(r0+(r1-r0)*f)*np.array([np.cos(A_),np.sin(A_)])),P0[2]+(P1[2]-P0[2])*f]) if arc else P0+(P1-P0)*f; q,pe,re,ok=s.solve(Pk,p0+(p1-p0)*f,t0+(t1-t0)*f,q0=q,seeds=0); bad=max(bad,pe+re/3); 
            if np.abs(q-last).max()>.45: return out,False,0
            last=q; out.append(q)
        return out,bad<3,max(np.linalg.norm(P1-P0)/.13,abs(a1-a0)/.7,np.radians(max(abs(p1-p0),abs(t1-t0)))/1.,.4)
    def cloud_hits(s,q,g,cloud,margin=.0015):
        m,d=s.m,s.dd; d.qpos[:]=s.st.d.qpos; d.qpos[s.st.A.qadr]=q; d.qpos[s.st.A.finger_qadr]=ang(g); mujoco.mj_kinematics(m,d); P=cloud[np.linalg.norm(cloud-d.site_xpos[s.st.A.tcp],axis=1)<.2]; n=0
        for i in s.st.robot_geoms:
            if m.geom_contype[i]==0 or m.body(m.geom_bodyid[i]).name not in("gripper","moving_jaw","wrist"): continue
            L=(P-d.geom_xpos[i])@d.geom_xmat[i].reshape(3,3)-m.geom_aabb[i,:3]; n+=int(np.all(np.abs(L)<m.geom_aabb[i,3:]+margin,axis=1).sum())
        return n
def propose1(ik,kp,cloud,k=4,maxopen=.075,want=60):
    """as grasp2.propose, for a hinged jaw: the fixed finger goes 4 mm beside the part, the hinged one closes onto it"""
    N=cloud[np.linalg.norm(cloud-kp,axis=1)<.06]; rej={}; C=[]; no=lambda w_:rej.__setitem__(w_,rej.get(w_,0)+1); az=np.arctan2(kp[1]-ik.st.pan[1],kp[0]-ik.st.pan[0])
    if len(N)<8: return [],{"few depth points there":1}
    for pitch in(90,75,60,45,30,15):
        for turn in range(-150,151,15):
            R=ik.R(pitch,turn,az); a,y=R[:,2],R[:,1]; L=(N-kp)@R; q=L[(np.abs(L[:,0])<.006)&(np.abs(L[:,2])<.03)]
            if len(q)<4: no("nothing between the fingers"); continue
            o=np.sort(q[:,1]); i=min(np.searchsorted(o,0),len(o)-1); lo=hi=i
            while lo>0 and o[lo]-o[lo-1]<.006: lo-=1
            while hi<len(o)-1 and o[hi+1]-o[hi]<.006: hi+=1
            w_=o[hi]-o[lo]; top=np.percentile(q[(q[:,1]>=o[lo])&(q[:,1]<=o[hi]),2],5)
            if w_>.05: no("too wide for the jaw"); continue
            g=min(maxopen,w_+.028); face=kp+y*(o[lo]-.004); dz=top+(.022 if w_>.012 else .013); low=min(face[2],(face+y*(w_+.01))[2])
            if a[2]<-.05: dz=min(dz,(low-.003-.008*abs(a[2])-.006*np.cos(np.radians(pitch)))/-a[2])
            bite=dz+.008-top
            if bite<.005: no("too low to reach past the surface"); continue
            C.append((min(bite/(.024 if w_>.012 else .016),1)-.6*w_/.05-.35*abs(np.radians(pitch-want))-abs(y[2])*.4-.05*abs(turn)/90,face+a*dz+y*REF,pitch,turn,w_,g))
    C.sort(key=lambda c:-c[0]); out=[]
    for sc,P,pitch,turn,w_,g in C[:45]:
        a=ik.R(pitch,turn,az)[:,2]; q1,_,_,ok=ik.solve(P-a*.05,pitch,turn,seeds=5)
        if not ok: no("cannot reach above it"); continue
        L,ok,_=ik.line((P,pitch,turn),q1)
        if not ok: no("cannot reach it"); continue
        if ik.hits(L[-1],ang(g)) or ik.hits(q1,ang(g)): no("the arm would hit the table"); continue
        if ik.cloud_hits(L[-1],g,cloud)+ik.cloud_hits(q1,g,cloud)>4: no("the hand would hit things around it"); continue
        out.append(NS(P=P,pitch=pitch,turn=turn,q1=q1,g=g,w=w_,sc=sc))
        if len(out)>=k: break
    return out,rej
# ---------------------------------------------------------------- tasks, sized for this small arm
def drawer_xml(W=.08,D=.075,h=.05):
    t=.003; g=lambda sx,sy,sz,x,y,z,c,m_:f'<geom type="box" size="{sx} {sy} {sz}" pos="{x} {y} {z}" rgba="{c}" mass="{m_}" {FR}/>'; B=".55 .57 .62 1"; F=".82 .84 .88 1"
    s=g(D,t,h/2+.004,D+.004,W+.006,h/2+.004,B,.3)+g(D,t,h/2+.004,D+.004,-W-.006,h/2+.004,B,.3)+g(t,W+.006,h/2+.004,2*D+.006,0,h/2+.004,B,.3)+g(D,W+.009,.002,D+.004,0,h+.0095,B,.2)
    s+='<body name="slide"><joint name="slide" type="slide" axis="-1 0 0" range="0 .11" damping="3" frictionloss=".4"/>'+g(D-.004,W-.002,.0015,D-.002,0,.0045,F,.05)+g(.003,W+.006,h/2,-.004,0,h/2+.004,F,.05)+g(.002,W-.002,h/2-.006,2*D-.01,0,h/2-.002,F,.02)+"".join(g(D-.004,.002,h/2-.006,D-.002,y,h/2-.002,F,.02) for y in(W-.002,-W+.002))
    s+=g(.018,.005,.014,-.025,0,.034,".15 .15 .17 1",.01)+"</body>"   # upright pull tab
    p=X/"unit.xml"; p.write_text(f'<mujoco model="unit"><worldbody><body name="unit">{s}</body></worldbody></mujoco>'); return p
pol=lambda r,a:(.0388+r*np.cos(np.radians(a)),r*np.sin(np.radians(a)))
def ring(rng,sect,r,dmin):
    while True:
        P=[np.array(pol(rng.uniform(*r),rng.uniform(*a))) for a in sect]
        if all(np.linalg.norm(P[i]-P[j])>dmin for i in range(len(P)) for j in range(i)): return P
class T1(Task):
    cubes=None
    def __init__(s,seed): s.rng=np.random.default_rng(500+seed); s.seed=seed; s.st=Station1(s.build(),s.cubes); s.st.reset(); s.st.hold(1.); s.m,s.d=s.st.m,s.st.d
    def build(s): return []
class Tower1(T1):
    text=Tower.text; check=Tower.check
    def build(s): P=ring(s.rng,((-55,55),)*3,(.14,.24),.085); return [dict(xml=cube(n,c),prefix=n+"/",pos=(*p,.001),quat=rz(s.rng.uniform(0,np.pi/2))) for n,c,p in zip(("g","r","b"),(".2 .6 .3 1",".8 .2 .2 1",".2 .35 .85 1"),P)]
class Bowls1(T1):
    text=Bowls.text; check=Bowls.check
    def build(s): P=ring(s.rng,((38,62),(-62,-38),(-8,8)),(.17,.23),.13); return [dict(xml=bowl(n,c),prefix=n+"/",pos=(*p,.001)) for n,c,p in zip(("b1","b2","b3"),(".85 .25 .2 1",".2 .45 .85 1",".95 .8 .25 1"),P)]
class Sort1(T1):
    text=Sort.text
    def build(s):
        P=ring(s.rng,((-28,28),)*4,(.12,.26),.07); C=s.rng.permutation([".8 .2 .2 1",".2 .6 .3 1",".25 .35 .8 1",".9 .7 .2 1"]); o=[]
        for i in range(4): xml=cube(f"q{i}",C[i]) if i<2 else stick(f"q{i}",C[i],.011,.035); o.append(dict(xml=xml,prefix=f"o{i}/",pos=(*P[i],.001),quat=rz(s.rng.uniform(0,np.pi))))
        return o+[dict(xml=basket("s"+n,".55 .42 .28 1",.055,.055,.04),prefix=n+"/",pos=(*pol(.22,a),.0005),quat=rz(np.radians(a))) for n,a in(("k1",62),("k2",-62))]
    def check(s):
        w_=[]
        for i in range(4): p=s.pos(f"o{i}"); q=[k for k in("k1","k2") if np.all(np.abs((p-s.pos(k))@s.d.xmat[s.b(k)].reshape(3,3))[:2]<.055) and p[2]<.05]; w_.append(q[0] if q else None)
        n=max(sum(x==a for x in w_[:2])+sum(x==b for x in w_[2:]) for a,b in(("k1","k2"),("k2","k1"))); return bool(n==4 and not s.touched(("o0","o1","o2","o3"))),dict(sorted=n,of=4,where=w_)
class Drawer1(T1):
    text="Put the red marker into the drawer, then close the drawer."
    def build(s): a=s.rng.uniform(48,70)*s.rng.choice([-1,1]); return [dict(xml=drawer_xml(),prefix="unit/",pos=(s.rng.uniform(.285,.30),s.rng.uniform(-.02,.02),0)),dict(xml=stick("marker",".85 .15 .15 1",.009,.034),prefix="tool/",pos=(*pol(s.rng.uniform(.17,.22),a),.001),quat=rz(s.rng.uniform(0,np.pi)))]
    def check(s):
        b=s.m.body("unit/slide").id; q=float(s.d.joint("unit/slide").qpos[0]); l=s.pos("tool")-s.d.xpos[b]; i=bool(-.002<l[0]<.15 and abs(l[1])<.078 and l[2]<.05); return i and q<.012,dict(inside=i,drawer_mm=round(q*1e3),stage=int(q>.05 or i)+int(i)+int(i and q<.012),of=3)
TASKS1=dict(tower=Tower1,bowls=Bowls1,sort=Sort1,drawer=Drawer1)
