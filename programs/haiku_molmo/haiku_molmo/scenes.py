"""Four full tasks on the two-arm YAM station, matching published frontier-model tasks. Truth (check) is for scoring only."""
import atexit,shutil,tempfile; from pathlib import Path
HERE=Path(__file__).resolve().parent; MODELS=HERE/"models"
import numpy as np, mujoco; from .core.station import Station
X=Path(tempfile.mkdtemp(prefix="haiku_molmo_")); atexit.register(shutil.rmtree,X,True)   # generated objects
FR='friction="0.8 0.005 0.0001" condim="4" solref="0.004 1" solimp="0.95 0.99 0.001"'
def w(name,body): p=X/f"{name}.xml"; p.write_text(f'<mujoco model="{name}"><worldbody><body name="{name}"><freejoint/>{body}</body></worldbody></mujoco>'); return p
def bowl(name,rgba,r0=.032,r1=.055,h=.042,n=24,t=.0016):
    FR='friction="0.65 0.005 0.0001" condim="4" solref="0.004 1" solimp="0.95 0.99 0.001"'   # smooth plastic
    s=f'<geom type="cylinder" size="{r0} .0015" pos="0 0 .0015" rgba="{rgba}" mass=".02" {FR}/>'; a=np.arctan2(r1-r0,h); L=np.hypot(r1-r0,h)/2
    for i in range(n):
        f=2*np.pi*i/n; r=(r0+r1)/2; q=np.zeros(4); qz=np.array([np.cos(f/2),0,0,np.sin(f/2)]); qy=np.array([np.cos(a/2),0,np.sin(a/2),0]); mujoco.mju_mulQuat(q,qz,qy)
        s+=f'<geom type="box" size="{t} {np.pi*r1/n*1.03:.5f} {L:.5f}" pos="{r*np.cos(f):.5f} {r*np.sin(f):.5f} {h/2+.0015:.5f}" quat="{" ".join(f"{x:.6f}" for x in q)}" rgba="{rgba}" mass=".0025" {FR}/>'
    return w(name,s)
def basket(name,rgba,a=.075,b=.075,h=.05,t=.003):
    s=f'<geom type="box" size="{a} {b} {t}" pos="0 0 {t}" rgba="{rgba}" mass=".4" {FR}/>'
    for x,y,p,q in((t,b,a,0),(t,b,-a,0),(a,t,0,b),(a,t,0,-b)): s+=f'<geom type="box" size="{x} {y} {h/2}" pos="{p} {q} {h/2}" rgba="{rgba}" mass=".1" {FR}/>'
    return w(name,s)
def cube(name,rgba,s=.018): return w(name,f'<geom type="box" size="{s} {s} {s}" pos="0 0 {s}" rgba="{rgba}" mass=".04" {FR}/>')
def stick(name,rgba,r=.011,l=.05): return w(name,f'<geom type="capsule" size="{r} {l}" pos="0 0 {r}" quat=".70710678 0 .70710678 0" rgba="{rgba}" mass=".03" friction=".8 .02 .002" condim="6" solref=".004 1"/>')
def bottle(name,rgba,r=.024,h=.12):   # origin at the base centre, z = bottle axis
    return w(name,f'<geom type="cylinder" size="{r} {h/2}" pos="0 0 {h/2}" rgba="{rgba}" mass=".09" friction=".8 .02 .003" condim="6" solref=".004 1"/><geom type="cylinder" size=".012 .014" pos="0 0 {h+.014}" rgba=".95 .95 .95 1" mass=".006" friction=".8 .02 .002" condim="6"/>')
rz=lambda a:(np.cos(a/2),0,0,np.sin(a/2))
def spread(rng,boxes,dmin):
    while True:
        P=[np.array([rng.uniform(*b[0]),rng.uniform(*b[1])]) for b in boxes]
        if all(np.linalg.norm(P[i]-P[j])>dmin for i in range(len(P)) for j in range(i)): return P
class Task:
    def __init__(s,seed): s.rng=np.random.default_rng(100+seed); s.objs=s.build(); s.st=Station(objects=s.objs); s.st.reset(); s.st.hold(1.); s.m,s.d=s.st.m,s.st.d
    def b(s,p): return [i for i in range(s.m.nbody) if s.m.body(i).name.startswith(p+"/")][0]
    def pos(s,p): return s.d.xpos[s.b(p)].copy()
    def up(s,p): return float(np.degrees(np.arccos(np.clip(s.d.xmat[s.b(p)].reshape(3,3)[2,2],-1,1))))
    def touched(s,ps):
        n=lambda g:s.m.body(s.m.geom_bodyid[g]).name.split("/")[0]
        return any((c.geom1 in s.st.robot_geoms and n(c.geom2) in ps) or (c.geom2 in s.st.robot_geoms and n(c.geom1) in ps) for c in s.d.contact[:s.d.ncon])
class Bowls(Task):
    text="Stack the three bowls on the table into one nested stack."
    def build(s):
        P=spread(s.rng,[((.22,.33),(.09,.20)),((.22,.33),(-.20,-.09)),((.22,.32),(-.08,.08))],.125)
        return [dict(xml=bowl(n,c),prefix=n+"/",pos=(*p,.001)) for n,c,p in zip(("b1","b2","b3"),(".85 .25 .2 1",".2 .45 .85 1",".95 .8 .25 1"),P)]
    def check(s):
        N=("b1","b2","b3"); B=sorted([s.pos(b) for b in N],key=lambda p:p[2]); t=max(s.up(b) for b in N); J=lambda p,q:np.linalg.norm(p[:2]-q[:2])<.02 and .003<p[2]-q[2]<.045; j=[J(B[i+1],B[i]) for i in(0,1)]
        k=sum(any(J(s.pos(a),s.pos(b)) and max(s.up(a),s.up(b))<18 for b in N if b!=a) for a in N)   # bowls sitting in another one; count only, the verdict uses j
        return bool(all(j) and t<18 and not s.touched(N)),dict(nested=int(k),of=2,tilt=round(t,1))
class Sort(Task):
    text="Classify the two types of objects on the table and place them into the two baskets, one type per basket."
    def build(s):
        P=spread(s.rng,[((.18,.30),(.02,.22)),((.18,.30),(-.22,-.02)),((.18,.30),(.02,.22)),((.18,.30),(-.22,-.02))],.075); C=s.rng.permutation([".8 .2 .2 1",".2 .6 .3 1",".25 .35 .8 1",".9 .7 .2 1"])
        o=[dict(xml=(cube if i<2 else stick)(f"o{i}",C[i]),prefix=f"o{i}/",pos=(*P[i],.001),quat=rz(s.rng.uniform(0,np.pi))) for i in range(4)]
        return o+[dict(xml=basket(n,".55 .42 .28 1"),prefix=n+"/",pos=(.42,y,.0005)) for n,y in(("k1",.13),("k2",-.13))]
    def check(s):
        w_=[]
        for i in range(4):
            p=s.pos(f"o{i}"); q=[k for k in("k1","k2") if np.all(np.abs((p-s.pos(k))@s.d.xmat[s.b(k)].reshape(3,3))[:2]<.075) and p[2]<.06]; w_.append(q[0] if q else None)
        n=max(sum(x==a for x in w_[:2])+sum(x==b for x in w_[2:]) for a,b in(("k1","k2"),("k2","k1"))); return bool(n==4 and not s.touched(("o0","o1","o2","o3"))),dict(sorted=n,of=4,where=w_)
class Drawer(Task):
    text="Put the screwdriver into the top drawer of the tool chest, then close the drawer."
    def build(s):
        A=MODELS; y=s.rng.uniform(.03,.12)*s.rng.choice([-1,1]); a=s.rng.uniform(0,2*np.pi)
        return [dict(xml=A/"drawer_cabinet_toolchest_01/drawer_cabinet_toolchest_01.xml",prefix="chest/",pos=(.60,s.rng.uniform(-.02,.02),0),quat=(0,0,0,1)),dict(xml=A/"screwdriver_01/screwdriver_01.xml",prefix="tool/",pos=(s.rng.uniform(.17,.21),y,.02),quat=rz(a))]
    def check(s):
        D=s.m.body("chest/drawer_1").id; q=float(s.d.joint("chest/drawer_1_slide").qpos[0]); p=s.d.xipos[s.b("tool")]; c=s.m.body("chest/drawer_cabinet_toolchest_01").id; l=(p-s.d.xpos[c])@s.d.xmat[c].reshape(3,3)-[q,0,0]
        i=bool(-.13<l[0]<.145 and abs(l[1])<.285 and .175<l[2]<.24); return i and q<.012,dict(inside=i,drawer_mm=round(q*1e3),stage=int(q>.05 or i)+int(i)+int(i and q<.012),of=3)
class Tower(Task):
    text="Build one tower from the three blocks: green at the bottom, red in the middle, blue on top."
    def build(s):
        P=spread(s.rng,[((.20,.34),(.05,.20)),((.20,.34),(-.20,-.05)),((.20,.32),(-.12,.12))],.085); P=[P[i] for i in s.rng.permutation(3)]
        return [dict(xml=cube(n,c),prefix=n+"/",pos=(*p,.001),quat=rz(s.rng.uniform(0,np.pi/2))) for n,c,p in zip(("g","r","b"),(".2 .6 .3 1",".8 .2 .2 1",".2 .35 .85 1"),P)]
    def check(s):
        a,b,c=[s.d.xipos[s.b(n)].copy() for n in("g","r","b")]; on=lambda lo,hi:np.linalg.norm(hi[:2]-lo[:2])<.018 and .030<hi[2]-lo[2]<.042; j=[a[2]<.024 and on(a,b),on(b,c)]   # block centres: a block may stand on any face
        n=int(j[0])+int(j[0] and j[1]); return bool(n==2 and not s.touched(("g","r","b"))),dict(stacked=n,of=2)
TASKS=dict(bowls=Bowls,sort=Sort,drawer=Drawer,tower=Tower)
