"""Molmo's step (pixel + image arrow / press in / pull out + sentence) -> 3D point + 3D direction, from RGB-D + known table.
Camera: MuJoCo axes (x right, y up, z back). No object model, no ground truth."""
import numpy as np, re
UP=np.array([0,0,1.])
class Cam:
    def __init__(s,f,pos,R,dep,table_z=0.): s.f,s.p,s.R,s.d,s.tz=f,np.array(pos),np.array(R).reshape(3,3),dep,table_z; s.H,s.W=dep.shape; v,u=np.mgrid[0:s.H,0:s.W]; s.X=s.un(u,v,dep)
    def un(s,u,v,z): u,v,z=np.broadcast_arrays(np.asarray(u,float),v,z); return s.p+np.stack([(u-s.W/2)/s.f*z,-(v-s.H/2)/s.f*z,-z],-1)@s.R.T
    def px(s,P): c=(np.atleast_2d(P)-s.p)@s.R; return np.c_[s.W/2+s.f*c[:,0]/-c[:,2],s.H/2+s.f*c[:,1]/c[:,2]]
    def raised(s,h=.003): return (s.X[...,2]>s.tz+h)&(s.d<6)
def snap(cam,uv,maxpx=70):
    """pixel on the object: if Molmo's pixel falls on the table (a finger loop, a gap), take the nearest raised pixel"""
    u,v=[int(np.clip(round(a),0,n-1)) for a,n in zip(uv,(cam.W,cam.H))]; M=cam.raised()
    if M[v,u]: return u,v,False
    a,b=max(0,v-maxpx),max(0,u-maxpx); y,x=np.nonzero(M[a:v+maxpx+1,b:u+maxpx+1])
    if not len(y): return u,v,None
    i=np.argmin((y+a-v)**2+(x+b-u)**2); return int(x[i]+b),int(y[i]+a),True
def plane(P,rng,tol,view):
    """dominant plane (RANSAC + refit), normal towards the camera"""
    best=None
    for _ in range(200):
        a,b,c=P[rng.choice(len(P),3,replace=False)]; n=np.cross(b-a,c-a); l=np.linalg.norm(n)
        if l<1e-12: continue
        k=np.abs((P-a)@(n/l))<tol
        if best is None or k.sum()>best.sum(): best=k
    Q=P[best]; w,V=np.linalg.eigh(np.cov((Q-Q.mean(0)).T)); n=V[:,0]; return (n if n@view>0 else -n),float(best.mean())
def faces(P,rng,tol,view,k=3,least=.12):
    """up to k flat faces in the patch, largest first: [(normal towards camera, share of points)]"""
    out,Q=[],P
    while len(out)<k and len(Q)>max(30,least*len(P)):
        n,_=plane(Q,rng,tol,view); on=np.zeros(len(Q),bool); d=Q@n; h=np.median(d[np.abs(d-np.median(d))<np.inf])
        c=np.histogram(d,bins=max(5,int(np.ptp(d)/(2*tol))+1)); i=np.argmax(c[0]); m=(c[1][i]+c[1][i+1])/2; on=np.abs(d-m)<2*tol
        if on.sum()<least*len(P): break
        out.append((n,float(on.sum()/len(P)))); Q=Q[~on]
    return out
def geometry(cam,uv,r=None):
    """local surface at the point: dominant plane of the nearby object, and the object's long axis"""
    rng=np.random.default_rng(0); u,v,sn=snap(cam,uv); P0=cam.X[v,u]; z=cam.d[v,u]; r=r or np.clip(.12*z,.02,.12)   # patch grows with viewing distance
    M=cam.raised(); D=np.linalg.norm(cam.X-P0,axis=-1); L=cam.X[M&(D<r)]; L=L[rng.permutation(len(L))[:3000]]
    if len(L)<30: return dict(p=P0,snapped=sn,ok=False)
    F=faces(L,rng,max(.0015,.02*r),cam.p-P0) or [plane(L,rng,max(.0015,.02*r),cam.p-P0)]; n,fr=F[0]
    ob=cam.X[M&(D<6*r)]; ob=ob[rng.permutation(len(ob))[:6000]]; w,V=np.linalg.eigh(np.cov((ob-ob.mean(0)).T)); return dict(p=P0,snapped=sn,ok=True,n=n,faces=F,view=cam.p-P0,frac=fr,axis=V[:,2],elong=float(np.sqrt(w[2]/max(w[1],1e-12))),r=float(r))
def arrow_of(cam,p,d,eps=.01):
    a,b=cam.px(np.array([p,p+eps*d])); e=b-a; return e/(np.linalg.norm(e)+1e-9),np.linalg.norm(e)*cam.d.min()*0+np.linalg.norm(e)
def direction(cam,g,vals,text):
    """3D unit direction for one mark. Returns (d, rule)"""
    f,dx,dy,dz=(vals+[0]*4)[:4]; t=text.lower(); n=g["n"]
    if re.search(r"straight up|\blift|pick .*up|raise",t) and dy<-.5: return UP,"up"
    if f==0: return None,"hold"
    if abs(dz)>.5:                               # "towards you": the face that looks at the viewer sideways, not a top it borders
        h=g["view"]*[1,1,0]; h/=np.linalg.norm(h)+1e-9; side=[(m@h,m) for m,_ in g["faces"] if abs(m[2])<.5 and m@h>.3]
        if dz<0 and side: n=max(side,key=lambda z:z[0])[1]
        d=-np.sign(dz)*n; return d,"pull out" if dz<0 else "press in"
    a=np.array([dx,dy]); a/=np.linalg.norm(a)+1e-9; C=[("up",UP),("down",-UP),("normal",n),("-normal",-n)]
    if g["elong"]>1.5: C+=[("axis",g["axis"]),("-axis",-g["axis"])]
    s=[(float(arrow_of(cam,g["p"],c)[0]@a),k,c) for k,c in C]; q,k,c=max(s,key=lambda z:z[0])
    if q>np.cos(np.radians(20)): return c,"arrow~"+k
    ray=cam.un(*(cam.px(g["p"])[0]+40*a),1.)-cam.p; h=((g["p"]-cam.p)@n)/(ray@n); d=cam.p+h*ray-g["p"]; return d/np.linalg.norm(d),"arrow on surface"
def naive(cam,g,vals):
    """no geometry: arrow in the image plane, pull out = towards the camera"""
    f,dx,dy,dz=(vals+[0]*4)[:4]; d=cam.R@np.array([dx,-dy,-dz]); return d/(np.linalg.norm(d)+1e-9)
def turn(text):
    t=text.lower(); m=re.search(r"counter-?clockwise|anti-?clockwise|clockwise",t); return None if not m else (-1 if m[0]=="clockwise" else 1)
def steps(ans):
    """marks with their step's sentence"""
    S={}; seq=[]
    for l in ans["text"].splitlines():
        m=re.match(r"\s*(\d+)\.\s(.*)",l); S.update({int(m[1]):m[2]} if m else {})
        if m: seq+=[(x,m[2]) for x in re.findall(r"\[([^\]]+)\]do",m[2])]          # Molmo's mark ids are not step numbers: pair marks by order in the text
    M=[m for m in ans["marks"] if m["tag"]=="dopoints"]; by=[s for _,s in seq] if [x for x,_ in seq]==[m["label"] for m in M] else [S.get(m["id"],"") for m in M]; ans=dict(ans,marks=[dict(m,_s=s) for m,s in zip(M,by)])
    return [dict(m,step=m["_s"],kind="hold" if not m["vals"] or m["vals"][0]==0 else "move") for m in ans["marks"] if m["tag"]=="dopoints" and m["uv"]]
