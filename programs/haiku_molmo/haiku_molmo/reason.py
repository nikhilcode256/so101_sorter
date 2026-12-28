"""Molmo's part of the work, as two commands for Haiku.
find = perception: words -> pixel -> 3D reading.
how  = reasoning: a handling question -> which part, hold or move, and the 3D direction of the move (Molmo gives the picture direction, depth turns it into 3D)."""
import os,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from . import lift
from .core.perception import MolmoClient
URL=os.environ.get("MOLMO_URL","http://127.0.0.1:8775")
class Bad(Exception): """told to Haiku as an error; nothing moved"""
def font(size):
    for f in("/System/Library/Fonts/Helvetica.ttc","DejaVuSans.ttf","arial.ttf"):
        try: return ImageFont.truetype(f,size)
        except OSError: pass
    return ImageFont.load_default(size)
def direction_text(d):
    e=np.degrees(np.arcsin(np.clip(d[2],-1,1)))
    if abs(e)>75: return "straight up" if e>0 else "straight down"
    t="heading %.0f deg"%np.degrees(np.arctan2(d[1],d[0])); return t+(", level" if abs(e)<10 else ", %.0f deg %s level"%(abs(e),"above" if e>0 else "below"))
class MolmoCommands:
    """mode: none | find | full (find and how)"""
    def molmo_start(s): s.molmo_log=[]; s.mc=MolmoClient(URL)
    def _ask(s,c,a):
        """words and optional crop -> (words, view, picture for Molmo, its pixel -> full-picture pixel)"""
        box=None; num=lambda x:x.lstrip("-").replace(".","",1).isdigit()
        if len(a)>=5 and all(num(x) for x in a[-4:]): box=[int(float(x)) for x in a[-4:]]; a=a[:-4]
        d=" ".join(a).strip().rstrip("?.")
        if not d: raise Bad(f"say what to {'find' if c=='find' else 'do, for example: how open the drawer'}")
        V=s.st.view("top_cam"); im=V.rgb; x0=y0=0; k=1; H,W=im.shape[:2]
        if box:
            x0,y0,x1,y1=max(0,box[0]),max(0,box[1]),min(W,box[2]),min(H,box[3])
            if x1-x0<20 or y1-y0<20: raise Bad("crop too small")
            k=min(W/(x1-x0),H/(y1-y0)); im=np.asarray(Image.fromarray(im[y0:y1,x0:x1]).resize((int((x1-x0)*k),int((y1-y0)*k)),3))
        return d,box,V,im,lambda p:(float(np.clip(x0+p[0]/k,0,W-1)),float(np.clip(y0+p[1]/k,0,H-1)))
    def _call(s,f,*a):
        try: return f(*a)
        except OSError as e: raise Bad("the pointing model does not answer. Use look and point instead.") from e
    def _mark(s,V,pts):
        I=Image.fromarray(V.rgb); D=ImageDraw.Draw(I)
        for i,(u,v) in enumerate(pts): D.line([u-14,v,u+14,v],fill="magenta",width=3); D.line([u,v-14,u,v+14],fill="magenta",width=3); D.text((u+12,v-24),str(i+1),fill="magenta",font=font(15))
        s.n+=1; f=f"view{s.n:03d}.png"; I.save(s.out/f); return f
    def find(s,a):
        if s.mode=="none": raise Bad("unknown command find")
        d,box,V,im,full=s._ask("find",a); t=time.time(); pts,_=s._call(s.mc.point,im,f"Point to {d}."); pts=[full(p) for p in pts]; s.molmo_log.append(dict(kind="find",q=d,box=box,pts=pts,s=round(time.time()-t,1)))
        if not pts: return f'the pointing model found no "{d}" in the picture. Describe it by colour and shape, or look yourself.'
        f=s._mark(V,pts[:8]); return f'"{d}": {len(pts)} point(s), marked with a cross in {f}\n'+"\n".join(s.point("top",round(u),round(v)) for u,v in pts[:8])
    def how(s,a):
        if s.mode!="full": raise Bad("unknown command how")
        d,box,V,im,full=s._ask("how",a); q=f"How do I {d[0].lower()+d[1:]}?"; t=time.time(); r=s._call(s.mc.how,im,q)
        S=[dict(m,uv=full(m["uv"])) for m in lift.steps(r)]; cam=lift.Cam(V.fy,V.pos,V.R,V.depth); out=[]
        for i,m in enumerate(S[:6]):
            g=lift.geometry(cam,m["uv"]); w=None
            if m["kind"]=="move" and g["ok"]: w,rule=lift.direction(cam,g,m["vals"],m["step"])
            out.append(f'{i+1}. {m["label"]}: '+("hold here" if m["kind"]=="hold" else "move it "+direction_text(w) if w is not None else "move it, direction unclear")+". "+s.point("top",*map(round,m["uv"]))); m["dir"]=None if w is None else [round(float(x),3) for x in w]
        s.molmo_log.append(dict(kind="how",q=q,box=box,text=r["text"],marks=S,s=round(time.time()-t,1)))
        return "the model says:\n"+r["text"].replace("]do","]").strip()+("\n\nIts points, marked with numbered crosses in "+s._mark(V,[m["uv"] for m in S[:6]])+", with depth:\n"+"\n".join(out) if S else "\n(it marked no point)")
