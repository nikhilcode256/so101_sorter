"""What the program sees and wants, written down for the page (live/show.py) beside a run: arms/<name>/runs/<time>/show.jsonl, one line each time something is new.

  notes = Notes(out); loop.beside -> notes.take(sorter)      once per decision
The loop only hands over copies (a tenth of a millisecond); everything else happens in a thread of its own. If that thread is behind, notes are dropped, and if anything here fails the arm goes on without a page.

  k "now"   what the belief holds for true (places, doubts, where that is in both pictures) and what is being done and comes next
  k "eye"   what the quick eye takes the parts of one picture for. cam: phone or wrist
  k "sam"   what SAM outlined in one picture of the phone, and how long that took
  k "state" ready, moving, over"""
import json
import os
import queue
import threading
import time

import cv2
import numpy as np

from live.belief import LOST

COL = ("red", "green", "blue")
PART = ("the base", "the shoulder", "the elbow", "the wrist tilt", "the wrist turn", "the fingers")          # in the order of the motions
THINGS = [f"{c} {w}" for w in ("cube", "bowl") for c in COL]


def outlines(mask, k):
    """a mask -> its outlines as [[x, y, x, y ..]] in a picture of 640 x 480. k: pixels of that picture per cell"""
    m = mask.astype(np.uint8) * 255
    if k > 1: m = cv2.GaussianBlur(cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR), (0, 0), 1.2); k /= 2
    P = [cv2.approxPolyDP(c, 1., True)[:, 0] for c in cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if cv2.contourArea(c) * k * k > 60]
    return [np.round((p + .5) * k).astype(int).ravel().tolist() for p in P if len(p) > 2]


def eye_note(cam, t, pic, seg, seen, plain=False):
    return dict(k="eye", cam=cam, t=round(t, 3), pic=pic, plain=plain, shapes=[[i, o] for i in range(6) if (o := outlines(np.asarray(seg) == i + 1, 4))], points=[[int(o["i"]), *np.round(o["uv"], 1).tolist(), round(float(o.get("here", o["p"])), 2)] for o in seen])


def sam_note(t, pic, things, seg, ms, clear=.6, plain=False):
    """SAM tells cubes from bowls; the colour is the one the quick eye (seg) sees inside its outline"""
    out = []
    for x in sorted(things, key=lambda x: -x["score"]):
        m = np.asarray(x["mask"]); s = cv2.resize(m.astype(np.uint8), (160, 120), interpolation=cv2.INTER_AREA if m.sum() < 400 else cv2.INTER_NEAREST) > 0; first = 1 if x["word"] == "cube" else 4; n = [(np.asarray(seg)[s] == first + c).sum() for c in range(3)]; c = int(np.argmax(n))
        if x["score"] >= clear and (o := outlines(m, 1)): out.append(dict(word=x["word"], i=first - 1 + c if s.any() and n[c] > .3 * s.sum() else None, score=round(float(x["score"]), 2), shape=o))
    return dict(k="sam", t=round(t, 3), pic=pic, plain=plain, ms=round(ms), things=out)


def at_in(P, r, C):
    """points and radii on the table -> [x, y, radius] in the picture of camera C (R, t, f), or None"""
    v = (P - np.asarray(C["t"], float)) @ np.asarray(C["R"], float); z = np.maximum(v[:, 2], .02); f = float(C["f"]); uv = 240 * np.array([4 / 3, 1]) + f * v[:, :2] / z[:, None]
    return [[round(float(u), 1), round(float(w), 1), round(float(f * a / b), 1)] if d > .03 and -60 < u < 700 and -60 < w < 540 else None for (u, w), a, b, d in zip(uv, r, z, v[:, 2])]


def task(rec, held, inside, mem):
    """in words: what is being done, what comes next and after that. The order after that is by what the program expects of each cube, as last
    worked out (mem: a dict that is kept from one call to the next); it decides anew five times a second"""
    left = [i for i in range(3) if not inside[i]]; T = rec.get("T"); way = rec.get("carry") or {}; why = way.get("why") or ""; mem.update(zip(rec["left"], rec["worth"])) if rec.get("worth") and len(rec["left"]) == len(rec["worth"]) else None
    line = lambda other: sorted((i for i in left if i != other), key=lambda i: -mem.get(i, 0.))  # noqa: E731
    to = (rec.get("order") or {}).get("to"); into = lambda i: f"into the {COL[i if to is None else to]} bowl" if to is None or to < 3 else "aside, onto the table"  # noqa: E731
    bring = lambda i: dict(what="bring", i=i, text=f"Put it {into(i)}")  # noqa: E731
    take = lambda i: dict(what="take", i=i, text=f"Pick up the {COL[i]} cube")  # noqa: E731
    final = dict(what="check", i=None, text="Check that all three are in")
    if held >= 0:
        now = dict(what="bring", i=held, text=f"{'Letting go of' if why == 'lets go' else 'Carrying'} the {COL[held]} cube", more=into(held)); L = line(held); then = [take(i) for i in L]
    elif T is not None:
        now = dict(what="take", i=T, text=f"{'Closing on' if why.startswith('closes') else 'Going for'} the {COL[T]} cube", more={"moves": "along the grip it worked out", "another way": "found a better grip", "blocked": "its way is blocked, looks for another"}.get(why, "")); then = [bring(T), *(take(i) for i in line(T))]
    elif rec.get("measures"):
        i = rec["measures"][0]; now = dict(what="look", i=i, text=f"Waiting for SAM to measure the {COL[i]} cube", more="before it grips"); then = [take(i), *(take(j) for j in line(i))]
    elif rec.get("denied"): i = rec["denied"][0]; now = dict(what="look", i=i, text=f"Not sure about the {COL[i]} cube", more="looks for it again"); then = [take(i)]
    elif rec.get("lost"): now = dict(what="look", i=None, text="Looking for the " + " and the ".join(THINGS[i] for i in rec["lost"]), more="not found yet"); then = [take(i) for i in line(None)]
    elif not left: return dict(now=dict(what="check", i=None, text="Checking that all three are in", more=""), then=[])
    else: now = dict(what="look", i=None, text="Deciding", more=""); then = [take(i) for i in line(None)]
    return dict(now=now, then=[*then, final])


def ahead(rec, cam):
    """what the world model was asked and what it said. opts: the futures that came into the last round, the plan as it was first; score: expected gain over that plan less the
    model's own doubt, so that one above 0 replaces it; way: where its cube would be now + 0.2 s and + 1 s, in the phone's picture. mm: where it expects all six things after the motion that is carried out now"""
    if not rec.get("candidates") or rec["candidates"] < 2: return None
    O = rec.get("others") or []; won = max(range(1, len(O)), key=lambda i: O[i]["score"]) if rec.get("chosen") and len(O) > 1 else 0; way = rec.get("carry"); W = rec.get("ways")
    word = {0: "The calculated way" if way else "The trained hand's way", 1: "Go on as a moment ago", 4: "Lift first", 5: "Lift and open the hand", 6: "Let go now", 7: "Stand still", 8: "The trained hand, slower", **({9: "The trained hand's way"} if way else {})}
    name = lambda o: f"The {COL[o['T']]} cube first" if o["k"] in (2, 3) else word.get(o["k"], f"Variation {o['k']}, mainly {PART[int(np.argmax(np.abs(np.subtract(o['a'], O[0]['a']))))]}")  # noqa: E731
    pix = lambda P: None if cam is None else [p and p[:2] for p in at_in(np.asarray(P, float), np.zeros(len(P)), cam)]  # noqa: E731
    P = np.asarray(rec["then"], float).reshape(6, 3) if rec.get("then") else None
    return dict(futures=rec["candidates"], changed=bool(rec.get("chosen")), ms=rec.get("ms"), then=None if P is None else pix(P), mm=np.round(1e3 * np.asarray(rec["next"], float).reshape(6, 3), 1).tolist() if rec.get("next") else None, T=rec.get("T"), won=won,
                opts=[dict(text=name(o), T=o["T"], score=o["score"], better=o["better"], way=pix(W[i]) if W else None) for i, o in enumerate(O)])


def now_note(t, s, S, rec, phone, wrist, inside, sure, says, pics, mem, n=None):
    """n: the decision's number in steps.jsonl; S: Belief.state(); phone, wrist: the cameras as they stand now; says: SAM's word on each thing, log odds, None without SAM"""
    S = np.asarray(S, float); P = S[12:30].reshape(6, 3); sd = S[30:36]; r = np.r_[S[48:51], S[51:54]]; top = P.copy(); top[3:, 2] += S[54:57]; held = int(np.argmax(S[61:64])) if S[61:64].max() > .5 else -1; known = sd < LOST; a, b = (at_in(top, r, C) if C is not None else [None] * 6 for C in (phone, wrist))
    return dict(k="now", n=n, cam=None if phone is None else dict(R=np.round(phone["R"], 6).tolist(), t=np.round(phone["t"], 5).tolist(), f=round(float(phone["f"]), 2)), t=round(t, 3), s=round(s, 2), pics=pics, held=held, task=task(rec, held, inside, mem), wm=ahead(rec, phone), refused=0,
                things=[dict(known=bool(known[i]), mm=np.round(1e3 * P[i]).astype(int).tolist(), sd=round(1e3 * sd[i], 1), wide=round(2e3 * r[i]), a=a[i] if known[i] else None, b=b[i] if known[i] else None, sam=None if says is None else round(float(says[i]), 2), **(dict(inside=bool(inside[i]), sure=round(float(sure[i]), 2)) if i < 3 else {})) for i in range(6)])


class Notes:
    def __init__(self, out, sim=False):
        self.out, self.sim, self.file, self.todo, self.over, self.was, self.stop, self.t0, self.mem = out, sim, open(out / "show.jsonl", "a", buffering=1), queue.Queue(12), False, {}, None, None, {}
        if sim: (out / "pictures").mkdir(exist_ok=True)
        self.thread = threading.Thread(target=self.run, daemon=True); self.thread.start(); self.say("ready")

    def put(self, *job):
        try: self.todo.put_nowait(job)
        except queue.Full: pass

    def say(self, what, **more): self.put("line", dict(k="state", t=round(time.time(), 3), what=what, **more))

    def listen(self, stop, more=None):
        """SPACE on the page stops the arm as SPACE in the Terminal does: the page leaves a file named stop. more: a second place for it. One that lies there already counts"""
        f = self.out / "stop"; f.unlink(missing_ok=True); self.stop = stop

        def wait():
            while not self.over:
                for q in (f, more):
                    if q is not None and q.exists():
                        q.unlink(missing_ok=True); told = stop.is_set(); stop.set()
                        if not told: print("\n*** STOP KEY (on the page) ***", flush=True)
                time.sleep(.04)
        threading.Thread(target=wait, daemon=True).start(); self.say("moving")

    def take(self, q):
        """q: live/run.py's Sorter, right after a decision"""
        try:
            from live.view import CAM_F, CAM_R, CAM_T
            b, L, now = q.b, dict(q.eyes.last), q.s.now(); self.t0 = now if self.t0 is None else self.t0; pics = {k: v[0] for k, v in L.items()}; segs = dict(phone=getattr(q.eyes, "eye_phone", None), wrist=getattr(q.eyes, "eye_wrist", None)); sam = getattr(q.second, "raw", None); x, R, _ = q.hand(q.s.joints())
            wrist = dict(R=R @ CAM_R, t=x + R @ CAM_T, f=CAM_F); phone = L["phone"][1] if "phone" in L else None
            self.put("all", now, now - self.t0, np.array(q.S), dict(q.rec), phone, wrist, b.inside().copy(), b.sorted_by().copy(), b.trust[:, 3].copy() if q.second is not None and not q.second.slow.dead else None, pics, {k: (L[k][0], segs[k], L[k][2]) for k in L}, sam, q.n)
        except Exception as e: self.fault(e)  # noqa: BLE001

    def fault(self, e):
        if "fault" not in self.was: self.was["fault"] = 1; print(f"  (the page misses something: {e!r})", flush=True)

    def name(self, f, cam):
        n = f"{f.t:.3f}_{cam}.jpg"
        if self.sim and not (self.out / "pictures" / n).exists(): cv2.imwrite(str(self.out / "pictures" / n), f.rgb()[..., ::-1])
        return n

    def run(self):
        w = lambda d: self.file.write(json.dumps(d, default=float) + "\n")  # noqa: E731
        while True:
            try: job = self.todo.get(timeout=1.)
            except queue.Empty: os.utime(self.out / "show.jsonl"); continue          # a sign of life: the page knows that this run goes on
            if job[0] == "end": break
            try:
                if job[0] == "line": w(job[1]); continue
                _, t, s, S, rec, phone, wrist, inside, sure, says, pics, eye, sam, n = job
                for cam, (f, seg, seen) in eye.items():
                    if seg is not None and self.was.get(cam) != f.t: self.was[cam] = f.t; w(eye_note(cam, f.t, self.name(f, cam), seg, seen, self.sim))
                if sam is not None and self.was.get("sam") != sam["t"]: self.was["sam"] = sam["t"]; w(sam_note(sam["t"], f"{sam['t']:.3f}_phone.jpg", sam["things"], sam["seg"], sam["ms"], plain=self.sim))
                w(now_note(t, s, S, rec, phone, wrist, inside, sure, says, {k: self.name(f, k) for k, f in pics.items()}, self.mem, n))
            except Exception as e: self.fault(e)  # noqa: BLE001
        self.file.close()

    def close(self, **end):
        """the last word"""
        if self.over: return
        self.over = True
        try: self.todo.put(("line", dict(k="state", t=round(time.time(), 3), what="over", **end)), timeout=1); self.todo.put(("end",), timeout=1)
        except queue.Full: return
        self.thread.join(2)
