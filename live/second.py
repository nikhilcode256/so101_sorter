"""A second opinion on what the belief holds to be true: SAM 3 (live/slow.py) looks at one phone picture about once a second and says which cubes and bowls it sees. It never says where to go and overwrites nothing: it makes
the belief surer of a thing where SAM sees one of its kind, and less sure where SAM sees none although nothing hides the place.

  second = Second(slow, eyes); second.step(belief, joints_at, now)          once per decision, takes no time worth mentioning
What SAM says is about the moment of its picture. For things that were gripped, let go or perhaps touched since then it says nothing. SAM tells cubes from bowls but not which is which: that name comes from the quick eye.
In the simulator, where the clock stands still while the computer works, the answer is waited for and handed over as late as it would come on the robot."""
import time

import cv2
import numpy as np

from live.belief import LOST, PHONE, SHIFT, TURN, Z
from live.eyes import shows

EVERY, LATE = 1., .5                                                        # s between two questions; s from question to answer, for the simulator only
CLEAR = .6                                                                  # SAM's score below which its outline counts as "something is there", for nothing and against nothing
BARE = .3                                                                   # share of an outline that must lie beside the arm, or it may be a part of the arm
TOUCHED = .15                                                               # chance that a thing was moved since the picture above which SAM's answer about it is out of date
COVERED, MISSED = .15, .5                                                   # share of a bin that may be hidden or outside the picture, when "there is no cube in it" shall count; share of it that SAM's outline of the bin must cover
SIZE = .15                                                                  # how far (share) the sizes of the cubes may be from what the belief has measured
KNOWN = .05                                                                 # ... once two or more of them were measured together, twice
MOST = 2.                                                                   # what one opinion may say (log odds)


class Second:
    def __init__(self, slow, eyes, sim=False): self.slow, self.eyes, self.sim, self.asked, self.open, self.held, self.n, self.log = slow, eyes, sim, -9., None, None, 0, []

    def step(self, b, at, now):
        if b.heard is None and not self.slow.dead: b.heard = np.zeros(6, bool)
        if self.slow.dead: b.heard = None          # it goes on without
        for a in self.slow.answers(): self.held = a
        if self.open is not None and self.sim and now >= self.open["asked"] + LATE:
            t0 = time.time()
            while self.held is None and not self.slow.dead and time.time() - t0 < 30: time.sleep(.002); self.held = next(iter(self.slow.answers()), None)
        if self.held is not None and self.open is not None and (not self.sim or now >= self.open["asked"] + LATE):
            q, a, self.open, self.held = self.open, self.held, None, None; self.raw = dict(t=q["t"], things=a["things"], seg=q["seg"], ms=a["ms"]); s, judged = opinion(b, a["things"], q); b.second(s, judged); solid = measured(b, a.get("solid"), q, now); self.n += 1; self.log.append(dict(solid=solid, solid_ms=round(a.get("solid_ms", 0)), fault=a.get("fault"), t=round(q["t"], 2), late=round(now - q["t"], 2), says=np.round(s, 2).tolist(), found={w: sum(x["word"] == w for x in a["things"]) for w in ("cube", "bowl")}))
        last = self.eyes.last.get("phone")
        if self.open is None and last is not None and now - self.asked >= EVERY and self.eyes.sight is not None:
            f, D, _ = last
            near = self.eyes.drawn(at(f.t), D)[1]
            if self.slow.ask("phone", f.t, f.rgb(), room=room(b, D, self.eyes.eye_phone, near)): self.asked = now; self.open = dict(t=f.t, asked=now, D=D, seg=self.eyes.eye_phone, near=near, cling=b.cling, risk=b.risk + b.near, let=b.let.copy(), old=(now - f.t) / .2, est=b.est.copy())


small = lambda m: cv2.resize(m.astype(np.uint8), (160, 120), interpolation=cv2.INTER_AREA if m.sum() < 400 else cv2.INTER_NEAREST) > 0  # noqa: E731


def room(b, D, seg, near):
    """what live/solid.py has to know to measure the cubes from SAM's outlines"""
    turn = b.y[TURN]; R = np.asarray(D["R"], float); R = R + np.cross(np.broadcast_to(turn, (3, 3)), R.T).T
    return dict(cam=dict(R=R, t=np.asarray(D["t"], float) + b.y[SHIFT], f=float(D["f"]), c=np.array([320., 240.])), seg=np.asarray(seg, np.uint8), arm=np.isfinite(near), tz=float(b.y[Z]), half=np.full(3, np.exp(np.log(b.half[:3]).mean()) if b.set_size is None else b.set_size[0]), half_sd=SIZE if b.set_size is None or b.set_size[1] < 2 else KNOWN,          # one size for all to begin with: what the belief thinks of a single cube's size comes from where it thinks that cube is, and would only confirm it
                clear=CLEAR - .2, bowls=[(*b.est[3 + j, :2], float(b.est[3 + j, 2]), float(b.br[j]), float(b.bh[j]), float(np.sqrt(b.var[3 + j]))) for j in range(3) if b.var[3 + j] < LOST**2])


def measured(b, cubes, q, now):
    """SAM's outlines measured in 3-D -> the belief, for cubes that nobody touched since the picture"""
    out = {}; S = [c["half"] for c in cubes or () if c is not None]
    if len(S) > 1 and max(S) < 1.15 * min(S): s = np.exp(np.log(S).mean()); m, n = b.set_size or (s, 0); b.set_size = (m + (s - m) / min(n + 1, 10), n + 1)          # seen together they tell how big the cubes of this set are; that helps later, when only one is seen
    for i, c in enumerate(cubes or ()):
        if c is None or i in (b.cling, q["cling"]) or (b.risk + b.near - q["risk"])[i] > TOUCHED or q["let"][i] < q["old"] + 1.5 or b.let[i] < q["old"] + 1.5: continue
        b.measured(i, c["p"], c["half"], c["up"], c["every"]); out[int(i)] = [*np.round(1e3 * np.asarray(c["p"])).astype(int).tolist(), round(1e3 * c["half"], 1), round(c["tilt"]), round(c["err"], 1), round(1e3 * c["up"])]
    return out


def codes(things, q):
    """SAM's outlines -> what is seen where (120 x 160), as Belief.sight wants it: 0 nothing, 1..3 cubes, 4..6 bins, 7 the arm, 8 something. Cubes whose name the quick eye does not know: 10"""
    seg, arm = q["seg"], np.isfinite(q["near"]); out = np.where(arm, 7, np.where(seg == 8, 8, 0))
    for word, names in (("bowl", (4, 5, 6)), ("cube", (1, 2, 3))):                 # cubes last: they lie in the bowls
        for x in sorted((x for x in things if x["word"] == word), key=lambda x: x["score"]):
            m = small(x["mask"])
            if not m.any(): continue
            free = (m & ~arm).sum() / m.sum()
            if x["score"] < CLEAR or free < BARE: out[m & (out == 0)] = 8; continue
            n = [(seg[m] == k).sum() for k in names]; k = int(np.argmax(n)); out[m] = names[k] if n[k] > .3 * m.sum() else 10 if word == "cube" else 8
    return out


def in_bin(b, things, q, i, j):
    """is there a cube in bin j, and can it be cube i? Asked are SAM's outlines alone: a cube's within the bin's. No sight line over the rim is worked out, a cube stands out of its bin and is seen where the floor is not.
    None: the arm is in the way just now, ask again"""
    D = q["D"]; w = np.arange(24) * np.pi / 12; P = np.concatenate([b.est[3 + j] + np.c_[b.br[j] * np.cos(w) * k, b.br[j] * np.sin(w) * k, np.full(24, h)] for k, h in ((1., b.bh[j]), (.6, 0.))]); v = (P - np.asarray(D["t"], float)) @ np.asarray(D["R"], float)
    if (v[:, 2] < .05).any(): return 0.
    uv = np.c_[320 + D["f"] * v[:, 0] / v[:, 2], 240 + D["f"] * v[:, 1] / v[:, 2]] / 4; A = np.zeros((280, 320), np.uint8); cv2.fillConvexPoly(A, cv2.convexHull(np.clip(uv + 80, -500, 800).round().astype(np.int32)), 1); full = A.sum(); A = A[80:200, 80:240] > 0; arm = np.isfinite(q["near"])
    if not full or not A.any(): return 0.
    cubes = [(x["score"], small(x["mask"])) for x in things if x["word"] == "cube"]; inside = [(s, m) for s, m in cubes if m.any() and (m & A).sum() > .6 * m.sum() and (m & ~arm).sum() > BARE * m.sum()]; sure = [m for s, m in inside if s >= CLEAR]
    for m in sure:
        n = [(q["seg"][m] == k).sum() for k in (1, 2, 3)]; k = int(np.argmax(n))
        if n[k] <= .3 * m.sum() or k == i: return MOST - .2
    bowl = np.zeros_like(A)
    for x in things:
        if x["word"] == "bowl" and x["score"] >= CLEAR: bowl |= small(x["mask"])
    if (A & arm).sum() > COVERED * full: return None
    if len(inside) > len(sure) or full - A.sum() > COVERED * full or (bowl & A).sum() < MISSED * full: return 0.
    return -MOST + .2


def opinion(b, things, q):
    """how much SAM's answer speaks for (+) or against (-) each thing being where it is believed to be, log odds (6); 0: hidden, moved meanwhile, or its place is not known anyway. And which things were judged at all"""
    M = codes(things, q); eye = np.asarray(q["D"]["t"], float); s = np.zeros(6); judged = []; since = b.risk + b.near - q["risk"]
    for i in range(6):
        if i in (b.cling, q["cling"]) or since[i] > TOUCHED or q["let"][i] < q["old"] + 1.5 or b.let[i] < (q["old"] + 1.5) or np.hypot(*(b.est[i] - q["est"][i])[:2]) > .015 or b.var[i] > LOST**2: continue
        j = int(np.hypot(*(b.est[3:, :2] - b.est[i, :2]).T).argmin())
        if i < 3 and np.hypot(*(b.est[3 + j, :2] - b.est[i, :2])) < b.br[j] - .2 * b.half[i]:
            r = in_bin(b, things, q, i, j)
            if r is not None: judged.append(i); s[i] = r
            continue
        judged.append(i); s[i] = float(b.sight(PHONE, np.array([i]), b.est[[i]], shows(np.where(M == 10, i + 1 if i < 3 else 8, M), q["D"], PHONE), eye)[0])
    return np.clip(s, -MOST, MOST), judged


def unseen(b): return [i for i in range(3) if abs(b.trust[i, 3]) < .3]        # cubes about which it could not say anything: hidden, or their bin is at the edge of the picture
