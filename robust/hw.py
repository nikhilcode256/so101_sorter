"""fast.py on the guarded SO-101 (programs/real_tower and programs/haiku_molmo_real).

  GuardRobot   every command is one small step through the guard, which checks table, phone, joint limits, load, lag and temperature
  Eyes         phone + SAM 3 beside the arm in a thread of its own, wrist camera with glance.py; pictures are matched with the joints at the time they were taken
  tour         the start: nine poses, for the phone's place, the table's height and lean and all sizes at once

Nothing here switches motors on. That is done by GuardedArm.arm_on(), which only sort_real.py --live calls.
"""
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import robust

PROG = Path(__file__).resolve().parent.parent / "programs"; KIT = PROG.parent


def attach():
    """their modules on the path. Our package stays the first; the kit's own only fills in what ours does not have"""
    if str(KIT / "robust") not in robust.__path__: robust.__path__.append(str(KIT / "robust"))
    for p in (PROG / "haiku_molmo_real", PROG / "real_tower"):
        if str(p) not in sys.path: sys.path.append(str(p))


attach()
from guarded import Rejected  # noqa: E402

from robust import glance as G, runtime as RT, setup as U  # noqa: E402
from robust import localize as LO  # noqa: E402
from robust.localize import localize, reachable  # noqa: E402
from robust.perception import perceive  # noqa: E402


class Halt(Exception): """the run is over: stop key, a lock of the guard, or a camera that is gone. The arm holds where it is"""


class GuardRobot:
    """robot of fast.py. arm: GuardedArm with its motors on. speed: fastest joint (deg/s), never above the guard's own limit"""
    HOLD = 7.          # the gripper is told to be at most this far (percent) from where it is: enough to hold a cube, less than what the guard calls blocked
    EASE = 4.          # percent: squeeze left on a cube after giving way
    AHEAD = .006       # m
    LEAD = .5          # share of the arm's own sag that is added to every command. This arm hangs about twice as far below its command as the simulated one that the world model learned from
    FINGERS = .25      # s: opening is commanded over this time, however long the arm's way is
    CREEP = 1.         # s in all behind the command in one segment: it is pushing something along, not moving freely
    BLOCKED = .3       # s behind the command: stop pushing there. The guard itself gives up after .5 s and locks the arm the second time

    def __init__(self, arm, offset_deg, speed=None, stop=None, plan_s=.1, say=print):
        self.arm, self.g, self.DT, self.say, self.stop, self.plan_s = arm, arm.g, arm.DT, say, stop, plan_s; self.off = np.r_[np.asarray(offset_deg, float)[:5], 0.]; self.speed = min(speed or arm.lim.speed_dps, arm.lim.speed_dps)
        self.hist, self.due = deque(maxlen=250), 0.; self.blocked = self.refused = 0; self.worst = 0.; self.push = 0.; self.gave = self.stuck = False; self.lead, self.free = np.zeros(5), True; self.tick()

    # ---- time and joints
    def now(self): return self.arm.src.t if self.arm.sim else time.time()

    def tick(self):
        """one step of the guard's clock"""
        if self.arm.sim: self.arm.tick()
        else:
            t = time.time(); self.due = max(self.due + self.DT, t); time.sleep(max(0., self.due - t))
        q = self.joints(); self.hist.append((self.now(), q)); self.worst = max(self.worst, float(np.abs(self.g.cmd - self.g.sens.pos)[:5].max()))
        self.push = self.push + self.DT if "stall" in self.g._since else 0.   # the guard has begun to count this as pushing against something: give way before it has to step in
        if self.push > self.BLOCKED: self.push = 0.; self.gave = self.stuck = True; self.blocked += 1; self.relax(); self.say("  something is in the way: stopped pushing")
        return q

    def joints(self): return self.arm.read() + self.off                # model angles (deg), gripper 0..100

    def at(self, t):
        """the joints when a picture was taken"""
        H = list(self.hist); T = [h[0] for h in H]; return np.array([np.interp(t, T, v) for v in np.array([h[1] for h in H]).T]) if len(H) > 1 else self.joints()

    def check(self):
        if self.stop is not None and self.stop.is_set(): self.g.stop(); raise Halt("STOPPED by the person at the arm")
        if self.arm.frozen(): raise Halt(f"the safety guard has locked the arm: {self.g.reason}")

    def wait(self, sec):
        t = self.now() + sec
        while self.now() < t - 1e-6: self.check(); self.tick()

    def thought(self):
        if self.arm.sim: self.wait(self.plan_s)                          # in simulation planning takes no time by itself

    def still(self, tol=.15, most=1.):
        """until the arm hangs quietly"""
        t = self.now(); L = [self.tick() for _ in range(3)]
        while self.now() - t < most and np.ptp(np.array(L[-3:])[:, :5], axis=0).max() > tol: self.check(); L.append(self.tick())

    def table(self, tz, offset_deg, phone):
        """from now on the guard judges every step with the measured table and phone. It judges commands, and those run up to 10 mm ahead of the hand, so its table lies AHEAD lower
        (real_tower did the same: its guard kept -8 mm on a desk at +0.5)"""
        from guarded import ModelGeometry
        g = self.g; n = ModelGeometry(tz - self.AHEAD, np.asarray(offset_deg, float)[:5], np.asarray(phone, float)); n.lo, n.hi = g.geo.lo, g.geo.hi
        with g._lock: g.geo = n

    # ---- moving
    def relax(self):
        """something is in the way: ask for the place where the arm already is, so that it stops pushing. Fingers around a cube keep a gentle squeeze"""
        g = self.g
        with g._lock:
            if g.state in ("MOVING", "READY"): g.cmd = g.sens.pos.copy(); g.cmd[5] -= self.EASE * bool(g.holding); g._since.pop("behind", None); g._since.pop("stall", None); g._send(); g.state, g.result = "READY", "stopped pushing"

    def sag(self):
        """how far the joints stay behind the command while the arm hangs still in the air (free: nothing holds it up)"""
        P = np.array([h[1][:5] for h in list(self.hist)[-4:]]); e = self.g.cmd[:5] - self.g.sens.pos[:5]
        if self.free and not self.stuck and len(P) == 4 and np.ptp(P, axis=0).max() < .4 and np.abs(e).max() < 7: self.lead = np.clip(self.LEAD * e, -3., 3.)

    def run(self, q0, q1, g0, g1):
        """fast.py's segment: arm angles (rad) q0 -> q1, gripper share g0 -> g1. -> what was commanded in the end (rad, share), which differs from q1 if something was in the way"""
        g, lim = self.g, self.arm.lim; self.check(); self.sag(); lead = self.lead.copy(); a = g.cmd[:5].copy(); b = np.clip(np.degrees(q1) - self.off[:5] + lead, g.geo.lo[:5], g.geo.hi[:5]); cap = .95 * max(1., lim.speed_dps * self.DT * 1.6)
        n = max(10, int(np.ceil(np.abs(b - a).max() / (min(self.speed, cap / self.DT) * self.DT)))); closing = g1 < .12 < g0; W = [a + (b - a) * min(1., (j + 1) / n) for j in range(n + 2)]; late, j, shut = 0., 0, []; self.gave = self.stuck = False
        far = closing and np.abs(b - a).max() > 1.5; there, wait, crept, last, m = not far, 0, 0., None, min(n / 2, max(1., self.FINGERS / self.DT))          # far: the arm has to arrive before the fingers close
        g.holding = bool(g1 < .12)                                       # the guard's way home keeps the fingers shut then
        try:
            g.begin_follow()
            while j < len(W) or closing and len(shut) < 30:                 # closing goes on until the fingers have stopped
                self.check(); pos = g.sens.pos
                if j >= len(W) and not there: wait += 1; there = wait > 15 or last is not None and np.abs(pos[:5] - last[:5]).max() < .12
                last = pos.copy(); want = 100 * (g0 if not there else g1 if j >= len(W) else g0 + min(1., (j + 1) / m) * (g1 - g0)); r = np.r_[W[min(j, len(W) - 1)], np.clip(want, pos[5] - self.HOLD, pos[5] + self.HOLD)]
                r[5] = np.clip(r[5], g.geo.lo[5], g.geo.hi[5])
                if g.follow(r): late = 0.; j += 1
                else:
                    late += self.DT; crept += self.DT
                    if late > self.BLOCKED or crept > self.CREEP: return self.give_way(g1)
                self.tick()
                if self.gave: g.end_follow(); return np.radians(g.cmd[:5] + self.off[:5]), g1
                if closing and there and j >= len(W):
                    shut.append(g.sens.pos[5])
                    if len(shut) > 4 and np.ptp(shut[-4:]) < .8: break
        except Rejected as e:
            self.check(); self.refused += 1; self.stuck = True; self.say(f"  the guard refuses: {e}"); g1 = float(g.cmd[5]) / 100   # fingers that were not allowed to close have not closed
            if "stalled" in g.result or "behind" in str(e): self.relax()
        g.end_follow(); return np.radians(g.cmd[:5] - lead * (not self.stuck) + self.off[:5]), g1

    def give_way(self, g1):
        self.blocked += 1; self.stuck = True; self.relax(); self.say("  something is in the way: stopped pushing"); g = self.g; return np.radians(g.cmd[:5] + self.off[:5]), g1

    def goto(self, q, grip=None, what="", patience=3):
        """to a pose given as model angles (deg), in a straight line in joint space, every step checked by the guard. -> True when there"""
        for _ in range(patience):
            q1, _ = self.run(None, np.radians(q[:5]), self.g.cmd[5] / 100, self.g.cmd[5] / 100 if grip is None else grip)
            if np.abs(np.degrees(q1) - np.asarray(q[:5])).max() < 1.5: return True
        self.say(f"  did not reach {what or 'the pose'}"); return False


class Eyes:
    """eyes of fast.py. src.phone(t) -> (rgb, time it was taken) not older than t; src.wrist() -> raw picture taken now. wrist: Wrist (camera on the hand)"""

    def __init__(self, robot, src, seg, camera, wrist, half, tz, bins=None, slope=(0., 0.), words=U.BIN_WORDS, sync=None, say=print):
        self.rb, self.src, self.seg, self.camera, self.w, self.half, self.tz, self.bins, self.slope, self.words, self.say = robot, src, seg, camera, wrist, dict(half), tz, bins, slope, words, say; self.cv = RT.cv_cam(camera); self.sil = None
        self.job, self.bad, self.took = None, 0, []; self.sync = robot.arm.sim if sync is None else sync; self.pool = None if self.sync else ThreadPoolExecutor(1); self.block = wrist.hand; self.blank = blank_of(wrist)

    def beyond(self, far=.62):
        """cubes that lie on the table out of the arm's reach, which the usual look leaves out -> {colour: xy}"""
        def f():
            rgb, tp = self.src.phone(self.rb.now()); self.sil = self.sil or RT.arm_sil(self.camera); r = localize(self.cv, perceive(self.seg, rgb, self.words, reachable(self.cv, self.tz, rgb.shape[:2], far=far)), self.tz, dict(self.half), self.sil(self.rb.at(tp)), self.bins, self.slope)
            return {c: d["pos"][:2] for c, d in r["cubes"].items() if d["iou"] > .75 and np.hypot(d["pos"][0] - .0388, d["pos"][1]) > .42}
        try: return f() if self.pool is None else self.pool.submit(f).result(timeout=15)
        except (Halt, Rejected): raise
        except Exception as e: self.say(f"  the wide look failed ({type(e).__name__}: {str(e)[:80]})"); return {}  # noqa: BLE001

    def _look(self, t):
        t0 = time.time(); rgb, tp = self.src.phone(t); self.sil = self.sil or RT.arm_sil(self.camera)      # its renderer has to live in the thread that uses it
        arm = self.sil(self.rb.at(tp)); self.zone = reachable(self.cv, self.tz, rgb.shape[:2]) if getattr(self, "zone", None) is None else self.zone
        d = perceive(self.seg, rgb, self.words, self.zone); r = localize(self.cv, d, self.tz, dict(self.half), arm, self.bins, self.slope); r["hidden"] = lambda pos, yaw, half, arm=arm: covered(self.cv, pos, yaw, half, arm); return tp, r, time.time() - t0

    def busy(self): return self.job is not None

    def ask(self):
        t = self.rb.now()
        if self.sync: o = self._look(t); self.job = t + min(o[2], 3.), o                                  # simulation: the answer comes as late as it would
        else: self.job = 0., self.pool.submit(self._look, t)

    def poll(self):
        if self.job is None or self.rb.now() < self.job[0] or not (self.sync or self.job[1].done()): return []
        j, self.job = self.job[1], None
        try: tp, r, s = j if self.sync else j.result()
        except Exception as e:  # noqa: BLE001
            self.bad += 1; self.say(f"  look failed ({type(e).__name__}: {str(e)[:80]})")
            if self.bad >= 5: raise Halt("no usable phone picture or no answer from SAM five times in a row") from e
            return []
        self.bad = 0; self.took.append(s); return [(tp, r)]

    # ---- the hand's camera
    def share(self, q6, pos, yaw, half): e = G.expected(RT.cv_cam(self.w.cam(q6)), pos, yaw, half, self.block); return 0. if e is None else e[2]
    def clear(self, tr, c, q6): return self.share(q6, tr.cubes[c], tr.cyaw.get(c, 0.), tr.half[c]) >= G.CLEAR

    def wrist(self, tr, cs, q6, careful=False):
        """a look with the hand's camera. If it fails, that costs this look, not the run"""
        try: o = self._wrist(tr, cs, q6, careful); self.bad = 0; return o
        except (Halt, Rejected): raise
        except Exception as e:  # noqa: BLE001
            self.bad += 1; self.say(f"  wrist look failed ({type(e).__name__}: {str(e)[:80]})")
            if self.bad >= 5: raise Halt("looking failed five times in a row") from e
            return {}

    def into(self, tr, c, q6):
        """the hand stands above the bin of cube c: SAM on the wrist picture. -> the cube's place, in the bin or beside it, or None"""
        try:
            t = time.time(); raw = self.src.wrist(); q6 = self.rb.joints(); rgb, cam, _ = self.w.look(q6, raw); r = localize(RT.cv_cam(cam), perceive(self.seg, rgb, self.words), self.tz, dict(self.half), self.block, self.bins, self.slope); d = r["cubes"].get(c)
            if self.sync: self.rb.wait(min(time.time() - t, 2.))
            return d if d is not None and d["iou"] > .7 and np.linalg.norm(d["pos"][:2] - tr.bins[c]) < .16 else None
        except (Halt, Rejected): raise
        except Exception as e: self.say(f"  looking into the bin failed ({type(e).__name__}: {str(e)[:80]})"); return None  # noqa: BLE001

    def around(self, tr, cs, q6):
        """what the hand's camera sees of these cubes from high above, wherever they are. SAM on one picture; near its edge the straightened picture is unsure, so only good fits count. -> {colour: place}"""
        try:
            t = time.time(); raw = self.src.wrist(); q6 = self.rb.joints(); rgb, cam, _ = self.w.look(q6, raw); r = localize(RT.cv_cam(cam), perceive(self.seg, rgb, self.words), self.tz, dict(self.half), self.block, self.bins, self.slope)
            if self.sync: self.rb.wait(min(time.time() - t, 2.))
            return {c: r["cubes"][c] for c in cs if c in r["cubes"] and r["cubes"][c]["iou"] > .75}
        except (Halt, Rejected): raise
        except Exception as e: self.say(f"  the search look failed ({type(e).__name__}: {str(e)[:80]})"); return {}  # noqa: BLE001

    def _wrist(self, tr, cs, q6, careful):
        raw = self.src.wrist(); q6 = self.rb.joints(); rgb, cam, _ = self.w.look(q6, raw); cam = RT.cv_cam(cam); out = {}; t = time.time()
        for c in cs:
            o = G.glance(rgb, cam, c, tr.cubes[c], tr.cyaw.get(c, 0.), tr.half[c], self.block, self.blank)
            if o is not None: out[c] = o
        miss = [c for c in cs if c not in out]
        if careful and miss:                                              # colours alone did not do it: SAM looks at the same picture
            d = perceive(self.seg, rgb, self.words)["cubes"]
            for c in miss:
                if c not in d: continue
                p, y, iou = G.fit_cube(cam, d[c]["mask"] & ~self.block, tr.cubes[c], tr.cyaw.get(c, 0.), tr.half[c], self.block)
                if iou >= .8 and np.linalg.norm(p[:2] - tr.cubes[c][:2]) < G.FAR: out[c] = dict(pos=p, yaw=y, iou=iou)
        if self.sync: self.rb.wait(min(time.time() - t, 2.))
        return out


def covered(cam, pos, yaw, half, arm):
    """share of a cube standing there that the arm hides from the phone"""
    uv, z = LO.project(cam, LO.cube_pts(np.asarray(pos, float), yaw, half)); m = np.zeros(arm.shape, np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(uv.round().astype(np.int32)), 1); return float(arm[m > 0].mean()) if m.any() else 1.


def blank_of(wrist, hw=(480, 640)):
    """pixels of the straightened wrist picture that lie outside the real one"""
    m = getattr(wrist, "map", None)
    if m is None: return np.zeros(hw, bool)
    return (m[0] < 0) | (m[1] < 0) | (m[0] > hw[1] - 1) | (m[1] > hw[0] - 1)


class Pictures:
    """src of Eyes on the real arm: the newest phone picture, and a wrist picture that is certainly younger than the last movement"""
    LATE = .13        # s: a wrist picture shows what was 80 to 110 ms ago

    def __init__(self, steady): self.s = steady

    def phone(self, t, most=4.):
        from phone_feed import picture
        f = self.s.feed; t0 = time.time()
        while time.time() - t0 < most:
            with f.lock: jpg, taken = f.jpg, f.taken
            if jpg and taken >= t - .05:
                im = picture(jpg)
                if im is not None: return im, taken
            time.sleep(.01)
        raise TimeoutError(f"no phone picture for {most:.0f} s ({f.why})")

    def wrist(self): time.sleep(self.LATE); return self.s.frame("wrist")


# -------------------------------------------------------------------- the start
def way(k, a, b, high):
    """stopovers (rad) for going from a to b with everything at least `high` minus 3 cm above the table: straight, else over the raised pose, else None"""
    from phone import lowest
    H = np.radians([0, -60, 60, 40, -90.])

    def fine(p, q):
        for u in np.linspace(0, 1, 9)[1:]:
            x = p + u * (q - p); k.pose(x); low = lowest(k); c = k.clearance(x, .5)
            if low < min(high - .03, lift) or c["phone"] < .055 or c["self"] < -.0025: return False
        return True
    k.pose(a); lift = lowest(k) + .002                                   # from a lower start it may rise, but not sink
    for via in ([], [np.r_[a[0], H[1:4], a[4]]], [np.r_[a[0], H[1:4], a[4]], np.r_[b[0], H[1:4], b[4]]]):
        L = [a, *via, b]
        if all(fine(p, q) for p, q in zip(L[:-1], L[1:])): return L[1:]
    return None


LOOSE = 28.  # mm: two halves of the pictures may disagree by this much about places on the table. Their common solution is about half as far off, and the wrist camera corrects what is left


class Tour:
    """The arm visits a few poses. Phone pictures of the arm give the phone's place, wrist pictures give the table and all sizes. camera: where the phone roughly is; k: their ArmModel"""

    def __init__(self, rb, src, seg, camera, wrist, k, sil, high=.10, say=print, pool=None):
        self.rb, self.src, self.seg, self.camera, self.w, self.k, self.sil, self.high, self.say, self.pool = rb, src, seg, camera, wrist, k, sil, high, say, pool; self.C = lambda q: RT.cv_cam(wrist.cam(np.degrees(q))); self.work = ThreadPoolExecutor(1); self.R, self.I, self.V, self.W, self.J, self.been = [], [], [], [], [], []

    def visit(self, Q):
        rb, src, seg, w = self.rb, self.src, self.seg, self.w; todo = list(Q); t0 = rb.now(); n = len(self.R)
        while todo:
            here = rb.joints(); q = todo.pop(int(np.argmin([np.abs(np.degrees(q) - here[:5]).max() for q in todo]))); L = way(self.k, np.radians(here[:5]), q, self.high)
            if L is None: self.say("  a pose left out: no way there that stays high enough"); continue
            if not all([rb.goto(np.r_[np.degrees(x), 0], .5, "a camera pose") for x in L]): continue
            rb.still(most=1.5); q6 = rb.joints(); a, _ = src.phone(rb.now()); rgb, cam, _ = w.look(q6, src.wrist()); m = len(self.R); self.been.append(q); self.R.append(q6 - rb.off); self.I.append(rgb); self.V.append(RT.cv_cam(cam)); self.W.append(a)
            self.J.append(self.work.submit(lambda a=a, rgb=rgb, m=m: (RT.arm_mask(seg, a), U.sights(seg, rgb, w.hand, m))))      # SAM works while the arm is on its way to the next pose
            if rb.arm.sim: self.J[-1].result()
        self.say(f"  {len(self.R) - n} poses in {rb.now() - t0:.0f} s"); return self

    def first(self, n=9):
        P = candidates(self.k, self.sil, self.camera, self.high, lambda q: U.aim(self.C(q)) is not None); Q = U.choose(P, self.C, n)
        if len(Q) < 6: raise Halt(f"only {len(Q)} safe poses found from where the phone seems to stand")
        self.say(f"  {len(P)} safe poses, {len(Q)} chosen"); return self.visit(Q)

    def closer(self, places, each=3):
        """another look at things that were not measured well enough: places [(x, y)] on the table"""
        Q = []
        for g in places:
            P = candidates(self.k, self.sil, self.camera, self.high, lambda q: U.aim(self.C(q), g, (.05, .06)) is not None, want=25, tries=30000, seed=7); Q += U.choose([p for p in P if all(np.abs(p - b).max() > .15 for b in self.been + Q)], self.C, each, g, (.05, .06))
        self.say(f"  {len(Q)} more poses for a closer look"); return self.visit(Q) if Q else self

    def more(self, n=5):
        """poses unlike those already visited, for a phone whose place is not certain yet"""
        P = [p for p in candidates(self.k, self.sil, self.camera, self.high, lambda q: U.aim(self.C(q)) is not None, seed=11) if all(np.abs(p - b).max() > .2 for b in self.been)]
        return self.visit(U.choose(P, self.C, n)) if P else self

    def phone(self, tz=0., again=True):
        """-> the phone's exact place, or Halt"""
        import phone as PH
        J = [j.result() for j in self.J]; ok = [i for i in range(len(J)) if J[i][0] is not None]
        try: cam, rep = PH.solve(self.sil, [J[i][0] for i in ok], [self.R[i] for i in ok], self.camera, tz)
        except PH.NotFound as e: raise Halt(f"the phone's place was not found: {e}") from e
        self.say(f"  phone: outline fits {rep['fit']}, {rep['edge']} px off, the two halves of the pictures differ by {rep['apart']} mm on the table"); bad = [w for w, b in (("the outline fits badly", rep["fit"] < PH.GOOD["fit"]), ("the outline is too far off", rep["edge"] > PH.GOOD["edge"]), ("the two halves disagree too much", rep["apart"] > PH.GOOD["apart"])) if b]
        if bad and again: n = len(self.R); self.say(f"  not certain enough ({', '.join(bad)}): a few more poses"); self.more(); return self.phone(tz, again=len(self.R) - n >= 3 and len(self.R) < 18)
        if bad == ["the two halves disagree too much"] and rep["apart"] < LOOSE: self.say(f"  the phone's place is only known to about {rep['apart'] / 2:.0f} mm: good enough to know where to look, the wrist camera measures every cube before it is gripped"); bad = []
        if bad: raise Halt("the phone's place is not certain enough: " + ", ".join(bad))
        self.far = min(ok, key=lambda i: J[i][0].sum()); self.arm = cv2.dilate(J[self.far][0].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0     # the phone picture in which the arm hides the least
        self.cam = dict(cam, report=rep); return self.cam

    def sizes(self):
        o = U.measured(self.I, self.V, self.seg, self.w.hand, say=self.say, pool=self.pool, seen=[x for j in self.J for x in j.result()[1]], phone=(self.W[self.far], RT.cv_cam(self.cam), self.arm))
        if o is None: raise Halt("neither cubes nor bins were found")
        return o

    def where(self, o, missing):
        """roughly where things stand that were not measured well: from the phone's picture alone"""
        d = perceive(self.seg, self.W[self.far], U.BIN_WORDS, reachable(RT.cv_cam(self.cam), o["tz"], self.W[self.far].shape[:2])); r = localize(RT.cv_cam(self.cam), d, o["tz"], {c: q["half"] for c, q in o["cubes"].items() if q["ok"]}, self.arm, {c: q for c, q in o["bins"].items() if q["ok"]}, o["slope"]); out = []
        for kind, c in missing:
            q = r["cubes"].get(c) if kind == "cube" else r["bins"].get(c)
            if q is not None: out.append(np.asarray(q["pos"] if kind == "cube" else q["xy"], float)[:2])
        return [g for g in out if .10 < np.linalg.norm(g) < .42]

    def save(self, f): np.savez_compressed(f, readings=np.array(self.R), phone=np.array(self.W), wrist=np.array(self.I), cams=np.array([np.r_[v["R"].ravel(), v["t"], v["f"]] for v in self.V]))


def tour(rb, src, seg, camera, wrist, k, sil, say=print, pool=None, keep=None):
    """the whole start -> (camera, measured)"""
    T = Tour(rb, src, seg, camera, wrist, k, sil, say=say, pool=pool).first(); cam = T.phone(); o = T.sizes()
    if o["missing"]:
        say(f"  not certain yet: {', '.join(' '.join(m[::-1]) for m in o['missing'])}"); G = T.where(o, o["missing"])
        if G: n = len(T.R); T.closer(G); o = T.sizes() if len(T.R) > n else o
    if keep is not None: T.save(keep)
    return cam, o


def candidates(k, sil, camera, high, useful=lambda q: True, want=90, tries=60000, seed=0):
    """arm poses that are safe (hand and fingers at least `high` above the table, away from the phone and from the arm itself), useful for the wrist camera and wholly in the phone's picture (rad). Where the phone stands is only roughly known
    by now: if hardly any pose seems wholly in the picture, those join in of which the least seems cut off by its edge"""
    from motion import Limits as L
    from phone import EDGE, lowest
    R, t, f = np.asarray(camera["R"], float), np.asarray(camera["t"], float), camera["f"]; out, cut = [], []
    for q in np.random.default_rng(seed).uniform(k.lo + EDGE, k.hi - EDGE, (tries, 5)):
        P = k.pose(q)[0]
        if not (high + .02 < P[2] - k.tz < L.z_top - .02 and L.x[0] + .02 < np.hypot(*P[:2]) and P[0] < L.x[1] - .02 and abs(P[1]) < L.y[1] - .02) or np.linalg.norm(P - t) < .16 or not useful(q): continue
        o = k.clearance(q, .3)
        if lowest(k) < high - .02 or o["phone"] < L.phone + .02 or o["self"] < -.0015: continue
        m = sil.render(np.r_[q, .3], R, t, f, 240)
        over = int(m[0].sum() + m[-1].sum() + m[:, 0].sum() + m[:, -1].sum())
        if over > 6: cut.append((over, len(cut), q)); continue
        out.append(q)
        if len(out) >= want: break
    return out + [q for over, _, q in sorted(cut)[:max(0, want // 3 - len(out))] if over < 60]
