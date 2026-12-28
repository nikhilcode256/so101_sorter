"""The general pipeline on the real SO-101: Haiku plans, SAM 3 outlines, Molmo measures (phone + wrist camera), IK moves.
Works from outlines and depth only. Nothing here knows an object, a colour or a task: the task is a sentence given to Haiku.

  python arm.py --task "Put the pen into the cup."            DRY RUN: reads arm and phone, plans, sends nothing
  python arm.py --task "Put the pen into the cup." --live     REAL MOTION. Asks once for the typed go-ahead, SPACE stops
  ... --live --go                                             REAL MOTION, hands free: the go-ahead was given beforehand, no key is asked for (see Orders)

The motion part is real_tower's, unchanged: every path is checked first (motion.py) and watched by the guard while it runs
(guarded.py). Differences to real_tower: things are point clouds, not blocks; grips come from haiku_molmo's planner; before a
grip the hand looks at the thing from above with its own camera; Haiku has the same find / how / point as in the simulator.
Keys in this window: SPACE or ESC = stop and hold | r = clear a stop | q = finish (fold, then limp)
"""
import argparse
import json
import secrets
import socket
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "real_tower"), str(HERE.parent / "haiku_molmo")]
import server as V  # noqa: E402
from arm_model import OFFSET_V3, gap_of, jaw_rad, reading_of  # noqa: E402
from guarded import Rejected  # noqa: E402
from motion import Refused, StopKey  # noqa: E402
from server import Bad, mm  # noqa: E402
from real_view import Molmo, View, grips, measure, outlines, patient, places, real_view  # noqa: E402
from phone_feed import Feed  # noqa: E402
from haiku_molmo import reason  # noqa: E402
from haiku_molmo.core.perception import MolmoClient  # noqa: E402
from carve import lowest, carve, coarse, covers, first_hit, fit_depth, hollow, pixels, shell, skin, which  # noqa: E402
from join import join  # noqa: E402
import phone  # noqa: E402
import table  # noqa: E402
import edges  # noqa: E402
from wrist import Wrist  # noqa: E402
from world import CELL, EYE, TIP, IK, Model, few, middle, solid, touch  # noqa: E402

PATCH = 5.           # mm along both fingers that must touch before it is worth closing
OFF = .005            # what is left of the error after the looks on the way down (3 to 6 mm in simulation)
GOOD = .5             # a planned grip with a lower score than this makes it look for better places on the same thing
NEED = .8             # share of the space between the open fingertips an outline must cover in the last picture, else they do not close (edges.filled): 1.0 before every simulated grip that held, .1 to .6 before four of six misses on the real arm (23 Dec)
FAINT, LIKE = .1, .5    # SAM 3 goes by words, and close up, where a thing is cut off by the edge of the picture, it is not sure of the word any more (a ball of yarn: .94 whole, .35 cut off, 24 Dec) though its
                        # outline is still right. So from close by an outline with a score this low counts too, if it lies where the thing has to be (this much of the two in common)
DEEPER = .025           # a thing in the hand is lowered this much further than worked out, if nothing is felt under it before (m)
ROOM = .02               # an empty hand closer than this to a thing first goes straight out before it turns or goes anywhere else; a thing can stand 20 mm from where it is believed to
AGREES = .6             # so much of the place where a thing is known to stand and of its outline in the phone's picture must be the same, else it has moved
POOR = .25           # below this score a grip that was clearly seen is not closed
THIN = 4.              # gripper reading above empty (about 6 mm): a thing thinner than this may be held without being felt
SHUT = 1.              # gripper reading above empty: with less there is nothing between the fingers
PEEK = .020          # after every closing the hand rises this much and looks whether the thing has come along
TRIES = 3            # so often one grasp command tries, each time with what the last miss has shown
OTHER = 40.          # degrees: after a miss the hand comes from a direction, or turned, at least this much different from every try before it
ROUND = .040         # and may take another place on the same thing this near to the one meant (m): a handle stays the handle


class Slipped(Bad): """what the fingers held is gone; the arm has stopped where that happened"""


class Missed(Bad): """nothing is held; the hand is back in front of the thing with open fingers, so it can try again from there"""


class Hand(V.Mover):
    """real_tower's Mover; what counts as "holding something" is measured on this hand instead of set for blocks"""
    empty = None                         # gripper reading when the fingers close on nothing
    idle = 0.                            # how far they stop short of their command with nothing in the way (friction)
    firm = None                          # how far a held thing kept them from their command right after closing; None: nothing is held
    width = 0.                           # how far that thing holds the fingers apart, in gripper readings
    AGAIN = 3                            # so often the fingers close on after a loss of pressure
    unfelt = False                       # the camera has seen that something is held, though it is too thin to press the fingers apart

    def pressure(self): return self.grip_reading() - float(self.arm.g.cmd[5])

    def pressing(self):
        """A held thing keeps the fingers from going where they are told to go. How far they are open says nothing: once something thick has slipped out, they still stand where it left them."""
        return self.grip_reading() > self.empty + 2. and self.pressure() - self.idle > max(1., .5 * ((self.firm if self.firm is not None else min(self.arm.g.lim.grip_squeeze, self.grip_reading())) - self.idle))

    def grasping(self):
        if self.dry or self.unfelt: return True
        if self.empty is None: return super().grasping()
        for _ in range(4):                                                     # one bad reading is not a loss
            if self.firm is None or self.pressing(): return self.firm is not None
            self.arm.tick(); self.arm.sim or time.sleep(self.arm.DT)
        return False

    def close_on(self):
        """closes until something presses back and goes on doing so, or until the fingers are closed -> why it was stopped, or None"""
        self.firm, self.unfelt = None, False
        for _ in range(self.AGAIN):
            r = super().grip(close=True) or (None if self.dry else self.hold(.25))
            if r or self.dry or self.empty is None: return r
            if self.pressing(): self.firm, self.width = self.pressure(), self.grip_reading() - self.empty; return None
            if self.grip_reading() <= self.empty + 2.: return None
        return None

    def stream(self, C, G, until_touch=False):
        """While something is held, its pressure is watched at every step. When it falls, the arm stops, the fingers close on once more, and if nothing is there: Slipped."""
        if self.dry or self.firm is None: return super().stream(C, G, until_touch)
        C, i = list(C), 0
        for _ in range(self.AGAIN + 1):
            low, n, gone = 0, 0, False

            def steps():
                nonlocal low, n, gone
                for c in C[i:]:
                    low = 0 if self.pressing() else low + 1
                    if low > 3: gone = True; return                                       # 0.15 s: not just a shake
                    n += 1; yield c
            r = super().stream(steps(), np.full(len(C) - i, self.g), until_touch)
            if r or not gone: return r
            i += n; r = self.close_on()
            if r: return r
            if self.firm is None and self.width < THIN:                          # as thin as this, a thing that settles in the fingers can no longer be felt: that alone does not mean it is gone
                self.unfelt = True; self.say("  the fingers do not feel it any more, but it is thin: the camera has to tell"); return super().stream(C[i:], np.full(len(C) - i, self.g), until_touch)
            if self.firm is None: break
            self.say("  the thing gave way a little; the fingers closed on and hold it again")
        self.firm = None; raise Slipped("it slipped out of the fingers")

    def feel(self, height, goal):
        """fingertips that reach the table have arrived, that is no fault"""
        r = super().feel(height, goal); return "touch" if r and "fingers too close to the table" in r else r

    def grip(self, gap=None, close=False):
        """opens as far as asked, or as far as the neighbours allow if that is enough to let go"""
        if close: return self.close_on()
        last, self.firm, self.unfelt = None, None, False
        for g in np.r_[gap, np.arange(gap - .005, gap_of(self.grip_reading()) + .012, -.005)]:
            try: return super().grip(float(g))
            except Refused as e:
                if "wider" not in str(e): raise
                last = last or e
        raise last

    def learn(self):
        """closes the empty fingers once, with a stop on the way: how far they stay behind their command there is friction, not a held thing"""
        r = self.grip(.03) or V.Mover.grip(self, .02)
        if not r and not self.dry: r = self.hold(.3); self.idle = max(0., self.pressure())
        r = r or self.grip(close=True)
        if r: raise Refused(r)
        if not self.dry: self.hold(.2); self.empty = self.grip_reading()


V.Mover = Hand
V.ArmModel = Model                       # real_tower's Episode builds its arm model by this name
ANY = "object on the table", "small object"      # what SAM 3 is asked for besides the words Haiku used: thin things and close-up pictures often answer only to the second
DARK = 10.                               # a wrist picture darker than this on average shows nothing (24 Dec: 25 to 145 with the lamp on, 5 without)
SAME = 8.                                # grey levels: a thing whose pixels changed less than this is not measured again
FMT = lambda p: "x={:.0f} y={:.0f} z={:.0f} mm".format(*(1e3 * np.asarray(p)))


class Client(MolmoClient):
    """haiku_molmo's client, with the token the Mac asks for"""
    def __init__(self, url, token): super().__init__(url, 90); self.token = token

    def _post(self, path, payload):
        import urllib.request
        q = urllib.request.Request(self.url + path, json.dumps(payload).encode(), {"Content-Type": "application/json", "X-Token": self.token})
        def once():
            with urllib.request.urlopen(q, timeout=self.timeout) as r: return json.loads(r.read())
        return patient(once)


class Real(V.Episode, reason.MolmoCommands):
    """One session. Commands as in haiku_molmo's SO-101 episode. self.world: {name: thing}; a thing is a dict with
    P (seen points, z = 0 on the table), S (filled points, base frame), mask, depth, sure, why, near (the wrist camera saw it), now"""

    free = None                                                                 # Orders, if nobody sits at the window
    phone = None                                                                # phone.Moved, once the start is over: notices when the phone is not where it was

    def __init__(self, arm, camera, table_z, seg, molmo, wrist=None, task="", **k):
        self.offered, self.pics, self.odds, self.tried, self.turned, self.fails = None, [], None, None, [], []
        self.words, self.V, self.faint = [], None, 0; super().__init__(arm, camera, table_z, seg, stage="tower", **k); self.molmo, self.wrist, self.task = molmo, wrist, task; self.up = np.array([0, 0, self.tz]); self.mode = "full"; self.molmo_log = []; self.mc = Client(molmo.url, molmo.token) if molmo.url else None; self.st = self

    # ---------------------------------------------------------------- seeing
    def view(self, _=None, depth=True): return self.V                           # what haiku_molmo's find and how ask for
    def names(self): return (*ANY, *self.words[-3:])
    def obstacles(self): return {k: t["S"] for k, t in self.world.items()}

    def held_mask(self, cam, hw=(480, 640)):
        """where the held thing should be in the picture"""
        m = np.zeros(hw, np.uint8)
        if self.held:
            W = self.k.held_at(self.mv.now()); c = (W - cam["t"]) @ np.asarray(cam["R"]); u = np.c_[hw[1] / 2 - cam["f"] * c[:, 0] / c[:, 2], hw[0] / 2 + cam["f"] * c[:, 1] / c[:, 2]].astype(int); ok = (c[:, 2] < 0) & (u >= 0).all(1) & (u[:, 0] < hw[1]) & (u[:, 1] < hw[0]); m[u[ok, 1], u[ok, 0]] = 1; m = cv2.dilate(m, np.ones((25, 25)))
        return m > 0

    def see(self):
        """Looks at the table with the phone and brings the list of things up to date. Only what changed is measured again."""
        rgb, am = self.arm.frame("top").copy(), self.arm_mask(); why = self.phone and self.phone.why(rgb, am)
        if why: raise Bad(f"PHONE MOVED: {why}. Every position would be wrong, so nothing new is done. The person at the arm has to put the phone back or start the arm program again (it then finds the phone's place by itself). home and grip open still work")
        cam = dict(R=np.asarray(self.camera["R"], float), t=np.asarray(self.camera["t"], float), f=self.camera["f"]); held = self.held_mask(cam)
        M = [(n, m) for n, m in outlines(self.seg, rgb, self.names(), am) if (m & held).sum() < .5 * m.sum()]; old = {k: t for k, t in self.world.items()}; keep = {}
        for i, (_, m) in enumerate(M):
            for k, t in old.items():
                b = t.get("mask")
                if b is None or k in keep.values() or not t["now"]: continue
                x = b & m
                if x.sum() > .88 * (b | m).sum() and np.median(np.abs(rgb[x].astype(float) - t["rgb"][x]).mean(-1)) < SAME: keep[i] = k; break
        View_, T = self.V, None
        if self.V is None or len(keep) < len(M) or len(keep) < len(old) or not M:
            z = measure(rgb, cam, self.tz, self.seg, self.molmo, self.names(), am, M=M, skip=keep); View_, T = real_view(z)
        world, fresh = {}, []
        for i, (n, m) in enumerate(M):
            if i in keep: t = old[keep[i]]; world[keep[i]] = t; View_.depth[t["mask"]] = t["depth"][t["mask"]]; continue
            P = View_.cloud(m & (View_.depth > 0), 1); S = solid(P, 0.); c = np.median(P, 0) if len(P) else None
            if len(S) < 6 or not .09 < np.hypot(*c[:2]) < .5: continue                      # nothing above the table, the arm's own foot, or out of reach
            fresh.append(dict(P=P, S=S + self.up, mask=m, depth=View_.depth.copy(), rgb=rgb, sure=T[i]["sure"], why=T[i]["why"], near=False, now=True, c=c))
        self.known_better(fresh, {k: t for k, t in old.items() if k not in world}, cam, View_.depth, am | held, [m for _, m in M])
        left = [k for k in old if k not in world]
        for t in fresh:                                                                    # the same name if it is still about where it was
            k = min(left, key=lambda k: np.linalg.norm(old[k]["c"][:2] - t["c"][:2]), default=None)
            if k is None or np.linalg.norm(old[k]["c"][:2] - t["c"][:2]) > .03: self.count += 1; k = f"thing{self.count}"
            else: left.remove(k)
            world[k] = t
        for k in left:                                                                     # not seen now: kept while the arm covers its place
            uv, _ = View_.project(old[k]["P"][::7]); i = np.clip(np.floor(uv).astype(int), 0, [639, 479])
            if (am | held)[i[:, 1], i[:, 0]].mean() > .4: world[k] = dict(old[k], now=False)
        self.world, self.rgb, self.am, self.V = world, rgb, am, View(name="top_cam", rgb=rgb, depth=View_.depth, fx=cam["f"], fy=cam["f"], pos=cam["t"] - self.up, R=cam["R"]); self.k.set_obstacles(self.obstacles()); return world

    def known_better(self, fresh, old, cam, depth, hidden, masks):
        """The phone can only guess how far away a thing is whose lower edge it does not see, one that stands on another above all (off by 30 mm in simulation, 24 Dec). What the hand
        has put down itself, or both cameras have measured, is known better: it stays there as long as the phone's picture agrees with that"""
        for t in fresh:
            if t["sure"]: continue
            free = ~(hidden | np.any([np.zeros(hidden.shape, bool)] + [m for m in masks if m is not t["mask"]], 0)); fit = lambda o: (lambda w: (w & t["mask"]).sum() / max((w | t["mask"]).sum(), 1))(self.expected(cam, o["P"] + self.up, hidden.shape) & free)
            v, k = max(((fit(o), k) for k, o in old.items() if o.get("put") or o["near"]), default=(0., None))
            if v < AGREES: continue
            o = old[k]; z = -((o["P"] + self.up - cam["t"]) @ cam["R"])[:, 2]; m = t["mask"] & (depth > 0)
            if m.any(): depth[m] *= np.percentile(z, 10) / np.percentile(depth[m], 10)
            t.update(P=o["P"], S=o["S"], c=o["c"], near=True, put=o.get("put", False), depth=depth.copy())

    def under(self, u, v):
        for k, t in self.world.items():
            if t["now"] and 0 <= int(v) < 480 and 0 <= int(u) < 640 and t["mask"][int(v), int(u)]: return dict(t, name=k)
        return None

    def uncover(self, u, v):
        """The thing at a pixel. If the arm hides part of it, its height and width would be read too small: then the arm turns aside first and looks again."""
        t = self.under(u, v)
        if t is None or self.held or self.dry: return t
        m = cv2.dilate(t["mask"].astype(np.uint8), np.ones((9, 9))) > 0; ring = m & ~t["mask"]
        if (ring & self.am).sum() < .04 * ring.sum(): return t
        full = cv2.dilate(m.astype(np.uint8), np.ones((61, 21)), anchor=(10, 0)) > 0; c = self.camera; jaw = jaw_rad(self.mv.grip_reading()); Q = []                   # it may go on upwards behind the arm
        for pan in sorted(np.linspace(max(self.k.lo[0], -1.3), min(self.k.hi[0], 1.3), 14), key=lambda a: abs(a - self.mv.q[0])):
            q = np.r_[pan, V.HOME[1:]]; n = int((full & (self.sil.render(np.r_[q, jaw], np.asarray(c["R"]), np.asarray(c["t"]), c["f"]) > 0)).sum())
            Q.append((n, len(Q), q))
        for _, _, q in sorted(Q)[:5]:
            try: r = self.joint_go(q, "aside, to see the whole thing")
            except Bad: continue                                              # that way is blocked
            if r: raise Bad(r)
            self.see(); return self.under(u, v)
        return t

    def snap(self, u, v):
        u, v = float(np.clip(u, 0, 639)), float(np.clip(v, 0, 479)); best = (V.SNAP, u, v)
        if self.am[int(v), int(u)] or self.under(u, v): return u, v
        for t in self.world.values():
            if t["now"]:
                y, x = np.nonzero(t["mask"]); e = np.hypot(x - u, y - v); i = int(e.argmin()); best = min(best, (float(e[i]), float(x[i]), float(y[i])))
        return best[1:]

    @staticmethod
    def box(P):
        """smallest upright box round some points, seen from above -> middle, long side, short side, heading of the long side"""
        xy = P[:, :2]; A = [(np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)]), a) for a in np.radians(np.arange(0, 90, 3))]; e = lambda v: np.percentile(v, [1, 99]); u, w, a = min(A, key=lambda o: np.ptp(e(xy @ o[0])) * np.ptp(e(xy @ o[1]))); p, q = e(xy @ u), e(xy @ w); s = np.ptp(p), np.ptp(q)
        return u * p.mean() + w * q.mean(), max(s), min(s), (np.degrees(a) + (0 if s[0] >= s[1] else 90) + 90) % 180 - 90

    def point(self, *a):
        u, v = float(a[-2]), float(a[-1])
        if not (0 <= u < 640 and 0 <= v < 480): raise Bad("pixel outside the 640x480 picture")
        h = f"({u:.0f},{v:.0f}): "
        if self.am[int(v), int(u)]: return h + "this pixel is on the robot itself"
        t = self.under(u, v); X = self.V.backproject(u, v, win=1)
        if t is None: return h + ("nothing measured there (above the table's edge or out of reach)" if X is None else f"{FMT(X)} - this is the bare table (nothing standing there was recognised)")
        c, a, b, ang = self.box(t["P"]); s = h + f"{FMT(X)}; the thing here is about {mm(a):.0f} x {mm(b):.0f} mm seen from above, top at z={mm(np.percentile(t['P'][:, 2], 98)):.0f} mm, middle x={mm(c[0]):.0f} y={mm(c[1]):.0f}" + (f", long side along heading {ang:.0f} deg" if a > 1.3 * b else "")
        return s + (" (it is where the hand has put it down)" if t.get("put") else " (measured with both cameras)" if t["near"] else "") + ("" if t["sure"] or t["near"] else f". WARNING: {t['why']}, so its distance may be off by 20 mm")

    def _mark(self, W, pts):
        from PIL import Image, ImageDraw
        I = Image.fromarray(W.rgb); D = ImageDraw.Draw(I)
        for i, (u, v) in enumerate(pts): D.line([u - 10, v, u + 10, v], fill="magenta", width=2); D.line([u, v - 10, u, v + 10], fill="magenta", width=2); D.text((u + 8, v - 18), str(i + 1), fill="magenta", font=self.F)
        return self.save(I)

    # ---------------------------------------------------------------- the wrist camera
    def look_pose(self, t, X=None, used=(), far=.19, tries=5000):
        """poses from which the wrist camera has the thing (or, if X is given, the part within 45 mm of X) in the free part of its picture -> best first.
        far: wanted distance. used: directions it was looked at from already; the new one must differ, since two equal views tell nothing about depth"""
        k, W = self.k, self.wrist; P = t["P"] if X is None else t["P"][np.linalg.norm(t["P"] - X, axis=1) < .045]
        if len(P) < 8: return []
        P = P[::max(1, len(P) // 60)] + self.up; c = P.mean(0); hw = W.hw; hide = cv2.dilate(W.hand.astype(np.uint8), np.ones((13, 13))) > 0; lo, hi = k.lo.copy(), k.hi.copy(); az = -np.arctan2(c[1] - k.pan[1], c[0] - k.pan[0]); lo[0], hi[0] = max(lo[0], az - .6), min(hi[0], az + .6); out = []
        for q in np.random.default_rng(1).uniform(lo, hi, (tries, 5)):
            C = W.cam(np.degrees(q)); d = c - C["t"]; r = np.linalg.norm(d); d = d / r; turn = min((np.degrees(np.arccos(np.clip(d @ o, -1, 1))) for o in used), default=90)
            if not .10 < r < .33 or -d[2] < (.45 if used else .62) or turn < 18: continue
            p = (P - C["t"]) @ C["R"]
            if (p[:, 2] > -.03).any(): continue
            uv = np.c_[hw[1] / 2 - C["f"] * p[:, 0] / p[:, 2], hw[0] / 2 + C["f"] * p[:, 1] / p[:, 2]]; i = uv.astype(int); ok = (uv > 14).all(1) & (uv < [hw[1] - 14, hw[0] - 14]).all(1); ok[ok] = ~hide[i[ok, 1], i[ok, 0]]
            if ok.mean() > .97: out.append(((0 if used else 3 * (1 + d[2])) + 4 * abs(r - far) + .25 * np.abs(q - self.mv.q).max() - .01 * min(turn, 45), q))
        return [q for _, q in sorted(out, key=lambda o: o[0])]

    def free_path(self, Q):
        for q in Q:
            for W in ([self.mv.q, q], [self.mv.q, np.r_[self.mv.q[0], V.HOME[1:4], q[4]], np.r_[q[0], V.HOME[1:4], q[4]], q]):
                L = [a + (b - a) * i / 10 for a, b in zip(W[:-1], W[1:]) for i in range(1, 11)]
                try: self.mv.check(L)
                except Refused: continue
                if not self.guard_says(L[-1:], reading_of(.070)): return L                     # the fingers must be able to open and close there
        return None

    def look_closer(self, name, X=None):
        try: return self.closer(name, X)
        finally: self.k.soft = {}                                            # until it is measured, the hand kept more distance from it

    def closer(self, name, X=None, stops=3):
        """Looks at a thing with the wrist camera on the way to it, from up to `stops` places, each nearer and from another side.
        The first look adds Molmo's depth to the phone's (join.py), all outlines together then give place, width and height (carve.py).
        -> text. Never raises for a failed look: what was known before then has to do."""
        if self.wrist is None or self.dry: return "no wrist look" + (" (dry run)" if self.dry else "")
        t = self.world[name]; hw = (480, 640); K = [k for k, o in self.world.items() if o["now"]]; looks, used, said, deep = [], [], [], np.zeros((0, 3)); self.k.soft = {k: -.012 for k, o in self.world.items() if not o["near"]}; view = lambda c: dict(c, t=c["t"] - self.up)
        if t["now"]: o = np.any([np.zeros(hw, bool)] + [self.world[k]["mask"] for k in K if k != name], 0); looks.append(dict(cam=dict(R=self.V.R, t=self.V.pos, f=self.V.fx), mask=t["mask"], hidden=self.am | o, other=o & ~self.am, off=.0025))
        for n in range(stops):
            t = self.world[name]; L = self.free_path((self.look_pose(t, None, used, .19 - .03 * n) or (self.look_pose(t, X, used, .19 - .03 * n) if X is not None else []))[:20])
            if L is None:
                if not n: return "the wrist camera cannot get a free view of it from where the arm can reach"
                break
            r = self.mv.play(L, f"wrist look {n + 1}") or self.mv.settle() or self.mv.hold(.8)
            if r: raise Bad(r)
            rgb, C, _ = self.wrist.look(np.degrees(self.mv.now()), self.arm.frame("wrist")); I = self.save_wrist(rgb)
            if rgb.mean() < DARK: raise Bad(f"TOO DARK: the wrist camera sees almost nothing ({I}). Nothing was gripped. A person has to switch the light on")
            hand = self.hand_in(C, self.mv.now()); c = t["P"].mean(0) + self.up - C["t"]; used.append(c / np.linalg.norm(c))
            try:
                if n: M = outlines(self.seg, rgb, self.names(), hand, .8)
                else:
                    w = measure(rgb, C, self.tz, self.seg, self.molmo, self.names(), hand, side=False); M = w["M"]; _, out, rep = join(self.V, [dict(name=k, mask=self.world[k]["mask"], sure=self.world[k]["sure"]) for k in K], [w])
                    for r in rep:
                        k = r["match"]
                        if k and len(S := solid(out[K.index(k)], 0.)) >= 6: self.world[k].update(P=out[K.index(k)], S=S + self.up, near=True)
                        if r.get("thing") == name: deep, eye = r["raw"], view(C)["t"]
                        if k == name: said.append(f"phone and wrist agree within {r['apart_mm']:.0f} mm")
            except RuntimeError as e: said.append(f"{I} not used: {e}"); continue
            b = which(self.world[name]["P"], view(C), [m for _, m in M])
            if b is None: said.append(f"not recognised in {I}"); continue
            o = np.any([np.zeros(hw, bool)] + [m for j, (_, m) in enumerate(M) if j != b], 0); looks.append(dict(cam=view(C), mask=M[b][1], hidden=hand | o, other=o & ~hand, off=.0015))
        t = self.world[name]
        if len(looks) > 1:
            P, fit, shift = self.outlines_to_points(looks, t["P"])
            if fit > .85:
                cells = lowest(P, looks)                                        # as the outlines alone give it: the depth below hollows it, and can take a cap or a piece of a rim away
                top = P[:, 2].max(); good = False
                if len(deep) > 30:
                    deep, f, share = fit_depth(deep, eye, P); seen = np.vstack([deep, t["P"]]) if t["sure"] else deep; good = share > .7; P = shell(hollow(P, deep), seen) if good else P; said.append(f"depth scaled by {f:.2f} to fit them, {100 * share:.0f} % of it does")
                if not good and len(cells) >= 30:                                 # no depth to say where its top is: outlines alone make a thing rise like a wedge towards the phone (a 36 mm cube became 60 mm high, and the hand closed above it)
                    P = cells
                    if top - P[:, 2].max() > .004: said.append(f"height taken from the outlines: {mm(P[:, 2].max()):.0f} mm")
                S = coarse(P, CELL); P = skin(P); self.world[name] = dict(t, P=P, S=S + self.up, near=True, seen=dict(cells=cells, looks=looks, at=P.mean(0))) if len(S) >= 6 else t; said.append(f"{len(looks)} outlines fit together to {100 * fit:.0f} %" + (f" with the phone's picture moved by {shift[0]} {shift[1]} pixels" if any(shift) else ""))
            else: said.append(f"the outlines do not fit together ({100 * fit:.0f} %), so depth alone is used")
        self.k.set_obstacles(self.obstacles()); return f"looked {len(used)} times from above: " + "; ".join(said)

    def outlines_to_points(self, looks, about):
        """-> (cells, how well they explain the worst picture, pixels the phone's picture had to be moved: it slips a little now and then)"""
        def fit(s, cell=.002):
            K = [dict(k) for k in looks]; [k.pop("grown", None) for k in K]
            if any(s) and t0: K[0] = dict(K[0], mask=np.roll(K[0]["mask"], s[::-1], (0, 1)), hidden=np.roll(K[0]["hidden"], s[::-1], (0, 1)), other=np.roll(K[0]["other"], s[::-1], (0, 1)))
            P = carve(K, about, cell=cell); c = [covers(P, k) for k in K] if len(P) else [0]; return P, min(c), sum(c)
        t0 = looks[0]["cam"]["f"] == self.V.fx; P, worst, _ = fit((0, 0)); best = (0, 0)
        if t0 and len(looks) > 2 and worst < .95:                                         # three pictures or more: enough to tell a moved phone from a wrong outline
            for step in (6, 3):
                best = max(((best[0] + a * step, best[1] + b * step) for a in (-1, 0, 1) for b in (-1, 0, 1)) if step == 3 else ((a * step, b * step) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2)), key=lambda s: (round(fit(s, .005)[2], 2), -abs(s[0]) - abs(s[1])))
            if any(best):
                Q, w, _ = fit(best)
                if w > worst + .03: return Q, w, best
        return P, worst, (0, 0)

    def save_wrist(self, rgb):
        from PIL import Image
        return self.save(Image.fromarray(rgb))

    # ---------------------------------------------------------------- what the hand holds
    def near(self, P): return [k for k, t in self.world.items() if len(t["S"]) and np.linalg.norm(t["S"][:, :2] - P[:2], axis=1).min() < .032]

    def rise_and_look(self, before, P0, felt):
        """after closing, always: a little up, then look -> what peek() says. What the fingers do not feel is looked at once more, a little higher up, and compared
        with the look just before: a thing may settle in the fingers on the first bit of the way, after that it must not move any more"""
        saw = now = None
        for n in range(2):
            if n and felt and not self.mv.unfelt: break
            P1, p1, t1 = self.k.pose(self.mv.q); near = tuple(self.near(P1)); r = "no way up"
            for dp in (0, -10, 10):
                L, ok = self.k.line(self.mv.q, (P1 + [0, 0, PEEK], p1 + dp, t1))
                if not ok: continue
                try: r = self.mv.play(L, "a little up, to look", near, slow=.5) or self.mv.hold(.4) or self.mv.settle()
                except Refused as e:
                    if "person" in str(e) or "LOST" in str(e): raise
                    continue
                if r: raise Bad(r + ". " + self.pose_txt())
                break
            if r: break
            saw, now = self.peek(before, P0)
            if saw: break
            before = now or before
        return saw, now or before

    def still_there(self):
        """what the fingers do not feel is looked at after every move: held, it is still at the same place in the wrist picture -> False if it is surely gone"""
        b = self.held.get("view") if self.held else None; now = self.by_the_fingers(np.zeros((0, 3)), b) if b else None
        if b is None or now is not None and ((b["mask"] & now["mask"] & ~b["hide"]).sum() > .5 * (b["mask"] & ~b["hide"]).sum()): return True
        return False

    def take(self, name):
        """the gripped thing now moves with the hand"""
        T = self.T(); L = (self.world[name]["S"] - T[:3, 3]) @ T[:3, :3]; b = L[(np.abs(L[:, 0]) < .010) & (np.abs(L[:, 2]) < .015)]
        if not self.dry and len(b): L[:, 1] -= np.clip(np.percentile(b[:, 1], 5), -.025, .025)                            # the closing finger pushes it against the fixed one
        W = T[:3, 3] + L @ T[:3, :3].T; W[:, 2] += max(0., self.tz - few(W[:, 2])); L = (W - T[:3, 3]) @ T[:3, :3]                          # it stood on something, so it cannot be inside the table
        c = self.box(W)[0]; self.held = dict(name=name, thing=self.world.pop(name), foot=T[:3, :3].T @ (np.r_[c, W[:, 2].min()] - T[:3, 3])); self.k.set_obstacles(self.obstacles()); self.k.at_grip = [self.mv.now(), self.mv.q]; self.k.set_held(L, T[:3, :3].T @ [0, 0, 1.])

    def held_pose(self): T = self.T(); W = self.k.held_at(self.mv.now()); return T, T[:3, 3] + T[:3, :3] @ self.held["foot"], float(np.partition(W[:, 2], 4)[4])
    def air_at(self, q): W = self.k.held_at(q); return float(np.partition(W[:, 2] - self.k.heights.at(W[:, :2]), 4)[4])
    def air(self): return self.air_at(self.mv.now())
    def under_held(self): return self.held_pose()[2] - self.air()

    def held_txt(self):
        if not self.held: return ""
        if not self.mv.grasping(): self.lose(); return " The fingers are now closed on nothing: what they held is gone."
        T, b, low = self.held_pose(); g = self.k.pose(self.mv.now())[0]; e = 1e3 * (b - g); f = lambda v, p, n: f"{abs(v):.0f} mm {p if v > 0 else n}"; air = mm(self.air()); on = "the thing" if self.under_held() > self.tz + .006 else "the table"; tilt = np.degrees(np.arccos(np.clip((T[:3, :3] @ self.k.up)[2], -1, 1)))
        return f"\nHeld thing (worked out from the grip and the joints, NOT seen): the middle of its underside is at {FMT(b - self.up)}, that is {f(e[0], 'farther', 'nearer')} (x) and {f(e[1], 'left', 'right')} (y) of the hand; tilted {tilt:.0f} deg from how it lay; its lowest part is at z={mm(low - self.tz):.0f} mm, " + (f"{air:.0f} mm of air above {on} below it: letting go here drops it." if air > 1e3 * V.HIGH else f"about {max(air, 0):.0f} mm above {on} below it.") + (f" Seen from above, {self.carrier_txt(o)}." if (o := self.carrier(self.k.held_at(self.mv.now()))) else "")

    def lose(self): self.held = None; self.mv.firm = None; self.mv.unfelt = False; self.k.set_held()

    def jaw_in(self, C, q):
        """where the hinged finger covers the wrist picture"""
        import mujoco
        k, hw, out = self.k, (480, 640), np.zeros((480, 640), np.uint8); m, d = k.m, k.d; d.qpos[k.qa[:5]] = q; d.qpos[k.qa[5]] = jaw_rad(self.mv.grip_reading()); mujoco.mj_kinematics(m, d)
        for g in range(m.ngeom):
            if m.body(m.geom_bodyid[g]).name != "moving_jaw" or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
            i = m.geom_dataid[g]; X = (d.geom_xpos[g] + m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]][::7] @ d.geom_xmat[g].reshape(3, 3).T - C["t"]) @ np.asarray(C["R"]); X = X[X[:, 2] < -.012]
            if len(X) < 12: continue
            u = np.clip(np.c_[hw[1] / 2 - C["f"] * X[:, 0] / X[:, 2], hw[0] / 2 + C["f"] * X[:, 1] / X[:, 2]], -4000, 4000).astype(np.int32)
            for s in np.array_split(np.argsort(X[:, 2]), 6): cv2.fillConvexPoly(out, cv2.convexHull(u[s]), 1)
        return cv2.dilate(out, np.ones((13, 13))) > 0

    def hand_in(self, C, q):
        """what the hand hides in a wrist picture: the two fingers where the joints say they are, and not the space between them. (A fixed box round both stood here until 24 Dec. It
        hid the very place that matters: the arm closed beside a ball of yarn six times and believed each time that it was in the right place.)"""
        import mujoco
        k, hw = self.k, (480, 640); out = np.zeros(hw, np.uint8); m, d = k.m, k.d; d.qpos[k.qa[:5]] = q; d.qpos[k.qa[5]] = jaw_rad(self.mv.grip_reading()); mujoco.mj_kinematics(m, d)
        for g in range(m.ngeom):
            if m.body(m.geom_bodyid[g]).name not in ("gripper", "moving_jaw") or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
            i = m.geom_dataid[g]; X = (d.geom_xpos[g] + m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]] @ d.geom_xmat[g].reshape(3, 3).T - C["t"]) @ np.asarray(C["R"]); F = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]; F = F[(X[F][:, :, 2] < -.012).all(1)]; z = np.minimum(X[:, 2], -.008)
            for f in np.clip(np.c_[hw[1] / 2 - C["f"] * X[:, 0] / z, hw[0] / 2 + C["f"] * X[:, 1] / z][F], -3000, 3000).astype(np.int32): cv2.fillConvexPoly(out, f, 1)
        return (cv2.dilate(out, np.ones((13, 13))) > 0) | self.wrist.blank

    def near_outlines(self, rgb, want, hide, largest):
        """The outlines in a picture from close by. want: where the thing should be in it, by its measured shape and by the picture before; hide: the hand"""
        found = self.seg(rgb, self.names(), FAINT); L = [(s, m) for n in found for s, m in found[n]]; want = [w & ~hide for w in want if (w & ~hide).sum() > 200]; fit = lambda m: max(((m & w).sum() / max(((m & ~hide) | w).sum(), 1) for w in want), default=0.)
        sure = max((fit(m) for s, m in L if s >= .5), default=0.); f, k = max(((fit(m), k) for k, (s, m) in enumerate(L) if s < .5), default=(0., None))
        if k is not None and f >= max(LIKE, sure + .1): m = L[k][1]; found = {n: [(max(s, .5) if x is m else s, x) for s, x in v] for n, v in found.items()}; self.faint += 1
        return [m for _, m in outlines(lambda *_: found, rgb, self.names(), np.zeros(rgb.shape[:2], bool), largest)]

    def expected(self, C, P, hw):
        """where points of a thing (base frame) are in a picture, as one patch"""
        i, ok = pixels(C, P, hw); m = np.zeros(hw, np.uint8); m[i[ok, 1], i[ok, 0]] = 1; return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25))) > 0

    def by_the_fingers(self, P, was=None):
        """A wrist picture of what is at the fingers. P: its points (base frame) if it had not moved, was: the same from before the hand rose -> dict, or None if it is not recognised"""
        if self.wrist is None or self.dry: return None
        q = self.mv.now(); rgb, C, _ = self.wrist.look(np.degrees(q), self.arm.frame("wrist")); file = self.save_wrist(rgb); hide = self.wrist.hand | self.jaw_in(C, q); T = self.T(); hw = rgb.shape[:2]; want = [self.expected(C, P, hw)] + ([was["mask"]] if was else [])
        M = [x for x in self.near_outlines(rgb, want, hide, .9) if (x & hide).sum() < .93 * x.sum()]; fit = lambda x: max((x & w & ~hide).sum() / max(((x | w) & ~hide).sum(), 1) for w in want); best = max(M, key=fit, default=None)
        return None if best is None or fit(best) < .2 else dict(mask=best, cam=C, hide=hide, grip=T[:3, 3] + T[:3, :3] @ [0, .005, 0], file=file)

    def peek(self, before, P):
        """The hand has risen a little since `before`: has the thing come along? -> True, False, None (cannot be told); this look"""
        now = self.by_the_fingers(P, before) if before else None
        return (None, None) if now is None else (edges.came_along(before["mask"], before["cam"], now["mask"], now["cam"], before["hide"] | now["hide"], before["grip"]), now)

    def fell(self):
        """after a slip: says where it was lost and what the phone sees there now"""
        P, H = self.k.pose(self.mv.now())[0] - self.up, None
        if self.held is not None: H = mm(max(self.air(), 0.))
        self.lose(); old = set(self.world); s = "LOST: it slipped out of the fingers" + (f" about {H:.0f} mm above what was below it" if H is not None else "") + f", with the hand at {FMT(P)}. The arm stopped there and holds NOTHING. "
        try: self.see(); new = sorted(((np.linalg.norm(t["c"][:2] - P[:2]), k) for k, t in self.world.items() if t["now"] and t["sure"] and k not in old))
        except (RuntimeError, OSError): return s + "The models did not answer, so it was not looked for yet. "
        except Bad as e: return s + f"It was not looked for yet: {e}. "
        return s + (f"Something that was not there before lies at {FMT(self.world[new[0][1]]['c'])}. " if new and new[0][0] < .12 else "Where it lies cannot be told well with the arm in the way: send the arm home and look. ")

    def release(self):
        """What was held is part of the world again, where the joints say it is, until a camera sees it."""
        W = self.k.held_at(self.mv.now()); k = self.held["name"]; t = self.held["thing"]; self.lose(); self.world[k] = dict(t, P=W - self.up, S=W, mask=None, now=False, put=True, seen=None, near=False, sure=True, c=np.median(W - self.up, 0)); self.k.free.add(k)

    def step_clear(self): return super().step_clear()

    def carrier(self, W, name=None):
        """what the points W stand on or hang over -> (its name, how far its middle is from theirs: dx, dy, how far their middle is inside its edge; metres), or None for the table"""
        c = self.box(W)[0]; low = float(np.partition(W[:, 2], 4)[4]); best = None
        for k, t in self.world.items():
            S = t["S"]; top = float(np.percentile(S[:, 2], 95))
            if k == name or top < self.tz + .012 or top > low + .015: continue                   # flat on the table, or beside the thing and not below it
            d = cv2.pointPolygonTest(cv2.convexHull(1e3 * S[:, :2].astype(np.float32)), tuple(float(v) for v in 1e3 * c), True) / 1e3
            if d > -.012 and (best is None or top > best[0]): m = self.box(S)[0]; best = top, k, m - c, d
        return best and best[1:]

    def carrier_txt(self, o):
        n, e, d = o; return f"the middle of the thing below it is {1e3 * np.hypot(*e):.0f} mm from its own middle ({1e3 * e[0]:+.0f} in x, {1e3 * e[1]:+.0f} in y)"

    def placed(self, name):
        """After letting go: straight out, a picture, and does the thing stand where the hand left it? Told in the reply, so that nothing is built on a thing that has fallen or hangs over
        (24 Dec: a block was swept off a stack and nobody noticed for eight minutes; later one was put on another that hung half over its edge)"""
        if r := self.leave(.03): raise Bad(r)
        W = self.world[name]["P"] + self.up; o = self.carrier(W, name); say = "" if o is None else f" It was put on another thing; {self.carrier_txt(o)}." + (" WARNING: it hangs far over the edge there and may fall. Put nothing on it; set it right first." if o[2] < .4 * self.box(self.world[o[0]]["S"])[2] / 2 else "")
        cam = dict(R=np.asarray(self.camera["R"], float), t=np.asarray(self.camera["t"], float), f=self.camera["f"]); rgb, am = self.arm.frame("top").copy(), self.arm_mask(); M = [m for _, m in outlines(self.seg, rgb, self.names(), am)]
        def fit(d):
            w = self.expected(cam, W + [d[0], d[1], 0.], am.shape) & ~am; return 0. if w.sum() < 60 else max(((w & m).sum() / (w | m).sum() for m in M), default=0.)
        if (self.expected(cam, W, am.shape) & am).mean() > .5 * self.expected(cam, W, am.shape).mean(): return say + " The arm hides it from the phone: send it home and look whether it stands there."
        v, d = fit((0., 0.)), (0., 0.)                                         # where it should be comes first: along the phone's line of sight a thing further down looks the same as this one a bit further away
        if v < AGREES - .1: v, d = max((fit(d) - .8 * np.hypot(*d), tuple(d)) for d in [(x, y) for x in np.arange(-.03, .031, .006) for y in np.arange(-.03, .031, .006)])
        far = 1e3 * np.hypot(*d); self.log.write(json.dumps(dict(placed=name, fit=round(float(v), 2), beside=[round(1e3 * x) for x in d])) + "\n")
        if v < AGREES - .1 or far > 25: self.world[name]["put"] = False; return say + " WARNING: the phone does NOT see it standing where it was let go. It has probably fallen or been pushed. Look at the top picture before doing anything else."
        return say + (" The phone sees it standing where it was let go." if far < 9 else f" The phone sees it standing, {far:.0f} mm beside where the hand let go ({1e3 * d[0]:+.0f} in x, {1e3 * d[1]:+.0f} in y).")

    def low_at(self, q): return float(np.partition(self.k.held_at(q)[:, 2], 4)[4])

    met = None                                                                  # height at which the last way down met something

    def until_it_meets(self, height, T1, allow=()):
        """Down to T1, 2 mm at a time, until something carries the hand or what it holds. The motors have no integral part: friction and weight keep the real hand 5 to 10 mm behind
        the command, and before it breaks loose it does not move at all. So paths are checked where the hand really is, and contact is what table.Touch says, not merely lagging behind.
        height(q): metres. -> "touch", None (arrived, or it may not go lower), or why it was stopped"""
        mv, k = self.mv, self.k; say, mv.say, self.met = mv.say, lambda *a: None, None; q0 = mv.now(); mv.trim = mv.q + mv.trim - q0; mv.q = q = q0; P, p, t = k.pose(q0); D = np.asarray(T1[0], float) - P; dp, dt = T1[1] - p, (T1[2] - t + 180) % 360 - 180; feel = table.Touch(height(q0))
        N = max(1, int(np.ceil(max(abs(D[2]) / .002, np.linalg.norm(D) / .006, abs(dp) / 2, abs(dt) / 2) - 1e-6))); L, ok = k.line(q0, T1); goal = height(L[-1]) if ok else -9.
        try:
            for n in range(1, N + 9):
                L, ok = k.line(q, (P + D * n / N, p + dp * min(n / N, 1), t + dt * min(n / N, 1))); a = mv.now()
                if not ok or height(a) <= goal + .0007: return None
                mv.check([a, a + L[-1] - q], None, allow, start=False)
                r = mv.stream(q + (L[-1] - q) * np.linspace(.1, 1, 10)[:, None], np.full(10, mv.g))
                if r: return None if "too close to the table" in r else r
                q = L[-1]
                if feel.add(height(q), height(mv.now()), self.arm.g.sens.load, self.held is not None and self.air() < .008): self.met = feel.where(); return "touch"
        finally: c = mv.q + mv.trim; mv.q = np.clip(mv.now(), k.lo, k.hi); mv.trim = np.clip(c - mv.q, -.2, .2); mv.say = say
        return None

    def set_down(self):
        """Before the fingers open the held thing has to stand, and that is felt. Heights are only worked out: a tower measured 13 mm too high, and a table taken to be 12 mm too low,
        each let a block fall from up there, and the opening finger flung it away (24 Dec). So the hand goes down until something carries the thing."""
        gap = self.air(); low = lambda: self.held_pose()[2]
        if gap > V.HIGH: raise Bad(f"not let go: the held thing hangs {mm(gap):.0f} mm above what is below it and would fall. Lower it first (its lowest part to within 5 mm). To drop it on purpose: grip open drop")
        if self.dry: return None
        P, p, t = self.k.pose(self.mv.q); allow = tuple(self.near(P)); trim = self.mv.trim.copy(); h = low()
        try: r = self.until_it_meets(self.low_at, (P - [0, 0, max(gap, 0.) + DEEPER], p, t), allow)
        except Refused as e:                                                    # the fingers are at the table: lower than this nothing can stand
            if "person" in str(e) or "LOST" in str(e): raise
            r = None
        if r not in (None, "touch"): return r
        d = mm(h - low()); self.mv.say(f"  set down: {d:.0f} mm lower " + (f"it stands ({mm(gap):.0f} mm were worked out)" if r else "nothing was felt under it")); return self.mv.relax(trim)

    def lower(self, T1, what, allow):
        """Lowers a held thing: high up like any other move, the last bit by feel. -> "touch" or None"""
        P, p, t = T1; q = self.k.solve(P, p, t, self.mv.q, seeds=2)[0]; up = V.NEAR - self.air_at(q)
        if up <= 0: self.go(T1, what, allow, slow=.5); return None
        W = self.k.held_at(q); low = float(np.partition(W[:, 2], 4)[4])
        if self.held_pose()[2] - low > up + .003: self.go((P + [0, 0, up], p, t), what + ", first part", allow, slow=.5)
        elif r := self.mv.settle(): raise Bad(r + ". " + self.pose_txt())
        trim = self.mv.trim.copy(); self.mv.say(f"  PATH {what}, last part: until it meets something"); r = self.until_it_meets(self.low_at, T1, allow)
        if r == "touch": r = self.mv.relax(trim) or r
        if r and r != "touch": raise Bad(r + ". " + self.pose_txt())
        return r

    # ---------------------------------------------------------------- the last centimetres, by sight
    def glance(self, name):
        """Another wrist picture on the way down, judged together with those before it. -> how far the thing really is beside where it was believed to be, across the line of sight
        (metres, base frame), or None if it was not recognised. The camera sits on the hand, so errors of the joints cancel out."""
        rgb, C, _ = self.wrist.look(np.degrees(self.mv.now()), self.arm.frame("wrist")); self.save_wrist(rgb); hand, t = self.hand_in(C, self.mv.now()), self.world[name]; k = t.get("seen"); want = ([self.expected(C, self.up + k["cells"] + t["P"].mean(0) - k["at"], rgb.shape[:2])] if k else []) + [y["it"] for y in self.pics[-1:] if y.get("it") is not None]
        self.pics.append(dict(cam=C, hand=hand, M=self.near_outlines(rgb, want, hand, .985)))         # close up a thing may fill nearly the whole picture; whether it is the thing is judged by how well its outline fits
        t, self.seen_fit = self.world[name], 0.; k = t.get("seen")
        if k is None: return None
        x = self.up + t["P"].mean(0) - k["at"]; Y = [dict(y, cam=dict(y["cam"], t=y["cam"]["t"] - x)) for y in self.pics[-5:]]; e, self.seen_fit = edges.agree(k["cells"], k["looks"], Y)
        if e is not None:                                                       # what these pictures see past is not part of it
            o = k["at"] - t["P"].mean(0); c, p, s = (edges.shown(A + e, Y) for A in (k["cells"], t["P"] + o, t["S"] - self.up + o))
            if not p.all() and p.sum() > 30 and s.sum() > 6: P = t["P"][p]; self.cut += 1 - p.mean(); self.world[name] = dict(t, P=P, S=t["S"][s], seen=dict(k, cells=k["cells"][c], at=P.mean(0) + o))
        return e

    def holds(self, name, G, R):
        """the score to be expected of closing with the grip point at G"""
        t = self.world[name]; return edges.sturdy(np.vstack([t["P"] + self.up, t["S"]]), G - R[:, 1] * V.REF, R, gap_of(self.mv.grip_reading()), self.odds)

    def set_right(self, name, pitch, turn, gone):
        """At the closing place, fingers still open: look, score the grip there, and if a small move makes it clearly better, make it (backing off first) and look again.
        -> (score or None if the thing was not recognised, way gone, what was done)"""
        said, s = [], None
        if self.wrist is None or self.dry: return s, gone, said
        for n in range(3):
            e = self.glance(name)
            if e is None: s = None; said.append("not recognised at the closing place"); break
            e = e * min(1, .010 / max(np.linalg.norm(e), 1e-9)); t = self.world[name]; self.world[name] = t = dict(t, P=t["P"] + e, S=t["S"] + e); self.k.set_obstacles(self.obstacles()); T = self.T(); H, R = T[:3, 3], T[:3, :3]; op = gap_of(self.mv.grip_reading()); W = np.vstack([t["P"] + self.up, t["S"]])
            places = [W + d for d in OFF * np.array([(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)])]; s = float(np.mean([edges.score(p, H, R, op) for p in places])); m = edges.mend(places, H, R, op, self.tz + .005); said.append(f"score {s:.2f}")
            if n == 2 or m["score"] < s + edges.BETTER: break
            if self.lift_for_closing(self.k.solve(m["H"] + m["R"][:, 1] * V.REF, pitch, turn + m["turn"], self.mv.q, seeds=1)[0]): said.append("the better place is too low to close there"); break
            back = .030 if m["move"][:2].any() or m["turn"] else 0.; a = R[:, 2]; G = m["H"] + m["R"][:, 1] * V.REF; turn2 = turn + m["turn"]; way = []
            try:
                go, q = [], self.mv.q
                for X, t2 in ([(self.k.pose(q)[0] - a * back, turn), (G - a * back, turn2)] if back else []) + [(G, turn2)]:         # all of it is worked out before the first step
                    L, ok = self.k.line(q, (X, pitch, t2)); go.append((X, t2, L))
                    if not ok: raise Refused("out of reach")
                    q = L[-1]
                self.mv.check(sum((L for _, _, L in go), []), None, (), target=name)
                for X, t2, L in go:
                    r = self.mv.play(L, "setting the hand right", slow=.6, target=name) or self.mv.settle(); way = way + L if t2 == turn2 or not back else [L[-1]]
                    if r: raise Refused(r)
                    if np.linalg.norm(self.k.pose(self.mv.now())[0] - X) > V.LANDED / 1e3: raise Refused("a finger probably came down on it")
            except Refused as e:
                if "person" in str(e) or "LOST" in str(e): raise
                said.append(f"a better place was not reached: {e}"); s = 0. if way else s; gone = way or gone; break
            said.append("moved {:.0f} mm across the fingers, {:.0f} mm beside them, {:.0f} mm deeper".format(*(1e3 * m["move"][[1, 0, 2]])) + f", turned {m['turn']:.0f} deg"); gone = way if back else gone + way; turn = turn2
        return s, gone, said

    def between(self, name):
        """Would closing now hold it well? (world.touch) -> (yes or no, mm of finger past its top, why not)"""
        T = self.T(); t = self.world[name]; L = (np.vstack([t["S"], t["P"] + self.up]) - T[:3, 3]) @ T[:3, :3]; open_ = gap_of(self.mv.grip_reading()); L = L[(np.abs(L[:, 0]) < .008) & (L[:, 2] < TIP)]
        if ((L[:, 1] < -.004) & (L[:, 1] > -.016) & (L[:, 2] < 0)).sum() > 16: return False, 0., "the fixed finger is on it, not beside it"
        if ((L[:, 1] > 0) & (L[:, 1] < open_)).sum() < 6: return False, 0., "nothing is between the fingertips yet"
        both, bite = touch(L, open_); return both >= PATCH, bite, f"both fingers would touch it over only {both:.0f} mm"

    def lift_for_closing(self, q):
        """how much higher (metres) the hand has to be for the hinged finger, which swings lower while it closes, not to scrape the table"""
        return max(0., IK.SWING + .0005 - min(self.k.clearance(q, j)["finger"] for j in (0., jaw_rad(self.mv.g) / 2)))

    def higher(self, name, pitch):
        """Corrections on the way down can end where the guard forbids closing (too near the table). Then the hand goes up by as little as it takes. -> None, or why it cannot close here"""
        g = getattr(self.arm, "g", None)
        if g is None or self.dry: return None
        def no(q): s = g.cmd.copy(); s[:5] += self.k.reading(q) - self.k.reading(self.mv.q); return g.geo.check_path([np.r_[s[:5], x] for x in np.linspace(s[5], 0., 15)])      # just what the guard will look at: the angles sent to the motors, from open to shut
        why = no(self.mv.q)
        if not why: return None
        P, _, turn = self.k.pose(self.mv.q)
        for up in (.002, .004, .006, .008, .011):
            L, ok = self.k.line(self.mv.q, (P + [0, 0, up], pitch, turn))
            if not ok or no(L[-1]): continue
            try: r = self.mv.play(L, f"{mm(up):.0f} mm higher, so that it may close", slow=.6, target=name) or self.mv.settle()
            except Refused as x:
                if "person" in str(x) or "LOST" in str(x): raise
                return str(x)
            if r: raise Bad(r)
            return None if self.between(name)[1] >= PATCH or self.between(name)[0] else "higher up the fingers would not reach far enough over it"
        return why

    def descend(self, name, P, pitch, turn, a):
        """From in front of the thing to round it: go a step, look, correct sideways, ask whether it can be gripped. Ends when it can, or when the hand can go no further.
        -> (joint paths gone, for the way back; None or why it stopped; what was seen)"""
        gone, seen, move, short, self.pics, self.cut = [], [], np.zeros(3), 0., [], 0.; R = self.T()[:3, :3]; first = self.holds(name, P, R)
        for left in (.032, .016, 0., -.004, -.008):
            e = self.glance(name) if self.wrist is not None and left > -.001 else None
            if e is not None:
                e -= a * (e @ a); e *= min(1, .010 / max(np.linalg.norm(e), 1e-9)); move = move + e; seen.append(f"{mm(np.linalg.norm(e)):.0f}"); t = self.world[name]; self.world[name] = dict(t, P=t["P"] + e, S=t["S"] + e); self.k.set_obstacles(self.obstacles())
                if self.cut > .02 and first >= POOR > self.holds(name, P + move, R): return gone, "the pictures on the way down show nothing where the fingers would close: it is shorter or lower there than it was measured", seen
            G = P + move - a * left
            if left < 0 and self.between(name)[0] and short < 2.5: break                                             # far enough
            L, ok = self.k.line(self.mv.q, (G, pitch, turn))
            if ok and left == 0 and (up := self.lift_for_closing(L[-1])): G = G + [0, 0, up]; move = move + [0, 0, up]; L, ok = self.k.line(self.mv.q, (G, pitch, turn))
            if not ok or left < 0 and min(self.k.clearance(L[-1], j)["finger"] for j in (0., jaw_rad(self.mv.g) / 2)) < IK.SWING: break      # deeper, the closing finger would scrape the table
            try: r = self.mv.play(L, f"to the thing, {mm(left):.0f} mm to go", slow=.6, target=name)
            except Refused as x:
                if "person" in str(x) or "LOST" in str(x): raise
                if left > 0: return gone, str(x), seen
                r = x
                for up in (.002, .004, .006, .008) if left == 0 else ():                            # a correction may point a little too low: then stay that much higher
                    L, ok = self.k.line(self.mv.q, (G + [0, 0, up], pitch, turn))
                    if not ok: continue
                    try: r = self.mv.play(L, f"to the thing, {mm(up):.0f} mm higher than planned", slow=.6, target=name); G = G + [0, 0, up]; move = move + [0, 0, up]; break
                    except Refused as y:
                        if "person" in str(y) or "LOST" in str(y): raise
                        r = y
                if isinstance(r, Refused): self.say(f"  no further down: {r}"); break               # the table or a neighbour ends the way down
            gone += L; r = r or self.mv.settle(); short = mm(np.linalg.norm(self.k.pose(self.mv.now())[0] - G))
            if r: return gone, r, seen
            if short > V.LANDED: return gone, f"the hand stopped {short:.0f} mm away from the grip position: a finger probably came down on the thing", seen
        return gone, None, seen

    # ---------------------------------------------------------------- gripping
    def meant(self, u, v, name, X):
        """A pixel is a line of sight, not a place: the part meant is where that line first meets the measured shape (depth alone blurs across edges, so a rim would come out far behind)"""
        hit = first_hit(self.V.pos, self.V.R @ [(u - 320) / self.V.fx, -(v - 240) / self.V.fx, -1.], self.world[name]["S"] - self.up); return X if hit is None else hit

    def rate(self, t, G):
        """gives every planned grip its score (edges.sturdy), less where a picture taken already shows nothing between the fingertips, and less for a hand angle that has failed about there -> the best one"""
        W = np.vstack([t["P"], t["S"] - self.up]); k = t.get("seen"); L = [(l["cam"], l["mask"] | l["hidden"], k["at"] - t["P"].mean(0)) for l in k["looks"]] if k else []
        L += [(y["cam"], y["it"] | y["hand"], self.up) for o in self.fails if np.linalg.norm(o["at"] - t["P"].mean(0)) < .015 for y in o["pics"]]       # and those on the way down in the tries before, if it still stands there
        bad = [o for o in self.fails if np.linalg.norm(o["at"] - t["P"].mean(0)) < .03]
        for g in G:
            R = self.k.R(g.pitch, g.turn, -g.q1[0]); H = g.P - R[:, 1] * V.REF; f = edges.seen_there(L, W, H, R, g.g); again = any(np.linalg.norm(o["H"] - self.up - H) < .05 and edges.apart(R, o["R"]) < OTHER / 2 for o in bad)
            g.sturdy = edges.sturdy(W, H, R, g.g, self.odds) * (1. if f >= .5 else f) * (.3 if again else 1.)
        return max((g.sturdy for g in G), default=0.)

    def elsewhere(self, t, ik, cloud, want, least):
        """better places on the same thing, for the planner to choose from: it knows what the thing is for, this only knows where fingers hold -> [(score, point)], best first"""
        out = []
        for _, x in places(ik, t["P"], want)[:9]:
            if any(np.linalg.norm(x - o[1]) < .02 for o in out): continue
            v = self.rate(t, grips(ik, x, cloud[np.linalg.norm(cloud - x, axis=1) < .2], want=want, k=3)[0])
            if v >= least: out.append((v, x))
        return sorted(out, key=lambda o: -o[0])[:3]

    def guard_says(self, Q, opening):
        """asks the guard beforehand what it would refuse on this path, and when the fingers close at its end -> reason or None"""
        g = getattr(self.arm, "g", None)
        if g is None: return None
        P = [np.r_[self.k.reading(q), opening] for q in Q]; return g.geo.check_path(P) or g.geo.check_path([np.r_[P[-1][:5], x] for x in np.r_[20., np.linspace(20., opening, 6), np.linspace(opening, 1., 8)]])          # it excuses what is wrong at the start, so start half closed

    def offer(self, x):
        """the offer made just now of better places on a thing, if x is on that thing and nothing has moved since; else None"""
        o = self.offered; return o if x is not None and o and o["world"] is self.world and np.array_equal(o["q"], self.mv.q) and time.time() - o["t"] < 90 and np.linalg.norm(self.world[o["name"]]["P"] - x, axis=1).min() < .02 else None

    def know(self, u, v):
        """finds the thing at a pixel and measures it from near by -> name, thing, point meant, what was done"""
        self.see(); u, v = self.snap(u, v); t = None if self.am[int(v), int(u)] else self.uncover(u, v)
        if self.am[int(v), int(u)]: raise Bad("that pixel is on the robot; send it home first")
        if t is None: raise Bad("nothing that stands on the table was recognised at that pixel. Look again and aim at the middle of the thing. If it is there but not recognised, use find with a short name for it first")
        name = t["name"]; X = self.V.backproject(u, v, win=1); X = X if X is None else self.meant(u, v, name, X); note = self.look_closer(name, X); t = self.world[name]; return name, t, X, note

    def back_off(self, L, above, trim, name, why):
        try: super().back_off(L, above, trim, name, why)
        except Bad as e:
            if self.stop_hit(): raise
            if "did not work either" in str(e):                                 # it still leaned on something: stop pressing altogether, then straight up a little, then back
                for d in (.012, .025, None):                                    # the guard locks the arm at the second stall in ten minutes: so it ends at the first resistance
                    P, p, t = self.k.pose(self.mv.now()); Q, ok = (self.k.line(self.mv.now(), (P + [0, 0, d], p, t)) if d else ([above], True))
                    try: r = (self.mv.relax(np.zeros(5)) or self.mv.play(Q, "clear of it", (name,), slow=.5)) if ok else "out of reach"
                    except Refused as x: r = str(x)
                    if r: break
                if r or self.stop_hit() or self.mv.settle(): raise
                e = str(e)[:str(e).index("Moving back up")] + "The hand has moved back up. The thing may have been pushed: send the arm home and look again. " + self.pose_txt()
            raise Missed(str(e)) from None

    def stalls(self):
        """how often the safety guard has stopped the arm because it pushed against something (it forgets after ten minutes, and locks the arm at the second)"""
        return len(getattr(getattr(self.arm, "g", None), "_stalls", ()))

    def grasp(self, u, v, want=60, lift=60, at=None):
        """grips the thing at a pixel, or at a place on it. After a miss the hand stays in front of it, works out where the thing may be instead, and tries again"""
        self.odds, known, tale, stalls, self.turned = None, None, [], self.stalls(), []
        try:
            for n in range(TRIES):
                self.tried = None
                try: return self.once(u, v, want, lift, at, known) + (f"\nIt took {n + 1} tries. " + " ".join(tale) if tale else "")
                except Missed as e:
                    T = self.tried
                    if T: self.fails = (self.fails + [dict(at=self.world[T["name"]]["P"].mean(0), R=T["R"], H=T["H"], pics=[y for y in self.pics if y.get("it") is not None][-5:])])[-6:]
                    if self.stalls() > stalls: raise Bad(str(e) + " The hand pushed against something until the safety guard stopped it. It does not try again by itself, because a second time within ten minutes locks the arm. Look first, then take another place or another PITCH") from None
                    if T is None or n == TRIES - 1: raise Bad((f"{n + 1} tries failed. " + " ".join(tale) + " Last: " if tale else "") + str(e)) from None
                    tale.append(f"Try {n + 1}: " + ("a finger came down on it" if T["landed"] else "the fingers closed without getting hold of it" if T["landed"] is False else f"not closed ({T.get('why') or 'no reason noted'})") + ".")
                    m = np.zeros(3); name = T["name"]
                    if T["landed"] is not None: X, w = edges.after_a_miss(T["W"], T["H"], T["R"], T["op"], T["landed"], self.odds); m = w @ X; self.odds = X - m, w; t = self.world[name]; self.world[name] = dict(t, P=t["P"] + m, S=t["S"] + m); tale.append(f"That suggests it is {mm(np.linalg.norm(m)):.0f} mm beside where it was believed to be.")
                    self.watch_again(); known, at = (name, T["note"]), self.aimed + m; self.say(f"  {tale[-1]} trying again")
        finally: self.odds, self.turned = None, []

    def once(self, u, v, want, lift, at, known):
        """one try. known: (name, what was measured), if the thing was measured already and only a grip has failed since"""
        if self.held: raise Bad("the hand already holds something. Put it down first")
        o = self.offer(at); self.offered = None
        if known: name, note = known; t = self.world[name]; X = np.asarray(at, float)
        elif o:                                                                 # the planner takes one of the places offered just now: nothing has moved, so nothing is measured again
            name, note = o["name"], o["note"]; t = self.world[name]; X = np.asarray(at, float)
        else: name, t, X, note = self.know(u, v)
        if self.mv.empty is None and not self.dry: self.mv.learn()
        if X is None: raise Bad("no depth at that pixel. Aim at the middle of the thing")
        if not t["sure"] and not t["near"] and not self.dry: raise Bad(f"its distance is not known well enough to grip it: {t['why']}. {note}")
        X = self.meant(u, v, name, X) if at is None else np.asarray(at, float); X = t["P"][np.linalg.norm(t["P"] - X, axis=1).argmin()]; self.aimed = X; every = np.vstack([o["P"] for o in self.world.values()]); every = every[every[:, 2] > .0015]; cloud = every[np.linalg.norm(every - X, axis=1) < .2]
        ik, G, rej = IK(self.k, V.HOME), [], {}; c = middle(t["S"] - self.up, X); mid = [X] if c is None else [c, X]
        for up, x in ((u, x) for u in (0., .005) for x in mid):                             # the middle of the part under the pixel, else the pixel itself; then the same as if all were measured 5 mm too low
            if len(G) < (3 if not up else 1): g, r = grips(ik, x + [0, 0, up], cloud + [0, 0, up], want=want, k=8); G += g; rej = {k: rej.get(k, 0) + r.get(k, 0) for k in {**rej, **r}}
        self.turned = [o["R"] for o in self.fails if np.linalg.norm(o["at"] - t["P"].mean(0)) < .03 and np.linalg.norm(o["H"] - self.up - X) < .05]        # tries that failed about here, also those of an earlier command
        if self.turned:                                                         # it has failed before: other hand angles, and other places near the one meant
            for x in [X] + [x for _, x in places(ik, t["P"], want) if .012 < np.linalg.norm(x - X) < ROUND][:3]:
                for w in dict.fromkeys((want, 90, 40)): G += grips(ik, x, cloud, want=w, k=4)[0]
        best = self.rate(t, G); new = lambda g: min((edges.apart(self.k.R(g.pitch, g.turn, -g.q1[0]), T) for T in self.turned), default=180.); fresh = {id(g): 0 if g.sturdy < max(POOR, best / 2) else 2 if new(g) >= OTHER else int(new(g) >= OTHER / 2) for g in G}
        if best < GOOD and (at is None or self.turned) and not self.dry:
            E = self.elsewhere(t, ik, every, want, best + .12)
            if E: self.offered = dict(world=self.world, q=self.mv.q.copy(), t=time.time(), name=name, note=note)
            if E: raise Bad(("It has failed here, and now also the pictures from close by speak against this place. " if self.turned else "") + f"not tried{' again' if self.turned else ''}: at that point the best grip would only get a score of {best:.2f} (0 slips out, 0.7 holds well). Places on the same thing that can be held better: " + "; ".join(f"x={1e3 * x[0]:.0f} y={1e3 * x[1]:.0f} z={1e3 * x[2]:.0f} (score {v:.2f})" for v, x in E) + ". To take one of them: grasp at X Y Z. If the thing has to be held at another part, choose a pixel there")
        if (known or o) and self.turned:                                               # never the same hand angle twice on the same measurement: what made it fail would make it fail again
            G = [g for g in G if fresh[id(g)]]
            if not G: raise Bad(f"{len(self.turned)} tries failed here, and by the pictures so far no clearly different hand angle would hold it at this place. Nothing was gripped. Send the arm home and look again, then grasp it nearer its middle or with another PITCH")
        good = None; self.k.soft = {name: .004}
        try:
            for g in sorted(G, key=lambda g: (-fresh[id(g)], -round(g.sturdy / .05), g.rank)):    # not again as in a try that failed; of the others the one that is good even if everything is a little off
                R = self.k.R(g.pitch, g.turn, -g.q1[0]); P = g.P + self.up; jaw = jaw_rad(reading_of(g.g)); L, ok = self.k.line(g.q1, (P, g.pitch, g.turn))
                if not ok: continue
                try: self.mv.check([g.q1] + L, jaw, (), start=False, target=name)
                except Refused as e: rej[str(e)] = rej.get(str(e), 0) + 1; continue
                why = self.guard_says([g.q1] + L, reading_of(g.g))
                if why: rej[why] = rej.get(why, 0) + 1; continue
                r = None if abs(self.mv.g - reading_of(g.g)) < 2 else self.mv.grip(g.g)
                if r: raise Bad(r)
                L0, why = self.route((P - R[:, 2] * .05, g.pitch, g.turn))
                if L0 is None: rej[why] = rej.get(why, 0) + 1; continue
                good = g; break
            if good is None:
                w = self.box(t["P"])[2]; raise Bad("no workable grip at that point. Reasons over the tried approaches: " + ", ".join(f"{k} x{n}" for k, n in sorted(rej.items(), key=lambda o: -o[1])[:3]) + ". Nothing was gripped. Try another point on it, or another PITCH." + (f" The whole thing is about {mm(w):.0f} mm wide and the fingers open 70 mm, so it may not fit across. A thin edge or wall of it (a rim, lip or handle) can be held: aim the pixel exactly on that edge." if w > .045 else ""))
            if self.turned: self.say(f"  this time the hand is turned {new(good):.0f} degrees or more away from the tries before (score {good.sturdy:.2f})")
            r = self.mv.play(L0, "in front of the thing") or self.mv.settle()
            if r: raise Bad(r)
            above, trim = self.mv.q.copy(), self.mv.trim.copy(); L, r, seen = self.descend(name, P, g.pitch, g.turn, R[:, 2]); s, said = None, []
            if not r: s, L, said = self.set_right(name, g.pitch, g.turn, L)
        finally: self.k.soft = {}
        self.k.free.add(name); measured = note; T = self.T(); hit = bool(r) and any(w in r for w in ("came down", "too close to the table", "stalled")) or bool(said) and "came down" in said[-1]
        if r and "too close to the table" in r and self.k.clearance(self.mv.now(), jaw_rad(self.mv.g))["finger"] > .006: r = "a finger came down on the thing, so the hand could go no lower"
        t = self.world[name]; self.tried = dict(name=name, note=measured, W=np.vstack([t["P"] + self.up, t["S"]]), H=T[:3, 3], R=T[:3, :3], op=gap_of(self.mv.grip_reading()), landed=True if hit else None)
        yes, bite, why = self.between(name); note += f"; on the way down corrected by {', '.join(seen) or 'nothing'} mm; fingertips {bite:.0f} mm past its top; planned with a score of {g.sturdy:.2f}" + ("; at the closing place: " + ", ".join(said) if said else "")
        if s is not None and s < POOR: yes, bite, why = False, 0., "seen from close up the fingers would not hold it well there"
        y = next((y for y in reversed(self.pics) if y["M"]), None)              # the last picture in which anything was recognised: the thing stands still, so the space between the fingers can be looked up there too
        full = None if r or not self.pics else 0. if y is None else edges.filled(y["cam"], y["M"], T[:3, 3], T[:3, :3], gap_of(self.mv.grip_reading()))
        if full is not None and full >= NEED and y is self.pics[-1] and not r and "fixed finger" not in why: yes = True                       # the newest picture shows it between the fingertips: that counts for more than the shape measured before, and closing is the surest test
        if full is not None and full < NEED: yes, bite, why = False, 0., f"in the last picture the thing is not between the fingertips (it covers {100 * full:.0f} % of the space there at most)"
        self.tried["why"] = r or why
        if r or not (yes or bite >= PATCH or self.dry): self.back_off(L or [above], above, trim, name, r or f"not closed, because {why} ({note})")
        why = self.higher(name, g.pitch)
        self.tried["why"] = why
        if why: self.back_off(L or [above], above, trim, name, f"not closed, because the safety guard would not allow it there: {why} ({note})")
        self.tried["landed"] = False; r = self.mv.grip(close=True)
        if r: raise Bad(r)
        felt = self.mv.grasping()
        if felt and not self.dry and np.linalg.norm(self.k.pose(self.mv.now())[0] - self.k.pose(self.mv.q)[0]) > .0025: r = self.mv.relax(self.mv.trim)      # closing has pushed the hand along: go on from where it is, not from where it was sent
        if r: raise Bad(r)
        P0 = self.world[name]["P"] + self.up; before = self.by_the_fingers(P0); self.take(name); low, z, up = self.mv.q.copy(), self.k.pose(self.mv.now())[0][2] - self.tz, 0
        saw, view = self.rise_and_look(before, P0, felt); felt = felt and not self.mv.unfelt
        if not (felt or saw):                                                   # neither felt nor seen: never open up there, it could be a thin thing after all
            r, trim2, t = None, self.mv.trim.copy(), self.held["thing"]
            if saw is None and self.mv.grip_reading() - self.mv.empty < SHUT: saw = False       # fully shut: at most something like paper is in them. Going down with shut fingers would knock over what stands there
            if saw is None:                                                     # down until it is back where it was, or something is in the way (a thing that was not held stands under the closed fingers)
                r = self.mv.play([low], "back down before opening", (name,), slow=.4, until_touch=True); r = self.mv.relax(trim2) if r == "touch" else r; self.release(); self.world[name] = t      # it stands where it stood: that was measured better than the fingers could tell
            else: self.lose(); self.world[name] = t; self.k.free.add(name); self.k.set_obstacles(self.obstacles())      # surely not in the hand: it opens up here
            self.watch_again(); r = r or self.mv.grip(g.g)
            self.back_off(list(L) + [low] if saw is None else [above], above, trim, name, r or "NOT gripped: the fingers felt nothing, and after rising 20 mm " + ("nothing was in the shut fingers, so the hand opened there" if saw is False else "the wrist camera could not tell whether the thing had come along. The hand went back down and opened there") + f" ({note})")
        self.fails = []; self.mv.unfelt = not felt; self.held["view"] = view; self.picked += 1; o = gap_of(self.mv.grip_reading())
        lift = max(0., lift - (self.k.pose(self.mv.now())[0][2] - self.tz - z) * 1e3) if lift > 0 else 0
        if lift > 0:
            P1, p1, t1 = self.k.pose(self.mv.q); near = tuple(self.near(P1)); r = "out of reach"
            for h, dp in ((lift, 0), (lift, -10), (lift, 10), (lift, -20), (lift / 2, 0), (lift / 2, -15)):
                L, ok = self.k.line(self.mv.q, (P1 + [0, 0, h / 1e3], p1 + dp, t1))
                if not ok: continue
                try:
                    self.mv.check(L, None, near)                                                  # the whole way, before the first bit of it
                    r = self.mv.play(L[:1], "lift a little", near, slow=.5) or self.mv.hold(.4) or (self.mv.play(L[1:], "lift", near, slow=.7) if L[1:] else None) or self.mv.settle(); up = h; break
                except Refused as e:
                    r = str(e)
                    if "person" in r or "LOST" in r: raise
            if r: raise Bad(f"gripped, but the lift did not work: {r}. " + self.pose_txt() + self.held_txt())
        if not self.mv.grasping() or lift > 0 and self.mv.unfelt and not self.still_there(): raise Slipped("it slipped out of the fingers")
        felt = not self.mv.unfelt; up = 1e3 * (self.k.pose(self.mv.now())[0][2] - self.tz - z)
        if not self.dry: note += "; after closing the hand rose 20 mm and the wrist camera " + ("saw the thing come along" if saw else "could not tell whether the thing came along" if saw is None else "saw it look different. WARNING: the fingers press on something, but it may have turned or shifted in the hand. Look before relying on where it is") + ("" if felt else ". The fingers do not feel it (it is thin), so only the camera can tell if it is lost")
        return f"gripped{f' and lifted {up:.0f} mm' if up else ''}: the fingers are held {mm(o):.0f} mm apart by something. Hand height when it gripped: z={mm(z):.0f} mm. Now {self.pose_txt()}{self.held_txt()}\n({note})"

    # ---------------------------------------------------------------- commands
    def watch_again(self):
        """a thing the hand was around counts as an obstacle again as soon as the hand has left it"""
        self.k.set_obstacles(self.obstacles()); f, self.k.free = self.k.free, set(); c = self.k.clearance(self.mv.now(), jaw_rad(self.mv.grip_reading()))["blocks"] if f else {}; self.k.free = {k for k in f if c.get(k, 9) < .004}

    def joint_go(self, q1, what):
        self.watch_again(); r = self.leave() or self.eye_free()
        if r: return r
        try: return super().joint_go(q1, what)
        except Bad as e:                                                        # no way from here: then first straight out, also from a thing that is not that close
            q = self.mv.q.copy()
            if self.held or "cannot go there safely" not in str(e): raise
            if r := self.leave(.045, .015): return r
            if np.abs(self.mv.q - q).max() < .01: raise
            return super().joint_go(q1, what)

    def leave(self, room=ROOM, more=0.):
        """An empty hand that still stands round a thing, or close beside one, first goes straight out, before anything turns -> None, or why it was stopped.
        The check of a path lets a pose that starts too close be left, and cannot tell the way out from a way through: a block just put on another one was swept off it (24 Dec)"""
        if self.held: return None
        k, q0 = self.k, self.mv.q; jaw = jaw_rad(self.mv.grip_reading()); free, k.free, W = k.free, set(), []; gaps = lambda q: k.clearance(q, jaw)["blocks"]
        try:
            c = gaps(q0)
            if min(c.values(), default=9) > room: return None
            if more: room = min(c.values()) + more                               # further away than now is enough
            P, p, t = k.pose(q0); a = -k.fk(q0)[1][:, 2]; up = np.array([0, 0, 1.])
            for i, d in enumerate((a, a + up, up)):                          # back along the fingers, or up
                for far in (.05, .07, .09, .03):
                    L, ok = k.line(q0, (P + far * d / np.linalg.norm(d), p, t))
                    if not ok: continue
                    V = [gaps(q) for q in L]; worse = max(min(c[n], room) - min(v[n] for v in V) for n in c)
                    if min(V[-1].values()) > room: W.append((max(round(1e3 * worse), 1), i, L)); break
        finally: k.free = free
        for worse, _, L in sorted(W, key=lambda w: w[:2]):
            if worse > 4: break
            try: r = self.mv.play(L, "straight out, clear of what stands there", tuple(self.near(P)), slow=.6); self.watch_again(); return r
            except Refused as e:
                if "person" in str(e) or "LOST" in str(e): raise
        return None

    def eye_free(self):
        """the wrist camera already leans on the arm: first straight up, off it, before anything turns -> None, or why it was stopped"""
        k = self.k; P, p, t = k.pose(self.mv.q)
        if min(k.eye_gap()) > EYE - .002: return None
        for up in (.08, .05, .03):
            L, ok = k.line(self.mv.q, (P + [0, 0, up], p, t))
            if ok:
                try: return self.mv.play(L, "straight up, the wrist camera off the arm", slow=.5)
                except Refused as e:
                    if "person" in str(e) or "LOST" in str(e): raise
        return None

    def cmd(self, a):
        if a[0] in ("move", "grip", "home", "grasp", "closer"): self.watch_again()
        try:
            if a[0] in ("move", "home", "grasp", "closer") and (r := self.leave()): raise Bad(r)
            if a[0] == "find":
                w = " ".join(x for x in a[1:] if not x.lstrip("-").replace(".", "", 1).isdigit()).strip(" ?."); w = w.split(" ", 1)[1] if w.lower().startswith(("the ", "a ", "an ")) else w; self.words = [x for x in self.words if x != w] + [w] if w else self.words; self.see(); return reason.MolmoCommands.find(self, a[1:])
            if a[0] == "how": self.see(); return reason.MolmoCommands.how(self, a[1:])
            if a[0] == "grasp" and a[1:2] == ["at"]:
                x = np.array([float(v) for v in a[2:5]]) / 1e3
                if self.offer(x): self.acts += 1; return self.grasp(0, 0, *[float(q) for q in a[5:7]], at=x)
                self.see(); k = min((k for k, t in self.world.items() if t["now"]), key=lambda k: np.linalg.norm(self.world[k]["P"] - x, axis=1).min(), default=None)
                if k is None or np.linalg.norm(self.world[k]["P"] - x, axis=1).min() > .02: raise Bad("nothing that can be seen now is at that place. If the arm hides it, send it home first, then give the same place again")
                self.acts += 1; m = self.world[k]["mask"]; e = np.argwhere(m); v, u = e[np.abs(e - e.mean(0)).sum(1).argmin()]; return self.grasp(u, v, *[float(q) for q in a[5:7]], at=x)
            if a[0] == "point": self.see(); n = [float(x) for x in a[1:]]; return "\n".join(self.point(n[i], n[i + 1]) for i in range(0, len(n) - 1, 2))
            if a[0] == "done" and self.free and not self.dry: self.over = True; return "The episode is over. Nobody sits at the arm to judge: whether the task is done is checked from the pictures. Stop now and reply."
            if a[0] == "closer":
                if self.held: raise Bad("the hand holds something, which would hide the view")
                self.see(); t = self.uncover(*self.snap(float(a[1]), float(a[2])))
                if t is None: raise Bad("nothing that stands on the table was recognised at that pixel")
                self.acts += 1; r = self.look_closer(t["name"]); v, u = np.argwhere(t["mask"]).mean(0); return r + "\n" + self.point(u, v)
            had = self.held["name"] if self.held and a[:2] == ["grip", "open"] and not self.dry else None; r = super().cmd(a)
            if had in self.world and not self.held: r = "let go." + self.placed(had) + " Now the " + self.pose_txt()
            if self.held and self.mv.unfelt and a[0] in ("move", "home") and not self.still_there(): raise Slipped("it is gone")
            return r
        except Slipped: raise Bad(self.fell() + self.pose_txt()) from None
        except reason.Bad as e: raise Bad(str(e)) from None
        except (RuntimeError, OSError) as e: raise Bad(f"the models on the Mac did not answer ({type(e).__name__}: {str(e)[:120]}). Try once more") from None

    def handle(self, a):
        if self.free: self.free.busy = True
        try: r = super().handle(a)
        finally:
            if self.free: self.free.busy, self.free.last = False, time.time()
        return r.replace("another block", "another thing").replace("the block", "the thing").replace("The block", "The thing").replace("held block", "held thing")


# -------------------------------------------------------------------- start-up
class Orders(threading.Thread):
    """Hands free (--go): nobody presses keys at this window, so one word in a file does it. python rest.py --order stop | clear | end
    stop = the stop key; clear = r; end = q: fold, motors off. SPACE in the window works as always. If no command comes for IDLE seconds it ends by itself, so that
    a forgotten arm does not hold itself up all night; but not after a stop: then somebody may have a hand at the arm, and it moves again only when told to."""
    FILE, IDLE = HERE / "logs" / "order.txt", 600.

    def __init__(self, keys): super().__init__(daemon=True); self.keys, self.last, self.busy = keys, None, False; self.FILE.parent.mkdir(exist_ok=True); self.FILE.unlink(missing_ok=True)

    def take(self):
        try: w = self.FILE.read_text().strip()
        except OSError: return None
        if w: self.FILE.unlink(missing_ok=True)
        return w

    def run(self):
        while True:
            w = self.take()
            if w == "stop": self.keys.key(" ")
            elif w in ("clear", "end"): self.last = self.last and time.time(); self.keys.key("r" if w == "clear" else "q")
            elif self.last and not self.busy and not self.keys.hit.is_set() and time.time() - self.last > self.IDLE: print(f"\nno command for {self.IDLE / 60:.0f} minutes: the arm folds and switches off", flush=True); self.last = None; self.keys.key("q")
            time.sleep(.05)


def usb_number(name):
    """Windows hands out new camera numbers when something is plugged in or out, so the wrist camera is looked up by name; a number is taken as it is"""
    if str(name).isdigit(): return str(name)
    if sys.platform != "win32": import this_computer; return this_computer.camera(name)
    import subprocess
    all_ = [x.strip() for x in subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HERE / "cams.ps1")], capture_output=True, text=True, timeout=30).stdout.splitlines() if x.strip()]
    if name not in all_: sys.exit(f"The wrist camera ({name}) is not connected. Windows sees: {', '.join(all_) or 'no camera'}. Check its USB plug.")
    return str(all_.index(name))


class Steady(V.RealArm):
    """real_tower's arm; a wrist picture counts only while the camera streams evenly. With a bad cable Windows still delivers about one frame a second,
    empty ones with leftovers from memory in them (even old phone pictures), and those must never be taken for what the hand sees"""
    def __init__(self, port, robot_id, top, wrist):
        self.feed = Feed(keep=True) if str(top) == "zmq" else None
        try: super().__init__(port, robot_id, None if self.feed else top, wrist)
        except BaseException: self.feed and self.feed.close(); raise

    def close(self): self.feed and self.feed.close(); super().close()

    def frame(self, name="top", most=4., gap=.25, row=4):
        if name == "top" and self.feed:
            try: return self.feed.frame()
            except TimeoutError as e: raise V.Lost(str(e)) from None
        t = time.time(); last, n = None, 0
        while name == "wrist" and name in self.cams:
            now = self.cams[name].latest_timestamp
            if now != last: n = n + 1 if last is not None and now - last < gap else 0; last = now
            if n >= row: break
            if time.time() - t > most: raise V.Lost("the wrist camera is connected but sends broken pictures. The person must check its USB plug and cable")
            time.sleep(.01)
        return super().frame(name)


def folder(d, port, token, task):
    d = V.play_folder(d, "127.0.0.1", port, token); (d / "TASK.txt").write_text(task + "\n", encoding="utf-8"); (d / "HELP.md").write_text((HERE / "help_real.md").read_text(encoding="utf-8"), encoding="utf-8"); return d


def main():
    S = V.settings(); ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument
    A("--task", required=True); A("--live", action="store_true"); A("--go", action="store_true", help="hands free: the go-ahead was given beforehand"); A("--no-wrist", action="store_true", help="phone only"); A("--port", default=S.get("port", "auto")); A("--robot-id", default=S.get("robot_id", "my_follower")); A("--top", default=S.get("front_cam", "zmq")); A("--wrist", default="Ausha Webcam", help="name or USB number of the wrist camera")
    A("--detector", default=S.get("detector", "none")); A("--molmo", default=S.get("molmo", "")); A("--listen", type=int, default=8791); A("--play", default=str(HERE / "play")); a = ap.parse_args(); keys = StopKey(); lim = V.GuardLimits.load(V.HERE / "limits.toml"); speed = lim.speed_dps
    camera = V.load_camera(phone.camera_file(V.camera_file())); tz = table.height(camera, S); floor = min(tz, table.assumed(camera, S)); off = camera.get("joint_offset_deg", OFFSET_V3)[:5]; seg = V.detector(a.detector, S.get("token", "")); wrist = None if a.no_wrist else Wrist()
    if seg is None or not a.molmo: sys.exit("The addresses of SAM 3 and Molmo on the Mac are missing in arm_settings.json (detector, molmo).")
    molmo = Molmo(a.molmo, S.get("token", ""))
    if a.live and not a.go and not sys.stdin.isatty(): sys.exit("Live motion needs a person at this window: no keyboard is attached.")
    src = Steady(a.port, a.robot_id, a.top, None if a.no_wrist else usb_number(a.wrist))
    print(f"the gripper turns {table.jaw_from(src.driver.robot.calibration):.0f} degrees from closed to open")
    try: src.read(); src.frame("top"); a.no_wrist or src.frame("wrist")
    except V.Lost as e: src.close(); sys.exit(f"Not started: {e}.")
    if a.live and a.go: import this_computer; print(f"\nREAL MOTION, hands free, {speed:.0f} degrees per second at most.\nTask: {a.task}\nSPACE stops it at once.", flush=True); this_computer.stay_awake()       # the laptop does not fall asleep while the motors are on
    elif a.live:
        print(f"\nREAL MOTION, {speed:.0f} degrees per second at most.\nTask: {a.task}\n  - Hands clear of the arm? Someone at the power plug?\n  - The motors will switch ON now and the arm goes home.\n  - Only if the phone has moved since its last calibration, the arm folds itself and may visit 9 poses to find it again (about 3 minutes,\n    hand 100 mm or more above the table). Keep the space around the arm free.\n  - After this it does not ask again before each move. SPACE stops it at once.\nType MOVE to go ahead, anything else to leave:", end=" ", flush=True)
        if input().strip() != "MOVE": src.close(); sys.exit("Nothing was switched on.")
    keys.start(); orders = Orders(keys); a.go and orders.start(); r = src.read(); x = src.sensors(); print(f"{'LIVE' if a.live else 'DRY RUN, nothing is sent'} | readings {r.round(1)} | {x.volt.min():.1f} V | warmest motor {x.temp.max():.0f} C"); out = HERE / "logs" / time.strftime("%m%d_%H%M%S"); out.mkdir(parents=True, exist_ok=True)
    arm = src; end = lambda why: (src.close(), sys.exit(why))
    import phone_moved
    if a.live:                                                                # where the phone stands now; if that is not known any more, the arm finds it out by itself
        def episode(cam): g = V.GuardedArm(src, lim, floor, off, cam["t"], out / "guard.jsonl"); g.arm_on(); return Real(g, cam, tz, seg, molmo, None, a.task, dry=False, speed=speed, stop=keys, out=out)
        try: camera = phone.start(src, camera, seg, tz, episode, lambda cam: fold(src, cam, seg, molmo, tz, lim, speed, keys, out, phone_moved.folded_reading()), V.load_camera(V.KIT / "camera.json"), out)
        except (phone.NotFound, Exception) as e: end(f"Not started: {e}\nIf the motors were on, they are still ON and holding.")  # noqa: BLE001
        arm = V.GuardedArm(src, lim, floor, off, camera["t"], out / "guard.jsonl")      # the guard judges commands, and those run up to 10 mm ahead of the hand: it keeps the height it always had
    else: camera, note, ok = phone_moved.refresh(src, camera, seg, tz, V.load_camera(V.KIT / "camera.json")); print(note)
    if a.live:
        try: arm.arm_on()
        except Exception as e:  # noqa: BLE001
            try: src.driver.restore()
            except Exception: pass  # noqa: BLE001
            end(f"Motors not switched on: {e}")
    if a.live and a.go and not table.FILE.exists():                            # once and for all: how high the table is
        park, deep = arm.g.rest.copy(), tz - .015; arm.g.close(); arm = V.GuardedArm(src, lim, deep, off, camera["t"], out / "guard.jsonl"); arm.arm_on(); arm.g.rest = park      # to feel the table the command must be able to go below it
        try: z = table.measure(Real(arm, camera, deep, seg, molmo, None, a.task, dry=False, speed=speed, stop=keys, out=out))
        except (Bad, Refused, Rejected, V.Lost) as e: end(f"Not started: {e}\nThe motors are still ON and holding.")
        print(f"The table is still taken to be at {1e3 * tz:.0f} mm." if z is None else f"The table is at {1e3 * z:.1f} mm, not {1e3 * tz:.0f}: kept in {table.FILE.name}."); tz = tz if z is None else z; floor = min(tz, floor); arm.g.close(); arm = V.GuardedArm(src, lim, floor, off, camera["t"], out / "guard.jsonl"); arm.arm_on(); arm.g.rest = park
    E = Real(arm, camera, tz, seg, molmo, wrist, a.task, dry=not a.live, speed=speed, stop=keys, out=out, judge=lambda: keys.ask(f"\n  Is this done?  {a.task}  y/n:")); E.phone = phone.Moved(src.frame("top").copy(), E.arm_mask()) if a.live else None; E.free = orders if a.go else None; orders.last = time.time(); token = secrets.token_hex(8); s = socket.socket(); s.bind(("127.0.0.1", a.listen)); s.listen(4); d = folder(a.play, s.getsockname()[1], token, a.task); print("commands:", d / "robot", "| log:", out, "| ready", flush=True)

    def quit_():
        if not a.live: return
        keys.clear()
        if a.go: import rest; why = rest.finish(E, src); print("  The arm is folded and all motors are off." if not why else f"  THE MOTORS ARE STILL ON: {why}", flush=True); return
        if keys.ask("  Fold the arm to its rest pose first? The space in front of the base must be empty. y/n:"):
            try: keys.clear(); E.mv.sync(); E.joint_go(E.k.rest, "to the folded rest pose")
            except (Bad, Refused) as e: print("  not folded:", e)
        if keys.ask("  Support the arm with your hand. Switch the motors off now? It goes limp. y/n:"): arm.g.close(); arm.g.torque_off(); src.driver.restore()
        else: arm.g.close(); print("  The motors stay ON and hold.")

    def reset():
        if not a.live: return
        if arm.g.state == "LOCKED":
            try: arm.g.reset(); print("guard reset, the arm holds where it is")
            except Rejected as e: print("cannot reset:", e); return
        E.mv.sync(); print("stop cleared")
    try: V.serve(E, s, token, keys, quit_, reset)
    except KeyboardInterrupt: print("\nClosed. If the motors were on, they are still ON and holding.")
    finally: s.close(); src.close()


def fold(src, camera, seg, molmo, tz, lim, speed, keys, out, goal):
    """real_tower's fold_first, looking at the table with this pipeline"""
    old = V.Episode; V.Episode = lambda arm, cam, z, s, **k: Real(arm, cam, z, s, molmo, **{x: v for x, v in k.items() if x != "stage"})
    try: return V.fold_first(src, camera, seg, tz, lim, speed, keys, out, goal)
    finally: V.Episode = old


if __name__ == "__main__": main()
