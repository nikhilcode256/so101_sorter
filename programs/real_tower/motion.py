"""Checks every path before it runs and watches the arm while it runs. Nothing else in this folder sends joint commands."""
import sys
import threading
import time

import numpy as np

from arm_model import READ_HI, READ_LO, gap_of, jaw_rad, reading_of
from guarded import Rejected

HZ = 25          # the guard looks at the arm 25 times a second


class Refused(Exception): """the path was not started"""


class Limits:
    """All distances in metres, angles in degrees."""
    x, y, z_top = (.09, .37), (-.29, .29), .30      # box for the grip point (arm base frame, z above the table)
    finger_table, arm_table = .003, .010             # smallest gap to the table: fingertips / everything else
    block, phone = .003, .06                         # smallest gap to a block that is not the target / to the phone
    # speed, load, heat, voltage and stall limits: limits.toml, watched by the guard
    touch_deg = 3.0                                  # extra difference that counts as contact while lowering


class StopKey(threading.Thread):
    """SPACE or ESC in the server window stops the arm at once and holds it. Works while a path is running."""

    def __init__(self): super().__init__(daemon=True); self.hit = threading.Event(); self.keys = []; self.on = sys.stdin.isatty()

    def run(self):
        if not self.on: return
        if sys.platform == "win32":
            import msvcrt
            while True: self.key(msvcrt.getwch())
        import termios
        import tty
        fd = sys.stdin.fileno(); old = termios.tcgetattr(fd)
        import atexit
        atexit.register(lambda: termios.tcsetattr(fd, termios.TCSADRAIN, old)); tty.setcbreak(fd)
        while True: self.key(sys.stdin.read(1))

    def key(self, c):
        if c in (" ", "\x1b"): self.hit.set(); print("\n*** STOP KEY ***", flush=True)
        elif c: self.keys.append(c.lower())

    def clear(self): self.hit.clear()

    def ask(self, text, yes="y", no="n"):
        """Waits for one of the two keys in this window; Enter and other keys are ignored. -> True only for `yes`"""
        self.keys.clear(); print(text, end=" ", flush=True)
        while not self.hit.is_set():
            if self.keys:
                k = self.keys.pop(0)
                if k in (yes, no): print(k, flush=True); return k == yes
            time.sleep(.03)
        return False


class Mover:
    """dry=True: paths are checked and printed, never sent; the arm is then imagined to be at the end of the path."""

    def __init__(self, arm, model, deg_per_s=15., dry=True, approve=None, stop=None, report=print):
        self.arm, self.k, self.dps, self.dry, self.approve, self.say = arm, model, float(deg_per_s), dry, approve, report; self.L = Limits
        self.stop = stop or StopKey(); r = arm.read(); self.q, self.g = np.clip(model.model(r), model.lo, model.hi), float(r[5]); self.trim = np.zeros(5); self.jump = np.degrees(np.abs(model.model(r) - self.q)).max(); self.paths = []; self.last_sent = r.copy(); self.contact = 0.

    # ---- where the arm is
    def now(self): return self.q.copy() if self.dry else self.k.model(self.arm.read())
    def grasping(self):
        """something keeps the fingers from closing to where they are told to go"""
        return self.dry or (self.arm.g.holding and self.grip_reading() > 9 and self.grip_reading() - float(self.arm.g.cmd[5]) > 2.)

    def grip_reading(self): return self.g if self.dry else float(self.arm.read()[5])

    # ---- before moving
    def check(self, Q, jaw=None, allow=(), z_min=None, start=True, target=None):
        """Raises Refused with the reason. allow: names of blocks the hand may touch. target: the block being gripped; the open fingers may come close to it but not into it."""
        k, L = self.k, self.L; Q = [self.q] + list(Q) if start else list(Q); jaw = jaw_rad(self.g) if jaw is None else jaw; worst = dict(finger=9, arm=9, block=9, phone=9, self=0); r0 = None
        fine = [a + (b - a) * f for a, b in zip(Q[:-1], Q[1:]) for f in np.linspace(0, 1, max(1, int(np.ceil(np.degrees(np.abs(b - a).max()) / 4))), endpoint=False)] + [Q[-1]]
        first = k.clearance(fine[0], jaw, allow)
        for n, q in enumerate(fine):
            r = k.reading(q)
            if (r < READ_LO[:5] - .01).any() or (r > READ_HI[:5] + .01).any(): raise Refused("a joint would leave its allowed range")
            c = k.clearance(q, jaw, allow); P = k.pose(q)[0]
            for a in worst: worst[a] = min(worst[a], c[a])
            if n:                                                  # a pose that starts too close may be left, but not made worse
                for a, lim, what in (("finger", L.finger_table, "the fingertips would come too close to the table"), ("arm", L.arm_table, "the arm would come too close to the table"), ("phone", L.phone, "the arm would come too close to the phone")):
                    if c[a] < lim and c[a] < first[a] - 5e-4: raise Refused(what)
                for b, v in c["blocks"].items():
                    if v < (-.0005 if b == target else L.block) and v < first["blocks"].get(b, 9) - 5e-4: raise Refused("the fingers would hit the block itself" if b == target else f"the hand would hit another block ({b})")
                if k.held is not None and c["held_table"] < -.004: raise Refused("the held block would be pushed into the table")
                if k.held is not None and c["held"] < -.004: raise Refused("the held block would hit another block")
                if c["self"] < -.0015 and c["self"] < first["self"] - 5e-4: raise Refused("the arm would hit itself")
                if not (L.x[0] - .001 < np.hypot(*(P[:2])) and P[0] < L.x[1] and L.y[0] < P[1] < L.y[1] and P[2] - k.tz < L.z_top) and np.linalg.norm(P - k.pose(fine[0])[0]) > .002 and not self._inward(k.pose(fine[0])[0], P): raise Refused("the hand would leave the allowed box")
                if z_min is not None and P[2] - k.tz < z_min and P[2] < k.pose(fine[0])[0][2] - .001: raise Refused(f"this test stage keeps the hand above {1e3 * z_min:.0f} mm")
        return worst, fine

    def _inward(self, A, B):
        c = np.array([.2, 0, .1]); return np.linalg.norm(B - c) < np.linalg.norm(A - c) + 1e-3

    def seconds(self, Q, slow=1.):
        a = np.array([self.q] + list(Q)); return max(.4, 1.5 * float(np.degrees(np.abs(np.diff(a, axis=0))).max(1).sum()) / (self.dps * slow))

    # ---- moving
    def play(self, Q, what, allow=(), jaw=None, slow=1., until_touch=False, z_min=None, target=None):
        """Runs one checked path. -> None, or why it ended early"""
        if self.stop.hit.is_set(): raise Refused("STOPPED by the person at the arm. Wait until they clear it.")
        worst, fine = self.check(Q, None if jaw is None else jaw_rad(jaw), allow, z_min, target=target); T = self.seconds(Q, slow); self.log(what, Q, T, worst)
        if self.dry: self.q = np.array(Q[-1]); return None
        if self.approve and not self.approve(f"  run '{what}' ({T:.1f} s)? y = yes, n = no:"): raise Refused("the person at the arm did not allow this move")
        n = max(2, int(T * HZ)); W = np.array([self.q] + list(Q)); s = np.r_[0, np.cumsum(np.degrees(np.abs(np.diff(W, axis=0))).max(1) + 1e-6)]; u = np.linspace(0, 1, n + 1)[1:]; u = u * u * (3 - 2 * u) if n > 12 else u
        C = np.array([np.interp(u * s[-1], s, W[:, j]) for j in range(5)]).T; return self.stream(C, np.full(n, self.g), until_touch)

    def stream(self, C, G, until_touch=False):
        """Sends one step at a time through the guard, which may stop it for its own reasons."""
        lag0 = []; g = self.arm.g; t_next = time.time()
        if self.stop.hit.is_set(): return "STOPPED by the person at the arm"
        try: g.begin_follow()
        except Rejected as e: return f"the safety guard refuses: {e}"
        for c, w in zip(C, G):
            if self.stop.hit.is_set(): g.stop(); self.sync(); return "STOPPED by the person at the arm"
            q = np.clip(c + self.trim, self.k.lo, self.k.hi); r = np.clip(np.r_[self.k.reading(q), w], READ_LO, READ_HI); d = np.r_[[max(.6, self.dps * self.arm.DT * 1.3)] * 5, 12]; r = np.clip(self.last_sent + np.clip(r - self.last_sent, -d, d), np.minimum(g.geo.lo, self.last_sent), np.maximum(g.geo.hi, self.last_sent))      # outside the limits (folded pose) it may only come back in
            try:
                while not g.follow(r): self.arm.tick(); self.arm.sim or time.sleep(self.arm.DT)
            except Rejected as e: self.sync(); return f"the safety guard stopped it: {e}"
            self.arm.tick(); act = self.arm.read(); self.last_sent = r; self.q, self.g = np.array(c), float(w)
            if until_touch:                                       # contact shows as a growing gap between command and position
                lag0.append(r[:4] - act[:4])
                if len(lag0) > 8:
                    x = np.abs(np.mean(lag0[-3:], 0) - np.median(lag0[:max(8, len(lag0) // 2)], 0)).max(); self.contact = float(x)
                    if x > self.L.touch_deg: g.end_follow(); self.q = self.k.model(act); self.trim[:] = np.clip(self.k.model(r) - self.q, -.12, .12); return "touch"
            if not self.arm.sim: t_next = max(t_next + self.arm.DT, time.time()); time.sleep(max(0, t_next - time.time()))
        g.end_follow()
        if g.state != "READY" or "stalled" in g.result: self.sync(); return f"the safety guard stopped it: {g.reason or g.result}"
        return None

    def sync(self):
        """after a stop: carry on from what the guard last sent and where the arm really is"""
        self.last_sent = self.arm.g.cmd.copy(); act = self.arm.read(); self.q, self.g = np.clip(self.k.model(act), self.k.lo, self.k.hi), float(self.last_sent[5]); self.trim = np.clip(self.k.model(self.last_sent) - self.q, -.12, .12)

    def relax(self, trim):
        """after setting something down: stop pressing, else the hand jumps when it lets go. trim = correction from before the lowering"""
        if self.dry: return None
        self.q, self.trim = np.clip(self.now(), self.k.lo, self.k.hi), trim; return self.hold(.4)

    def hold(self, secs): n = max(1, int(secs * HZ)); return self.stream(np.repeat(self.q[None], n, 0), np.full(n, self.g))

    def settle(self, n=4):
        """The servos hang a little below the command. Read the joints, correct what is left (at most 7 degrees)."""
        if self.dry: return None
        for _ in range(n):
            why = self.hold(.25)
            if why: return why
            e = self.q - self.now()
            if np.abs(e).max() < np.radians(.3) or np.abs(e).max() > np.radians(8): break
            self.trim = np.clip(self.trim + .8 * e, -.12, .12)
        return self.hold(.15)

    def feel(self, height, goal):
        """Last few mm downwards. The real servos stay behind the command by several mm, so distance to the command says nothing about contact.
        Pushes a little more each time until height() (metres, from the joints) reaches goal, or until pushing no longer moves the hand: that is contact.
        -> None (arrived), "touch", or why it was stopped"""
        if self.dry: return None
        still, last = 0, height()
        for _ in range(24):
            if last <= goal + .001: return None
            e = self.q - self.now(); d = .5 * e; top = np.abs(d).max()
            if top > np.radians(.8): d *= np.radians(.8) / top                                 # at most 0.8 degrees more per push
            self.trim = np.clip(self.trim + d, -.2, .2); why = self.hold(.25)
            if why: return why
            h = height(); still = still + 1 if last - h < .0004 else 0; last = h
            if still >= 4: return "touch"
        return "touch"

    def grip(self, gap=None, close=False):
        """open to `gap` metres, or close"""
        g1 = 0. if close else reading_of(gap)
        if self.stop.hit.is_set(): raise Refused("STOPPED by the person at the arm. Wait until they clear it.")
        self.say(f"  PATH grip: gripper reading {self.g:.0f} -> {g1:.0f}" + (" (dry run, not sent)" if self.dry else ""))
        if self.dry: self.g = g1; return None
        if self.approve and not self.approve(f"  run 'gripper to {g1:.0f}'? y = yes, n = no:"): raise Refused("the person at the arm did not allow this move")
        if not close and g1 > self.g + 3:                         # opening swings the hinged finger outwards
            P = self.k.pose(self.now())[0]; near = [n for n, i in self.k.obs.items() if np.linalg.norm(self.k.m.geom_pos[self.k.m.geom(f"obs{i}").id][:2] - P[:2]) < .032]; q = self.now()
            for w in np.linspace(self.g, g1, 8)[1:]:
                c = self.k.clearance(q, jaw_rad(w), near)
                if c["block"] < 0 and c["block"] < self.k.clearance(q, jaw_rad(self.g), near)["block"] - 5e-4: raise Refused(f"opening the fingers wider than about {1e3 * gap_of(w) - 8:.0f} mm here would hit another block ({c['block_name']})")
        g = self.arm.g; was = 999.
        for _ in range(6 if close else 1):                        # the first contact may be one finger pushing the block along: close again until nothing gives any more
            try: g.set_gripper(g1)                                # the guard closes until it feels something, then squeezes a little more
            except Rejected as e: return f"the safety guard refuses: {e}"
            n = 0
            while g.state == "MOVING" and n < 400:
                if self.stop.hit.is_set(): g.stop(); break
                self.arm.tick(); n += 1
                if not self.arm.sim: time.sleep(self.arm.DT)
            for _ in range(8 if close and g.holding else 0):       # a third of a second for the squeeze to take hold
                self.arm.tick()
                if not self.arm.sim: time.sleep(self.arm.DT)
            p = float(self.arm.read()[5])
            if self.stop.hit.is_set() or g.state != "READY" or not g.holding or was - p < .7: break
            was = p
        self.last_sent = g.cmd.copy(); self.g = float(g.cmd[5])
        if self.stop.hit.is_set(): return "STOPPED by the person at the arm"
        return None if g.state == "READY" and "stalled" not in g.result else f"the safety guard stopped it: {g.reason or g.result}"

    def log(self, what, Q, T, worst):
        A = np.array([self.k.reading(q) for q in Q]); a = self.k.reading(self.q); P = self.k.pose(Q[-1])[0]
        self.paths.append(dict(what=what, start=a.round(2).tolist(), joints=A.round(2).tolist(), gripper=round(self.g, 1), seconds=round(T, 2), clear_mm={k: round(1e3 * float(v), 1) for k, v in worst.items()}))
        f = lambda v: " ".join(f"{x:7.1f}" for x in v); self.say(f"  PATH {what}: {len(Q)} points, {T:.1f} s, fastest joint {np.degrees(np.abs(np.diff(np.array([self.q] + list(Q)), axis=0))).max(1).sum() / T * 1.5:.0f} deg/s peak" + (" (dry run, not sent)" if self.dry else ""))
        self.say(f"      from {f(a)}"); self.say(f"      to   {f(A[-1])}   hand x={1e3 * P[0]:.0f} y={1e3 * P[1]:.0f} z={1e3 * (P[2] - self.k.tz):.0f} mm"); self.say(f"      smallest gaps mm: fingers-table {1e3 * worst['finger']:.0f}, arm-table {1e3 * worst['arm']:.0f}, other blocks {1e3 * worst['block']:.0f}, phone {1e3 * worst['phone']:.0f}")


__all__ = ["Mover", "StopKey", "Refused", "Limits", "gap_of", "reading_of"]
