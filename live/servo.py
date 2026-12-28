"""Carries out small motions on the guarded arm, one tick of the guard's clock (0.04 s) at a time. The motion may change at any tick.

Every step goes through the user's own guard (real_tower), which stays exactly as it is: table, phone, joint limits, load, lag, temperature. Its rules are treated as walls: the hand
glides along them, and learns that it did (refused share). If the arm stays behind its command for a third of a second something is in the way: the servo then asks for the
place where the arm already is, before the guard would have to step in (it locks the arm the second time)."""
import time
from collections import deque

import numpy as np

from live.belief import HI, LO

JAW_V = 2.                    # share of the full opening per second
HOLD = 7.                     # percent: the fingers are told to be at most this far from where they are; enough to hold a cube, and less than what the guard calls blocked
BEHIND, PATIENCE = 7.5, .30   # degrees, s
AHEAD = .003                  # m: the guard's table lies this much below the measured one


class Halt(Exception): """the run is over: stop key, a lock of the guard, or a camera that is gone. The arm holds where it is"""


class Servo:
    def __init__(self, arm, offset_deg, stop=None, say=print):
        """arm: GuardedArm with its motors on. offset_deg: joint angle of the model = reading + this"""
        self.arm, self.g, self.DT, self.stop, self.say = arm, arm.g, arm.DT, stop, say; self.off = np.r_[np.asarray(offset_deg, float)[:5], 0.]; self.vmax = np.radians(arm.lim.speed_dps); self.hist = deque(maxlen=100); self.due = 0.; self.behind = 0.; self.refused = self.blocked = 0; self.why = ""; self.told = self.model(self.g.cmd); self.tape = None; self.note()

    def model(self, reading): r = np.asarray(reading, float) + self.off; return np.append(np.radians(r[:5]), r[5] / 100)
    def reading(self, m): return np.append(np.degrees(m[:5]), 100 * m[5]) - self.off
    def now(self): return self.arm.src.t if self.arm.sim else time.time()
    def joints(self): return self.model(self.arm.read())          # rad, share open
    def note(self):
        t = self.now(); self.hist.append((t, self.joints()))
        if self.tape is not None: s = self.g.sens; self.tape.append([round(t, 3), *np.round(s.pos, 2).tolist(), *np.round(self.g.cmd, 2).tolist(), *np.round(s.load, 3).tolist()])          # time, readings, commands, loads

    def at(self, t):
        """the joints when a picture was taken"""
        T = np.array([h[0] for h in self.hist]); i = int(np.clip(np.searchsorted(T, t), 1, len(T) - 1)) if len(T) > 1 else 0
        if not i: return self.hist[-1][1]
        (a, x), (b, y) = self.hist[i - 1], self.hist[i]; u = np.clip((t - a) / max(b - a, 1e-6), 0, 1); return x + u * (y - x)

    def check(self):
        if self.stop is not None and self.stop.is_set(): self.g.stop(); raise Halt("STOPPED by the person at the arm")
        if self.arm.frozen(): raise Halt(f"the safety guard has locked the arm: {self.g.reason}")

    def table(self, tz, phone):
        """from now on the guard judges every step with the table and the phone where they are believed to be. Commands run a little ahead of the hand, which hangs lower, so the guard's table
        lies slightly below the real one: the fingertips may touch the table, but not press into it"""
        from guarded import ModelGeometry
        if getattr(self, "at_table", None) is not None and abs(self.at_table - tz) < .001: return
        g = self.g; n = ModelGeometry(tz - AHEAD, self.off[:5], np.asarray(phone, float)); n.lo, n.hi = g.geo.lo, g.geo.hi; self.at_table = tz
        with g._lock:
            g.geo = n
            if g.state == "MOVING": g.best = np.maximum(n._worst(g.cmd), 0)

    def slide(self, r):
        """the guard's rules are walls: the part of a step that leads into one is taken away, the rest is done, so the hand glides along a wall instead of stopping at it. -> the step, or
        None if nothing of it can be done. The guard itself judges the result again"""
        g = self.g; cap = min(.95 * max(1., self.arm.lim.speed_dps * self.DT * 1.6), 2 * np.degrees(self.vmax) * self.DT); r = r.copy()
        with g._lock:
            best = g.best if g.state == "MOVING" else np.maximum(g.geo._worst(g.cmd), 0)
            for _ in range(4):
                w = g.geo._worst(r) - best; k = int(w.argmax())
                if w[k] <= .25: return r
                G = np.array([g.geo._worst(r + d)[k] - w[k] - best[k] for d in .2 * np.eye(6)[:5]]) / .2; n = G @ G          # mm per degree of each joint
                if n < 1e-3: return None
                s = r[:5] - G * (w[k] - .1) / n - g.cmd[:5]; r[:5] = g.cmd[:5] + s * min(1., cap / max(np.abs(s).max(), 1e-9))
            return r if (g.geo._worst(r) - best).max() <= .25 else None

    def tick(self, a):
        """one step of the guard's clock with motion a (six numbers from -1 to 1). -> False if the guard's rules did not allow all of it"""
        from guarded import Rejected
        if not np.isfinite(a).all(): a = np.zeros(6); self.why = "a motion that is not a number"          # comparisons with such a thing are never true, so the guard would not catch it
        self.check(); g = self.g; q = self.joints(); new = self.told.copy(); new[:5] = np.clip(new[:5] + np.clip(a[:5], -1, 1) * self.vmax * self.DT, LO, HI); new[5] = np.clip(new[5] + np.clip(a[5], -1, 1) * JAW_V * self.DT, 0, .95); lag = np.abs(np.degrees(self.told[:5] - q[:5])).max(); self.behind = self.behind + self.DT if lag > BEHIND else 0.
        if self.behind > PATIENCE: self.relax(); self.wait(); return False
        r = self.reading(new); pos = g.sens.pos; r[:5] = np.clip(r[:5], g.geo.lo[:5], g.geo.hi[:5]); r[5] = np.clip(np.clip(r[5], pos[5] - HOLD, pos[5] + HOLD), g.geo.lo[5], g.geo.hi[5]); r[5] = np.clip(r[5], g.cmd[5] - 14.9, g.cmd[5] + 14.9); g.holding = bool(new[5] < .12); s = self.slide(r); ok = s is not None and np.abs(s - r).max() < 1e-6
        if s is None: s = g.cmd.copy()
        if not ok: self.refused += 1; self.why = "a wall: " + g.geo.NAMES[int((g.geo._worst(r) - np.maximum(g.geo._worst(g.cmd), 0)).argmax())]
        try:
            if g.state != "MOVING": g.begin_follow()
            if g.follow(s): m = self.model(s); self.told[:5] = m[:5]; self.told[5] = new[5] if abs(s[5] - r[5]) < 1e-6 else self.told[5]
            else: ok = False; self.why = "the arm is behind"
        except Rejected as e: ok = False; self.why = str(e); self.check()
        self.wait(); return ok

    def wait(self):
        """to the next tick"""
        if self.arm.sim: self.arm.tick()
        else: t = time.time(); self.due = max(self.due + self.DT, t); time.sleep(max(0., self.due - t))
        self.note()

    def wait_a_moment(self, n=3):
        """holds still for n ticks"""
        for _ in range(n): self.check(); self.wait()

    def relax(self):
        g = self.g; self.blocked += 1; self.behind = 0.; self.why = "something is in the way"
        with g._lock:
            if g.state in ("MOVING", "READY"): j = g.cmd[5]; g.cmd = g.sens.pos.copy(); g.cmd[5] = np.clip(j, g.cmd[5] - HOLD, g.cmd[5] + HOLD); g._since.pop("behind", None); g._since.pop("stall", None); g._send(); g.state, g.result = "READY", "stopped pushing"
        m = self.model(g.cmd); self.told[:5] = m[:5]

    def rest(self):
        """end of the work: hold still"""
        if self.g.state == "MOVING": self.g.end_follow()
