"""The loop that sorts: look, believe, foresee, choose, move a fifth of a second, and again. There is no list of steps and no list of failures.

  Sorter(servo, eyes, planner, belief).run(limit) -> result
The same loop runs the real arm and live/world.py."""
import json
import time

import numpy as np
import torch

from live.mind import Mind
from live.model import Arm
from live.servo import Halt

STEP = .2                                                                   # s between two decisions
TICKS = 5


class Sorter:
    def __init__(self, servo, eyes, planner, belief, phone, log=None, think=2, say=print):
        """phone: where it stands, so that the arm keeps away from it; think: ticks between looking and the first effect of the decision (0.04 s each)"""
        self.s, self.eyes, self.plan, self.b, self.log, self.think, self.say = servo, eyes, planner, belief, log, think, say; self.phone = phone; self.arm = Arm(); self.last = np.zeros(6); self.no = 0.; self.n = 0; self.pictures = 0; self.beside = self.second = None          # second: live/second.py or nothing; beside(self): called after every decision (records, waiting for cameras)

    def hand(self, m): x, R, low = self.arm(torch.as_tensor(m, dtype=torch.float32)[None]); return x[0].double().numpy(), R[0].double().numpy(), float(low[0])

    def look(self):
        """joints and new pictures -> the belief. -> the state the decision is made from"""
        m = self.s.joints(); x, R, low = self.hand(m); self.b.hand(x, R, m[5], self.s.told[5], low)
        for p in self.eyes.new(self.s.at, self.hand, self.b.tz, self.b):
            old = (self.s.now() - p.pop("t")) / STEP; arm = p.pop("arm", None); self.pictures += 1
            if arm is not None: self.b.outline(*arm)
            self.b.picture(**p, old=old)
        if self.second is not None: self.second.step(self.b, self.s.at, self.s.now())
        self.s.table(self.b.tz, self.phone)
        return self.b.state(m, self.s.told, self.last, self.no, self.s.vmax / np.radians(15.) - 1)

    def run(self, limit=300.):
        s = self.s; t0 = s.now(); end = "time is up"; mind = Mind(self.plan, order=getattr(self.plan, "order", None))
        try:
            while s.now() - t0 < limit:
                t = s.now(); S = self.look(); a, rec, done = mind.next(S, s.joints(), s.told, self.b, s.vmax); self.S, self.rec = S, rec
                if done: end = "sorted" if done is True else done; break
                bad = 0; busy = 0 if s.arm.sim else max(0, int(np.ceil((s.now() - t) / s.DT)))
                for j in range(TICKS): bad += not s.tick(self.last if j < max(self.think - busy, 0) else a)
                self.no = bad / TICKS; self.n += 1; self.last = np.clip(a, -1, 1)
                if self.log is not None: self.log.write(json.dumps(dict(t=round(t - t0, 2), n=self.n, state=[round(float(v), 4) for v in S], a=[round(float(v), 3) for v in a], refused=round(self.no, 2), why=s.why if bad else "", **rec)) + "\n")
                if self.beside is not None: self.beside(self)
        except Halt as e: end = str(e)
        s.rest(); return dict(end=end, seconds=round(s.now() - t0, 1), decisions=self.n, pictures=self.pictures, inside=self.b.inside().tolist(), sure=[round(float(c), 3) for c in self.b.sorted_by()], refused=s.refused, blocked=s.blocked)


def first_look(eyes, servo, hand, tz, n=4, **kw):
    """the belief from the first pictures, before anything is known. -> Belief. Everything starts where the surest answer puts it, with so much doubt that only the pictures count, and then all of them are taken in
    like any later ones. kw: how well phone and table are known (Belief)"""
    from live.belief import FAR, SURE, Belief
    P, best = [], [None] * 6
    for _ in range(n): P += eyes.new(servo.at, hand, tz); servo.wait_a_moment()
    P.sort(key=lambda p: p["cam"]); of = lambda p, k, j: p[k][j] if p.get(k) is not None else np.nan  # noqa: E731
    for p in P:
        for j, i in enumerate(p["things"]):
            d = p["way"][j]; far = (tz + (.018 if i < 3 else 0.) - p["eye"][2]) / min(d[2], -.05); at = p["eye"] + far * d; sure = of(p, "sure", j) if "sure" in p else SURE[p["cam"], int(i > 2)]
            if np.hypot(*at[:2]) > FAR or d[2] > -.05: continue                              # nothing of ours stands there
            if best[i] is None or sure > best[i][0]: best[i] = (sure, at, p["size"][j] * far, of(p, "high", j), of(p, "yaw", j), of(p, "square", j))
    val = lambda i, k, other: other if best[i] is None or np.isnan(best[i][k]) else best[i][k]  # noqa: E731
    b = Belief([np.clip(val(i, 2, .018), .009, .027) for i in range(3)], [np.clip(val(i, 2, .055), .03, .08) for i in range(3, 6)], [np.clip(val(i, 3, .045), .01, .11) for i in range(3, 6)], [val(i, 5, 0.) for i in range(3, 6)], tz,
               np.array([q[1] if q else [.25, 0., tz] for q in best]), .12, [val(i, 4, 0.) for i in range(6)], **kw)
    if hand is not None: m = servo.joints(); x, R, low = hand(m); b.hand(x, R, m[5], servo.told[5], low)
    b.stand()                                                                                # before any picture counts: things stand on the table
    for p in P: b.picture(**{k: v for k, v in p.items() if k not in ("t", "arm")})
    return b
