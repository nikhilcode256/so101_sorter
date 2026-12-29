"""A slow look round with the camera on the hand, for the point cloud. It grips nothing and never goes low.

Everything around it is live/robot.py as it is: finding the phone, SPACE as stop key, the word MOVE, the guard, rising, coming back, folding, records. Only the sorting loop is replaced:
the hand hangs high over the table and the arm turns from side to side, once for each distance at which something stands. Pictures, joints and times land in live/runs/<time>.

  python live/sweep.py                 only looks, nothing moves (as robot.py)
  python live/sweep.py --live          REAL MOTION, slow: at most 8 degrees per second"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live import run as RUN  # noqa: E402
from live.belief import HI, LO, PAN  # noqa: E402
from live.servo import Halt  # noqa: E402
from live.view import CAM_R, CAM_T  # noqa: E402

SLOW = 8.                     # degrees per second, fastest joint
AWAY = .25                    # m from the camera to the table along its line of sight
FREE = .155                   # m: the lowest part of the fingers is told to stay this far above the table. The arm hangs up to 2 cm lower than told, and a tower of three cubes is about .115 high
ROLL = np.radians(-90.)       # turn of the hand, as in the home pose
EVERY = 4                     # ticks of .04 s between two pictures
SIDE = np.radians(12.)        # it turns this far beyond the outermost thing
MOST = np.radians(60.)        # and never further than this from straight ahead


class Sweep(RUN.Sorter):
    """stands in for live.run.Sorter"""
    def pose(self, far, seed=0):
        """shoulder, elbow, wrist with which the camera looks as steeply as possible at a place `far` (m) in front of the arm's turning point -> joints (5) with the arm straight ahead, or None"""
        import torch
        r = np.random.default_rng(seed); best = None; q = np.zeros((60000, 5)); q[:, 4] = ROLL; q[:, 1:4] = r.uniform(LO[1:4] + .06, HI[1:4] - .06, (len(q), 3)); wide = .02
        for _ in range(5):
            with torch.no_grad(): x, R, low = self.arm(torch.as_tensor(np.c_[q, np.full(len(q), .5)], dtype=torch.float32))
            x, R, low = x.double().numpy(), R.double().numpy(), low.double().numpy(); eye, z = x + R @ CAM_T, (R @ CAM_R)[:, :, 2]; down = np.maximum(-z[:, 2], .05); d = (eye[:, 2] - self.b.tz) / down; hit = eye + d[:, None] * z
            cost = np.abs(hit[:, 0] - PAN[0] - far) / .01 + np.abs(d - AWAY) / .02 + np.degrees(np.arccos(np.clip(-z[:, 2], -1, 1))) / 20 + 200 * np.maximum(FREE + self.b.tz - low, 0) / .01; k = np.argsort(cost)[:40]
            if best is None or cost[k[0]] < best[0]: best = float(cost[k[0]]), q[k[0]].copy(), float(low[k[0]] - self.b.tz), float(np.hypot(hit[k[0], 0] - PAN[0] - far, 0)), float(d[k[0]])
            q = q[np.repeat(k, 500)]; q[:, 1:4] = np.clip(q[:, 1:4] + r.normal(0, wide, (len(q), 3)), LO[1:4] + .06, HI[1:4] - .06); wide /= 2
        return best[1] if best[2] >= FREE - .002 and best[3] < .03 and best[4] < .32 else None

    def fine(self, q):
        """does the guard allow this pose, with room to spare for table and phone? (it judges every step again anyway). The fingers do not move here: closed as far as they go is no reason against a pose"""
        r = self.s.reading(np.append(q, .5)); g = self.s.g.geo; r[5] = np.clip(self.s.g.cmd[5], g.lo[5] + 2, g.hi[5] - 2); return bool(self.s.g.geo._worst(r).max() < -1.)

    def ways(self):
        """one turn from side to side for each distance -> [(joints at one end, joints at the other)]"""
        P = self.b.est[:, :2] - PAN; far, turn = np.hypot(*P.T), np.arctan2(P[:, 1], P[:, 0]); ok = far < .46; far, turn = far[ok], turn[ok]
        if not ok.any(): raise Halt("nothing was recognised on the table")
        a, b = max(turn.min() - SIDE, -MOST), min(turn.max() + SIDE, MOST); lo, hi = np.clip([far.min(), far.max()], .17, .37); out = []
        for i, d in enumerate(np.linspace(lo, hi, max(2, int(np.ceil((hi - lo) / .07)) + 1))):
            q = self.pose(d)
            if q is None: self.say(f"  no pose for {1e3 * d:.0f} mm in front: left out"); continue
            T = [t for t in np.linspace(a, b, 41) if self.fine(np.r_[t, q[1:]])]
            if len(T) < 8: self.say(f"  the guard leaves no room at {1e3 * d:.0f} mm: left out"); continue
            e = [np.r_[T[0], q[1:]], np.r_[T[-1], q[1:]]]; out.append(e[::-1] if len(out) % 2 else e)          # there and back in turn
        if not out: raise Halt("no way round was found that the guard allows")
        return out

    def go(self, q):
        """straight in the joints to q, slowly, a picture every few ticks. -> whether it got there"""
        s = self.s; share = np.radians(SLOW) / s.vmax; stuck = 0
        while True:
            e = q - s.told[:5]
            if np.abs(e).max() < np.radians(.15): return True
            step = e / max(np.abs(e).max(), 1e-9) * min(share, np.abs(e).max() / (s.vmax * s.DT)); ok = s.tick(np.append(step, 0.)); self.n += 1; stuck = 0 if ok else stuck + 1
            if self.n % EVERY == 0: self.pictures += self.src.frame("wrist") is not None
            if self.n % 25 == 0: self.src.frame("phone")
            if self.n % 5 == 0 and self.beside is not None: self.beside(self)
            if stuck > 25: self.say(f"  the way is blocked here ({s.why}): going on with the next one"); return False

    def run(self, limit=300.):
        s = self.s; self.src = self.eyes.src; t0 = s.now(); done = 0; end = "the sweep was not completed"
        try:
            W = self.ways(); self.say(f"sweeping {len(W)} times from side to side, about {sum(np.degrees(np.abs(b - a).max()) for a, b in W) / SLOW + 6 * len(W):.0f} s. Fingers stay about {1e2 * FREE - 2:.0f} cm above the table")
            self.go(np.r_[s.told[0], W[0][0][1:]])                            # first straight up, only then to the side: the home pose is lower than a tower of three cubes
            for i, (a, b) in enumerate(W):
                if s.now() - t0 > limit: break
                self.go(a); s.wait_a_moment(5); done += self.go(b); s.wait_a_moment(5); self.say(f"  {i + 1} of {len(W)} done")
            end = "the sweep is complete (nothing was to be sorted)" if done == len(W) else f"{done} of {len(W)} sweeps were complete"
        except Halt as e: end = str(e)
        s.rest(); s.g.holding = False                                        # it grips nothing. Fingers that were shut all along count as holding something, and then the arm would not fold
        return dict(end=end, what="sweep", seconds=round(s.now() - t0, 1), sweeps=done, pictures=self.pictures, places=self.b.est.round(4).tolist(), refused=s.refused, blocked=s.blocked)


if __name__ == "__main__":
    from live import robot
    RUN.Sorter = Sweep                                                       # robot.main() takes it from there
    if "--method" not in " ".join(sys.argv): sys.argv += ["--method", "hand"]          # the world model is not needed for looking
    for k, f in (("--eye", "eye_real.pt"), ("--hand", "hand_real.pt")):
        if k not in sys.argv: sys.argv += [k, str(Path(__file__).resolve().parent / "out" / f)]
    robot.main()
