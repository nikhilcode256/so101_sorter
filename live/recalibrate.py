"""Five looks at the same spot of the table with the wrist turned differently, for calibrating the camera on the hand and the phone together (live/two_cameras.py does the calculating).

It grips nothing and never goes low. Everything around it is live/robot.py as it is: SPACE as stop key, the word MOVE, the guard, rising, coming back, folding, records.
A camera that sits a little askew on the hand turns its error with the wrist; an error of the phone or of a height does not. That is why the wrist turns.

  python live/recalibrate.py            only looks, nothing moves
  bash calibrate.sh                     REAL MOTION, slow: at most 12 degrees per second, about a minute"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live import run as RUN  # noqa: E402
from live import sweep as SW  # noqa: E402
from live.belief import HI, LO, PAN  # noqa: E402
from live.servo import Halt  # noqa: E402
from live.view import CAM_R, CAM_T  # noqa: E402

SPEED = 12.                   # degrees per second, fastest joint
FREE = .155                   # m: as in sweep.py, where the arm itself went with it on 27 December
LOWEST = .125                 # m: on the way between two looks
HOLD = 35                     # ticks of .04 s it holds still at every look, after it has come to rest
REST = 15
# turn of the wrist (deg, model), lean of the line of sight (share of the way sideways, outwards), m from the camera to the spot
LOOKS = [(-90, (0, 0), .26), (-155, (0, 0), .26), (-125, (.40, 0), .28), (-60, (-.40, 0), .28), (-25, (0, .30), .27)]


class Five(SW.Sweep):
    def aim(self, spot, turn, lean, away, seed=0):
        """joints (5) from which the camera looks at spot (x, y on the table), leaning like that -> (joints, how far it misses in mm, how far the fingers stay up in m) or None"""
        import torch
        r = np.random.default_rng(seed); f = np.arctan2(spot[1] - PAN[1], spot[0] - PAN[0]); out, side = np.array([np.cos(f), np.sin(f), 0]), np.array([-np.sin(f), np.cos(f), 0]); want = lean[0] * side + lean[1] * out - [0, 0, 1.]; want /= np.linalg.norm(want)
        lo, hi = LO + .06, HI - .06; n = 60000; q = np.zeros((n, 5)); q[:, 0] = np.clip(f + r.uniform(-.7, .7, n), lo[0], hi[0]); q[:, 1:4] = r.uniform(lo[1:4], hi[1:4], (n, 3)); q[:, 4] = np.clip(np.radians(turn), lo[4], hi[4]); wide = .05; best = None
        for _ in range(7):
            with torch.no_grad(): x, R, low = self.arm(torch.as_tensor(np.c_[q, np.full(len(q), .5)], dtype=torch.float32))
            x, R, low = x.double().numpy(), R.double().numpy(), low.double().numpy(); eye, z = x + R @ CAM_T, (R @ CAM_R)[:, :, 2]; d = (eye[:, 2] - self.b.tz) / np.maximum(-z[:, 2], .05); hit = eye + d[:, None] * z; miss = np.hypot(hit[:, 0] - spot[0], hit[:, 1] - spot[1])
            cost = miss / .008 + np.abs(d - away) / .02 + np.degrees(np.arccos(np.clip(z @ want, -1, 1))) / 4 + 200 * np.maximum(FREE + self.b.tz - low, 0) / .01; k = np.argsort(cost)[:40]
            if best is None or cost[k[0]] < best[0]: best = float(cost[k[0]]), q[k[0]].copy(), 1e3 * float(miss[k[0]]), float(low[k[0]] - self.b.tz)
            q = q[np.repeat(k, 500)]; q[:, :4] = np.clip(q[:, :4] + r.normal(0, wide, (len(q), 4)), lo[:4], hi[:4]); wide /= 2
        return best[1:] if best[3] >= FREE - .002 and best[2] < 25 and self.fine(best[1]) else None

    def free(self, a, b):
        """is the straight way in the joints from a to b allowed by the guard, and high enough?"""
        for t in np.linspace(0, 1, max(3, int(np.degrees(np.abs(b - a).max()) / 3))):
            q = a + t * (b - a)
            if not self.fine(q) or self.hand(np.append(q, .5))[2] - self.b.tz < LOWEST: return False
        return True

    def spot(self):
        """the place with the most to see around it, well within reach: things there give the cameras something to agree on. -> the places to try, best first"""
        import os
        P = self.b.est[:, :2]; G = np.array([[PAN[0] + d * np.cos(a), PAN[1] + d * np.sin(a)] for d in np.arange(.20, .301, .02) for a in np.radians(np.arange(-40, 41, 5))]); s = np.exp(-((G[:, None] - P[None])**2).sum(2) / 2 / .06**2).sum(1)
        if os.environ.get("BOARD"): s = -np.hypot(*(G - PAN - [.27, 0.]).T)          # calibrate.sh: the printed board lies there
        return G[np.argsort(-s)]

    def looks(self):
        """-> (spot, the five poses): the first spot at which at least four looks are possible"""
        best = None
        for n, c in enumerate(self.spot()[::9][:8]):
            L = [self.aim(c, *k) for k in LOOKS]; q = [x[0] for x in L if x is not None]
            if L[0] is None: continue
            if best is None or len(q) > len(best[1]): best = c, q
            if len(q) == len(LOOKS): break
        if best is None or len(best[1]) < 4: raise Halt("no spot was found that can be looked at from four sides")
        return best

    def go(self, q):
        slow, SW.SLOW = SW.SLOW, SPEED
        try: return super().go(q)
        finally: SW.SLOW = slow

    def still(self, n):
        s = self.s
        for i in range(n):
            s.wait_a_moment(1); self.pictures += self.src.frame("wrist") is not None
            if i % 5 == 0: self.src.frame("phone")

    def run(self, limit=240.):
        s = self.s; self.src = self.eyes.src; t0 = s.now(); times = []; end = "the looks were not completed"; c = np.zeros(2); Q = []
        try:
            c, Q = self.looks(); high = np.r_[s.told[0], Q[0][1:4], s.told[4]]; self.say(f"{len(Q)} looks at x={1e3 * c[0]:.0f} y={1e3 * c[1]:.0f} mm with the wrist turned to {', '.join(f'{np.degrees(q[4]):.0f}' for q in Q)} degrees. Fingers stay about {1e2 * FREE - 2:.0f} cm above the table")
            self.go(high); at = high                                            # first up, only then to the side: the home pose is lower than a tower of three cubes
            for i, q in enumerate(Q):
                if s.now() - t0 > limit: break
                if i and not self.free(at, q):
                    if not (self.free(at, Q[0]) and self.free(Q[0], q)): self.say(f"  look {i + 1}: no clear way there, left out"); continue
                    self.go(Q[0]); at = Q[0]
                if not self.go(q): at = s.told[:5].copy(); continue
                at = q; self.still(REST); a = s.now(); self.still(HOLD); times.append([round(a, 3), round(s.now(), 3)]); self.beside is not None and self.beside(self); self.say(f"  look {i + 1} of {len(Q)} done")
            end = "all looks are done (nothing was to be sorted)" if len(times) == len(Q) else f"{len(times)} of {len(Q)} looks are done"
        except Halt as e: end = str(e)
        s.rest(); s.g.holding = False                                        # it grips nothing, see sweep.py
        return dict(end=end, what="recalibrate", seconds=round(s.now() - t0, 1), spot=np.round(c, 4).tolist(), looks=times, joints=[np.round(q, 4).tolist() for q in Q], pictures=self.pictures, places=self.b.est.round(4).tolist(), refused=s.refused, blocked=s.blocked)


if __name__ == "__main__":
    from live import robot
    RUN.Sorter = Five                                                        # robot.main() takes it from there
    if "--method" not in " ".join(sys.argv): sys.argv += ["--method", "hand"]
    sys.argv += ["--no-order"]                                               # nothing is sorted here
    for k, f in (("--eye", "eye_real.pt"), ("--hand", "hand_real.pt")):
        if k not in sys.argv: sys.argv += [k, str(Path(__file__).resolve().parent / "out" / f)]
    robot.main()
