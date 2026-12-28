"""Looks where something is in doubt: from which pose of the arm would the camera on the hand see most of it, for the least time on the way?

Two questions send it out. Where is a thing whose place is not known? The belief keeps a map of all places where it can still be (behind a high bin, under the arm, in another bin); the hand goes where it sees
most of what is left of that map. And is the work really done? A cube that was let go may have jumped out of its bin, and the phone often cannot see into one. As long as the eyes do not vouch for every cube,
the hand goes where it can see into the bin. If the cube is not there, the belief says so, and the work goes on.

  Look().choose(joints, told, belief, vmax) -> motion, record                is it done?       None as motion: nothing is in doubt any more
  Look().find(joints, told, belief, vmax, things) -> motion, record          where are these?  None: there is no place left where looking would help
"""
import numpy as np
import torch

from live.belief import CELLS, FLOOR, HI, LO, OVER, PAN
from live.model import Arm
from live.view import CAM_F, CAM_R, CAM_T

STEP = .2                                                 # s between two decisions
ENOUGH = .95                                              # a cube counts as sorted when that sure
ABOVE = .015                                              # m the fingers stay above everything on the way
N = 5000                                                  # poses that are compared


class Look:
    def __init__(self, seed=4):
        """poses with the hand over the table and the camera looking down, all of them possible for this arm"""
        self.arm = Arm(); r = np.random.default_rng(seed); Q = []
        while sum(map(len, Q)) < N:
            q = r.uniform(LO, HI, (20000, 5)); x, R, low = self.hand(q); h = x[:, :2] - PAN; ahead = h[:, 0] * np.cos(q[:, 0]) - h[:, 1] * np.sin(q[:, 0]); ok = (low > .02) & (low < .26) & (R[:, 2, 2] > .3) & (np.hypot(h[:, 0], h[:, 1]) < .42) & (ahead > .08) & ((R @ CAM_R)[:, 2, 2] < -.5); Q.append(q[ok])
        self.q = np.concatenate(Q)[:N]; self.x, self.R, self.low = self.hand(self.q); self.eye = self.x + self.R @ CAM_T; self.cam = self.R @ CAM_R; self.goal = None; self.floor = None

    def hand(self, q, jaw=1.):
        with torch.inference_mode(): x, R, low = self.arm(torch.as_tensor(np.c_[q, np.full(len(q), jaw)], dtype=torch.float32))
        return x.double().numpy(), R.double().numpy(), low.double().numpy()

    def sees(self, b, i, middle=False):
        """from which poses can the camera see cube i in its bin (or one in the middle of it)? Not behind the fingers, not too far, and over the rim"""
        p = np.r_[b.est[3 + i if middle else i, :2], b.est[3 + i, 2] + FLOOR + b.half[i]]; v = p - self.eye; c = np.einsum("nji,nj->ni", self.cam, v); z = np.maximum(c[:, 2], 1e-3); u, w = CAM_F * c[:, 0] / z, CAM_F * c[:, 1] / z; far = np.linalg.norm(v, axis=1)
        n = -v[:, :2]; D = np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-6); n = n / D[:, None]; o = p[:2] - b.est[3 + i, :2]; s = n @ o; r = b.br[i]; s = np.sqrt(np.maximum(s * s + r * r - o @ o, 0)) - s; over = p[2] - s * v[:, 2] / D - b.est[3 + i, 2] - b.bh[i]
        return (c[:, 2] > .05) & (far < .30) & (np.abs(u) < 240) & (w > -190) & (w < 70) & (over > OVER + .006)

    def shows(self, P):
        """from which poses (N) can the camera see each of these places (k, 3)? What stands in between does not count"""
        v = P[None] - self.eye[:, None]; c = np.einsum("nji,nkj->nki", self.cam, v); z = np.maximum(c[:, :, 2], 1e-3); u, w = CAM_F * c[:, :, 0] / z, CAM_F * c[:, :, 1] / z; return (c[:, :, 2] > .05) & (c[:, :, 2] < .42) & (np.abs(u) < 270) & (w > -200) & (w < 70)

    def height(self, b, x):
        """how high things stand around these places of the hand (n, 3) -> (n)"""
        top = np.r_[b.est[:3, 2] + b.half, b.est[3:, 2] + b.bh]; r = np.r_[b.half * 1.5, b.br * 1.3] + .06; d = np.hypot(x[:, None, 0] - b.est[:, 0], x[:, None, 1] - b.est[:, 1]); return np.where(d < r, top, b.tz).max(1)

    def choose(self, m, told, b, vmax):
        """m, told: five joints and the opening, measured and commanded; b: the belief; vmax: rad/s"""
        chance = b.sorted_by(); doubt = [i for i in range(3) if chance[i] < ENOUGH]; rec = dict(T=None, chance=[round(float(c), 2) for c in chance])
        if not doubt: return None, rec
        gain = np.zeros(N)
        for i in doubt: s = self.sees(b, i); old = b.viewed[i]; gain += s * (1 - chance[i] + .05) * (1. if np.isnan(old[0]) else 1 - np.exp(-((self.eye - old)**2).sum(1) / .04**2))          # from where it was seen last there is nothing new to see
        a, more = self.go(gain, m, told, b, vmax); return a, dict(rec, **more)

    def find(self, m, told, b, vmax, things):
        """things: which places are not known. What the hand holds it keeps"""
        gain = np.zeros(N); rec = dict(T=None, lost=[int(i) for i in things])
        if self.floor is None or abs(self.floor - b.tz) > .01: self.floor = float(b.tz); self.seen = self.shows(np.c_[CELLS, np.full(len(CELLS), self.floor + .01)])
        into = np.stack([self.sees(b, k, True) for k in range(3)], 1)
        for i in things:
            G = b.map.get(int(i))
            if G is not None: gain += self.seen @ G[:-3] + into @ G[-3:]
        if gain.max() < .02: return None, rec
        a, more = self.go(gain, m, told, b, vmax, None if b.cling < 0 else 0.); return a, dict(rec, **more)

    def go(self, gain, m, told, b, vmax, jaw=1.):
        """one motion towards the pose that shows most for its time, over everything that stands in the way. jaw: what the fingers do; None as before"""
        x, R, low = self.hand(np.asarray(m, float)[None, :5], m[5]); need = self.height(b, x + R[:, :, 2] * -.1)[0] + ABOVE; jaw = 1. if jaw is None else jaw; up = np.array([0., -.7, 0, 0, 0, jaw]); rec = {}
        if low[0] < need: return up, dict(rec, look="up")          # out of the bin first
        way = np.abs(self.q - told[:5]).max(1) / vmax; ok = self.low > self.height(b, self.x + self.R[:, :, 2] * -.1) + ABOVE; score = np.where(ok, gain, 0.) / (.6 + way)
        if self.goal is not None and ok[self.goal]: score[self.goal] *= 1.4          # what was begun is carried through
        for j in np.argsort(-score)[:12]:
            if score[j] <= 0: break
            p = told[:5] + np.linspace(.1, 1, 8)[:, None] * (self.q[j] - told[:5]); X, Q, L = self.hand(p)
            if (L < self.height(b, X + Q[:, :, 2] * -.1) + .5 * ABOVE).any(): continue
            self.goal = int(j); d = self.q[j] - told[:5]; far = np.abs(d).max(); a = np.zeros(6); a[:5] = d / max(far, vmax * STEP); a[5] = jaw; return a, dict(rec, look=int(j), shows=round(float(gain[j]), 2))
        self.goal = None; return up, dict(rec, look="higher")
