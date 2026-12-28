"""Where should the fingers go? For the wanted cube, wherever it stands: many ways of taking hold of it are thought through (which two faces, how slanted, how deep, how wide open), each is judged by
one number, and the best one is approached. For letting go it is the same with places in the bin.

The number is the chance that the grip holds (HOLDS, fitted to the grips of the real arm) times the chance that hand and fingers get there without touching anything else. There are no cases: a bin
beside the cube, a pile, a rim or the table are all surfaces that take up room, and turn the best way of gripping by themselves.

  Teacher().act(S, T) -> motion (6), record          S: Belief.state(), T: wanted cube. 
  Mix().act(S, T, a) -> motion, record                 the same together with the trained hand, whose motion a is: this is what the robot uses (live/plan.py)"""
import numpy as np
import torch

from live.belief import FIX, FLOOR, GAP, HI, LO, PAN
from live.model import BH, BR, CLING, EST, HALF, M_, SD, SPEED, SQ, STUCK, TOLD, TZ, VSTEP, YAW, Arm

BOX = [(0, [-.0025, 0, -.022], [.0325, .015, .015]), (0, [-.0114, 0, -.0985], [.0036, .0042, .0044]), (0, [-.0147, 0, -.0893], [.0048, .0068, .005]), (0, [-.0183, 0, -.0744], [.0067, .008, .0099]), (0, [-.0226, 0, -.0544], [.0094, .010, .0101]), (0, [-.0242, 0, -.042], [.011, .0155, .005]), (0, [-.0025, .0807, -.0116], [.030, .017, .017]), (0, [-.005, 0, -.010], [.022, .030, .036]),
       (1, [0, -.0055, .019], [.010, .0175, .024]), (1, [-.0085, -.0757, .0189], [.0042, .0048, .0042]), (1, [-.0042, -.065, .0189], [.0062, .006, .0068]), (1, [-.0016, -.042, .0189], [.0066, .017, .008])]          # the hand and the moving finger as boxes (robust/so101/so101.xml)
UNIT = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if abs(x) + abs(y) + abs(z) in (1, 3)], float); EDGE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
HAND, JAW = (np.concatenate([np.array(p) + UNIT * s for k, p, s in BOX if k == i]) for i in (0, 1))
JAW_AT = np.array([.0202, .0188, -.0234]); JAW_R = np.array([[1., 0, 0], [0, 0, -1.], [0, 1., 0]])
SLANT = np.radians([10., 0, -10, -20, -30, -40, -52, -66]); TIGHT = .002          # negative slant: the hand leans back towards the base
WALL = .0015
DROP = .3                                          # log chance that a cube jumps out again when it falls 10 cm, growing with the square: measured in the practice world with and without bounce (up to 6 cm nearly none)


HOLDS = np.array([-1.15, -1.07, -1.61, 2.75])          # log odds that a grip lifts: per cm too high, per 10 degrees more than 20 off a face, per cm to the side, and at best; fitted to 133 grips of the real arm


def holds(high, off, side):
    """log odds that closing here lifts the cube on the real arm. high: how far the fingers' ends are too high (m), off: closing direction off a face (rad), side: past the middle (m)"""
    return HOLDS[0] * np.clip(high, 0, .08) / .01 + HOLDS[1] * np.maximum(np.degrees(off) - 20, 0) / 10 + HOLDS[2] * np.minimum(side, .08) / .01 + HOLDS[3]


def width(share): return np.interp(share, GAP[:, 0], GAP[:, 1])
def share(w): return np.interp(w, GAP[:, 1], GAP[:, 0])
def turn(z, a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) if np.ndim(z) == 0 else None


class Teacher:
    def __init__(self, seed=0):
        self.arm = Arm(); self.fit(); self.r = np.random.default_rng(seed); self.lo, self.hi = np.array(LO), np.array(HI); g = np.random.default_rng(1); q = g.uniform(LO, HI, (14000, 5)); q[:, 0] = 0; q[:, 4] = -2.3; x, R = self.fk(q); p = x + R @ np.array([.010, 0, -.0955]); k = (p[:, 0] > .10) & (p[:, 2] > -.06) & (p[:, 2] < .30) & (R[:, 2, 2] > .3); self.pq = q[k]; s = np.arctan2(R[k, 0, 2], R[k, 2, 2]); self.pool = np.c_[p[k, 0] / .02, p[k, 2] / .02, s / .15]; self.pool2 = (self.pool**2).sum(1)
        self.jl, self.jh = self.arm.lo, self.arm.hi; q = np.array([[0., 0, 0, 0, -2.3], [0., 0, 0, 0, -2.2]]); _, R = self.fk(q); v = R[0].T @ R[1]; self.sign = np.sign(v[1, 0]); self.forget()

    square = .1          # how exactly the closing direction is wanted

    def forget(self): self.firm = 0; self.shut = 1.; self.bad = []; self.still = 0; self.near = 9.; self.via = None; self.kind = None; self.goal = None; self.off = None; self.T = None; self.n = 0

    def slowly(self, q):
        with torch.inference_mode(): x, R, _ = self.arm(torch.as_tensor(np.c_[q, np.full(len(q), .5)], dtype=torch.float32))
        return x.double().numpy(), R.double().numpy()

    def fit(self):
        """place and direction of the hand are sums of products of sines and cosines of the joints (three joints turn about parallel axes): the factors are found once, then one product of matrices gives them"""
        q = np.random.default_rng(2).uniform(-1.5, 1.5, (600, 5)); x, R = self.slowly(q); a, b = self.waves(q); self.A = np.linalg.lstsq(a, x, rcond=None)[0]; self.B = np.linalg.lstsq(b, R.reshape(-1, 9), rcond=None)[0]; q = np.random.default_rng(3).uniform(-1.5, 1.5, (200, 5)); x, R = self.slowly(q); y, Q = self.fk(q); assert abs(x - y).max() < 1e-5 and abs(R - Q).max() < 1e-4, (abs(x - y).max(), abs(R - Q).max())

    @staticmethod
    def waves(q):
        a = q[:, 1]; b = a + q[:, 2]; c = b + q[:, 3]; o = np.ones(len(q)); p = np.stack([o, np.cos(q[:, 0]), np.sin(q[:, 0])], 1); cc, sc = np.cos(c), np.sin(c); r = np.stack([o, np.cos(q[:, 4]), np.sin(q[:, 4])], 1); u = np.stack([o, np.cos(a), np.sin(a), np.cos(b), np.sin(b), cc, sc], 1); n = len(q); return (u[:, :, None] * p[:, None]).reshape(n, 21), ((np.stack([o, cc, sc], 1)[:, :, None] * p[:, None]).reshape(n, 9, 1) * r[:, None]).reshape(n, 27)

    def fk(self, q): a, b = self.waves(q); return a @ self.A, (b @ self.B).reshape(-1, 3, 3)

    # ------------------------------------------------------------ joints for a wish
    def solve(self, c, v, s, n, q=None, steps=7):
        """joints for which the point c (k, 3) lies at v (k, 3) in the hand's frame, the fingers slant by s (k) outwards, and the closing direction is n (k, 3), as far as this arm can. -> q, how far off (k)"""
        k = len(c)
        if q is None:
            d = c[:, :2] - PAN; az = np.arctan2(d[:, 1], d[:, 0]); up = np.c_[np.sin(s), np.cos(s)] * (v[:, 2:3] + .0955); want = np.c_[(np.hypot(d[:, 0], d[:, 1]) + PAN[0] - up[:, 0]) / .02, (c[:, 2] - up[:, 1]) / .02, s / .15]; i = ((want**2).sum(1)[:, None] - 2 * want @ self.pool.T + self.pool2).argmin(1); q = self.pq[i].copy(); q[:, 0] = -az; _, R = self.fk(q); a = np.arctan2((R[:, :, 1] * n).sum(1), (R[:, :, 0] * n).sum(1)) * self.sign; q[:, 4] += a; q[:, 4] = np.where(q[:, 4] > self.hi[4], q[:, 4] - 2 * np.pi, np.where(q[:, 4] < self.lo[4], q[:, 4] + 2 * np.pi, q[:, 4]))
        q = np.clip(q, self.lo, self.hi); E = np.concatenate([np.zeros((1, 5)), 2e-3 * np.eye(5)]); lam = np.full(k, 1e-2); I = np.eye(5); r = None
        for _ in range(steps):          # Levenberg-Marquardt: a step counts only if it helps; a joint at its limit that would leave it is held there
            Q = (q[:, None] + E).reshape(-1, 5); a = self.miss(Q, *(np.repeat(b, 6, 0) for b in (c, v, s, n))).reshape(k, 6, 5); r = a[:, 0]; J = np.swapaxes(a[:, 1:] - a[:, :1], 1, 2) / 2e-3; g = np.einsum("kij,ki->kj", J, r); stop = (q <= self.lo + 1e-6) & (g > 0) | (q >= self.hi - 1e-6) & (g < 0); J = J * ~stop[:, None]; g = g * ~stop
            H = np.swapaxes(J, 1, 2) @ J; d = np.linalg.solve(H + lam[:, None, None] * (I * (1e-3 + np.einsum("kii->ki", H))[:, None]), g[..., None])[..., 0]; d *= np.minimum(1, .6 / np.maximum(np.abs(d).max(1), 1e-9))[:, None]; q1 = np.clip(q - d, self.lo, self.hi); r1 = self.miss(q1, c, v, s, n); ok = (r1**2).sum(1) < (r**2).sum(1); q = np.where(ok[:, None], q1, q); lam = np.where(ok, lam * .1, lam * 10)
        return q, np.abs(self.miss(q, c, v, s, n)).max(1)

    def miss(self, q, c, v, s, n):
        x, R = self.fk(q); d = np.einsum("nji,nj->ni", R, c - x) - v; h = x[:, :2] - PAN; u = np.c_[np.cos(q[:, 0]), -np.sin(q[:, 0])]; t = np.arctan2(R[:, 0, 2] * u[:, 0] + R[:, 1, 2] * u[:, 1], R[:, 2, 2]); return np.c_[d / .01, (t - s) / .5, (R[:, :, 1] * n).sum(1) / self.square]          # the slant is a wish only

    # ------------------------------------------------------------ room
    def points(self, x, R, jaw, cube=None):
        """points on hand and fingers (k, m, 3); cube: (offset, rotation, half) of one between the fingers"""
        k = len(x); a = self.jl + np.broadcast_to(jaw, k) * (self.jh - self.jl); c, s = np.cos(a), np.sin(a); Z = np.zeros((k, 3, 3)); Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1], Z[:, 2, 2] = c, -s, s, c, 1; J = JAW_AT + np.einsum("ij,kjl,ml->kmi", JAW_R, Z, JAW); P = np.concatenate([np.broadcast_to(HAND, (k, *HAND.shape)), J], 1)
        if cube is not None: P = np.concatenate([P, np.broadcast_to(cube[0] + cube[2] * .95 * UNIT @ cube[1].T, (k, len(UNIT), 3))], 1)
        return x[:, None] + np.einsum("kij,kmj->kmi", R, P)

    def room(self, P, w, skip=(), own=None):
        """distance of points P (.., 3) from everything that is there: table, bins, cubes. skip: cubes that do not count"""
        d = P[..., 2] - w["tz"]
        for i in range(3):
            v = P - w["est"][3 + i]; r, h = w["br"][i], w["bh"][i]
            if w["sq"][i] > .5: y = w["yaw"][3 + i]; a, b = np.abs(v[..., 0] * np.cos(y) + v[..., 1] * np.sin(y)), np.abs(-v[..., 0] * np.sin(y) + v[..., 1] * np.cos(y)); rho = np.maximum(a, b)
            else: rho = np.hypot(v[..., 0], v[..., 1])
            z = v[..., 2]; r0 = .62 * r; L = (r - r0)**2 + h * h; t = np.clip(((rho - r0) * (r - r0) + z * h) / L, 0, 1); e = np.hypot(rho - r0 - t * (r - r0), z - t * h) - WALL; d = np.minimum(d, np.where(rho < r0, np.minimum(e, np.abs(z - FLOOR)), e))
        for i in range(3):
            if i in skip: continue
            y = w["yaw"][i]; v = P - w["est"][i]; u = np.abs(np.stack([v[..., 0] * np.cos(y) + v[..., 1] * np.sin(y), -v[..., 0] * np.sin(y) + v[..., 1] * np.cos(y), v[..., 2]], -1)) - w["half"][i]; d = np.minimum(d, np.sqrt((np.maximum(u, 0)**2).sum(-1)) + np.minimum(u.max(-1), 0))
        return d

    def sweep(self, x, R, jaw, shut, w, T):
        """least room of the moving finger on its way from open to closed; the wanted cube itself does not count. Otherwise it would close around the wall of a bin and lift it with the cube"""
        return np.min([self.room(self.points(x, R, float(j))[:, len(HAND):], w, (T,)).min(1) for j in np.linspace(jaw, shut, 6)[1:]], 0)

    def free(self, d, w, sd=0.): return -np.logaddexp(0, -(d - TIGHT) / (.0015 + .5 * sd))          # log chance not to touch, with so much room and the place known to sd

    def hit(self, x, R):
        """cost of going again where the hand was stopped by something nobody saw: like touching, for poses close to that one"""
        J = np.zeros(len(x))
        for p, Q in self.bad: a = np.arccos(np.clip((np.einsum("kji,ji->k", R, Q) - 1) / 2, -1, 1)); J += 2.5 * np.exp(-((x - p)**2).sum(1) / .012**2 - (a / .35)**2)
        return J

    # ------------------------------------------------------------ ways to hold, places to let go
    def holds(self, x, R, w, T):
        h = w["half"][T]; v = np.einsum("kji,kj->ki", R, w["est"][T] - x) - (FIX + [h, 0, 0]); y = w["yaw"][T]; N = np.array([[np.cos(y), np.sin(y), 0], [-np.sin(y), np.cos(y), 0]]); off = np.arccos(np.clip(np.abs(np.einsum("kj,nj->kn", R[:, :, 0], N)).max(1), 0, 1)); side = np.hypot(v[:, 1], np.maximum(np.abs(v[:, 0]) - .015, 0)); return -np.logaddexp(0, -holds(-v[:, 2], off, side)) - .02 * off / np.radians(1) * .5, v, off          # among equally good ones the squarest

    def grips(self, w, T, q0):
        sd = float(np.clip(w["sd"][T], .002, .02) - .002); h, c, y = w["half"][T], w["est"][T], w["yaw"][T]; N = np.array([[np.cos(a), np.sin(a), 0] for a in y + np.arange(4) * np.pi / 2]); far = np.hypot(*(c[:2] - PAN)); S = SLANT[(-SLANT > (far - .33) * 4) & (-SLANT < .25 + max(far - .18, 0) * 5)]; D = np.array([.016, .010, .004, -.003]); A = [(n, s, d) for n in range(4) for s in S for d in D]
        if not A: return None                                                 # out of reach, however the hand is held
        n, s, d = np.array([a[0] for a in A]), np.array([a[1] for a in A]), np.array([a[2] for a in A])
        v = np.c_[np.full(len(A), FIX[0] + h + .006), np.zeros(len(A)), FIX[2] + d]; q, miss = self.solve(np.broadcast_to(c, (len(A), 3)), v, s, N[n]); ok = miss < 1.5          # not where it was aimed counts but where the hand gets: holds() judges the pose reached
        if not ok.any(): return None
        q, n, s, d = q[ok], n[ok], s[ok], d[ok]; x, R = self.fk(q); good, _, _ = self.holds(x, R, w, T); best = None; x0, R0, q_, n_, s_, d_, good_ = x, R, q, n, s, d, good
        for more in (.026, .013, .007):
            if more < .01 and best is not None and best["clear"] > -.3: break          # only where it is tight
            x, R, q, n, s, d, good = x0, R0, q_, n_, s_, d_, good_
            jaw = float(share(min(2 * h + more, .084))); P = self.points(x, R, jaw); up = np.arange(0, .061, .012); G = [self.room(P + R[:, None, :, 2] * u, w, (), None).min(1) for u in up]; e = self.free(np.min(G, 0), w, sd); J = good + e - .7 * np.abs(q - q0).max(1) - self.hit(x, R) - (0. if more > .02 else .25 if more > .01 else .6)
            top = np.argsort(-J)[:20]; J, e, x, R, q, n, s, d, good = J[top], e[top], x0[top], R0[top], q_[top], n_[top], s_[top], d_[top], good_[top]; c_ = self.free(self.sweep(x, R, jaw, float(share(2 * h)), w, T) + .001, w, sd); J = J + c_; e = e + c_
            if self.goal is not None and self.goal["kind"] == "grip": g = self.goal; J = J + .5 * ((N[n] @ g["nv"] > .8) & (np.abs(s - g["s"]) < .2) & (abs(more - g["more"]) < .001))
            k = int(J.argmax())
            if best is None or J[k] > best["J"]: best = dict(kind="grip", J=float(J[k]), q=q[k], x=x[k], R=R[k], n=int(n[k]), s=float(s[k]), more=more, jaw=jaw, good=float(good[k]), clear=float(e[k]), up=R[k][:, 2], v=R[k].T @ (c - x[k]), nv=N[n[k]])
        return best

    def places(self, w, T, q0, x0, R0):
        """where to let go: the cube in its bin, as low as it goes, without the fingers getting stuck when they open"""
        h = w["half"][T]; b = w["est"][3 + T]; off, C = self.off; far = np.hypot(*(b[:2] - PAN)); S = SLANT[(-SLANT > (far - .33) * 4 - .4) & (-SLANT < .5 + max(far - .15, 0) * 5)]; Y = np.arange(8) * np.pi / 4; A = [(y, s, r) for y in Y for s in S for r in (0., .3)]
        if not A: return None
        y, s, o = (np.array(v) for v in zip(*A)); N = np.c_[np.cos(y), np.sin(y), np.zeros(len(y))]
        room_ = max(w["br"][T] - 1.3 * h, .008); inn = [i for i in range(3) if i != T and np.hypot(*(w["est"][i, :2] - b[:2])) < w["br"][T]]; best = None
        for z in (.003, .015, .03, .045, .06, .08):
            c = np.c_[b[:2] + N[:, :2] * (o * room_)[:, None], np.full(len(y), max(b[2], w["tz"]) + FLOOR + z + h)]; q, _ = self.solve(c, np.broadcast_to(off, (len(y), 3)), s, N, steps=6); x, R = self.fk(q); p = x + np.einsum("kij,j->ki", R, off); aside = np.hypot(*(p[:, :2] - b[:2]).T) / room_; ok = aside < max(.8, aside.min() + .15)          # not where it was aimed counts but where the cube gets; if the middle is out of reach, as near as it goes
            q, x, R, p, aside, a = q[ok], x[ok], R[ok], p[ok], aside[ok], s[ok]; low = h * np.abs(np.einsum("kj,jl->kl", R[:, 2], C)).sum(1); under = p[:, 2] - low - max(b[2], w["tz"]) - FLOOR; lift = np.maximum(.002 - under, 0); x = x + np.c_[lift * 0, lift * 0, lift]
            P0, P1 = self.points(x, R, float(share(2 * h)), (off, C, h)), self.points(x, R, float(share(2 * h + .014))); e = self.free(np.minimum(self.room(P0, w, (T,)).min(1) + .001, self.room(P1, w, (T,)).min(1)), w, w["sd"][3 + T]); J = e - DROP * (np.maximum(under, 0) / .1)**2 - .5 * np.abs(q - q0).max(1) - self.hit(x, R) - 1.2 * aside**2
            if self.goal is not None and self.goal["kind"] == "place": g = self.goal; J = J + .8 * np.exp(-((x - g["x"])**2).sum(1) / .02**2)
            k = int(J.argmax())
            if best is None or J[k] > best["J"]: best = dict(kind="place", J=float(J[k]), q=q[k], x=x[k], R=R[k], s=float(a[k]), nv=R[k][:, 0], v=off, high=float(under[k]), clear=float(e[k]), up=np.array([0, 0, 1.]))
        return best

    # ------------------------------------------------------------ one decision
    def act(self, S, T):
        S = np.asarray(S, float); w = dict(est=S[EST].reshape(6, 3), sd=S[SD], yaw=S[YAW], half=S[HALF], br=S[BR], bh=S[BH], sq=S[SQ], tz=float(S[TZ][0])); q, told, jaw, jtold = S[M_][:5], S[TOLD][:5], S[M_][5], S[TOLD][5]; cl = S[CLING]; h = w["half"][T]; (x,), (R,) = self.fk(q[None]); v = VSTEP * (1 + float(S[SPEED][0])); a = np.zeros(6)
        if T != self.T: self.forget(); self.T = T
        held = cl[T] > .5; other = cl.sum() > .5 and not held
        if other: a[1] = -.5; a[5] = 1.; return a, dict(why="lets go of the wrong one")
        b = w["est"][T] - w["est"][3 + T]
        if not held and np.hypot(b[0], b[1]) < w["br"][T] - .2 * h and b[2] < w["bh"][T] + .9 * h:          # it lies where it belongs: away from it, straight up
            Q, _ = self.solve(x[None] + [[0, 0, .03]], np.zeros((1, 3)), np.array([np.arctan2(R[0, 2] * np.cos(-q[0]) + R[1, 2] * np.sin(-q[0]), R[2, 2])]), R[None, :, 0], q[None], 3); D = Q[0] - told; a[:5] = D / max(np.abs(D).max(), v) * (width(jaw) > 2 * h + .004); a[5] = 1. if width(jaw) < 2 * h + .014 else 0.; self.goal = None; return a, dict(why="leaves it")
        unsure = float(np.clip(w["sd"].max(), .002, .02)) - .002          # more room where places are less well known
        self.firm = 0 if not held else self.firm + 1 if self.shut - jaw < .012 else self.firm; self.shut = jaw
        if held and self.firm < 2: a[5] = -1.; return a, dict(why="closes firmly")          # carried only when the fingers have come to rest on it
        kind = "place" if held else "grip"
        if held: self.goal = None if self.off is None else self.goal; y = w["yaw"][T]; self.off = (R.T @ (w["est"][T] - x), R.T @ np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1.]]))
        if not held: self.off = None
        if self.kind != kind: self.kind = kind; self.near = 9.; self.still = 0; self.via = None
        if self.goal is None or self.goal["kind"] != kind or self.n % 3 == 0:
            g = self.places(w, T, q, x, R) if held else self.grips(w, T, q); self.goal = g if g is not None else self.goal
        self.n += 1; g = self.goal
        if g is None or g["kind"] != kind: a[1] = -.4; a[5] = -1. if held else 1.; return a, dict(why="no way")
        c = w["est"][T] if not held else g["x"] + g["R"] @ g["v"]; x1 = c - g["R"] @ g["v"]; e = x - x1; along = float(e @ g["up"]); side = float(np.linalg.norm(e - along * g["up"])); ang = np.arccos(np.clip((np.trace(g["R"].T @ R) - 1) / 2, -1, 1)); wide = width(jaw); rec = dict(kind=kind, side=side, along=along, ang=float(np.degrees(ang)), J=g["J"])
        far = max(side, .3 * abs(along)) + .5 * abs(along) + .04 * ang; self.still = 0 if far < self.near - .002 else self.still + 1; self.near = min(self.near, far)
        if self.still > 9: self.bad.append((x + 0, R + 0) if side < .02 else (g["x"], g["R"])); self.bad.append((g["x"], g["R"])); self.still = 0; self.near = 9.; self.goal = None; self.via = None; a[1] = -1.; a[5] = -1. if held else 0.; return a, dict(rec, why="blocked")
        if held:
            if (w["est"][3:, 2] > w["tz"] + .012).any() and w["est"][T, 2] > w["tz"] + h + .012: self.bad.append((x + 0, R + 0)); self.goal = None; a[5] = 1.; return a, dict(rec, why="lets go of a bin")          # something else comes up with the cube
            top = max(.035 + unsure + w["bh"][T] - g["high"], .012)
            if side < .009 and along < .007 and ang < .3: a[5] = 1.; return a, dict(rec, why="lets go")
            a[5] = -1.; s = min(1.3 * max(side - .006, 0) + .06 * max(ang - .25, 0), top)
        else:
            good, vv, off = self.holds(x[None], R[None], w, T); good = float(good[0]); rec["now"] = good; between = abs(vv[0, 0]) < .02 and abs(vv[0, 1]) < .016 and side < .02
            if between and good > g["good"] - .15 and along < .006 or side < .007 and along < .004 and ang < .12 or S[STUCK][0] > .5 and between and jtold < jaw: a[5] = -1.; return a, dict(rec, why="closes")
            need = 2 * h + min(.008, .7 * g["more"]); a[5] = np.clip((g["jaw"] - jtold) / .4, -1, 1); s = min(1.5 * max(side - .009, 0) + .08 * max(ang - .15, 0), .06)
            if .012 < along < .09 and self.room(self.points((x - g["up"] * along)[None], R[None], jaw), w).min() < .001: s = max(s, min(along, 2 * h + .012))          # straight down from here something would be touched: line up first
            if wide < need and along < 2 * h + .012: s = max(s, 2 * h + .012 if side < .03 else .06)
        # the way there: straight if nothing is in it, else up first
        t = x1 + g["up"] * s; Q, _ = self.solve(np.array([t + g["R"] @ g["v"]]), g["v"][None], np.array([g["s"]]), g["nv"][None], g["q"][None], 5)
        if _[0] > .8: self.square = 1.; Q, _ = self.solve(np.array([t + g["R"] @ g["v"]]), g["v"][None], np.array([g["s"]]), g["nv"][None], q[None], 6); self.square = .1          # up there the place matters, not the angle
        qt = Q[0]; cube = (self.off[0], self.off[1], h) if held else None; skip = (T,)

        def way(q_a, q_b, m=0): m = m or int(np.clip(np.abs(q_b - q_a).max() / .035, 4, 28)); L = q_a + np.linspace(0, 1, m)[1:, None] * (q_b - q_a); X, RR = self.fk(L); return self.room(self.points(X, RR, jaw, cube), w, skip if held else ()).min(1)
        here = self.room(self.points(x[None], R[None], jaw, cube), w, skip if held else ()).min(); d = way(q, qt); goal_ok = min(here, float(d[-1])); rec["here"] = here
        if self.via is not None and (np.abs(self.via[0] - q).max() < .06 or self.via[1] <= 0): self.via = None
        if self.via is not None: self.via[1] -= 1; qt = self.via[0]; rec["via"] = True
        elif d[:-1].min() < min(.002 + (.010 + unsure) * min(1., side / .06) if held else .005 + .5 * unsure, goal_ok) - 3e-4 and (side > .01 or here < .001 and held):
            az = np.array([[*PAN, 0]]); best = None
            for up, pull in ((.03, 0), (.06, 0), (.09, 0), (.12, 0), (.05, .04), (.08, .08), (.12, .06), (.03, .08)):
                r_ = x[:2] - PAN; r_ = r_ / max(np.hypot(*r_), 1e-6); p = x + np.r_[-pull * r_, up]; s0 = np.arctan2(R[0, 2] * np.cos(-q[0]) + R[1, 2] * np.sin(-q[0]), R[2, 2]); Qv, m = self.solve(p[None], np.zeros((1, 3)), np.array([s0]), R[None, :, 0], q[None], 3)
                if m[0] > .6: continue
                f = min(way(q, Qv[0]).min(), way(Qv[0], qt).min()); cost = min(f, .013 + unsure) * 200 - 4 * up - 3 * pull
                if best is None or cost > best[0]: best = (cost, Qv[0])
            if best is not None: qt = best[1]; rec["via"] = True; self.via = [qt, 8]
        sag = np.clip(told - q, -.08, .08) * (np.abs(S[-8:-3]).max() < .3); D = qt + .9 * sag - told; a[:5] = D / max(np.abs(D).max(), v); return a, dict(rec, why="moves", s=s)


class Mix:
    """The learned hand and the calculated way together. Who leads depends on one thing: how well the place of the wanted cube is known. While it is not known well, the learned hand leads; it has learned
    to go where the cameras see better. As soon as it is known better than `known` (m, one standard deviation), so well that the fingers can be placed by it, the best way of gripping is worked out and
    followed, until it is known worse than twice that. A cube between the fingers is known: it is carried and let go the way that is worked out. If the calculation gets no further, the learned hand goes on.

      act(S, T, a) -> motion, record          a: what the learned hand wants to do"""
    REST = 12                                                              # decisions the learned hand has at least when the calculation got no further

    def __init__(self, known=.006, seed=0): self.t = Teacher(seed); self.known = known; self.T = None; self.lead = False; self.rest = 0

    def act(self, S, T, a):
        t = self.t; S = np.asarray(S, float); held = S[CLING][T] > .5; sd = float(S[SD][T])
        if T != self.T: self.T = T; t.forget(); self.lead = False; self.rest = 0
        if not held and t.kind == "place": t.forget(); self.lead = False          # let go or lost
        self.rest = max(self.rest - 1, 0); self.lead = held or not self.rest and sd < self.known * (2 if self.lead else 1)
        if self.lead:
            b, rec = t.act(S, T)
            if rec["why"] != "no way" and (held or rec["why"] != "blocked"): return np.clip(b, -1, 1), dict(rec, by="calculated")
            self.rest = 0 if held else self.REST; self.lead = False
            if rec["why"] == "blocked": return np.clip(b, -1, 1), dict(rec, by="calculated")
        if not held: t.goal = None
        return a, dict(by="learned")


def true_state(P):
    """what is really there, in the layout of Belief.state: for the teacher in the practice world only; the hand that learns from it is told what the cameras show"""
    S = np.asarray(P.state(), float).copy(); q = P.d.qpos[P.q[:5]]; S[M_][:5] = q; S[TOLD][:5] = P.cmd[:5] - P.dq; S[EST] = P.p.ravel(); S[SD] = .002; S[YAW] = P.yaw; S[HALF] = P.half; S[BR] = P.br; S[BH] = P.bh; S[SQ] = P.sq; S[TZ] = P.tz; t = P.touch[:3, :2].all(1); S[CLING] = t & (np.arange(3) == (P.T if t[P.T] else int(t.argmax()))); return S
