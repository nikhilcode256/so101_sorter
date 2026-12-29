"""Where should the fingers go? For the wanted cube, wherever it stands: many ways of taking hold of it are thought through (which two faces, how slanted, how deep, how wide open), each is judged by
one number, and the best one is approached. For letting go it is the same with places in the bin.

The number is the chance that the grip holds (HOLDS, fitted to the grips of the real arm) times the chance that hand and fingers get there without touching anything else. There are no cases: a bin
beside the cube, a pile, a rim or the table are all surfaces that take up room, and turn the best way of gripping by themselves.

  Teacher().act(S, T) -> motion (6), record          S: Belief.state(), T: wanted cube. 
  Mix().act(S, T, a) -> motion, record                 the same together with the trained hand, whose motion a is: this is what the robot uses (live/plan.py)"""
import numpy as np
import torch

from live.belief import FIX, FLOOR, GAP, HI, LO, PAN
from live.belief import STUCK as STOPS
from live.model import BH, BR, CLING, EST, HALF, M_, SD, SPEED, SQ, STUCK, TOLD, TZ, VSTEP, YAW, Arm

BOX = [(0, [-.0025, 0, -.022], [.0325, .015, .015]), (0, [-.0114, 0, -.0985], [.0036, .0042, .0044]), (0, [-.0147, 0, -.0893], [.0048, .0068, .005]), (0, [-.0183, 0, -.0744], [.0067, .008, .0099]), (0, [-.0226, 0, -.0544], [.0094, .010, .0101]), (0, [-.0242, 0, -.042], [.011, .0155, .005]), (0, [-.0025, .0807, -.0116], [.030, .017, .017]), (0, [-.005, 0, -.010], [.022, .030, .036]),
       (1, [0, -.0055, .019], [.010, .0175, .024]), (1, [-.0085, -.0757, .0189], [.0042, .0048, .0042]), (1, [-.0042, -.065, .0189], [.0062, .006, .0068]), (1, [-.0016, -.042, .0189], [.0066, .017, .008])]          # the hand and the moving finger as boxes (robust/so101/so101.xml)
UNIT = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if abs(x) + abs(y) + abs(z) in (1, 3)], float); EDGE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
HAND, JAW = (np.concatenate([np.array(p) + UNIT * s for k, p, s in BOX if k == i]) for i in (0, 1))
JAW_AT = np.array([.0202, .0188, -.0234]); JAW_R = np.array([[1., 0, 0], [0, 0, -1.], [0, 1., 0]])
SLANT = np.radians([10., 0, -10, -20, -30, -40, -52, -66]); TIGHT = .002          # negative slant: the hand leans back towards the base
WALL = .0015
SKIM = .004                                         # the fingers may skim the table on their way
STOOD, TRIES = 5, 30                                # decisions: after so many without any motion of the joints something is in the way; after so many without coming closer another way is taken
DROP = .3                                          # log chance that a cube jumps out again when it falls 10 cm, growing with the square: measured in the practice world with and without bounce (up to 6 cm nearly none)


HOLDS = np.array([-1.15, -1.07, -1.61, 2.75])          # log odds that a grip lifts: per cm too high, per 10 degrees more than 20 off a face, per cm to the side, and at best; fitted to 133 grips of the real arm


def holds(high, off, side):
    """log odds that closing here lifts the cube on the real arm. high: how far the fingers' ends are too high (m), off: closing direction off a face (rad), side: past the middle (m)"""
    return HOLDS[0] * np.clip(high, 0, .08) / .01 + HOLDS[1] * np.maximum(np.degrees(off) - 20, 0) / 10 + HOLDS[2] * np.minimum(side, .08) / .01 + HOLDS[3]


def width(share): return np.interp(share, GAP[:, 0], GAP[:, 1])
def share(w): return np.interp(w, GAP[:, 1], GAP[:, 0])
def log_ndtr(x): return torch.special.log_ndtr(torch.as_tensor(np.asarray(x, float))).numpy()          # log chance that something known to one sd is on the right side, x sd away from the edge
def turn(z, a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) if np.ndim(z) == 0 else None


class Teacher:
    def __init__(self, seed=0):
        self.arm = Arm(); self.fit(); self.r = np.random.default_rng(seed); self.lo, self.hi = np.array(LO), np.array(HI); g = np.random.default_rng(1); q = g.uniform(LO, HI, (14000, 5)); q[:, 0] = 0; q[:, 4] = -2.3; x, R = self.fk(q); p = x + R @ np.array([.010, 0, -.0955]); k = (p[:, 0] > .10) & (p[:, 2] > -.06) & (p[:, 2] < .30) & (R[:, 2, 2] > .3); self.pq = q[k]; s = np.arctan2(R[k, 0, 2], R[k, 2, 2]); self.pool = np.c_[p[k, 0] / .02, p[k, 2] / .02, s / .15]; self.pool2 = (self.pool**2).sum(1)
        self.jl, self.jh = self.arm.lo, self.arm.hi; q = np.array([[0., 0, 0, 0, -2.3], [0., 0, 0, 0, -2.2]]); _, R = self.fk(q); v = R[0].T @ R[1]; self.sign = np.sign(v[1, 0]); self.forget()

    square = .1          # how exactly the closing direction is wanted
    to = None            # where the cube goes: None its own bin, 0..2 a bin, TABLE a free place on the table (live/order.py says so)
    went = None

    def bin(self, T): return T if self.to is None else self.to if self.to < 3 else None          # the bin it goes to, if it goes to one

    def forget(self): self.firm = 0; self.shut = 1.; self.bad = []; self.still = 0; self.near = 9.; self.via = None; self.kind = None; self.goal = None; self.off = None; self.T = None; self.n = 0; self.way = []; self.wish = 0.; self.going = 0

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
        k = len(x); a = self.jl + np.broadcast_to(jaw, k) * (self.jh - self.jl); c, s = np.cos(a), np.sin(a); Z = np.zeros((k, 3, 3)); Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1], Z[:, 2, 2] = c, -s, s, c, 1; J = JAW_AT + JAW @ np.swapaxes(JAW_R @ Z, 1, 2); P = np.concatenate([np.broadcast_to(HAND, (k, *HAND.shape)), J], 1)
        if cube is not None: P = np.concatenate([P, np.broadcast_to(cube[0] + cube[2] * .95 * UNIT @ cube[1].T, (k, len(UNIT), 3))], 1)
        return x[:, None] + P @ np.swapaxes(R, 1, 2)

    def room(self, P, w, skip=(), own=None, table=0., each=False):
        """table: so much nearer may the table be than anything else: it cannot be dragged along. distance of points P (.., 3) from everything that is there: table, bins, cubes. skip: cubes that do not count"""
        d = P[..., 2] - w["tz"] + table; D = [d] if each else None
        for i in range(3):
            v = P - w["est"][3 + i]; r, h = w["br"][i], w["bh"][i]
            if w["sq"][i] > .5: y = w["yaw"][3 + i]; a, b = np.abs(v[..., 0] * np.cos(y) + v[..., 1] * np.sin(y)), np.abs(-v[..., 0] * np.sin(y) + v[..., 1] * np.cos(y)); rho = np.maximum(a, b)
            else: rho = np.hypot(v[..., 0], v[..., 1])
            z = v[..., 2]; r0 = .62 * r; L = (r - r0)**2 + h * h; t = np.clip(((rho - r0) * (r - r0) + z * h) / L, 0, 1); e = np.hypot(rho - r0 - t * (r - r0), z - t * h) - WALL; f = np.where(rho < r0, np.minimum(e, np.abs(z - FLOOR)), e)
            if "solid" in w and w["solid"][i]:          # a finger inside it would have the wall between itself and the other one: all of its inside counts as filled
                out = r0 + (r - r0) * np.clip(z / h, 0, 1); f = np.where((rho < out) & (z >= h), np.minimum(f, z - h), np.where((rho < out) & (z > 0), -np.minimum(e + WALL, h - z) - WALL, f))
            if "within" in w and w["within"][i]:          # the wanted cube lies in it: beside the wall, outside, is just as much the wrong side as its inside is for a cube that lies outside
                out = r0 + (r - r0) * np.clip(z / h, 0, 1); f = np.where((rho >= out) & (z < h), -np.minimum(e + WALL, h - z) - WALL, f)
            f = f - (w["pad"][3 + i] if "pad" in w else 0.); d = np.minimum(d, f); D is None or D.append(f)
        for i in range(3):
            if i in skip: D is None or D.append(np.full(P.shape[:-1], 9.)); continue
            y = w["yaw"][i]; v = P - w["est"][i]; u = np.abs(np.stack([v[..., 0] * np.cos(y) + v[..., 1] * np.sin(y), -v[..., 0] * np.sin(y) + v[..., 1] * np.cos(y), v[..., 2]], -1)) - w["half"][i]; f = np.sqrt((np.maximum(u, 0)**2).sum(-1)) + np.minimum(u.max(-1), 0) - (w["pad"][i] if "pad" in w else 0.); d = np.minimum(d, f); D is None or D.append(f)
        return D if each else d

    PAD = 1.

    SOLID = 1.

    def inside(self, w, T):
        """the bins the wanted cube lies in"""
        c = w["est"][T]; b = w["est"][3:]; return (np.hypot(*(b - c)[:, :2].T) < w["br"]) & (c[2] - w["half"][T] < b[:, 2] + w["bh"])

    def solid(self, w, T, held):
        """on the way: bins no finger may reach into. All but the one the wanted cube lies in, and the one it is to be let go in"""
        s = ~self.inside(w, T) & (self.SOLID > 0)
        if held and self.bin(T) is not None: s[self.bin(T)] = False
        return s

    def sides(self, w, T):
        """for gripping there is one rule for every wall: both fingers on the side of it where the cube is, or the wall is gripped as well"""
        i = self.inside(w, T); return dict(w, solid=~i, within=i)

    def pad(self, w, T, held):
        """everything counts as larger by a share of what its place is uncertain by, beyond what the cube's own is (the fingers go by the cube); the wanted cube and, for letting go, its bin are aimed at and stay as they are"""
        p = self.PAD * np.clip(np.asarray(w["sd"], float) - .003, 0, .02); p[T] = 0.
        if held and self.bin(T) is not None: p[3 + self.bin(T)] = 0.
        return p

    def free(self, d, w, sd=0.): return -np.logaddexp(0, -(d - TIGHT) / (.0015 + .5 * sd))          # log chance not to touch, with so much room and the place known to sd

    def hit(self, x, R):
        """cost of going again where the hand was stopped by something nobody saw: like touching, for poses close to that one"""
        J = np.zeros(len(x))          # one failure says that something there is not as believed; a second one says the same again, and with time things move and are seen anew
        for p, Q, n in self.bad: a = np.arccos(np.clip((np.einsum("kji,ji->k", R, Q) - 1) / 2, -1, 1)); J = np.maximum(J, 2.5 * np.exp(-((x - p)**2).sum(1) / .012**2 - (a / .35)**2 - (self.clock - n) / self.FADES))
        return J
    FADES = 75.                                        # decisions (15 s) after which a failure counts for a third
    clock = tried = 0

    # ------------------------------------------------------------ ways to hold, places to let go

    HOPE = .05                                         # below this chance nothing is tried while something better may still turn up
    KNOWN = .004                                       # m: how far off hand and things are beyond what the belief says of itself
    HIGH = 2.                                          # log odds a grip loses per half cube that the fingers hold above its middle: from 133 grips of the real arm (HOLDS: 1.15 per cm, cubes of 35 mm)
    HOLD = 2.32, 1.55                                  # log odds that a grip holds, and what being askew takes off: from 1529 grips tried out in the practice world, cubes of 20 to 50 mm. It knows no size

    def score(self, x, R, jaw, w, T, way=True):
        """log chance that closing the fingers here takes hold of the cube and of nothing else, for hands (k). Nothing but room against doubt: every condition is a distance that must be larger than nought, known as well as
        the two things are between which it is measured. -> (k), of that: the hold alone (k)"""
        k = len(x); jaw = np.broadcast_to(jaw, k); h, c, y = w["half"][T], w["est"][T], w["yaw"][T]; sd = np.asarray(w["sd"], float); own = np.hypot(sd[T], self.KNOWN); u = np.array([own, *np.hypot(sd[3:], own), *np.hypot(sd[:3], own)]); u[4 + T] = own
        v = np.einsum("kji,kj->ki", R, c - x) - FIX; a = np.arctan2(R[:, 1, 0], R[:, 0, 0]) - y; off = np.abs((a + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        push = np.maximum(v[:, 0] - FIX[0] - h, 0); grows = np.exp(np.minimum(push / h, 8.))          # a thing pushed by one finger turns and slides off to the side: what it is off the middle grows with the way, by e for every cube width (squared: half a width)
        askew = ((v[:, 1]**2 + own**2) * grows + v[:, 2]**2 + own**2) / h**2 + (np.arcsin(np.clip(R[:, 2, 0], -1, 1))**2 + np.arcsin(np.clip(R[:, 2, 1], -1, 1))**2 + off**2) / (np.pi / 4)**2          # how far it is from being held square and in the middle: places in half widths of the cube, angles in eighths of a turn, doubt counts as distance
        hold = -np.logaddexp(0, -(self.HOLD[0] - self.HOLD[1] * askew - self.HIGH * np.maximum(-v[:, 2], 0) / h))          # above its middle the fingers hold less than the practice world believes: the real grips say how much less
        hold = np.where((v[:, 0] > 0) & (v[:, 0] < width(jaw)), hold, -99.)          # its middle is between the two fingers, or closing them takes hold of nothing
        # so far the closing finger pushes it until it lies against the one that stands still. Up to then it must stay on what carries it, if that is another cube
        for j in range(3):
            e = c - w["est"][j]; hj = w["half"][j]
            if j == T or not .5 * (h + hj) < e[2] < 1.5 * (h + hj) or np.hypot(e[0], e[1]) > h + hj: continue
            yj = w["yaw"][j]; to = e[:2] - push[:, None] * R[:, :2, 0]; over = np.maximum(np.abs(to @ [np.cos(yj), np.sin(yj)]), np.abs(to @ [-np.sin(yj), np.cos(yj)])); hold = hold + log_ndtr((hj - over) / np.hypot(own, sd[j]))
        W = {a: b for a, b in self.sides(w, T).items() if a != "pad"}; P = self.points(x, R, jaw); D = np.stack(self.room(P, W, (), None, SKIM, each=True)).min(-1)
        if way:
            for up in np.arange(.012, .061, .012): D = np.minimum(D, np.stack(self.room(P + R[:, None, :, 2] * up, W, (), None, SKIM, each=True)).min(-1))
            shut = float(share(2 * h))
            for a in np.linspace(0, 1, 7)[1:]: D[:4 + 3] = np.minimum(D, self.others(self.room(self.points(x, R, jaw + a * np.minimum(shut - jaw, 0))[:, len(HAND):], W, (T,), None, SKIM, each=True), T))
        return hold + log_ndtr(D / u[:, None]).sum(0), hold

    @staticmethod
    def others(D, T): D = np.stack(D).min(-1); D[4 + T] = 9.; return D

    ABOVE = .06                                        # m: so far above the grip the way down has been looked at
    ON = .88                                           # share of its last step that the hand still moves after it was told to stop (measured in the practice world: motors and pictures are late)
    SHUT = 2.35                                        # s: from fully open to closed (measured)
    stop = 0
    DEEP = True
    TRY = 9.                                           # s: closing the fingers, seeing whether it holds, lifting: what every try takes, from wherever the hand comes

    def spent(self, q, q0, shut=0., w=None):
        """log of the time a try takes, so that chance / time is what is looked for: cubes lifted per second. A grip close by is worth more than one just as good on the other side of the cube. Where something is in the straight way the hand has to go up and down again"""
        t = np.abs(q - q0).max(1) / (VSTEP / .2) + self.SHUT * shut          # the way there, and closing the fingers from as far open as they are
        if w is not None: k = len(q); X, RR = self.fk((q0 + np.linspace(0, 1, 7)[1:-1, None, None] * (q - q0)).reshape(-1, 5)); d = self.room(self.points(X, RR, .5), {a: b for a, b in w.items() if a not in ("pad", "solid")}, (), None, SKIM).min(1).reshape(5, k).min(0); t = t + 2. * (d < 0)
        return np.log(t + self.TRY)

    def grips(self, w, T, q0, n=220, again=2):
        """The best way to take hold of the cube from here. Any hand that could is drawn: every side of the cube, turned a little or not, leaning as far as this arm can, high or low on it, more or less open, the cube nearer to
        the one finger or the other. Each is judged by score(). Around the best ones it is drawn again, closer. Nothing is prescribed, sizes and places are what was measured"""
        h, c, y = w["half"][T], w["est"][T], w["yaw"][T]; r = self.r; most = float(width(.95)) - 2 * h - .001
        if most <= .001: return None
        lo, hi = np.array([-.5, -1.25, -h - .004, 0., .1, -.5 * h]), np.array([.5, .25, h, most, .9, .5 * h]); U = r.uniform(lo, hi, (n, 6)); U[:n // 2, 0] *= .2; U[:n // 2, 5] *= .2; side = np.arange(n) % 4; q1 = None; best = None; stay = -1e9; g = self.goal if self.goal is not None and self.goal["kind"] == "grip" and "u" in self.goal else None
        for turn_ in range(1 + again):
            if turn_ == 0 and g is not None: U[0], side[0] = g["u"], g["side"]          # what it is about to do is one of them
            a = y + side * np.pi / 2 + U[:, 0]; N = np.c_[np.cos(a), np.sin(a), np.zeros(len(a))]; v = np.c_[FIX[0] + h + U[:, 3] * U[:, 4], U[:, 5], FIX[2] + U[:, 2]]; q, miss = self.solve(np.broadcast_to(c, (len(a), 3)), v, U[:, 1], N, q1, 7 if q1 is None else 4); x, R = self.fk(q); jaw = share(2 * h + U[:, 3])
            J, _ = self.score(x, R, jaw, w, T, False); J = J - self.spent(q, q0, jaw - share(2 * h)) - self.hit(x, R); top = np.argsort(-J - self.like(x, R, c, g))[:20]; full, hold = self.score(x[top], R[top], jaw[top], w, T); Jt = full - self.spent(q[top], q0, jaw[top] - share(2 * h), w) - self.hit(x[top], R[top]); like = self.like(x[top], R[top], c, g); k = int((Jt + like).argmax()); i = top[k]
            if best is None or Jt[k] + like[k] > stay: stay = Jt[k] + like[k]; best = dict(kind="grip", J=float(Jt[k]), q=q[i], x=x[i], R=R[i], u=U[i].copy(), side=int(side[i]), n=int(side[i]), s=float(U[i, 1]), more=float(U[i, 3]), jaw=float(jaw[i]), good=float(hold[k]), clear=float(full[k] - hold[k]), up=R[i][:, 2], v=R[i].T @ (c - x[i]), nv=N[i])
            if turn_ == again: break
            e = top[np.argsort(-Jt - like)[:8]]; m = 72; j = e[np.arange(m) % len(e)]; j[-9:] = e[0]; U1 = np.clip(U[j] + r.normal(0, 1, (m, 6)) * (hi - lo) * (.12 if turn_ == 0 else .05), lo, hi); q1 = q[j]; side = side[j]; U = U1
        return best if best is not None and best["good"] > -50 else None          # no hand this arm can make has the cube between its fingers: there is no grip

    STAY = 1.          # so much better (log of chance / time) must something else look before what is being done is left: every look and every draw gives a slightly different sum
    def like(self, x, R, c, g):
        """what a hand is worth more because it goes on with what is being done"""
        if g is None: return np.zeros(len(x))
        a = np.arccos(np.clip((np.einsum("kji,ji->k", R, g["R"]) - 1) / 2, -1, 1)); return self.STAY * np.exp(-((x - c + g["R"] @ g["v"])**2).sum(1) / .03**2 - (a / .6)**2)

    def above(self, x1, g, off, R, jaw, w):
        """how far above the grip the hand has to stay as long as it is off its line by `off` and turned like R: down from ABOVE as far as nothing is in the way"""
        up = np.linspace(self.ABOVE, 0, 9); W = {a: b for a, b in self.sides(w, self.T).items() if a != "pad"}; X = x1 + up[:, None] * g["up"]
        now, best = (self.room(self.points(X + o, np.broadcast_to(Q, (9, 3, 3)), j), W, (), None, SKIM).min(1) for o, Q, j in ((off, R, jaw), (0., g["R"], g["jaw"]))); k = np.flatnonzero(now < np.minimum(best, .002) - .001); return 0. if not len(k) else float(up[max(k[0] - 1, 0)])

    def now_(self, x, R, jaw, w, T): return float(self.score(x[None], R[None], jaw, w, T)[0][0] - self.hit(x[None], R[None])[0])          # what has been tried from here and caught nothing counts here too

    def places(self, w, T, q0, x0, R0):
        """where to let go: the cube in its bin, as low as it goes, without the fingers getting stuck when they open"""
        if self.bin(T) is None: return self.aside(w, T, q0)
        B = self.bin(T); h = w["half"][T]; b = w["est"][3 + B]; off, C = self.off; far = np.hypot(*(b[:2] - PAN)); S = SLANT[(-SLANT > (far - .33) * 4 - .4) & (-SLANT < .5 + max(far - .15, 0) * 5)]; Y = np.arange(8) * np.pi / 4; A = [(y, s, r) for y in Y for s in S for r in (0., .3)]
        if not A: return None
        y, s, o = (np.array(v) for v in zip(*A)); N = np.c_[np.cos(y), np.sin(y), np.zeros(len(y))]
        room_ = max(w["br"][B] - 1.3 * h, .008); best = None
        for z in (.003, .015, .03, .045, .06, .08):
            c = np.c_[b[:2] + N[:, :2] * (o * room_)[:, None], np.full(len(y), max(b[2], w["tz"]) + FLOOR + z + h)]; q, _ = self.solve(c, np.broadcast_to(off, (len(y), 3)), s, N, steps=6); x, R = self.fk(q); p = x + np.einsum("kij,j->ki", R, off); aside = np.hypot(*(p[:, :2] - b[:2]).T) / room_; ok = aside < max(.8, aside.min() + .15)          # not where it was aimed counts but where the cube gets; if the middle is out of reach, as near as it goes
            q, x, R, p, aside, a = q[ok], x[ok], R[ok], p[ok], aside[ok], s[ok]; low = h * np.abs(np.einsum("kj,jl->kl", R[:, 2], C)).sum(1); under = p[:, 2] - low - max(b[2], w["tz"]) - FLOOR; lift = np.maximum(.002 - under, 0); x = x + np.c_[lift * 0, lift * 0, lift]
            P0, P1 = self.points(x, R, float(share(2 * h)), (off, C, h)), self.points(x, R, float(share(2 * h + .014))); e = self.free(np.minimum(self.room(P0, w, (T,)).min(1) + .001, self.room(P1, w, (T,)).min(1)), w, w["sd"][3 + B]); J = e - DROP * (np.maximum(under, 0) / .1)**2 - .5 * np.abs(q - q0).max(1) - self.hit(x, R) - 1.2 * aside**2
            if self.goal is not None and self.goal["kind"] == "place": g = self.goal; J = J + .8 * np.exp(-((x - g["x"])**2).sum(1) / .02**2)
            k = int(J.argmax())
            if best is None or J[k] > best["J"]: best = dict(kind="place", J=float(J[k]), q=q[k], x=x[k], R=R[k], s=float(a[k]), nv=R[k][:, 0], v=off, high=float(under[k]), clear=float(e[k]), up=np.array([0, 0, 1.]))
        return best

    CLEAR = .05                                        # m: so much room around a cube that was put aside is as good as any more
    def aside(self, w, T, q0):
        """a place on the table to put the cube down for now: with room around it, so that it is easily taken again and is in nobody's way, and not far"""
        h = w["half"][T]; off, C = self.off; X, Y = np.meshgrid(np.arange(.10, .40, .015), np.arange(-.30, .31, .015)); G = np.c_[X.ravel(), Y.ravel()]; d = np.hypot(*(G - PAN).T); G = G[(d > .17) & (d < .34)]; o = [i for i in range(3) if i != T]
        near = np.concatenate([np.hypot(*(G[:, None] - w["est"][3:, :2]).transpose(2, 0, 1)) - w["br"] * np.where(w["sq"] > .5, 1.42, 1.), np.hypot(*(G[:, None] - w["est"][o, :2]).transpose(2, 0, 1)) - 1.2 * w["half"][o]], 1).min(1) - 1.2 * h; x0, _ = self.fk(q0[None]); g = self.goal if self.goal is not None and self.goal["kind"] == "place" else None
        tight = np.maximum(self.CLEAR - near, 0) / self.CLEAR; k = np.argsort(4 * tight**2 + 2 * np.hypot(*(G - x0[0, :2]).T) - (0 if g is None else .8 * np.exp(-((G - (g["x"] + g["R"] @ off)[:2])**2).sum(1) / .02**2)))[:10]; k = k[near[k] > .004]
        if not len(k): return None
        A = [(i, y, s) for i in k for y in np.arange(8) * np.pi / 4 for s in (0., -.25, -.5)]; i, y, s = (np.array(v) for v in zip(*A)); N = np.c_[np.cos(y), np.sin(y), np.zeros(len(y))]; z0 = w["tz"] + .003; c = np.c_[G[i], np.full(len(i), z0 + h)]; q, miss = self.solve(c, np.broadcast_to(off, (len(y), 3)), s, N, steps=6); x, R = self.fk(q); p = x + np.einsum("kij,j->ki", R, off)
        low = h * np.abs(np.einsum("kj,jl->kl", R[:, 2], C)).sum(1); lift = np.maximum(z0 - (p[:, 2] - low), 0); x = x + np.c_[lift * 0, lift * 0, lift]; under = p[:, 2] + lift - low - w["tz"]; P1 = self.points(x, R, float(share(2 * h + .014))); e = self.free(self.room(P1, w, (T,), None, SKIM).min(1), w, .003)
        J = e - 30 * np.maximum(np.hypot(*(p[:, :2] - c[:, :2]).T) - .01, 0) / .01 - DROP * (np.maximum(under, 0) / .02)**2 - .5 * np.abs(q - q0).max(1) - self.hit(x, R) - 4 * tight[i]**2
        if g is not None: J = J + .8 * np.exp(-((x - g["x"])**2).sum(1) / .02**2)
        k = int(J.argmax()); return dict(kind="place", J=float(J[k]), q=q[k], x=x[k], R=R[k], s=float(s[k]), nv=R[k][:, 0], v=off, high=float(under[k]), clear=float(e[k]), up=np.array([0, 0, 1.]))

    # ------------------------------------------------------------ one decision
    def act(self, S, T):
        S = np.asarray(S, float); w = dict(est=S[EST].reshape(6, 3), sd=S[SD], yaw=S[YAW], half=S[HALF], br=S[BR], bh=S[BH], sq=S[SQ], tz=float(S[TZ][0])); q, told, jaw, jtold = S[M_][:5], S[TOLD][:5], S[M_][5], S[TOLD][5]; cl = S[CLING]; h = w["half"][T]; (x,), (R,) = self.fk(q[None]); v = VSTEP * (1 + float(S[SPEED][0])); a = np.zeros(6)
        if T != self.T: self.forget(); self.T = T
        if self.to != self.went: self.went = self.to; self.goal = None if self.kind == "place" else self.goal; self.via = None          # it goes somewhere else now
        held = cl[T] > .5; w["pad"] = self.pad(w, T, held); w["solid"] = self.solid(w, T, held); other = cl.sum() > .5 and not held
        if other: a[1] = -.5; a[5] = 1.; return a, dict(why="lets go of the wrong one")
        b = w["est"][T] - w["est"][3 + T]
        if not held and self.bin(T) == T and np.hypot(b[0], b[1]) < w["br"][T] - .2 * h and b[2] < w["bh"][T] + .9 * h:          # it lies where it belongs: away from it, straight up
            Q, _ = self.solve(x[None] + [[0, 0, .03]], np.zeros((1, 3)), np.array([np.arctan2(R[0, 2] * np.cos(-q[0]) + R[1, 2] * np.sin(-q[0]), R[2, 2])]), R[None, :, 0], q[None], 3); D = Q[0] - told; a[:5] = D / max(np.abs(D).max(), v) * (width(jaw) > 2 * h + .004); a[5] = 1. if width(jaw) < 2 * h + .014 else 0.; self.goal = None; return a, dict(why="leaves it")
        unsure = float(np.clip(w["sd"].max(), .002, .02)) - .002          # more room where places are less well known
        self.firm = 0 if not held else self.firm + 1 if self.shut - jaw < .012 else self.firm; before = self.shut; self.shut = jaw
        if held and self.firm < 2: a[5] = -1.; return a, dict(why="closes firmly")          # carried only when the fingers have come to rest on it
        kind = "place" if held else "grip"
        if held: self.goal = None if self.off is None else self.goal; y = w["yaw"][T]; self.off = (R.T @ (w["est"][T] - x), R.T @ np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1.]]))
        if not held: self.off = None
        if held: self.going = 0
        elif self.going:          # a closing that was begun is finished: whether it holds is known when the fingers rest on something or have met, not while the cube is still being pushed into place
            self.going += 1
            self.stop = self.stop + 1 if before - jaw < .012 and self.going > 3 else 0          # fingers that stand still rest on something: that is how a cube is held, and it takes a moment until that is certain
            if self.going <= 3 or self.stop < 5 and jaw > .03: a[5] = -1.; return a, dict(kind="grip", why="closes")
            self.going = 0; self.bad.append((x + 0, R + 0, self.clock)); self.goal = None; self.near = 9.; self.still = 0          # it caught nothing: the same again is less promising than another one
        if self.kind != kind: self.kind = kind; self.near = 9.; self.still = 0; self.via = None
        if self.goal is None or self.goal["kind"] != kind or self.n % 3 == 0:
            g = self.places(w, T, q, x, R) if held else self.grips(w, T, q); self.goal = g if g is not None else self.goal
        self.n += 1; g = self.goal
        if g is not None and not held and g["kind"] == "grip" and np.exp(g["good"] + g["clear"]) < self.HOPE * np.exp((self.tried - self.clock) / self.FADES) and not self.going: g = None          # as good as no chance: trying it only pushes things about. The longer nothing better turns up, the less is asked for
        if g is None or g["kind"] != kind: a[1] = -.4; a[5] = -1. if held else 1.; return a, dict(why="no way")
        c = w["est"][T] if not held else g["x"] + g["R"] @ g["v"]; x1 = c - g["R"] @ g["v"]; e = x - x1; along = float(e @ g["up"]); side = float(np.linalg.norm(e - along * g["up"])); ang = np.arccos(np.clip((np.trace(g["R"].T @ R) - 1) / 2, -1, 1)); wide = width(jaw); rec = dict(kind=kind, side=side, along=along, ang=float(np.degrees(ang)), J=g["J"])
        far = max(side, .3 * abs(along)) + .5 * abs(along) + .04 * ang; self.still = 0 if far < self.near - .002 else self.still + 1; self.near = min(self.near, far)
        self.way = [*self.way[-STOOD:], (q + 0, self.wish)]; stands = len(self.way) > STOOD and min(b for _, b in self.way[:-1]) > .06 and np.abs(q - self.way[0][0]).max() < .02          # the joints were told to go on for a second, and did not: something is in the way
        if stands or self.still > TRIES: self.bad.append((x + 0, R + 0, self.clock) if stands else (g["x"], g["R"], self.clock)); self.bad.append((g["x"], g["R"], self.clock)); self.way = []; self.still = 0; self.near = 9.; self.goal = None; self.via = None; a[1] = -1.; a[5] = -1. if held else 0.; self.wish = 0.; return a, dict(rec, why="blocked" if stands else "another way")
        self.wish = 0.
        if held:
            if (w["est"][3:, 2] > w["tz"] + .012).any() and w["est"][T, 2] > w["tz"] + h + .012: self.bad.append((x + 0, R + 0, self.clock)); self.goal = None; a[5] = 1.; return a, dict(rec, why="lets go of a bin")          # something else comes up with the cube
            top = max(.035 + unsure + (w["bh"].max() if self.bin(T) is None else w["bh"][self.bin(T)]) - g["high"], .012)
            if side < .009 and along < .007 and ang < .3: a[5] = 1.; return a, dict(rec, why="lets go")
            a[5] = -1.; s = min(1.3 * max(side - .006, 0) + .06 * max(ang - .25, 0), top)
        else:
            (xr,), (Rr,) = self.fk((q + self.ON * v * S[-8:-3])[None]); now = self.now_(xr, Rr, jaw, w, T); rec["now"] = now          # the same number that chose the grip decides when to close
            slack = .4 + .01 * self.still + float(self.spent(g["q"][None], q[None], g["jaw"] - share(2 * h))[0] - self.spent(q[None], q[None], jaw - share(2 * h))[0])          # it closes as soon as going on costs more than it gains: the same sum, chance / time
            qn = q + self.ON * v * S[-8:-3]; D = g["q"] - qn; (xn,), (Rn,) = self.fk((qn + D * min(1., v / max(np.abs(D).max(), 1e-9)))[None]); more = self.now_(xn, Rn, jaw, w, T) - now; rec["more"] = more          # what one more step towards the best grip would add
            deeper = self.DEEP and more > .2 / self.TRY and self.still < 3          # good enough is not the end: as long as a step adds more than its time costs, and the hand does come closer, it goes on. Coming from above it would else hold the cube by its upper edge
            if not deeper and now > g["good"] + g["clear"] - self.hit(g["x"][None], g["R"][None])[0] - slack: a[5] = -1.; self.going = 1; self.tried = self.clock; return a, dict(rec, why="closes")
            a[5] = np.clip((max(g["jaw"], jaw - .5 * STOPS) - jtold) / .4, -1, 1)          # on the way the fingers are never told to go further shut than they follow: fingers that stay behind are how a cube between them is noticed
            s = self.above(x1, g, e - along * g["up"], R, jaw, w)          # it comes down along the fingers, as score() has looked at it, and only as far as there is room for it where it is now: in line first, then down. From up there its own camera sees the cube best
        # the way there: straight if nothing is in it, else up first
        up = s * np.array([1., .75, .5, .25, 0.]) if not held else np.array([s]); k = len(up); lean = g["s"] if held else float(np.arctan2(g["R"][0, 2] * np.cos(g["q"][0]) - g["R"][1, 2] * np.sin(g["q"][0]), g["R"][2, 2])); same = lambda a, n=k: np.broadcast_to(a, (n, *np.shape(a)))  # noqa: E731
        t = x1 + up[:, None] * g["up"]; Q, off = self.solve(t + g["R"] @ g["v"], same(g["v"]), same(lean), same(g["nv"]), same(g["q"]), 5); i = 0
        if off[0] > .8: self.square = 1.; Q, off = self.solve(t + g["R"] @ g["v"], same(g["v"]), same(lean), same(g["nv"]), Q, 6); self.square = .1; i = int(np.argmax(off < .8)) if (off < .8).any() else int(off.argmin())          # up there the place matters, not the angle: the angle comes on the way down. Only as high as the arm reaches
        s = float(up[i]); Q = Q[i:i + 1]
        qt = Q[0]; cube = (self.off[0], self.off[1], h) if held else None; skip = (T,)

        def way(q_a, q_b, m=0): m = m or int(np.clip(np.abs(q_b - q_a).max() / .035, 4, 28)); L = q_a + np.linspace(0, 1, m)[1:, None] * (q_b - q_a); X, RR = self.fk(L); return self.room(self.points(X, RR, jaw, cube), w, skip if held else (), None, SKIM).min(1)
        here = self.room(self.points(x[None], R[None], jaw, cube), w, skip if held else (), None, SKIM).min(); d = way(q, qt); rec["here"] = here
        if self.via is not None and (np.abs(self.via[0] - q).max() < .06 or len(self.way) > 3 and np.abs(q - self.way[-4][0]).max() < .02 and self.via[3] > 3 or self.via[1] <= 0 or not held and way(q, self.via[0]).min() < min(self.via[2], here) - .004): self.via = None          # reached, or as near as the arm comes, or no longer free
        if self.via is not None: self.via[1] -= 1; self.via[3] += 1; qt = self.via[0]; rec["via"] = True
        elif (d[:-1].min() < min(.002 + (.010 + unsure) * min(1., side / .06) if held else .005 + .5 * unsure, float(d[-1])) - 2e-3) and (side > .01 or here < .001 and held):
            # the straight way comes too close to something. Ways over one place in between are compared with it by the least room on the way and by the room on average: when the hand touches something already,
            # the least is the same for all of them, and the one that comes free soonest wins: out along the fingers, not sideways with the thing that is between them
            worth = lambda *D: (lambda D: 200 * min(D.min(), .013 + unsure) + 200 * np.minimum(D, .013 + unsure).mean())(np.concatenate(D))  # noqa: E731
            best = (worth(d) - .6 * np.abs(qt - q).max(), None); r_ = x[:2] - PAN; r_ = r_ / max(np.hypot(*r_), 1e-6); s0 = np.arctan2(R[0, 2] * np.cos(-q[0]) + R[1, 2] * np.sin(-q[0]), R[2, 2])
            for to, how in ((R[:, 2] * .03, 0), (R[:, 2] * .06, 0), (R[:, 2] * .09, 0), (np.r_[0, 0, .03], 0), (np.r_[0, 0, .06], 0), (np.r_[0, 0, .09], 0), (np.r_[0, 0, .12], 0), (np.r_[-.04 * r_, .05], 0), (np.r_[-.08 * r_, .08], 0), (np.r_[-.06 * r_, .12], 0), (np.r_[-.08 * r_, .03], 0), (np.r_[0, 0, .03], 1), (np.r_[0, 0, .05], 1), (np.r_[0, 0, .075], 1), (np.r_[0, 0, .10], 1), *((None, 2) for _ in range(0 if held else 16))):          # from here, or above the goal and there already held like at the goal
                if how == 2: Qv = np.clip(qt + self.r.normal(0, 1, 5) * [.12, .35, .35, .35, .25] * self.r.uniform(.3, 1), self.lo, self.hi)[None]; m = [0.]          # any pose around the goal: whether it serves is seen from the way
                elif how: Qv, m = self.solve((x1 + g["R"] @ g["v"] + to + [0, 0, s])[None], g["v"][None], np.array([g["s"]]), g["nv"][None], g["q"][None], 4)
                else: Qv, m = self.solve((x + to)[None], np.zeros((1, 3)), np.array([s0]), R[None, :, 0], q[None], 3)
                if m[0] > (1.5 if how else .6) and held: continue
                cost = worth(way(q, Qv[0]), way(Qv[0], qt)) - .6 * (np.abs(Qv[0] - q).max() + np.abs(Qv[0] - qt).max())
                if cost > best[0]: best = (cost, Qv[0])
            if best[1] is not None: qt = best[1]; rec["via"] = True; self.via = [qt, 8 if held else 30, float(way(q, qt).min()), 0]
        self.wish = float(np.abs(qt - q).max()); sag = np.clip(told - q, -.08, .08) * (np.abs(S[-8:-3]).max() < .3); D = qt + .9 * sag - told; a[:5] = D / max(np.abs(D).max(), v); return a, dict(rec, why="moves", s=s)


class Mix:
    """The learned hand and the calculated way together. Who leads depends on one thing: how well the place of the wanted cube is known. While it is not known well, the learned hand leads; it has learned
    to go where the cameras see better. As soon as it is known better than `known` (m, one standard deviation), so well that the fingers can be placed by it, the best way of gripping is worked out and
    followed, until it is known worse than twice that. A cube between the fingers is known: it is carried and let go the way that is worked out. If the calculation gets no further, the learned hand goes on.

      act(S, T, a) -> motion, record          a: what the learned hand wants to do"""
    REST = 12                                                              # decisions the learned hand has at least when the calculation got no further

    def __init__(self, known=.006, seed=0): self.t = Teacher(seed); self.known = known; self.T = None; self.lead = False; self.rest = 0; self.sure = {}; self.bad = {}; self.away = self.count = 0

    whole = False                                                          # True: the way there is worked out as well, not only the last centimetres
    CATCH, LONG = .15, 40                                                  # below this chance of holding the fingers do not close; decisions the calculation has for the last centimetres
    STAY = 1.                                                              # so much better (log chance) must another cube look before the one it is going for is left

    def which(self, S, left, spent):
        """the cube that can be gripped most surely from here, by the same number that chooses the grip; the one it is going for stays unless another is clearly better. None: nothing to say"""
        S = np.asarray(S, float); t = self.t
        if self.whole and t.going and self.T in left: return self.T
        if not self.whole or not self.known or S[CLING].sum() > .5 or min(S[SD][i] for i in left) > self.known: return None
        w = dict(est=S[EST].reshape(6, 3), sd=S[SD], yaw=S[YAW], half=S[HALF], br=S[BR], bh=S[BH], sq=S[SQ], tz=float(S[TZ][0])); keep = t.goal, t.bad
        fresh = False
        for i in left:
            if i in self.sure and i != self.T and fresh: continue          # one of the others at a time
            if i in self.sure and self.sure[i][1] > 0 and i != self.T: self.sure[i][1] -= 1; continue          # the others are thought through now and then only
            if S[SD][i] > 2 * self.known: self.sure[i] = [-6., 3]; continue
            fresh = fresh or i != self.T; w["pad"] = t.pad(w, i, False); w["solid"] = t.solid(w, i, False); t.goal = t.goal if i == self.T else None; t.bad = keep[1] if i == self.T else self.bad.get(i, []); g = t.goal if i == self.T and t.goal is not None and t.goal["kind"] == "grip" else t.grips(w, i, S[M_][:5]); self.sure[i] = [-8. if g is None else g["J"], 5]; t.goal, t.bad = keep
        v = {i: self.sure[i][0] - np.log1p(.111 * np.exp(spent[i] / 12.)) + (self.STAY if i == self.T else 0) for i in left}; return max(v, key=v.get)

    def act(self, S, T, a):
        t = self.t; t.clock += 1; S = np.asarray(S, float); held = S[CLING][T] > .5; sd = float(S[SD][T])
        if T != self.T: self.bad[self.T] = t.bad[-6:]; self.T = T; t.forget(); t.T = T; t.bad = self.bad.get(T, []); self.lead = False; self.rest = 0          # where something was in the way is remembered
        if not held and t.kind == "place": t.forget(); self.lead = False          # let go or lost
        self.rest = max(self.rest - 1, 0)
        if held or self.whole:
            self.lead = held or not self.rest and sd < self.known * (2 if self.lead else 1)
            if self.lead:
                b, rec = t.act(S, T)
                if rec["why"] != "no way": return np.clip(b, -1, 1), dict(rec, by="calculated")
                self.rest = 0 if held else self.REST; self.lead = False
            if not held: t.goal = None
            return a, dict(by="learned")
        if not self.known or sd > self.known * (2 if self.lead else 1): self.lead = False; t.goal = None; return a, dict(by="learned")
        # The learned hand brings the fingers there, quickly and in one go. The last centimetres are worked out: as soon as a good grip can be reached straight from here. And whoever leads: the
        # fingers close only where they would take hold of the cube and of nothing else
        if not self.rest:
            b, rec = t.act(S, T); why = rec["why"]; near = why == "closes" or why == "moves" and not rec.get("via") and rec["side"] < (.09 if self.lead else .06) and -.02 < rec["along"] < (.13 if self.lead else .10) and rec["ang"] < (70 if self.lead else 50)
            self.away = 0 if near else self.away + 1; self.lead = near or self.lead and self.away < 3 and why == "moves"; self.count = self.count + 1 if self.lead else 0
            if why in ("blocked", "another way") or self.count > self.LONG: self.rest = self.REST; self.lead = False; self.count = 0; t.via = None
            if self.lead or why in ("leaves it", "lets go of the wrong one") or why == "blocked": return np.clip(b, -1, 1), dict(rec, by="calculated")
            t.via = None; t.still = 0; t.near = 9.
        else: t.goal = None
        now = self.now(S, T)
        if a[5] < 0 and now < self.CATCH and width(S[TOLD][5] + .4 * a[5]) < 2 * S[HALF][T] + .016: a = np.array(a, float); a[5] = np.clip((float(share(min(2 * S[HALF][T] + .022, .084))) - S[TOLD][5]) / .4, 0, 1); return a, dict(by="learned, open", why="does not close here", now=now)
        return a, dict(by="learned")

    def gate(self, S, T, a):
        """-> the motion with the fingers kept open and the chance of holding, if closing now would not take hold of the cube; None: it may close"""
        S = np.asarray(S, float); need = 2 * S[HALF][T]
        if self.t.going and T == self.T: return None          # a closing that was begun is finished
        if S[CLING].sum() > .5 or width(S[TOLD][5] + .4 * a[5]) > need + .016: return None          # it holds something, or stays wide enough
        now = self.now(S, T)
        g = self.t.goal; best = np.exp(g["good"] + g["clear"]) if g is not None and g["kind"] == "grip" and self.T == T else 1.
        if now >= min(self.CATCH, .5 * best): return None          # where even the best grip is tight, that one may still be tried
        a = np.array(a, np.float32); a[5] = np.clip((float(share(min(need + .022, .084))) - S[TOLD][5]) / .4, 0, 1); return a, now

    def now(self, S, T):
        """the chance that closing the fingers here and now takes hold of the cube and of nothing else"""
        t = self.t; w = dict(est=S[EST].reshape(6, 3), sd=S[SD], yaw=S[YAW], half=S[HALF], br=S[BR], bh=S[BH], sq=S[SQ], tz=float(S[TZ][0])); (x,), (R,) = t.fk(S[M_][:5][None]); w["solid"] = t.solid(w, T, False); return float(np.exp(t.now_(x, R, float(S[M_][5]), w, T)))


def true_state(P):
    """what is really there, in the layout of Belief.state: for the teacher in the practice world only; the hand that learns from it is told what the cameras show"""
    S = np.asarray(P.state(), float).copy(); q = P.d.qpos[P.q[:5]]; S[M_][:5] = q; S[TOLD][:5] = P.cmd[:5] - P.dq; S[EST] = P.p.ravel(); S[SD] = .002; S[YAW] = P.yaw; S[HALF] = P.half; S[BR] = P.br; S[BH] = P.bh; S[SQ] = P.sq; S[TZ] = P.tz; t = P.touch[:3, :2].all(1); S[CLING] = t & (np.arange(3) == (P.T if t[P.T] else int(t.argmax()))); return S
