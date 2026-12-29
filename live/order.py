"""Which cube next, and where to? Worked out from the table as it is now, one move at a time; nothing here is trained, and no order is written down.

THE REWARD (everything the planner wants is in these lines)
  -1        for every second until each cube lies in its own bin and the hand is empty
  -LOST     once, when a cube can no longer be reached: then this table cannot be finished
   0        for everything else. No points for single cubes, for putting aside or for emptying a bin: what those are worth follows from the seconds they save
LOST says how many seconds one would spend to keep a cube from being lost. It must be larger than the slowest table takes, or losing a cube would be the quick way out of a hard table.

A move takes one cube that nothing lies on, from where it is, to a bin or to a free place on the table. What moves lead to is counted (Facts), what follows from that is calculated (Order).
What is known about how well each cube can be gripped is part of the situation: a failed try lowers it, and it stays lowered until that cube or something at it has moved.

On by default since 29 Dec 2026 (live/robot.py, --no-order turns it off). Where the table cannot be put into words, because something is unseen or hangs on a rim, the rules in live/mind.py decide"""
import itertools
from dataclasses import dataclass, field

import numpy as np

TABLE = 3                                                  # places: 0, 1, 2 the bins of cube 0, 1, 2
LEVELS = np.array([.9, .6, .4, .27, .18, .12, .08])        # how good a cube's best grip can be believed to be. One failure: one level down (one try against two tries of earlier knowledge)
NL = len(LEVELS)
AXIS = (NL, 1, 1), (1, NL, 1), (1, 1, NL)


@dataclass(frozen=True)
class Reward:
    second: float = 1.                                     # cost of one second
    lost: float = 1200.                                    # cost of losing a cube for good, in seconds. From 150 to 1500 the order of moves came out practically the same (test_reward.py)
    home: float = 0.                                       # points when a cube comes into its own bin: only for comparing, see test_reward.py
    back: float = 0.                                       # points taken away when it leaves it again


@dataclass(frozen=True)
class Facts:
    """what moves lead to, counted on the real arm (28 Dec; exam/order_planner/cal.json and the labels by eye) unless marked as a guess"""
    grip: dict = field(default_factory=lambda: dict(table=.72, stacked=.30, bin=.45, shared=.27))          # table: 18 of 24; stacked: 10 of 36 in all versions; bin: between 16 of 64 (all) and 5 of 7 (current); shared: guess
    try_: float = 10.                                      # s: one try, looking included
    carry: float = 9.                                      # s: from holding it to having let go
    lost_try: float = .05                                  # share of failed tries that throw the cube out of reach: about 4 of 76
    lost_carry: float = .06                                # share of carries that do: about 6 of 102
    astray: float = .05                                    # share of carries that end on the table instead
    ontop: float = .7                                      # a second cube let go into a bin comes to lie on the first (guess)


# ------------------------------------------------------------------------------------------------ situations: (place of each cube, cube it lies on or -1)
def situations():
    out = []
    for p in itertools.product(range(4), repeat=3):
        for on in itertools.product(range(-1, 3), repeat=3):
            under = [o for o in on if o >= 0]
            if any(o == i or o >= 0 and p[o] != p[i] for i, o in enumerate(on)) or len(under) != len(set(under)): continue
            if all(ends(on, i) for i in range(3)): out.append((p, on))
    return out


def ends(on, i):
    for _ in range(3):
        i = on[i]
        if i < 0: return True
    return False


def home(s): return s[0] == (0, 1, 2)
def free(s, i): return i not in s[1]


def kind(s, i):
    """how cube i stands there: what decides how well it can be gripped"""
    p, on = s
    if p[i] == TABLE: return "stacked" if on[i] >= 0 else "table"
    return "shared" if any(p[j] == p[i] for j in range(3) if j != i) else "bin"


def same(s, t, k): return s[0][k] == t[0][k] and s[1][k] == t[1][k] and kind(s, k) == kind(t, k) and free(s, k) == free(t, k)          # nothing has changed for cube k


def level(p): return int(np.abs(np.log(LEVELS) - np.log(max(p, 1e-3))).argmin())


class Order:
    """solves the whole thing once (about a second); after that every answer is looked up. V: cost still to come, for every situation and every level of the three cubes"""

    def __init__(self, reward=Reward(), facts=Facts()):
        self.w, self.f = reward, facts; self.S = situations(); self.at = {s: n for n, s in enumerate(self.S)}; self.moves = [self.options(s) for s in self.S]; self.solve()

    def land(self, s, i, to):
        """where it may come to lie when it is let go there -> [(chance, situation)]"""
        p, on = list(s[0]), [-1 if o == i else o for o in s[1]]; p[i], on[i] = to, -1; beside = (tuple(p), tuple(on)); tops = [j for j in range(3) if j != i and to != TABLE and p[j] == to and j not in on]
        if not tops: return [(1., beside)]
        q = self.f.ontop; return [(1 - q, beside)] + [(q / len(tops), (tuple(p), tuple(j if k == i else o for k, o in enumerate(on)))) for j in tops]

    def after(self, s, i, to):
        """a cube that is held is carried there -> [(chance, situation number, levels that start anew, points)], chance that it is lost"""
        f = self.f; a = f.astray if to != TABLE else 0.; O = [(c * (1 - a - f.lost_carry), t) for c, t in self.land(s, i, to)] + ([(a, self.land(s, i, TABLE)[0][1])] if a else [])
        return [(c, self.at[t], tuple(None if k != i and same(s, t, k) else level(f.grip[kind(t, k)]) for k in range(3)), self.w.home * (t[0][i] == i != s[0][i]) - self.w.back * (s[0][i] == i != t[0][i])) for c, t in O], f.lost_carry

    def options(self, s): return [] if home(s) else [(i, to, *self.after(s, i, to)) for i in range(3) if free(s, i) for to in range(4) if to != s[0][i] or s[1][i] >= 0]

    def solve(self, tol=.05, most=400):
        w, f = self.w, self.f; V = np.zeros((len(self.S), NL, NL, NL)); V[[n for n, s in enumerate(self.S) if not home(s)]] = w.lost; self.rounds = most
        for r in range(most):
            W = V.copy()
            for n, M in enumerate(self.moves):
                if M: W[n] = np.min([self.cost(V, W[n], *m) for m in M], 0)
            d = abs(W - V).max(); V = W
            if d < tol: self.rounds = r + 1; break
        self.V = V

    def cost(self, V, here, i, to, O, lose):
        """of one move, for all levels at once"""
        w, f = self.w, self.f; p = LEVELS.reshape(AXIS[i]); worse = np.take(here, np.minimum(np.arange(NL) + 1, NL - 1), axis=i); good = w.second * f.carry + lose * w.lost
        for c, n, new, pts in O: good = good + c * (V[n][np.ix_(*[np.arange(NL) if k is None else np.full(NL, k) for k in new])] - pts)
        return w.second * f.try_ + p * good + (1 - p) * (f.lost_try * w.lost + (1 - f.lost_try) * worse)

    # ------------------------------------------------------------ asking
    def usual(self, s): return [level(self.f.grip[kind(s, i)]) for i in range(3)]

    def ask(self, s, levels=None):
        """all moves from here, best first: [(cost to the end, cube, where to)]. levels: how well each cube can be gripped, by what is known"""
        n = self.at[s]; L = tuple(self.usual(s) if levels is None else levels); return sorted((float(self.cost(self.V, self.V[n], *m)[L]), m[0], m[1]) for m in self.moves[n])

    def carry(self, s, i, levels=None):
        """cube i is held: where to with it? [(cost, where)], best first"""
        L = self.usual(s) if levels is None else levels; o = []
        for to in range(4): O, lose = self.after(s, i, to); o.append((self.w.second * self.f.carry + lose * self.w.lost + sum(c * (float(self.V[(n, *[L[k] if v is None else v for k, v in enumerate(new)])]) - pts) for c, n, new, pts in O), to))
        return sorted(o)


class Choice:
    """keeps the order going from look to look: what the table is like (only what has been seen for a moment counts), how well each cube could be gripped so far, and what is being done"""
    STEADY = 4                                             # looks in a row that must say the same before it counts
    CALM = 6.                                              # s: moves whose cost is this close count as equal; then the surest grip decides, and what is being done goes on
    LONG = 1.5                                             # a try that takes this many times as long as tries do counts as failed, whether the fingers closed or not
    MOVED = .025                                           # m: a cube that has moved this far can be gripped anew

    def __init__(self, order=None): self.o = order or Order(); self.s = self.new = None; self.n = 0; self.L = [0] * 3; self.fails = [0] * 3; self.at = None; self.going = 0; self.held = -1; self.T = self.to = None; self.was = [None] * 3; self.on = [0.] * 3          # on: s spent going for each cube since its last try

    def fresh(self, i, est): self.fails[i] = 0; self.on[i] = 0.; self.was[i] = est[i].copy()

    def next(self, S, b, plan):
        """-> (cube, where to, record), or None where the table cannot be put into words: then the rules decide"""
        S = np.asarray(S, float); est = S[12:30].reshape(6, 3); held = int(b.cling); known = b.var < .05**2
        t = getattr(plan.mix, "t", None); going = 0 if t is None else t.going
        for i in range(3):
            if self.was[i] is None or np.linalg.norm(est[i] - self.was[i]) > self.MOVED: self.fresh(i, est)
        if self.going and not going and held < 0 and self.T is not None: self.fails[self.T] += 1; self.on[self.T] = 0.          # the fingers closed and hold nothing
        if held < 0 and self.T is not None and not going:
            self.on[self.T] += .2
            if self.on[self.T] > self.LONG * self.o.f.try_: self.fails[self.T] += 1; self.on[self.T] = 0.
        self.going = going; s = seen(est, S[48:51], S[51:54], S[54:57], known, held)
        self.n = self.n + 1 if s == self.new else 1; self.new = s
        if self.n >= self.STEADY or self.s is None or held != self.held and s is not None: self.s = s
        self.held = held
        if self.s is None or held < 0 and home(self.s): self.T = self.to = None; return None
        s = self.s; u = self.o.usual(s); L = [min(u[i] + self.fails[i], NL - 1) for i in range(3)]
        if held >= 0:
            C = self.o.carry(s, held, L); c = {to: v for v, to in C}; to = self.to if self.T == held and self.to is not None and c[self.to] < C[0][0] + 2 * self.CALM else C[0][1]; rest = C
        else:
            C = self.o.ask(s, L); near = {}
            for v, i, to in C:
                if v < C[0][0] + self.CALM and i not in near: near[i] = to
            mine = next(((v, to) for v, i, to in C if i == self.T and to == self.to), None)
            if mine and mine[0] < C[0][0] + 2 * self.CALM: i = self.T; near[i] = self.to          # what is being done goes on unless something else is clearly better
            elif len(near) > 1: i = plan.mix.which(S, list(near), plan.spent) if hasattr(plan.mix, "which") else None; i = i if i is not None else self.T if self.T in near else C[0][1]
            else: i = C[0][1]
            held, to, rest = i, near[i], C
        self.T, self.to = held, to; return held, to, dict(table=[list(s[0]), list(s[1])], to=int(to), cost=round(rest[0][0], 1), next=round(rest[1][0] - rest[0][0], 1), fails=list(self.fails))


# ------------------------------------------------------------------------------------------------ from the belief
def seen(est, half, br, bh, known=None, held=-1):
    """places of 3 cubes and 3 bins (6, 3), half edges, half widths and heights of the bins -> situation, or None where it cannot be said in these words. held: a cube in the fingers; it counts as where it would fall"""
    if known is not None and not np.all(known): return None
    d = np.linalg.norm(est[:3, None, :2] - est[None, 3:, :2], axis=2); low = est[:3, 2] - half; p, on = [], [-1] * 3
    for i in range(3):
        b = int(np.argmin(d[i] / br)); r = d[i, b] / br[b]; p.append(b if r < 1 else TABLE)
        if .85 < r < 1 and low[i] > est[3 + b, 2] + .6 * bh[b]: return None          # it hangs on the rim
    for i in range(3):
        if i == held: continue
        c = [j for j in range(3) if j not in (i, held) and p[j] == p[i] and np.abs(est[i, :2] - est[j, :2]).max() < .9 * (half[i] + half[j]) and est[i, 2] - est[j, 2] > .55 * (half[i] + half[j])]
        if c: on[i] = max(c, key=lambda j: est[j, 2])
    s = tuple(p), tuple(on); under = [o for o in on if o >= 0]; return s if len(under) == len(set(under)) and all(ends(on, i) for i in range(3)) else None
