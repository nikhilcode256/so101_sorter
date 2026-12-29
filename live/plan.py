"""Chooses the next small motion: several times a second, from what is believed right now, by playing many possible futures through the world model.

Every choice starts from nothing: which cube, which motion. Candidates come from the trained hand (its own proposal, its proposal with changes, the plan of a moment ago, the way to
other cubes). While a cube is carried, a second proposal is worked out from the measured places and sizes (live/grasp.py): how to bring it low into the middle of its bin, past what
is in the way. It then stands in front as the way to beat, and the trained hand's own way is one of the others. Each is played ahead for about a second by all members of the world model with their uncertainty; the hand's sense of worth judges where that leads. The best one is
carried out for 0.2 s, then everything is looked at and decided again.

  Planner(hand, model).choose(state, left) -> action, record          predict=False: the hand alone, without any look ahead (for the comparison the competition asks for)
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live import GAMMA  # noqa: E402
from live.belief import HI, LO
from live.grasp import Mix  # noqa: E402
from live.model import CLING, EST, Foresight, tell  # noqa: E402
from live.train_hand import Net  # noqa: E402

STEP = .2                                                                   # seconds between two decisions


def load(hand, model=None, dev="cpu"):
    c = torch.load(hand, map_location=dev, weights_only=False); net = Net(*c["shape"]); net.load_state_dict(c["net"]); net.eval().to(dev).requires_grad_(False)
    if model is None: return net, None
    c = torch.load(model, map_location=dev, weights_only=False); f = Foresight(*c["shape"]); f.load_state_dict(c["net"]); f.how = c.get("plan", {}); f.lo.copy_(torch.tensor(LO)); f.hi.copy_(torch.tensor(HI)); return net, f.eval().to(dev).requires_grad_(False)


WAYS = 9                                                                   # futures that differ from the hand's own way in kind, not in detail (see Planner.tries)


class Planner:
    def __init__(self, net, model=None, n=48, ahead=10, sd=.3, best=5, luck=6, doubt=1., gain=.5, stay=4., patience=12., seed=0, predict=True, stir=(0., 1.5, 10.), law=1, known=None):
        """known: how well (m) a cube's place must be known for the worked out way of gripping it to come before the hand's own. 0: only what is carried goes the worked out way, None: nothing does; n: candidates; ahead: motions played ahead; sd: how much candidates differ from the hand's own proposal; best, luck: the best few are played again, each with this many courses of luck
        for every member, before one of them is believed; doubt: how much disagreement between the members counts against a change; gain: how much better than the hand's own way another one
        must look; stay: advantage a new cube must have; patience: s without success after which a cube is expected to be worth clearly less than it looks, soon after that nothing; stir: (from, to, s): the longer a cube resists, the
        more the hand varies its motion, in units of the spread it was trained with: beginning after s seconds"""
        how = getattr(model, "how", {}); known, gain = how.get("known", known), how.get("gain", gain)          # a world model brings along how it was trained to be used; without that everything is as before
        self.net, self.model, self.n, self.H, self.sd, self.best, self.luck, self.doubt, self.gain, self.stay, self.predict = net, model, n, ahead, sd, best, luck, doubt, gain, stay, predict and model is not None; self.g = torch.Generator().manual_seed(seed); self.T, self.last, self.kind = None, None, 0; self.patience, self.spent = patience, np.zeros(3); self.stir, self.law, self.eps = stir, law, torch.zeros(6); self.arm = model.arm if model is not None else __import__("live.model", fromlist=["Arm"]).Arm(); self.dev = net.om.device; self.fast = None
        self.whole = bool(how.get("whole")); self.predict = self.predict and how.get("predict", True)
        self.free = how.get("grip") == "free"          # which sweep: live/grip.py, from lists of directions, or live/grip_free.py, any hand this arm can make
        if self.whole:
            if self.free: from live.grip_free import Mix as Grip
            else: from live.grip import Mix as Grip
            self.mix = Grip(known, seed); self.mix.whole = True          # the gripping is worked out as well, not only the letting go
        else: self.mix = None if known is None else Mix(known, seed)
        if self.predict and self.dev.type == "cpu":
            from live.ahead import Ahead
            self.fast = Ahead(net, model, ahead)

    def tries(self, n, H, k, main):
        """what is added to the hand's own motions in every candidate (H, n, 6), how much of the hand's own motion stays (H, n, 1) and which cube each goes for (n).
        0: the hand's own way. 1: the plan of a moment ago. Then other cubes; up and away first; let go; stand still and look; slower; the rest: the own way with changes that last"""
        eps = torch.randn(H, n, 6, generator=self.g)
        for h in range(1, H): eps[h] = .8 * eps[h - 1] + .6 * eps[h]
        eps = eps * torch.rand(1, n, 1, generator=self.g) * 2 * self.sd; own = torch.ones(H, n, 1); T = torch.full((n,), main); eps[:, :WAYS] = 0
        for j, c in enumerate([c for c in range(k) if c != main][:2]): T[2 + j] = c
        t = min(4, H); eps[:t, 4, 1], own[:t, 4] = -1., 0.; eps[:t, 5, 1], eps[:t, 5, 5], own[:t, 5] = -.7, 1., 0.; eps[:t, 6, 5], own[:t, 6] = 1., .3; own[:t, 7] = 0.; own[:, 8] = .5
        if self.last is not None: eps[:-1, 1], own[:-1, 1] = self.last[0][1:], self.last[1][1:]          # what is left of it, and then the hand's own way
        return eps.to(self.dev), own.to(self.dev), T.to(self.dev)

    def play(self, S0, eps, own, T, luck):
        """plays candidates ahead: every member of the world model `luck` times. The same luck for all of them: then they differ only by what they do. -> worth (members, luck, n), first motions,
        where the things are after the first motion and after a second (members * luck * n, 18)"""
        m, H = self.model.k, self.H; z, u = torch.randn(H, m * luck, 24, generator=self.g), torch.rand(H, m * luck, 7, generator=self.g); return self.slow(S0, eps, own, T, z, u) if self.fast is None else self.fast.play(S0, eps, own, T, z, u)

    def slow(self, S0, eps, own, T, z, u):
        """the same as live/ahead.c, written with the networks as they were trained: for the graphics card, and to check the quick one"""
        n, H, c = eps.shape[1], self.H, z.shape[1]; N = n * c; rep = lambda v: v.repeat(c, *[1] * (v.dim() - 1)); S = S0.expand(N, -1); T = rep(T); hand = tuple(x.expand(N, *x.shape[1:]) for x in self.arm(S0[:, :6])); total = torch.zeros(N, device=self.dev); alive = torch.ones_like(total); disc = 1.; path = []; first = None; fate = lambda v: v.to(self.dev).repeat_interleave(n, 0)  # noqa: E731
        for h in range(H):
            o = tell(S, T, self.arm, hand); a = (self.net.act(o) * rep(own[h]) + rep(eps[h])).clamp(-1, 1); first = a[:n] if h == 0 else first
            S, r, end, win, hand = self.model.own(S, T, a, fate(z[h]), hand, o, fate(u[h])); total += disc * alive * r; alive = alive * (1 - end); disc *= GAMMA; path.append(S[:, EST])
        total += disc * alive * self.model.worth(tell(S, T, self.arm, hand), each=True); return total.view(self.model.k, -1, n), first, (path[0], path[min(4, H - 1)])

    def carry(self, state, T, own):
        """the way worked out for this cube -> motion, what it does and why; None: the trained hand's own way (own) stands. It is worked out as soon as the cube's place is known well enough"""
        if self.mix is None: return None
        a, rec = self.mix.act(state, T, own)
        return None if rec["by"] == "learned" else (np.asarray(a, np.float32), {k: (v if isinstance(v, (str, bool)) else round(float(v), 4)) for k, v in rec.items() if isinstance(v, (str, bool, int, float, np.floating))})

    def choose(self, state, left, to=None):
        """whoever proposes the motion, the worked out way, the trained hand or the world model: with live/grip.py the fingers close only where they would take hold of the wanted cube, at its height, and of nothing else"""
        self.away = to is not None and to != left[0]          # not to its own bin: neither the world model nor the sense of worth know any other goal, they would talk the arm out of it
        if self.mix is not None and hasattr(self.mix, "t"): self.mix.t.to = to if self.away else None
        a, rec = self.pick(state, left)
        if self.whole and a[5] < 0 and (b := self.mix.gate(state, rec["T"], a)) is not None: rec["kept_open"] = round(float(b[1]), 3); a = b[0]; self.last = None
        return a, rec

    away = False

    @torch.no_grad()
    def pick(self, state, left):
        """state: Belief.state(); left: cubes that are not in their bins. -> action (6), record for the log"""
        t0 = time.time(); S0 = torch.as_tensor(state, device=self.dev)[None]; L = torch.as_tensor(left, device=self.dev); hand0 = self.arm(S0[:, :6]); k = len(left); wide = lambda n: tuple(x.expand(n, *x.shape[1:]) for x in hand0); o = tell(S0.expand(k, -1), L, self.arm, wide(k)); worth = self.net.guess(o) * self.net.vs + self.net.vm if self.model is None else self.model.worth(o).mean(0)  # noqa: E731
        self.spent[[i for i in range(3) if i not in left]] = 0.; self.spent *= .995; worth = worth * torch.as_tensor(self.patience / (self.patience + self.spent[left]) if not self.law else 1 / (1 + .111 * np.exp(self.spent[left] / self.patience)), dtype=worth.dtype, device=self.dev).where(worth > 0, 1.)          # the longer something has not worked, the less likely it works next: another cube first, this one again later
        now = left.index(self.T) if self.T in left else None; self.last = None if now is None else self.last; main = int(worth.argmax()) if now is None or worth.max() > worth[now] + self.stay else now; round_ = lambda v: [round(float(x), 2) for x in v]  # noqa: E731
        if self.whole and k > 1 and (c := self.mix.which(state, left, self.spent)) is not None: main = left.index(c)
        way = self.carry(state, left[main], self.net.act(o[main:main + 1])[0].clamp(-1, 1).cpu().numpy())
        if (not self.predict or self.away or self.free and self.mix.t.going) and way is not None: self.T = left[main]; self.spent[self.T] += STEP; return way[0], dict(T=self.T, worth=round_(worth), carry=way[1], candidates=1, chosen=0, ms=round(1e3 * (time.time() - t0), 1))
        if not self.predict or self.away: self.T = left[main]; self.spent[self.T] += STEP; lo, hi, more = self.stir; amp = lo + (hi - lo) * min(max((self.spent[self.T] - more) / more, 0.), 1.); self.eps = .5 * self.eps + .866 * torch.randn(6, generator=self.g); a = (self.net.act(o[main:main + 1])[0] + amp * self.net.log.exp() * self.eps.to(self.dev)).clamp(-1, 1); return a.cpu().numpy(), dict(T=self.T, worth=round_(worth), candidates=1, ms=round(1e3 * (time.time() - t0), 1))
        eps, own, C = self.tries(self.n, self.H, k, main); T = L[C]
        if way is not None:                                                  # the way worked out is the one to beat; half of the changes are changes of it; the hand's own way is still among them
            w = torch.as_tensor(way[0], dtype=eps.dtype, device=self.dev); half = [0, *range(WAYS + 1, self.n, 2)]; own[0, half] = 0.; eps[0, half] += w; eps[:, WAYS] = 0.; own[:, WAYS] = 1.
        went_on = self.last is not None and T[1] == T[0]; V, first, _ = self.play(S0, eps, own, T, 1); D = V[:, 0] - V[:, 0, :1]; score = D.mean(0) - self.doubt * D.std(0) - self.stay * (C != main); score[0] = -1e9
        if not went_on: score[1] = -1e9
        few = score.argsort(descending=True)[:self.best].tolist(); few = [0, *few] if not went_on or 1 in few else [0, 1, *few[:-1]]; V, first, path = self.play(S0, eps[:, few], own[:, few], T[few], self.luck); D = (V - V[:, :, :1]).mean(1); C = C[few]; must = torch.full((len(few),), self.gain, device=self.dev); must[0] = 0.
        if went_on: must[few.index(1)] = 0.                                  # a plan that was begun goes on unless it no longer looks better than the hand's own way
        score = D.mean(0) - self.doubt * D.std(0) - must - self.stay * (C != main); score[0] = 0.; j = int(score.argmax()); c = few[j]; self.T = int(T[c]); self.spent[self.T] += STEP; self.last = (eps[:, c].cpu(), own[:, c].cpu()) if c > 3 or c == 1 else None
        if j: self.kind = self.kind if c == 1 else c
        view = lambda h: path[h].view(-1, len(few), 18)[:, j].mean(0).cpu().numpy().round(4).tolist(); rec = dict(T=self.T, worth=round_(worth), candidates=self.n, chosen=self.kind if j else 0, own=round(float(V[..., 0].mean()), 2), best=round(float(V[..., j].mean()), 2), ahead=round(float(score[j]), 2), doubt=round(float(D[:, j].std()), 2), spread=round(float(V[..., j].std()), 2), others=[dict(k=k, T=int(T[k]), better=round(float(D[:, i].mean()), 2), score=round(float(score[i]), 2), a=round_(first[i])) for i, k in enumerate(few)], next=view(0), then=view(1), ms=round(1e3 * (time.time() - t0), 1))  # noqa: E731
        at = [path[h].view(-1, len(few), 6, 3).mean(0).cpu().numpy() for h in (0, 1)]; rec["ways"] = [[p[i, int(T[k])].round(4).tolist() for p in at] for i, k in enumerate(few)]          # for the page: where each of the finalists would have its cube after 0.2 s and after 1 s
        if way is not None: rec["carry"] = way[1]
        return first[j].cpu().numpy(), rec
