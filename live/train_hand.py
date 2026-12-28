"""Trains the hand in the practice world: PPO, the actor sees only what cameras and motors would tell it, the critic also the truth.

  python live/train_hand.py --out live/out --workers 60 --envs 12 --minutes 60        [--init FILE]
Writes OUT/hand.pt (actor, critic, scaling) every few minutes and OUT/log.jsonl. Nothing of a real run is used, and nothing is trained while the arm sorts.
"""
import argparse, json, multiprocessing as mp, os, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live import GAMMA  # noqa: E402
KINDS = ("fresh", "near", "held", "odd", "next", "again"); LONG = 100      # decisions per episode
AGAIN = .5, 3                                             # how often a start that went wrong is tried again with other luck, and at most how many times in a row
ON = .6                                                   # share of the episodes after which the same table goes on with another cube
BOUND = 1.1                                               # the hand's answer stays within this: far beyond 1 (full speed) its tries would all be the same motion, and it could not learn from them


def actor(w, no, wide=(512, 256, 128), na=6):
    """the hand as plain arrays (much faster than torch for a few rows). w: numbers of Net.flat() -> function (n, no) -> (n, na), and the spread of its tries"""
    k = [0]
    def cut(*s): a = w[k[0]:k[0] + int(np.prod(s))].reshape(s); k[0] += a.size; return a
    m, d = cut(no), cut(no); L = [(cut(b, a).T, cut(b), cut(b), cut(b)) for a, b in zip((no, *wide), wide)]; W, B, sd = cut(na, wide[-1]).T, cut(na), np.exp(cut(na))

    def go(o):
        x = np.clip((o - m) / d, -8, 8)
        for M, b, g, c in L: x = x @ M + b; x = x - x.mean(1, keepdims=True); x = x / np.sqrt((x * x).mean(1, keepdims=True) + 1e-5) * g + c; x = x / (1 + np.exp(-x))
        return BOUND * np.tanh((x @ W + B) / BOUND)
    return go, sd


def work(pipe, bufs, shape, ids, seed):
    """T decisions in a row in each of its worlds, with the hand's present numbers; nobody waits for anybody in between"""
    from live.practice import Practice
    T, N, no, nf, nw = shape; view = lambda k, s: np.frombuffer(bufs[k], np.float32).reshape(s)  # noqa: E731
    A, O, F, R, D, L, I, C, W = view("a", (T, N, 6)), view("o", (T + 1, N, no)), view("f", (T + 1, N, nf)), view("r", (T, N)), view("d", (T, N, 2)), view("l", (T, N, nf + no)), view("i", (T, N, 4)), view("c", (4,)), view("w", (nw,))
    E = [Practice(seed + i, easy=float(C[0])) for i in ids]; tries = dict.fromkeys(ids, 0); r = np.random.default_rng([seed, ids[0], 7]); a, b = ids[0], ids[-1] + 1
    for i, e in zip(ids, E): O[T, i] = e.reset(); F[T, i] = e.full()
    pipe.send(1)
    while pipe.recv():
        O[0, a:b], F[0, a:b] = O[T, a:b], F[T, a:b]; go, sd = actor(W.copy(), no)
        for t in range(T):
            A[t, a:b] = go(O[t, a:b]) + sd * r.normal(size=(b - a, 6))
            for i, e in zip(ids, E):
                try: o, rew, done, info = e.step(A[t, i])
                except Exception: o, rew, done, info = O[t, i], np.nan, True, dict(win=False, far=True, kind=e.kind, t=e.t, held=False)      # numbers that blew up: a new start  # noqa: BLE001
                cut = e.t >= LONG and not done; bad = not (np.isfinite(o).all() and np.isfinite(rew)); R[t, i] = 0. if bad else rew; D[t, i] = done or bad, cut; I[t, i] = info["win"], KINDS.index("again" if tries[i] else info["kind"]), info["t"], info["held"]
                if done or cut or bad:
                    if cut and not bad: L[t, i, :nf], L[t, i, nf:] = e.full(), o
                    e.easy = float(C[0]); e.calm = C[1] > .5; more = not (bad or info["win"] or info["kind"] == "next") and tries[i] < AGAIN[1] and r.random() < AGAIN[0]; tries[i] = tries[i] + 1 if more else 0
                    if more: o = e.again()                       # what went wrong is practised more often than what works
                    else: o = e.go_on() if not bad and (cut or info["win"]) and r.random() < ON else None; o = e.reset() if o is None else o
                O[t + 1, i] = o; F[t + 1, i] = e.full()
        pipe.send(1)


class Net(nn.Module):
    """act: what is seen -> motion; worth: everything -> expected reward; guess: the same from what is seen alone, for choosing between plans on the real arm"""
    def __init__(self, no, nf, na=6, w=(512, 256, 128)):
        super().__init__(); self.shape = no, nf; body = lambda n: [x for a, b in zip((n, *w), w) for x in (nn.Linear(a, b), nn.LayerNorm(b), nn.SiLU())]  # noqa: E731
        self.pi, self.v = nn.Sequential(*body(no), nn.Linear(w[-1], na)), nn.Sequential(*body(no + nf), nn.Linear(w[-1], 1)); self.g = nn.Sequential(*body(no), nn.Linear(w[-1], 1)); self.log = nn.Parameter(torch.full((na,), -.4))
        for k, v in dict(om=torch.zeros(no), os=torch.ones(no), fm=torch.zeros(nf), fs=torch.ones(nf), n=torch.tensor(1e-3), vm=torch.tensor(0.), vs=torch.tensor(10.)).items(): self.register_buffer(k, v)
        nn.init.normal_(self.pi[-1].weight, 0, .01); nn.init.zeros_(self.pi[-1].bias)

    def flat(self): return torch.cat([v.detach().flatten().cpu() for v in (self.om, self.os, *self.pi.parameters(), self.log)]).numpy()          # what actor() reads
    def raw(self, o): return self.pi(((o - self.om) / self.os).clamp(-8, 8))
    def act(self, o): return BOUND * torch.tanh(self.raw(o) / BOUND)
    def worth(self, o, f): return self.v(torch.cat([((o - self.om) / self.os).clamp(-8, 8), ((f - self.fm) / self.fs).clamp(-8, 8)], -1))[..., 0]          # in units of vs around vm
    def guess(self, o): return self.g(((o - self.om) / self.os).clamp(-8, 8))[..., 0]
    def scale(self, o, f):
        n = len(o); t = self.n + n
        for x, m, s in ((o, self.om, self.os), (f, self.fm, self.fs)): d = x.mean(0) - m; v = (s**2 * self.n + x.var(0) * n + d**2 * self.n * n / t) / t; m += d * n / t; s.copy_(v.sqrt().clamp(min=.02))
        self.n.copy_(t.clamp(max=3e7))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="live/out"); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--envs", type=int, default=12); ap.add_argument("--minutes", type=float, default=60.); ap.add_argument("--init"); ap.add_argument("--T", type=int, default=24); ap.add_argument("--easy", type=float, default=.7); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--ent", type=float, default=.002); ap.add_argument("--dev"); ap.add_argument("--warm", type=float, default=0., help="minutes in which only the sense of worth is learned"); a = ap.parse_args(); torch.manual_seed(a.seed); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from live.practice import Practice
    p = Practice(0); no = len(p.reset()); nf = len(p.full()); N = a.workers * a.envs; dev = a.dev or ("cuda" if torch.cuda.is_available() else "cpu"); T = a.T; ctx = mp.get_context("fork" if sys.platform == "linux" else "spawn"); net = Net(no, nf); nw = len(net.flat()); size = dict(a=(T, N, 6), o=(T + 1, N, no), f=(T + 1, N, nf), r=(T, N), d=(T, N, 2), l=(T, N, nf + no), i=(T, N, 4), c=(4,), w=(nw,)); bufs = {k: ctx.RawArray("f", int(np.prod(s))) for k, s in size.items()}; V = {k: np.frombuffer(bufs[k], np.float32).reshape(s) for k, s in size.items()}; V["c"][:2] = a.easy, a.easy > .3; P = []
    for w in range(a.workers): x, y = ctx.Pipe(); q = ctx.Process(target=work, args=(y, bufs, (T, N, no, nf, nw), range(w * a.envs, (w + 1) * a.envs), 1000 * a.seed), daemon=True); q.start(); P.append(x)
    for x in P: x.recv()
    net = net.to(dev); start = 0
    if a.init: c = torch.load(a.init, map_location=dev, weights_only=False); net.load_state_dict(c["net"], strict=False); start = c.get("steps", 0)
    opt = torch.optim.Adam(net.parameters(), a.lr, eps=1e-5); lr, G, LAM = a.lr, GAMMA, .95; t0 = last = time.time(); n = start; won = {k: [] for k in KINDS}; took = []; log = open(out / "log.jsonl", "a"); g = lambda k: torch.as_tensor(V[k].copy(), device=dev)  # noqa: E731
    it = 0; clock = [0., 0.]; print(f"{N} worlds, seen {no}, truth {nf}, {sum(q.numel() for q in net.parameters()) / 1e6:.2f} M numbers, {dev}", flush=True)
    while time.time() - t0 < 60 * a.minutes:
        warm = time.time() - t0 < 60 * a.warm; tw = time.time(); V["w"][:] = net.flat(); [x.send(1) for x in P]; [x.recv() for x in P]; tl = time.time(); clock[0] += tl - tw; O, F, A, R, D = g("o"), g("f"), g("a"), g("r"), g("d"); cut = D[..., 1] > 0; D = D.amax(2)
        with torch.no_grad():
            VV = net.worth(O, F) * net.vs + net.vm; v = VV[T]
            if cut.any(): l = g("l")[cut]; R[cut] += G * (net.worth(l[:, nf:], l[:, :nf]) * net.vs + net.vm)                          # episode cut off by the clock: what would have come after it counts
        for w, k, t, _ in V["i"][V["d"].any(2)]: won[KINDS[int(k)]].append(w); took += [t] * int(w)
        adv = torch.zeros(N, device=dev); AD = []
        for t in reversed(range(T)): nx = v if t == T - 1 else VV[t + 1]; adv = R[t] + G * nx * (1 - D[t]) - VV[t] + G * LAM * (1 - D[t]) * adv; AD.insert(0, adv)
        O, F, A, VV, AD = (x.flatten(0, 1) for x in (O[:T], F[:T], A, VV[:T], torch.stack(AD))); RT = AD + VV; n += len(O); it += 1
        if n < 4e7: net.scale(O, F)
        if n < 4e7 or warm: net.vm += .1 * (RT.mean() - net.vm); net.vs += .1 * (RT.std() + 1e-3 - net.vs)
        AD = (AD - AD.mean()) / (AD.std() + 1e-6); y = (RT - net.vm) / net.vs; kl = 0.; B = len(O) // 4
        with torch.no_grad(): mu0 = net.act(O); lp0 = (-.5 * ((A - mu0) / net.log.exp())**2 - net.log).sum(-1)                         # the scaling has moved a little: start from the present answer
        LP = lp0; s0 = net.log.detach().exp()
        for ep in range(5):
            for i in torch.randperm(len(O), device=dev).split(B):
                raw = net.raw(O[i]); mu = BOUND * torch.tanh(raw / BOUND); sd = net.log.exp(); lp = (-.5 * ((A[i] - mu) / sd)**2 - net.log).sum(-1); ra = (lp - LP[i]).exp(); loss = (0. if warm else 1.) * (-torch.min(ra * AD[i], ra.clamp(.8, 1.2) * AD[i]).mean() - a.ent * net.log.sum() + .01 * (raw.abs() - 1.3).clamp(min=0).pow(2).sum(-1).mean()) + .5 * nn.functional.smooth_l1_loss(net.worth(O[i], F[i]), y[i]) + .5 * nn.functional.smooth_l1_loss(net.guess(O[i]), y[i])
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
                with torch.no_grad(): net.log.clamp_(-2.5, 0.); k = (torch.log(sd / s0) + (s0**2 + (mu0[i] - mu)**2) / (2 * sd**2) - .5).sum(-1).mean().item(); kl = k
            if kl > .04: break
        lr = (5e-4 if time.time() - t0 < 60 * a.warm - 5 else 1e-4) if warm else max(5e-5, lr / 1.3) if kl > .02 else min(1.5e-3, lr * 1.2) if kl < .007 else lr
        for q in opt.param_groups: q["lr"] = lr
        clock[1] += time.time() - tl
        if time.time() - last > 60:
            last = time.time(); rate = {k: round(float(np.mean(w[-1500:])), 3) for k, w in won.items() if w}; [w.__delitem__(slice(0, max(0, len(w) - 1500))) for w in won.values()]; took = took[-3000:]; all_ = float(np.mean([*rate.values()])) if rate else 0.; V["c"][0] = min(V["c"][0], max(0., a.easy * (1 - max(0., all_ - .25) / .45))); V["c"][1] = V["c"][0] > .3
            rec = dict(min=round((last - t0) / 60, 1), steps=n, per_s=round((n - start) / (last - t0)), won=rate, seconds=round(float(np.mean(took)) * .2, 1) if took else None, easy=round(float(V["c"][0]), 2), reward=round(float(R.mean()), 3), held=round(float(V["i"][..., 3].mean()), 3), spread=round(float(net.log.exp().mean()), 2), kl=round(kl, 4), lr=round(lr, 5), learning=round(clock[1] / sum(clock), 2)); clock = [0., 0.]; print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush(); torch.save(dict(net=net.state_dict(), shape=net.shape, steps=n, log=rec), out / "tmp.pt"); os.replace(out / "tmp.pt", out / "hand.pt")
    [x.send(0) for x in P]


if __name__ == "__main__": main()
