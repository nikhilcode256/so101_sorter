"""Questions to the world model about a run, for the page (live/page.html), while it goes on or later. It only reads what the run wrote down and never touches the arm.

  moment(run, n, since)   for decision n: a few different motions from the same situation and where each would lead (what_if), and all forecasts from decision `since` on that can be judged by now (track)
  check(run)              all forecasts of a run that is over, also for two simple rules; printed by  foresee.py arms/NAME/runs/TIME"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
H = 10                                               # motions played ahead, as in planning
LUCK = 12                                            # courses of luck for each of the five members
FLIP = np.diag([1., -1., -1.])
lock, reading = threading.Lock(), threading.Lock(); have = {}


def model():
    if "m" not in have:
        import armfile  # noqa: F401
        import torch
        torch.set_num_threads(2)          # a run may be going on beside this
        from live.plan import load
        have["m"] = load(ROOT / "live/out/hand_real.pt", ROOT / "live/out/free_wm.pt")
    return have["m"]


def rows(run):
    """the decisions written down so far; only what is new is read"""
    f = ROOT / run / "steps.jsonl"; h = have.setdefault(("rows", run), dict(at=0, L=[]))
    if not f.exists(): return []
    with reading:
        if f.stat().st_size < h["at"]: h.update(at=0, L=[])
        with open(f, "rb") as g: g.seek(h["at"]); b = g.read()
        b = b[:b.rfind(b"\n") + 1]; h["at"] += len(b); h["L"] = h["L"] + [json.loads(x) for x in b.splitlines()]
        return h["L"]


def camera(run):
    f = ROOT / run / "known.json"
    if f.exists(): c = json.loads(f.read_text())["phone"]; return dict(R=np.asarray(c["R"], float) @ FLIP, t=np.asarray(c["t"], float), f=float(c["f"]))
    with open(ROOT / run / "show.jsonl", "rb") as h: h.seek(max(0, h.seek(0, 2) - 60000)); L = h.read().decode(errors="ignore").split("\n")
    for x in reversed(L):
        if x.startswith('{"k": "now"') and x.endswith("}") and (c := json.loads(x).get("cam")): return dict(R=np.array(c["R"]), t=np.array(c["t"]), f=c["f"])
    return None


def px(P, C):
    """places (.., 3) -> pixels of the phone's picture (.., 2)"""
    P = np.asarray(P, float); v = (P - C["t"]) @ C["R"]; return np.round(np.array([320., 240.]) + C["f"] * v[..., :2] / np.maximum(v[..., 2:], .02), 1)


def inside(S, i):
    """by the same rule as Belief.inside(): does cube i lie in its bowl? S: (n, state)"""
    d = S[:, 12 + 3 * i:15 + 3 * i] - S[:, 21 + 3 * i:24 + 3 * i]; return (np.hypot(d[:, 0], d[:, 1]) < S[:, 51 + i] - .2 * S[:, 48 + i]) & (d[:, 2] < S[:, 54 + i] + .9 * S[:, 48 + i]) & (S[:, 61 + i] < .5)


WAYS = {4: "Lift first", 5: "Lift and open the hand", 6: "Open the hand now", 7: "Stand still"}


def what_if(run, n):
    import torch

    from live import GAMMA
    from live.model import tell
    L = rows(run); i = next((i for i, x in enumerate(L) if x["n"] == n), None)
    if i is None: return dict(why="this decision is not in the record yet")
    x = L[i]; C = camera(run)
    if x.get("T") is None: return dict(why="nothing to compare: it is looking or waiting, not moving a cube")
    if C is None: return dict(why="the phone's place is not known")
    with lock, torch.no_grad():
        net, m = model(); T = x["T"]; S0 = torch.tensor(x["state"], dtype=torch.float32)[None]; held = x["state"][61 + T] > .5; O = x.get("others") or []; won = max(range(1, len(O)), key=lambda j: O[j]["score"]) if x.get("chosen") and len(O) > 1 else 0
        name = lambda o: WAYS.get(o["k"]) or ("Go on as a moment ago" if o["k"] == 1 else "The hand's own way, slower" if o["k"] == 8 else f"Another variation of the motion ({o['k']})")  # noqa: E731
        opts = [dict(text="The plan", k=0, a=O[0]["a"] if O else x["a"], done=won == 0)]
        if won: opts.append(dict(text=name(O[won]), k=O[won]["k"], a=O[won]["a"], done=True, T=O[won]["T"]))
        for k in (6, 4, 7) if held else (7, 4, 5):
            if len(opts) < 4 and all(o["k"] != k for o in opts): opts.append(dict(text=WAYS[k], k=k, a=None, done=False))
        g = torch.Generator().manual_seed(1); N = m.k * LUCK; z, u = torch.randn(H, N, 24, generator=g), torch.rand(H, N, 7, generator=g); out = []; base = None
        for o in opts:
            t = o.get("T", T); TT = torch.full((N,), t); S = S0.expand(N, -1); hand = tuple(v.expand(N, *v.shape[1:]) for v in m.arm(S0[:, :6])); total, alive, disc = torch.zeros(N), torch.ones(N), 1.; path, grip = [S.numpy()], [hand[0].numpy()]
            for h in range(H):
                w = tell(S, TT, m.arm, hand); a = net.act(w).clamp(-1, 1)          # after its own first motion every candidate goes on as the trained hand would, as in planning
                if o["a"] is not None and h == 0: a = torch.tensor(o["a"], dtype=torch.float32).expand(N, -1)
                elif h < 4 and o["k"] in WAYS: a = torch.zeros_like(a); a[:, 1] = {4: -1., 5: -.7}.get(o["k"], 0.); a[:, 5] = 1. if o["k"] in (5, 6) else 0.
                S, r, end, _, hand = m.own(S, TT, a, z[h], hand, w, u[h]); total += disc * alive * r; alive = alive * (1 - end); disc *= GAMMA; path.append(S.numpy()); grip.append(hand[0].numpy())
            total += disc * alive * m.worth(tell(S, TT, m.arm, hand), each=True); V = total.view(m.k, -1).mean(1); base = V if base is None else base; P = np.stack(path); E = P[-1]; ins, hold = inside(E, t), E[:, 61 + t] > .5; rest = [c for c in range(6) if c != t]
            shift = np.linalg.norm(E[:, 12:30].reshape(-1, 6, 3) - P[0][:, 12:30].reshape(-1, 6, 3), axis=2).mean(0); far = max(rest, key=lambda c: shift[c])
            out.append(dict(text=o["text"], done=o["done"], T=t, inside=round(float(ins.mean()), 3), held=round(float((hold & ~ins).mean()), 3), gain=round(float((V - base).mean()), 1), doubt=round(float((V - base).std()), 1), pushes=dict(i=far, mm=round(1e3 * float(shift[far]))), lifts=round(1e3 * float((E[:, 14 + 3 * t] - P[0][:, 14 + 3 * t]).mean())),
                            path=px(P[:, :, 12 + 3 * t:15 + 3 * t].mean(1), C).tolist(), ends=px(E[:, 12 + 3 * t:15 + 3 * t], C).tolist(), hand=px(np.stack(grip).mean(1), C).tolist(),
                            top=np.round(1e3 * P[:, :, 12 + 3 * t:14 + 3 * t].mean(1)).tolist()))          # the same seen from above, mm
    r = x["state"]; b = np.array(r[21 + 3 * T:24 + 3 * T]) + [0, 0, r[54 + T]]; return dict(n=n, T=T, held=bool(held), cube=px(r[12 + 3 * T:15 + 3 * T], C).tolist(), bowl=px(b, C).tolist(), futures=N, steps=H, opts=out)


def play(X, A, T, steps):
    """X: situations (n, state), A: the motions that were really made from there (steps, n, 6), T: the wanted cube -> places by the model (steps, n, 6, 3), by the simple rule, and how likely each cube is held (steps, n, 3)"""
    import torch
    n = len(X)
    with lock, torch.no_grad():
        _, m = model(); W = torch.tensor(T); K = m.k; S = torch.tensor(X).repeat(K, 1); TT = W.repeat(K); G, B, hold, rule = [], [], [], torch.tensor(X); was = m.arm(rule[:, :6])
        for h in range(steps):
            a = torch.tensor(A[h]); S = m.own(S, TT, a.repeat(K, 1))[0]; G.append(S[:, 12:30].view(K, n, 6, 3).mean(0).numpy()); hold.append(S[:, 61:64].view(K, n, 3).mean(0).numpy())
            aim = m.target(rule, a); q = rule[:, :6] + .7 * (aim - rule[:, :6]); now = m.arm(q); E = rule[:, 12:30].view(n, 6, 3); c = torch.cat([rule[:, 61:64], torch.zeros(n, 3)], 1)[:, :, None]; stiff = now[0][:, None] + torch.einsum("nij,nkj->nki", now[1], torch.einsum("nji,nkj->nki", was[1], E - was[0][:, None])); E = E + c * (stiff - E); rule = torch.cat([q, aim, E.reshape(n, 18), rule[:, 30:]], 1); was = now; B.append(E.numpy())
    return np.stack(G), np.stack(B), np.stack(hold)


def arrays(L): return np.array([x["state"] for x in L], np.float32), np.array([x["a"] for x in L], np.float32), [x["T"] if x.get("T") is not None else 0 for x in L]


def track(run, since=0, h=5):
    """forecasts over h motions of the cube that is carried or wanted, each judged as soon as those motions are made; each is worked out once"""
    L = rows(run); C = camera(run); k = have.setdefault(("track", run), []); a, n = len(k), len(L) - h
    if C is not None and n > a:
        X, A, T = arrays(L[a:]); m = n - a; G, B, hold = play(X[:m], np.stack([A[j:j + m] for j in range(h)]), T[:m], h); P = X[:, 12:30].reshape(-1, 6, 3); d = lambda u, v: round(1e3 * float(np.linalg.norm(u - v)), 1); new = []  # noqa: E731
        for i in range(m):
            c = int(np.argmax(X[i, 61:64])) if X[i, 61:64].max() > .5 else T[i]; end = P[i + h, c]; new.append(dict(n=L[a + i]["n"], to=L[a + i + h]["n"], t=L[a + i + h]["t"], ahead=round(L[a + i + h]["t"] - L[a + i]["t"], 1), c=c, moved=d(end, P[i, c]), off=d(G[-1, i, c], end), rule=d(B[-1, i, c], end), sure=bool(max(X[i, 30 + c], X[i + h, 30 + c]) < .03),
                                                                                       says=bool(hold[-1, i, c] > .5), came=bool(X[i + h, 61 + c] > .5), said=px(np.stack([P[i, c], *G[:, i, c]]), C).tolist(), real=px(P[i:i + h + 1, c], C).tolist()))
        if len(k) == a: k.extend(new)
    return [x for x in k if x["n"] > since]


def moment(run, n, since):
    end = time.time() + .25
    while n > 0 and (not rows(run) or rows(run)[-1]["n"] < n) and time.time() < end: time.sleep(.01)          # the page may ask a moment before the decision is written down
    return dict(what=what_if(run, n), track=track(run, since))


def check(run):
    L = rows(run); X, A, T = arrays(L); n = len(L) - H
    if n < 5: return dict(why="the run is too short")
    G, B, hold = play(X[:n], np.stack([A[h:h + n] for h in range(H)]), T[:n], H); P = X[:, 12:30].reshape(-1, 6, 3); d = lambda a, b: 1e3 * np.linalg.norm(a - b, axis=-1); line = []  # noqa: E731
    for h in range(H):
        real = P[h + 1:h + 1 + n]; mv = d(real, P[:n]); ok = (mv > 10) & (X[:n, 30:36] < .03) & (X[h + 1:h + 1 + n, 30:36] < .03); q = lambda v: [round(float(np.median(v[ok])), 1), round(float(v[ok].mean()), 1)] if ok.any() else [None, None]; line.append(dict(motions=h + 1, n=int(ok.sum()), model=q(d(G[h], real)), rule=q(d(B[h], real)), still=q(mv)))  # noqa: E731
    came = X[5:5 + n, 61:64] > .5; return dict(line=line, held=round(float(((hold[4] > .5) == came).all(1).mean()), 3), starts=n)


if __name__ == "__main__":
    for r in sys.argv[1:]:
        c = check(r); print(f"\n{r}: " + (c["why"] if c.get("why") else f"{c['starts']} moments; held or not, 5 motions ahead: right in {100 * c['held']:.0f} %\nmm off, typical / average, things that moved more than 1 cm\nmotions ahead    world model    simple rule    nothing moves"))
        for q in c.get("line", []):
            if q["motions"] in (1, 2, 5, 10): print(f"{q['motions']:8d}     " + "".join(f"{q[k][0]:7} /{q[k][1]:6}" for k in ("model", "rule", "still")))
