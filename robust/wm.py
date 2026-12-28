"""Object-state world model: a learned, action-conditioned transition function in the gripper frame.

Per cube:  (cube relative to gripper, gripper, nearby bin/cube, action) -> held', cube motion, gripper motion.
No pixels, no absolute table coordinates and no camera pose are inputs, so table texture, lighting, camera
placement and base relocation cannot shift its input distribution. An ensemble gives epistemic uncertainty.
Held-ness is a separate Bernoulli head, because "grasped" and "missed" are two modes a single mean would blur.
"""
import sys, time, json, argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robust import sim as S  # noqa: E402

NX, NA = 29, 5
OLD = [*range(24), *range(29, 34)]  # columns of the first model (wm.pt), which knew nothing about bin sizes
# state tensor (per scene): dict of arrays with leading batch dims, all in the base frame
KEYS = ("tcp", "yaw", "tilt", "jaw", "cubes", "cyaw", "half", "held", "bins", "tz", "cmd", "cmdyaw", "grip", "br", "bh")


def rot(v, yaw):
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


def features(s, a):
    """s: dict of [B,...] tensors, a: [B,5] base-frame action -> [B,3,NX+NA] (one row per cube)."""
    y = s["yaw"][:, None]
    rel = s["cubes"] - s["tcp"][:, None]
    r = torch.cat([rot(rel[..., :2], y), rel[..., 2:]], -1)
    t4 = 4 * (s["cyaw"] - y)
    h = (s["cubes"][..., 2] - s["tz"][:, None] - s["half"])[..., None]
    B = s["bins"]
    def near(p):  # nearest bin to each point p [B,3,2]
        d = B[:, None] - p[:, :, None]
        i = d.norm(dim=-1).argmin(-1)
        return torch.gather(d, 2, i[..., None, None].expand(-1, -1, 1, 2))[:, :, 0], torch.gather(s["br"], 1, i)[..., None], torch.gather(s["bh"], 1, i)[..., None]
    e3 = lambda v: v[:, None].expand(-1, 3, *v.shape[1:])  # noqa: E731
    (bg, rg, hg), (bc, rc, hc) = near(e3(s["tcp"][:, :2])), near(s["cubes"][..., :2]); bg, bc = rot(bg, y).clamp(-.15, .15), rot(bc, y).clamp(-.15, .15)
    d = s["cubes"][:, None] - s["cubes"][:, :, None]
    dn = d.norm(dim=-1) + 10 * torch.eye(3, device=d.device)
    io = dn.argmin(-1); ho = torch.gather(s["half"], 1, io)[..., None]; o = torch.gather(d, 2, io[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
    o = torch.cat([rot(o[..., :2], y), o[..., 2:]], -1).clamp(-.12, .12)
    off = s["cmd"] - s["tcp"]
    arm = torch.cat([(s["tcp"][:, 2] - s["tz"])[:, None], s["jaw"][:, None], s["grip"][:, None], s["tilt"][:, None],
                     rot(off[:, :2], s["yaw"]), off[:, 2:], torch.sin(s["cmdyaw"] - s["yaw"])[:, None], s["tcp"][:, :2].norm(dim=-1, keepdim=True)], -1)
    act = torch.cat([rot(a[:, :2], s["yaw"]), a[:, 2:]], -1)
    return torch.cat([r.clamp(-.25, .25), torch.cos(t4)[..., None], torch.sin(t4)[..., None], s["half"][..., None], h, s["held"].float()[..., None],
                      e3(arm), bg, bc, o, rg, hg, rc, hc, ho, e3(act)], -1)[..., :]


class Ensemble(nn.Module):
    """out: held logit (1) | cube shift if held (3) | cube shift if not held (3) | cos4,sin4 (2) | tcp shift (3), dyaw, jaw', tilt' """
    def __init__(self, n_in, M=5, h=384):
        super().__init__()
        self.M = M; self.drop = 0.; self.cols = None if n_in == NX + NA else OLD
        self.register_buffer("mu", torch.zeros(n_in)); self.register_buffer("sd", torch.ones(n_in)); self.register_buffer("osd", torch.ones(14))
        dims = [n_in, h, h, h, 15]
        self.W = nn.ParameterList([nn.Parameter(torch.randn(M, i, o) / i**.5) for i, o in zip(dims, dims[1:])])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(M, 1, o)) for o in dims[1:]])

    def forward(self, x):
        """x [M,N,n_in] -> [M,N,15] (regression part already in physical units)"""
        x = (x - self.mu) / self.sd
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            y = torch.baddbmm(b, x, W)
            x = y if i == len(self.W) - 1 else nn.functional.dropout(nn.functional.silu(y), self.drop, self.training) + (x if 0 < i else 0)
        return torch.cat([x[..., :1], x[..., 1:] * self.osd], -1)

    @torch.no_grad()
    def rollout(self, s, A, P=2, gen=None, blur=None):
        """s: single-scene dict (unbatched tensors); A: [K,H,5]. Each candidate gets M*P particles (P per member).
        blur [M,P,2]: every particle sees the cubes shifted by this much (m), because where they stand is only known to some mm.
        Returns the final state dict with leading [K, M*P] (under "next": the state after the first segment) plus the per-step held probability [K,H,3]."""
        K, H, _ = A.shape; M = self.M; N = K * P
        st = {k: v[None].expand(M * N, *v.shape).clone() for k, v in s.items()}
        if blur is not None: st["cubes"][..., :2] += torch.as_tensor(blur, dtype=st["cubes"].dtype, device=st["cubes"].device)[:, None].expand(M, K, P, 2).reshape(-1, 1, 2) * (~st["held"].bool())[..., None]
        ph = []
        for t in range(H):
            a = A[:, t][None, :, None].expand(M, K, P, 5).reshape(-1, 5)
            st, p = self.step(st, a, gen); ph.append(p.view(M, K, P, 3).mean((0, 2)))
            if t == 0: first = {k: st[k] for k in ("cubes", "held", "tcp")}
        by = lambda d: {k: v.view(M, K, P, *v.shape[1:]).transpose(0, 1).flatten(1, 2) for k, v in d.items()}; out = dict(by(st), next=by(first))  # noqa: E731
        return out, torch.stack(ph, 1)

    def step(self, st, a, gen=None):
        n = a.shape[0]; f = features(st, a); f = f if self.cols is None else f[..., self.cols]
        o = self(f.view(self.M, n // self.M * 3, -1)).view(n, 3, 15)
        p = torch.sigmoid(o[..., 0]); held = torch.rand(p.shape, device=p.device, generator=gen) < p
        only = torch.zeros_like(held).scatter_(1, p.argmax(1, keepdim=True), True); held = held & only  # one cube in the jaw at a time
        y = st["yaw"][:, None]
        dc = torch.where(held[..., None], o[..., 1:4], o[..., 4:7])
        s = dict(st)
        back = lambda v, yy: torch.cat([rot(v[..., :2], -yy), v[..., 2:]], -1)  # noqa: E731
        s["cubes"] = st["cubes"] + back(dc, y)
        arm = o[..., 9:].mean(1)
        s["tcp"] = st["tcp"] + back(arm[:, :3], st["yaw"]); s["yaw"] = st["yaw"] + arm[:, 3]; s["jaw"] = arm[:, 4].clamp(0, 1); s["tilt"] = arm[:, 5]
        s["cyaw"] = y + torch.atan2(o[..., 8], o[..., 7]) / 4
        s["held"] = held
        lag = (st["cmd"] - st["tcp"]).norm(dim=-1) > S.MAXLAG
        cmd = torch.where(lag[:, None], st["tcp"], st["cmd"]) + a[:, :3]; cmd[:, 2] = torch.maximum(cmd[:, 2], st["tz"] + .018)
        s["cmd"], s["cmdyaw"], s["grip"] = cmd, torch.where(lag, st["yaw"], st["cmdyaw"]) + a[:, 3], a[:, 4]
        return s, p


def targets(s, n):
    y = s["yaw"][:, None]; dc = n["cubes"] - s["cubes"]; dc = torch.cat([rot(dc[..., :2], y), dc[..., 2:]], -1)
    t4 = 4 * (n["cyaw"] - y); dt = n["tcp"] - s["tcp"]
    arm = torch.cat([rot(dt[:, :2], s["yaw"]), dt[:, 2:], torch.atan2(torch.sin(n["yaw"] - s["yaw"]), torch.cos(n["yaw"] - s["yaw"]))[:, None], n["jaw"][:, None], n["tilt"][:, None]], -1)
    return n["held"].float(), torch.cat([dc, dc, torch.cos(t4)[..., None], torch.sin(t4)[..., None], arm[:, None].expand(-1, 3, -1)], -1)


def loss_fn(o, held, t, osd):
    lh = nn.functional.binary_cross_entropy_with_logits(o[..., 0], held.expand(o.shape[:-1]))
    e = nn.functional.smooth_l1_loss(o[..., 1:] / osd, (t / osd).expand(o[..., 1:].shape), reduction="none")
    w = torch.ones_like(e); w[..., 0:3] = held[..., None]; w[..., 3:6] = 1 - held[..., None]
    return lh + (e * w).mean(), lh


def pack(st, sim):
    x, y = sim.cmd_pose()
    d = {k: np.asarray(v, np.float32) for k, v in st.items()}
    d.update(cmd=x.astype(np.float32), cmdyaw=np.float32(y), grip=np.float32((sim.grip - sim.kin.lo[5]) / (sim.kin.hi[5] - sim.kin.lo[5])))
    return d


def collect(args):
    """Broad exploration: sampled pick/place programs with wide errors, random starts, plus raw random motion. No expert."""
    seed, secs, onpol, wide = args
    from robust import plan
    torch.set_num_threads(1); pol = plan.WMPlanner(load(onpol), K=48, P=1, seed=seed) if onpol else None
    s = S.Sim(seed, wide=wide); r = s.rng; X, A, N, E = [], [], [], []; t0 = time.time(); ep = 0
    while time.time() - t0 < secs:
        if ep % (6 if wide else 25) == 5: s.new_model()
        st = pack(s.reset(), s); ep += 1; k = 0
        if pol: pol.reset(); bias = r.normal(0, .004, (3, 3)) * [1, 1, .3]
        while pol and k < 60 and not S.sorted_mask(st).all():  # the planner's own behaviour, mistakes included
            o = dict(st); o["cubes"] = (st["cubes"] + bias + r.normal(0, .002, (3, 3)) * [1, 1, .3]).astype(np.float32)
            a = pol.act(o)[0]; n = pack(s.step(a), s); X.append(st); A.append(a); N.append(n); E.append(seed * 100000 + ep); st = n; k += 1
        while not pol and k < 40:
            prog = plan.propose(st, 1, r, wide=r.random() < .5)[0][0] if r.random() > .12 else r.normal(0, 1, (4, 5)) * [.035, .035, .03, .4, 0] + [0, 0, 0, 0, r.random()]
            for a in prog[: r.integers(1, 9)]:
                n = pack(s.step(a), s); X.append(st); A.append(a); N.append(n); E.append(seed * 100000 + ep); st = n; k += 1
            if not np.isfinite(st["cubes"]).all() or np.abs(st["cubes"]).max() > 1: break
    f = lambda L: {k: np.stack([d[k] for d in L]) for k in KEYS}  # noqa: E731
    return f(X), np.array(A, np.float32), f(N), np.array(E)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--secs", type=float, default=30); ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--drop", type=float, default=.1); ap.add_argument("--train_secs", type=float, default=60); ap.add_argument("--init", help="model to continue from"); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--out", default=str(Path(__file__).parent / "wm.pt")); ap.add_argument("--data", nargs="*", default=[]); ap.add_argument("--collect"); ap.add_argument("--policy"); ap.add_argument("--wide", type=float, default=0., help="share of the workers that see cubes and bins of any size"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); torch.manual_seed(0)
    if a.collect:
        with ProcessPoolExecutor(a.workers) as ex: R = list(ex.map(collect, [(1000 + a.seed * 100 + i, a.secs, a.policy, i < round(a.wide * a.workers)) for i in range(a.workers)]))
    else: R = [torch.load(f, weights_only=False) for f in a.data]
    cat = lambda j: {k: np.concatenate([r[j][k] for r in R]) for k in KEYS}  # noqa: E731
    X, A, N, E = cat(0), np.concatenate([r[1] for r in R]), cat(2), np.concatenate([r[3] for r in R])
    if a.collect: torch.save((X, A, N, E), a.collect); print("collected", len(A), "segments, held rate", round(float(N["held"].mean()), 4)); return
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    T = lambda d: {k: torch.as_tensor(v) for k, v in d.items()}  # noqa: E731
    X, N, A = T(X), T(N), torch.as_tensor(A); va, te = torch.as_tensor(E % 10 == 0), torch.as_tensor(E % 10 == 1); fit = ~(va | te)  # whole episodes: fit / early stopping / untouched test
    f = features(X, A); h, t = targets(X, N)
    net = Ensemble(f.shape[-1]); net.drop = a.drop; net.mu[:] = f[fit].mean((0, 1)); net.sd[:] = f[fit].std((0, 1)) + 1e-3; net.osd[:] = t[fit].flatten(0, 1).std(0) + 1e-4
    if a.init:  # start from an earlier model. Inputs it did not have begin with zero weight, so at first it answers exactly as before
        c = torch.load(a.init, map_location="cpu", weights_only=False); q = c["sd"]; cols = list(range(NX + NA)) if c["n_in"] == NX + NA else OLD
        with torch.no_grad():
            net.W[0].zero_(); net.W[0][:, cols] = q["W.0"]; net.mu[cols], net.sd[cols], net.osd[:] = q["mu"], q["sd"], q["osd"]
            for i in range(1, len(net.W)): net.W[i].copy_(q[f"W.{i}"])
            for i in range(len(net.b)): net.b[i].copy_(q[f"b.{i}"])
    net.to(dev); tr = [v[fit].to(dev) for v in (*[X[k] for k in KEYS], A)]; h, t, f = h.to(dev), t.to(dev), f.to(dev); ht, tt = h[fit], t[fit]
    print(f"segments {len(A)} (val {int(va.sum())}), held rate {h.mean():.3f}, params {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd); t0 = time.time(); it = 0; B = 1024; best = (9e9, None, 0); vi = torch.nonzero(va)[:, 0].to(dev); vi = vi[:6000]
    while (el := time.time() - t0) < a.train_secs:
        for g in opt.param_groups: g["lr"] = a.lr * .5 * (1 + np.cos(np.pi * el / a.train_secs)) + 1e-5
        i = torch.randint(len(ht), (net.M * B,), device=dev); b = {k: v[i] for k, v in zip(KEYS, tr)}
        noise = torch.randn(len(i), 3, 3, device=dev) * torch.tensor([.004, .004, .002], device=dev)  # perception error on cube position
        clean = b["cubes"]; b["cubes"] = clean + noise * (~b["held"].bool())[..., None]
        o = net(features(b, tr[-1][i]).view(net.M, B * 3, -1)); l, _ = loss_fn(o, ht[i].view(net.M, B * 3), tt[i].view(net.M, B * 3, -1), net.osd)
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); it += 1
        if it % 200 == 0:  # early stopping on whole held-out episodes
            net.eval()
            with torch.no_grad(): vl = float(loss_fn(net(f[vi].flatten(0, 1)[None].expand(net.M, -1, -1)), h[vi].flatten(), t[vi].flatten(0, 1), net.osd)[0])
            net.train()
            if vl < best[0]: best = (vl, {k: v.detach().clone() for k, v in net.state_dict().items()}, it)
    if best[1] is not None: net.load_state_dict(best[1])
    net.eval(); print("best held-out loss", round(best[0], 4), "at iteration", best[2], "of", it, flush=True); va = te
    with torch.no_grad():
        fv, hv, tv = f[va].flatten(0, 1), h[va].flatten(), t[va].flatten(0, 1); o = net(fv[None].expand(net.M, -1, -1)); p = torch.sigmoid(o[..., 0]).mean(0); m = o.mean(0)
        was = fv[:, 7] > .5; chg = (hv > .5) != was
        d = torch.where(hv[:, None] > .5, m[:, 1:4], m[:, 4:7]); err = (d - tv[:, :3]).norm(dim=-1) * 1e3; mv = tv[:, :3].norm(dim=-1) > .005
        g = torch.Generator(device=dev).manual_seed(0); fs = fv.clone(); perm = torch.randperm(len(fv) // 3, generator=g, device=dev); fs.view(-1, 3, fv.shape[-1])[..., -5:] = fv.view(-1, 3, fv.shape[-1])[perm][..., -5:]
        os_ = net(fs[None].expand(net.M, -1, -1)); ps = torch.sigmoid(os_[..., 0]).mean(0)
        res = dict(segments=len(A), iters=it, held_acc=((p > .5) == (hv > .5)).float().mean().item(), held_acc_on_changes=((p > .5) == (hv > .5))[chg].float().mean().item(), n_changes=int(chg.sum()),
                   held_acc_on_changes_wrong_action=((ps > .5) == (hv > .5))[chg].float().mean().item(), cube_err_mm_moving=err[mv].median().item(), copy_last_mm_moving=(tv[mv, :3].norm(dim=-1) * 1e3).median().item(),
                   tcp_err_mm=((m[:, 9:12] - tv[:, 8:11]) if False else (m[:, 9:12] - tv[:, 8:11])).norm(dim=-1).median().item() * 1e3)
    print(json.dumps(res, indent=1)); torch.save(dict(sd=net.cpu().state_dict(), n_in=f.shape[-1], res=res), a.out)


MODEL = Path(__file__).parent / "wm_any.pt"  # the model in use


def load(path=None, dev="cpu"):
    c = torch.load(path or MODEL, map_location="cpu", weights_only=False); n = Ensemble(c["n_in"]); n.load_state_dict(c["sd"]); return n.to(dev).eval()


if __name__ == "__main__":
    main()
