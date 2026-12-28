"""Candidate generation and world-model planning.

Candidates are sampled gripper programs (reach, lower, close, lift | carry, lower, open, retreat) for ANY unsorted cube,
starting from ANY phase. Which cube, which phase, which grasp and which release point are all chosen by predicted outcome.
Only the first segment runs before the scene is observed again.
"""
import numpy as np
import torch

from robust.sim import MAXD, MAXYAW, dims, in_bin, sorted_mask

PAN, FAR = np.array([.0388, 0.]), .275  # the arm turns about PAN; farther than FAR from it the hand cannot point straight down at the table
LOW = .027    # m: lowest grip point above the table. The fingertips reach 25 to 26 mm below it; any lower and they press on the table. Cubes of normal size are taken 3 mm higher, small ones would slip then
BLUR = .005  # m: a grip has to work for cubes this far from where they are believed to be, in ten directions
WAIT, KEEP = 5, .06  # after this many decisions without a new grip or release, every further one makes changing the plan cost this much more
AGAIN = .15  # share of candidates that grip the held cube anew
H = 12  # lift, cross 40 cm, lower, close and lift must all fit, or far cubes score zero


ROLL = (-4.30, -.35)  # usable wrist roll of this arm (rad, inside its stops). Hand pointing down: roll = yaw - direction of the hand + .05


def roll_of(yaw, xy):
    """Wrist roll for a downward hand, unwrapped into one turn centred on the usable range."""
    m = sum(ROLL) / 2; return (yaw - np.arctan2(xy[1], xy[0]) + .05 - m + np.pi) % (2 * np.pi) - np.pi + m


def turn_to(yaw, cy, cxy, xy):
    """Yaw target near `yaw`, written so that going there from cy never crosses the wrist stop (it may be the long way round)."""
    r = np.clip(roll_of(yaw, xy), *ROLL); d = lambda p: np.arctan2(p[1], p[0])  # noqa: E731
    return cy + (r - roll_of(cy, cxy)) + (d(xy) - d(cxy))


def to_segments(cmd, yaw, grip, wps):
    """Waypoints [(xyz, yaw, grip)] -> [H,5] bounded segments, padded by holding still."""
    out = []
    g0 = grip
    for p, y, g in wps:
        if np.abs(p - cmd).max() < .004 and abs(y - yaw) < .05 and abs(g - g0) < .3: continue  # already there: a no-op step invites endless waiting
        g0 = g
        for _ in range(5):
            d = np.clip(p - cmd, -MAXD, MAXD); dy = np.clip(y - yaw, -MAXYAW, MAXYAW)
            out.append([*d, dy, g]); cmd = cmd + d; yaw = yaw + dy
            if np.abs(p - cmd).max() < 1e-4 and abs(y - yaw) < 1e-3: break
        if len(out) >= H: break
    n = len(out); out = out[:H] + [[0, 0, 0, 0, wps[-1][2]]] * (H - n)
    return np.array(out, np.float32), n


GAP = np.array([[0., 1.5], [9.1, 16.], [40.3, 55.], [61.2, 67.], [87.2, 80.], [97.6, 85.]]) / [100, 1e3]  # share the gripper is open -> free width between the fingertips (m)


def opening(width): return float(np.interp(width, GAP[:, 1], GAP[:, 0]))


def room(q, half, ys, bins, br):
    """free space (m) between the open hand and the nearest bin wall, per rotation: the fixed finger stands on one side of the cube, the moving one swings out on the other"""
    u = np.stack([np.cos(ys), np.sin(ys)], 1); side = np.stack([-u[:, 1], u[:, 0]], 1)
    P = np.concatenate([q[:2] + s * u + l * side for s in (-(half + .007), -(half + .030), half + .026, half + .045) for l in (-.012, .012)]).reshape(8, len(ys), 2)
    return (np.linalg.norm(P[:, :, None] - np.asarray(bins)[None, None], axis=-1) - np.asarray(br) * 1.04).min((0, 2))


def propose(st, K, rng, wide=False, nominal=False, skip=0):
    """-> (programs [K,H,5], targets [K], lengths [K])"""
    known = np.asarray(st.get("known", np.ones(3)), bool)  # cube and bin of this colour have both been seen
    done = sorted_mask(st) | ~known; br, bh = dims(st); half = np.asarray(st["half"], float); real = np.flatnonzero(known) if known.any() else np.arange(3)
    todo = np.flatnonzero(~done) if not (done.all() or (wide and rng.random() < .15)) else real
    stray = [any(j != c and not done[j] and np.linalg.norm(st["cubes"][j][:2] - st["bins"][c]) < .96 * br[c] for j in range(3)) for c in todo]
    if not all(stray): todo = todo[~np.array(stray, bool)]  # empty a bowl of its stray cube before filling it
    P, T, L = [], [], []; k = 2.0 if wide else 1.0; nz = 0.0 if nominal else 1.0
    fits = [room(st["cubes"][j], half[j], st["cyaw"][j] + np.arange(4) * np.pi / 2, st["bins"], br) for j in range(3)]
    held = np.flatnonzero(st["held"]); cmd, cy, tz = st["cmd"].astype(float), float(st["cmdyaw"]), float(st["tz"])
    for _ in range(K):
        again = len(held) > 0 and not nominal and rng.random() < AGAIN  # let go of a bad grip and take the same cube properly
        if len(held) and not again:
            c = held[0]; b = st["bins"][c if not wide or rng.random() < .7 else rng.choice(real)] if known[c] else st["tcp"][:2]  # no bin known: put it down again
            hold = st["cubes"][c] - st["tcp"]; g = float(rng.uniform(0, .05)) * nz
            xy = b - hold[:2] + nz * rng.normal(0, .010 * k, 2); under = half[c] - min(0., hold[2]); rim = bh[np.argmin(np.linalg.norm(st["bins"] - b, axis=1))]  # under: how far the cube reaches below the grip point
            zc = tz + max(max(bh.max(), 2 * half.max()) + under + .045, .10) + nz * rng.uniform(-.015, .025) * k; zr = tz + rim + under + .012 + nz * rng.uniform(-.02, .03)
            y = turn_to(cy + nz * rng.normal(0, .25) * k, cy, cmd, xy); op = min(.9, opening(2 * half[c] + .026))
            up = np.array([*cmd[:2], max(cmd[2], zc)]); w = [(up, cy, g), (np.array([*xy, zc]), y, g), (np.array([*xy, zr]), y, g), (np.array([*xy, zr]), y, op), (np.array([*xy, zc + .02]), y, op)]
            lo = np.linalg.norm(cmd[:2] - xy) < .02
            i0 = (2 if lo and cmd[2] > zr else 3 if lo else 1 if cmd[2] > zc - .02 else 0) if nominal else rng.choice([0, 1, 2, 3], p=[.35, .3, .2, .15])
            if i0 == 3 and cmd[2] > zr + .015: i0 = 2                    # let go only when low: from high up, or out of a leaning hand, it jumps over the rim
        else:
            c = held[0] if again else todo[skip % len(todo)] if nominal else rng.choice(todo); q = st["cubes"][c].astype(float)
            ys = st["cyaw"][c] + np.arange(4) * np.pi / 2; rs = np.array([roll_of(v, q) for v in ys]); ok = (rs > ROLL[0]) & (rs < ROLL[1]); out = q[:2] - PAN; reach = np.linalg.norm(out); out = out / reach; lean = float(np.clip(7.5 * (reach - FAR), 0, .5))
            if lean > 0 and (up := ok & (np.cos(ys - np.arctan2(out[1], out[0])) > -.35)).any(): ok = up;  # far out the hand leans; the moving finger must not be on its lower side, it would hang up to 17 mm deeper
            free = fits[c]; ok = ok & (free > 0) if (ok & (free > 0)).any() else ok & (free >= free[ok].max() - .004) if ok.any() else ok; tight = ok.any() and free[ok].max() < 0  # both fingers must fit beside the bins; if they never do, open less
            bad = st["avoid"][c] if "avoid" in st else np.zeros(0); bad = bad[np.isfinite(bad)]        # hand directions that came back empty more than once: another one, if there is one
            if len(bad) and (new := ok & (np.abs((ys[:, None] - bad + np.pi) % (2 * np.pi) - np.pi).min(1) > .5)).any(): ok = new
            best = ys[np.argmin(np.where(ok, np.abs(rs + np.pi / 2), 9))]
            y = float(best if nominal or rng.random() < .5 else rng.choice(ys[ok])) + nz * rng.normal(0, .12) * k; o = .007 + half[c] + nz * rng.normal(0, .006) * k
            u = np.array([np.cos(y), np.sin(y)]); xy = q[:2] - o * u + nz * rng.normal(0, .005, 2) * k; y = turn_to(y, cy, cmd, xy)
            wide_open = 2 * half[c] + (.014 if tight else .026); zg = max(tz + LOW + .003 * float(np.clip((half[c] - .013) / .005, 0, 1)), q[2] - .004 + nz * rng.normal(0, .006) * k); za = q[2] + .085 + nz * rng.uniform(-.03, .02); g = float(np.clip(opening(wide_open) + nz * rng.uniform(-.08, .05 if tight else .2), .2, .95))
            xa = xy - out * (za - zg) * np.tan(lean)  # a leaning hand comes in along its own axis
            w = [(np.array([*cmd[:2], max(cmd[2], tz + max(.10, 2 * half.max() + .055))]), cy, g), (np.array([*xa, za]), y, g), (np.array([*xy, zg]), y, g), (np.array([*xy, zg]), y, 0.), (np.array([*xy, zg + .08]), y, 0.), (np.array([*xy, zg + .08]), y, 0.)]
            far = min(np.linalg.norm(cmd[:2] - xy), np.linalg.norm(cmd[:2] - xa))
            low = cmd[2] < zg + .015  # closing starts only from the height of the grip: a slow arm would arrive with closed fingers
            i0 = 0 if nominal else rng.choice([0, 2], p=[.4, .6]) if again else rng.choice([0, 1, 2, 3], p=[.35, .3, .2, .15]) if far < .04 else rng.choice([0, 1], p=[.5, .5]) if cmd[2] > tz + .085 else 0
            i0 = min(i0, 2) if not low else i0
        seg, n = to_segments(cmd, cy, st["grip"], w[i0:]); P.append(seg); T.append(c); L.append(n)
    return np.stack(P), np.array(T), np.array(L)


def value(out, tgt, L, st, A):
    """Expected task value of predicted final states. out arrays are [K, particles, ...]."""
    K = len(tgt); i = torch.arange(K, device=out["cubes"].device); tz = float(st["tz"]); cubes, bins = out["cubes"], out["bins"]
    r, h = (torch.as_tensor(np.asarray(v, np.float32), device=i.device) for v in dims(st)); half = torch.as_tensor(np.asarray(st["half"], np.float32), device=i.device)
    inb = (torch.linalg.norm(cubes[..., :2] - bins, dim=-1) < .67 * r) & (cubes[..., 2] - tz < .8 * h + half + .025) & ~out["held"]
    lifted = out["held"] * (.4 + .6 * ((cubes[..., 2] - tz - half - .006) / .03).clamp(0, 1));  # near full reach only small lifts exist
    was = torch.as_tensor(in_bin(st["cubes"], st["bins"], tz, dims(st)[0]) & ~st["held"].astype(bool), device=i.device)
    holding = bool(st["held"].any())
    good = (inb[i, :, tgt].float() if holding else lifted[i, :, tgt].float())
    A = torch.as_tensor(A, device=i.device); again = (A[:, -1, 4] < .12) if holding else torch.zeros(K, dtype=torch.bool, device=i.device)  # ends with closed fingers: a new grip
    good = torch.where(again[:, None], .5 * lifted[i, :, tgt].float(), good)  # worth less than reaching the bin, more than a way there that fails
    lost = ((~inb) & was).float().sum(-1)
    moved = torch.linalg.norm(cubes[..., :2] - torch.as_tensor(st["cubes"], device=i.device)[:, :2], dim=-1); moved[i, :, tgt] = 0
    # predicted progress, so that unfinished programs are still ranked: hand to cube, then cube to its bowl
    gap = torch.linalg.norm(cubes[i, :, tgt, :2] - bins[i, :, tgt], dim=-1) if holding else torch.linalg.norm(cubes[i, :, tgt] - out["tcp"], dim=-1)
    v = good - .5 * gap.clamp(0, .5) * (1 - good) - lost - 2 * moved.clamp(0, .1).sum(-1)
    mean, std = v.mean(1), v.view(K, 5, -1).mean(-1).std(1)
    if holding: mean = mean - .3 * ((A[:, 0, 4] > .12) & (good.mean(1) < .25)).float()  # do not open the hand on a way that is not expected to work
    return mean - 1.0 * std - .025 * torch.as_tensor(np.minimum(L, H), device=i.device, dtype=torch.float32), good.mean(1), std


class WMPlanner:
    def __init__(self, net, K=96, P=2, seed=0, dev="cpu"): self.net, self.K, self.P, self.dev = net, K, P, dev; self.rng = np.random.default_rng(seed); self.reset()

    def reset(self): self.prev = None; self.idle = 0
    def forget(self): self.prev = None                                    # things are not as they were: no plan from before counts

    def act(self, st, wide=False):
        A, T, L = propose(st, self.K, self.rng)
        if wide:  # nothing promising: search further from the usual grasps instead of waiting
            B = propose(st, self.K, self.rng, wide=True); ok = np.isin(B[1], np.unique(T)); A, T, L = (np.concatenate([x, y[ok]]) for x, y in zip((A, T, L), B))
        c = self.prev[1] if self.prev is not None else 0; self.idle = 0 if self.prev is not None and self.prev[3] != bool(st["held"].any()) else self.idle
        fresh = self.prev is not None and self.prev[3] == bool(st["held"].any()) and not (in_bin(st["cubes"][c], st["bins"][c], st["tz"], dims(st)[0][c]) and not st["held"][c])
        if fresh:  # keep last plan's tail in the running
            A[0], T[0], L[0] = self.prev[0], self.prev[1], self.prev[2]
        st = dict(st, br=np.float32(dims(st)[0]), bh=np.float32(dims(st)[1])); s = {k: torch.as_tensor(np.asarray(v)).to(self.dev) for k, v in st.items()}; s["held"] = s["held"].bool()
        free = BLUR > 0 and not st["held"].any(); d = self.rng.uniform(0, np.pi) + np.arange(self.net.M)[:, None] * np.pi / self.net.M + np.arange(self.P) * 2 * np.pi / self.P  # every member two opposite ones
        out, _ = self.net.rollout(s, torch.as_tensor(A).to(self.dev), self.P, blur=BLUR * np.stack([np.cos(d), np.sin(d)], -1).astype(np.float32) if free else None)
        v, good, std = value(out, torch.as_tensor(T, device=self.dev), L, st, A)
        if fresh: v[0] += .10 + (KEEP * max(0, self.idle - WAIT) if good[0] >= .25 else 0.)  # switching plans must be worth something, or near-ties make the arm dither
        k = int(v.argmax()); self.idle = 0 if A[k, 0, 4] < .12 and not st["held"].any() else self.idle + (not wide)  # closing the fingers is an attempt: count anew
        if float(good[k]) < .25 and not wide: self.prev = None; return self.act(st, wide=True)
        self.prev = (np.concatenate([A[k, 1:], [[0, 0, 0, 0, A[k, -1, 4]]]]).astype(np.float32), int(T[k]), max(1, int(L[k]) - 1), bool(st["held"].any()))
        return A[k, 0], dict(k=k, target=int(T[k]), p_success=float(good[k]), std=float(std[k]), values=v.cpu().numpy(), kept=fresh and k == 0, why=self.why(k, A, T, L, v, good, std, out))


    def why(self, k, A, T, L, v, good, std, out):
        """the chosen program next to rivals judged from the same observation, each with what the model expects after its first segment (the next observation shows whether that was right) and at its end"""
        n = v.cpu().numpy(); other = (np.linalg.norm(A[:, 0, :3] - A[k, 0, :3], axis=1) > .02) | ((A[:, 0, 4] < .12) != (A[k, 0, 4] < .12)); best = lambda m: int(np.where(m, n, -np.inf).argmax()) if m.any() else None  # noqa: E731
        R = []
        for role, i in (("chosen", k), ("best for another cube", best(T != T[k])), ("best with another first move", best(other)), ("worst", int(n.argmin()))):
            if i is None or i in [r["k"] for r in R]: continue
            then = {when: dict(cubes=o["cubes"][i].mean(0).cpu().numpy().round(4).tolist(), held=o["held"][i].float().mean(0).cpu().numpy().round(2).tolist(), hand=o["tcp"][i].mean(0).cpu().numpy().round(4).tolist()) for when, o in (("next", out["next"]), ("end", out))}
            R.append(dict(role=role, k=i, target=int(T[i]), segments=int(min(L[i], H)), score=round(float(n[i]), 3), p_success=round(float(good[i]), 3), std=round(float(std[i]), 3), program=np.round(A[i], 4).tolist(), **then))
        return R


class Rescued:
    """The world model decides. Only when that gets nowhere, the fixed program takes over for a while: after LONG decisions without a new grip or release, or OFTEN grips without a cube more in its bin.
    Such steps carry fallback=True in the log and are counted in the result: they are not the world model's work."""
    LONG, OFTEN, TURNS = 12, 4, 14

    def __init__(self, main, seed=0): self.main, self.other = main, NoPrediction(True, seed); self.reset()

    def reset(self): self.main.reset(); self.other.reset(); self.left = self.idle = self.grips = self.best = 0; self.was = False
    def forget(self): self.main.forget(); self.other.forget()

    def act(self, st):
        held = bool(st["held"].any()); n = int(sorted_mask(st).sum()); self.idle = 0 if held != self.was else self.idle + 1; self.grips = 0 if n > self.best else self.grips + (held and not self.was); self.was, self.best = held, n
        if self.left == 0 and (self.idle > self.LONG or self.grips >= self.OFTEN): self.left, self.grips = self.TURNS, 0; self.other.reset()
        if self.left == 0: return self.main.act(st)
        self.left -= 1; self.idle = 0; self.main.reset(); a, info = self.other.act(st); return a, dict(info, fallback=True)


class HandWritten:
    """In the place of the learned model, for the ablation that changes nothing else (same candidates, score, memory and replanning): the hand goes where it is told,
    a cube between closing fingers is held and follows, a cube in the way is pushed along, an open hand drops it straight down. Every number in it is a guess, none was fitted."""
    M = 5

    def rollout(self, s, A, P=2, gen=None, blur=None):
        K, H_, _ = A.shape; N = self.M * P; many = lambda v: v[None, None].expand(K, N, *v.shape).clone()  # noqa: E731
        s = {k: v.double() if v.is_floating_point() else v for k, v in s.items()}; A = A.double(); half, tz = s["half"], float(s["tz"]); bins = many(s["bins"])
        cubes, held, tcp, yaw = many(s["cubes"]), many(s["held"].bool()), many(s["cmd"]), many(s["cmdyaw"]); grip = torch.full((K, N), float(s["grip"]), dtype=torch.double); first = None
        if blur is not None: cubes[..., :2] += torch.as_tensor(blur).reshape(N, 1, 2).double()[None] * (~held)[..., None]
        for t in range(H_):
            a = A[:, t][:, None].expand(K, N, 5); d, turn, g = a[..., :3], a[..., 3], a[..., 4]; new = tcp + d; new[..., 2] = new[..., 2].clamp(min=tz + .018)
            rel = cubes - tcp[:, :, None]; c, q = torch.cos(turn)[..., None], torch.sin(turn)[..., None]; turned = torch.stack([c * rel[..., 0] - q * rel[..., 1], q * rel[..., 0] + c * rel[..., 1], rel[..., 2]], -1)
            cubes = torch.where(held[..., None], new[:, :, None] + turned, cubes); tcp, yaw = new, yaw + turn
            push = (cubes[..., 2] + half > tcp[:, :, None, 2] - .030) & (d[..., :2].norm(dim=-1)[..., None] > .012) & ((cubes[..., :2] - tcp[:, :, None, :2]).norm(dim=-1) < half + .05) & ~held
            cubes[..., :2] = torch.where(push[..., None], cubes[..., :2] + d[:, :, None, :2], cubes[..., :2])
            rel = cubes - tcp[:, :, None]; c, q = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]; u, v = c * rel[..., 0] + q * rel[..., 1], c * rel[..., 1] - q * rel[..., 0]
            between = ((u - .007 - half).abs() < .012) & (v.abs() < .012) & (rel[..., 2].abs() < half + .006); one = torch.zeros_like(between).scatter_(-1, torch.where(between, u.abs(), 9.).argmin(-1, keepdim=True), True)
            held = held | (between & one & ((g < .12) & (grip >= .12) & ~held.any(-1) & (d.norm(dim=-1) < .012))[..., None])
            drop = held & (g >= .12)[..., None]; over = ((cubes[..., None, :2] - bins[:, :, None]).norm(dim=-1) < .8 * s["br"]).any(-1); cubes[..., 2] = torch.where(drop, tz + half + .006 * over, cubes[..., 2]); held = held & ~drop; grip = g
            if first is None: first = dict(cubes=cubes.clone().float(), held=held.clone(), tcp=tcp.clone().float())
        return dict(cubes=cubes.float(), held=held, tcp=tcp.float(), bins=bins.float(), next=first), None


class NoPrediction:
    """Same candidate generator and segment budget, no world model. nominal=True: the noise-free hand-designed program;
    nominal=False: one random sample. Runs a whole program, then looks again. After a missed grasp the nominal one moves on to
    the next cube, so that it is not beaten merely by repeating one hopeless attempt."""
    def __init__(self, nominal=True, seed=0): self.nominal, self.rng, self.q = nominal, np.random.default_rng(seed), []; self.skip = 0; self.was = False

    def reset(self): self.q = []; self.skip = 0; self.was = False
    def forget(self): self.q = []; self.was = False

    def act(self, st):
        if not self.q:
            held = bool(st["held"].any())
            if self.was and not held: self.skip += 1  # the last program was a pick and it came back empty
            self.was = not held
            A, T, L = propose(st, 1, self.rng, nominal=self.nominal, skip=self.skip); self.q = list(A[0][: min(H, L[0])]); self.t = int(T[0])
        return self.q.pop(0), dict(target=self.t)


METHODS = dict(wm="the learned world model chooses; the fixed program takes over for 14 segments when that gets nowhere (logged as fallback)", wm_alone="the learned world model chooses, no fallback", nominal="fixed program, no prediction: one noise-free program per cube, carried through to its end", byhand="as wm, but the learned model replaced by a transition written by hand", random="fixed program with one random sample")


def make(name, seed=0, model=None):
    """the planner called `name`. model: file of a world model, else the one in use"""
    from robust import wm as W
    if name in ("wm", "wm_alone"): p = WMPlanner(model if hasattr(model, "rollout") else W.load(model), seed=seed); return p if name == "wm_alone" else Rescued(p, seed)
    return WMPlanner(HandWritten(), seed=seed) if name == "byhand" else NoPrediction(name == "nominal", seed)
