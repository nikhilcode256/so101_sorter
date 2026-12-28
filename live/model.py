"""The world model: what will one small motion of the arm do to everything on the table?

It learns, from motions in the practice world, how the belief (live/belief.py) changes within 0.2 s: how far the joints really get, which cube or bin is pushed, carried, dropped or
tipped and by how much, what the cameras will still see, and how good or bad that is. Five networks learned from different samples; where they disagree the future is uncertain.
Known geometry is not learned but computed: where the hand is follows from the joints, and a cube between the fingers moves with the hand. The networks predict the differences.

  tell(S, T, arm)            the same numbers the hand gets from Belief.obs, but for many states at once and on any device
  Foresight.step(S, T, a)    one possible next state for every row, with reward, end and success
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live.belief import FIX, HI, LO, PAN  # noqa: E402

# one state = one row: joints and opening (6), the same as told (6), places of 3 cubes and 3 bins (18), their error (6), age (6), direction (6), half edge (3), bin half width (3),
# bin height (3), square (3), table height (1), which cube is held (3), something between the fingers (1), last action (6), refused share (1), speed (1)
CUT = np.cumsum([0, 6, 6, 18, 6, 6, 6, 3, 3, 3, 3, 1, 3, 1, 6, 1, 1]); M_, TOLD, EST, SD, AGE, YAW, HALF, BR, BH, SQ, TZ, CLING, STUCK, LAST, REFUSED, SPEED = (slice(a, b) for a, b in zip(CUT, CUT[1:])); NS = int(CUT[-1])
VSTEP = float(np.radians(15.) * .2)                   # joint motion per decision at full speed, 15 degrees a second


class Arm(nn.Module):
    """where the hand is, for many joint readings at once; numbers taken from the arm's own description"""
    def __init__(self, xml=None):
        super().__init__(); import mujoco
        m = mujoco.MjModel.from_xml_path(str(xml or Path(__file__).resolve().parent.parent / "robust/so101/so101.xml")); mat = lambda q: (lambda R: (mujoco.mju_quat2Mat(R, q), R.reshape(3, 3))[1])(np.zeros(9)); f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        J = [m.joint(j) for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]; chain, b = [], m.body("gripper").id
        while b: chain.insert(0, b); b = int(m.body_parentid[b])
        jaw = m.body("moving_jaw").id; self.body = [*chain, jaw]; jb = {int(j.bodyid[0]): i for i, j in enumerate(J)}; self.which = [jb.get(b, -1) for b in self.body]
        for k, v in dict(pos=[m.body_pos[b] for b in self.body], rot=[mat(m.body_quat[b]) for b in self.body], axis=[J[w].axis if w >= 0 else [0, 0, 1] for w in self.which], at=[J[w].pos if w >= 0 else [0, 0, 0] for w in self.which]).items(): self.register_buffer(k, f(np.array(v)))
        self.lo = float(J[5].range[0]); self.hi = self.lo + float(np.radians(131.)); G = [(m.geom(n), extra) for n, extra in (("fixed_pad_1", 0.), ("moving_pad_1", 0.), ("palm", .006), ("fixed_jaw_root", .006), ("moving_jaw_root", .006))]; c = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        self.moves = [int(g.bodyid[0]) == jaw for g, _ in G]; self.register_buffer("corners", f(np.array([(c * g.size) @ mat(g.quat).T + g.pos for g, _ in G]))); self.register_buffer("extra", f([e for _, e in G])); self.register_buffer("fix", f(FIX))

    def forward(self, m):
        """m: (n, 6) five joints and the opening 0..1 -> place (n, 3) and rotation (n, 3, 3) of the gripper, height of the lowest corner (n)"""
        n = len(m); x, R = m.new_zeros(n, 3), torch.eye(3, device=m.device).expand(n, 3, 3); q = torch.cat([m[:, :5], self.lo + m[:, 5:6] * (self.hi - self.lo)], 1); low = []
        for i, w in enumerate(self.which):
            if i == len(self.body) - 1: hand = x, R
            x = x + R @ self.pos[i]; R = R @ self.rot[i]
            if w >= 0:
                a, (u, v, z) = q[:, w], self.axis[i]; c, s = torch.cos(a), torch.sin(a); C = 1 - c; Q = torch.stack([c + u * u * C, u * v * C - z * s, u * z * C + v * s, v * u * C + z * s, c + v * v * C, v * z * C - u * s, z * u * C - v * s, z * v * C + u * s, c + z * z * C], -1).view(n, 3, 3); p = x + R @ self.at[i]; R = R @ Q; x = p - R @ self.at[i]
        for k, mv in enumerate(self.moves): X, Q = (x, R) if mv else hand; low.append((X[:, 2:3] + Q[:, 2] @ self.corners[k].T).amin(1) - self.extra[k])
        return *hand, torch.stack(low, 1).amin(1)


def tell(S, T, arm, hand=None):
    """what the hand is told about each state, for target cube T (n): row by row the same as Belief.obs"""
    n = len(S); i = torch.arange(n, device=S.device); m, told, E, sd, age = S[:, M_], S[:, TOLD], S[:, EST].view(n, 6, 3), S[:, SD], S[:, AGE]; half, br, bh, sq, tz = S[:, HALF], S[:, BR], S[:, BH], S[:, SQ], S[:, TZ]; x, R, low = arm(m) if hand is None else hand; q = m[:, :5]; lo, hi = (torch.as_tensor(v, dtype=S.dtype, device=S.device) for v in (LO, HI))
    g = x + R[:, :, 0] * (float(FIX[0]) + half[i, T])[:, None] + R[:, :, 2] * float(FIX[2]); hy = torch.atan2(R[:, 1, 0], R[:, 0, 0]); az = q[:, 0]; top = E.clone(); top[:, 3:, 2] += bh; V = (torch.einsum("nki,nij->nkj", top - g[:, None], R) / .1).clamp(-4, 4); z = (E[:, :, 2] - tz) / .05; sd, age = sd / .01, age.clamp(max=25) / 10; near = (E[:, :3, :2] - E[:, 3:, :2]).norm(dim=2); w = 4 * (S[:, YAW][i, T] - hy); cling = S[:, CLING]; held = cling[i, T]
    def cube(c): return [V[i, c], (z[i, c] - half[i, c] / .05).clamp(-1, 4)[:, None], (half[i, c] / .02 - 1)[:, None], sd[i, c][:, None], age[i, c][:, None]]
    def box(c): return [V[i, 3 + c], z[i, 3 + c].clamp(-1, 4)[:, None], (br[i, c] / .05 - 1)[:, None], (bh[i, c] / .05 - 1)[:, None], sd[i, 3 + c][:, None], age[i, 3 + c][:, None], sq[i, c][:, None]]
    hx, hy_ = g[:, 0] - float(PAN[0]), g[:, 1] - float(PAN[1]); c, s = torch.cos(az), torch.sin(az); one = lambda v: v[:, None]  # noqa: E731
    o = [q - (lo + hi) / 2, 8 * (told[:, :5] - q), m[:, 5:6], told[:, 5:6], 5 * (told[:, 5:6] - m[:, 5:6]), S[:, STUCK], one(held), one(cling.sum(1) - held), (g[:, 2:3] - tz) / .1, (one(low) - tz) / .05, R[:, 2], one(4 * (hx * c - hy_ * s)), one(4 * (hx * s + hy_ * c)), S[:, LAST], S[:, REFUSED], S[:, SPEED], *cube(T), one(torch.cos(w)), one(torch.sin(w)), *box(T), one(near[i, T] / .1)]
    for k in (1, 2): u = (T + k) % 3; o += [*cube(u), *box(u), one((near[i, u] < br[i, u]).to(S.dtype))]
    return torch.cat(o, 1)


# ------------------------------------------------------------------------------------------------ the learned part
OUT = dict(dm=6, dm_s=6, told=6, move=18, move_s=18, sd=6, seen=6, yaw=6, cling=3, stuck=1, refused=1, reward=1, end=1, win=1)      # what every network says about the next state
CM = .01                                              # unit of learned displacements, m
GRIP_BONUS = 45.                                      # reward for a cube that lies in its bin; predicted apart, as a chance


def by_name(w, T):
    """the networks hear and speak of "the wanted cube, the next one, the one after" (tell sorts everything that way); here their words are put back in the fixed order red, green, blue"""
    r = (torch.arange(3, device=T.device)[None] - T[:, None]) % 3; six = torch.cat([r, r + 3], 1); out = dict(w)
    for k, n in (("move", 3), ("move_s", 3), ("sd", 1), ("seen", 1), ("yaw", 1), ("cling", 1)):
        v = w[k]; i = r if k == "cling" else six; u = v.reshape(*v.shape[:-1], -1, n); out[k] = torch.gather(u, -2, i[..., None].expand(*u.shape[:-2], *i.shape[1:], n)).reshape(v.shape)
    return out


class Many(nn.Module):
    """a linear layer for each member of the group at once"""
    def __init__(self, k, a, b): super().__init__(); self.w = nn.Parameter(torch.randn(k, a, b) * (1 / a)**.5); self.b = nn.Parameter(torch.zeros(k, 1, b))
    def forward(self, x): return torch.baddbmm(self.b, x, self.w)


class Foresight(nn.Module):
    """what one motion changes (net), and what a situation is worth: the reward to come if the hand simply goes on (value). Both once per member"""
    def __init__(self, members=5, wide=640, deep=3):
        super().__init__(); self.shape = members, wide, deep; self.arm = Arm(); n = 84 + 6; self.k = members; self.register_buffer("m", torch.zeros(n)); self.register_buffer("s", torch.ones(n)); L = []
        for i in range(deep): L += [Many(members, n if i == 0 else wide, wide), nn.LayerNorm(wide), nn.SiLU()]
        self.net = nn.Sequential(*L, Many(members, wide, sum(OUT.values()))); self.net[-1].w.data *= .1; self.value = nn.Sequential(*[x for i in range(2) for x in (Many(members, 84 if i == 0 else wide // 2, wide // 2), nn.LayerNorm(wide // 2), nn.SiLU())], Many(members, wide // 2, 1)); self.register_buffer("vm", torch.tensor(0.)); self.register_buffer("vs", torch.tensor(10.)); self.register_buffer("lo", torch.tensor(LO, dtype=torch.float32)); self.register_buffer("hi", torch.tensor(HI, dtype=torch.float32))

    def worth(self, o, each=False):
        """o: (n, 84) from tell() -> what every member thinks it is worth (members, n); each: the rows are sorted by who speaks -> (n)"""
        x = ((o - self.m[:84]) / self.s[:84]).clamp(-8, 8); return self.value(x.view(self.k, -1, 84) if each else x.expand(self.k, *x.shape))[..., 0].reshape(*((-1,) if each else (self.k, len(o)))) * self.vs + self.vm

    def say(self, S, T, a, hand=None):
        """the raw words of all members: dict of (members, n, ..)"""
        x = ((torch.cat([tell(S, T, self.arm, hand), a], 1) - self.m) / self.s).clamp(-8, 8); y = self.net(x.expand(self.k, *x.shape)); return by_name(dict(zip(OUT, y.split(list(OUT.values()), -1))), T)

    def own(self, S, T, a, noise=None, hand=None, o=None, sight=None):
        """like step, but the rows are sorted by who speaks: the first n/k rows belong to member 0, and so on. For planning: no word is computed that nobody hears"""
        o = tell(S, T, self.arm, hand) if o is None else o; x = ((torch.cat([o, a], 1) - self.m) / self.s).clamp(-8, 8); y = self.net(x.view(self.k, -1, x.shape[1])).flatten(0, 1); w = by_name(dict(zip(OUT, y.split(list(OUT.values()), -1))), T); S1, hand1 = self.put(S, a, w, noise, hand, sight); win = torch.sigmoid(w["win"][:, 0]); return S1, w["reward"][:, 0] + GRIP_BONUS * win, torch.sigmoid(w["end"][:, 0]), win, hand1

    def target(self, S, a):
        """what the arm is told next if the guard refuses nothing"""
        v = VSTEP * (1 + S[:, SPEED]); t = S[:, TOLD]; return torch.cat([torch.minimum(torch.maximum(t[:, :5] + a[:, :5] * v, self.lo), self.hi), (t[:, 5:] + a[:, 5:] * .4).clamp(0, .95)], 1)

    def put(self, S, a, w, noise=None, hand=None, sight=None):
        """state, action, words of one member per row -> next state. noise: (n, 24) standard normal numbers or None for the likeliest future; sight: (n, 7) numbers from 0 to 1 that decide
        what is seen and whether the fingers keep hold"""
        n = len(S); x, R, _ = self.arm(S[:, M_]) if hand is None else hand; aim = self.target(S, a); told = aim + VSTEP * w["told"]; e_m, e_p = (0., 0.) if noise is None else (noise[:, :6] * torch.exp(w["dm_s"].clamp(-6, 1)), (noise[:, 6:] * torch.exp(w["move_s"].clamp(-6, 1.5))).view(n, 6, 3))
        m = S[:, M_] + VSTEP * (w["dm"] + e_m); m = torch.cat([m[:, :5], m[:, 5:].clamp(0, 1)], 1); hand1 = self.arm(m); x1, R1, _ = hand1; E = S[:, EST].view(n, 6, 3); c = torch.cat([S[:, CLING], torch.zeros_like(S[:, CLING])], 1)[:, :, None]; rigid = x1[:, None] + torch.einsum("nij,nkj->nki", R1, torch.einsum("nji,nkj->nki", R, E - x[:, None])); E1 = E + c * (rigid - E) + torch.einsum("nij,nkj->nki", R, CM * (w["move"].view(n, 6, 3) + e_p)); seen = torch.sigmoid(w["seen"]); u = seen.new_full((n, 7), .5) if noise is None else torch.rand(n, 7, device=S.device) if sight is None else sight; hit = seen > u[:, :6]; age = torch.where(hit, 0., S[:, AGE] + 1.)
        cl = w["cling"]; best = cl.argmax(1); cling = F.one_hot(best, 3).to(S.dtype) * (torch.sigmoid(cl.amax(1, keepdim=True)) > u[:, 6:]); return torch.cat([m, told, E1.reshape(n, 18), (S[:, SD] * torch.exp(w["sd"].clamp(-3, 3))).clamp(.0012, .3), age, S[:, YAW] + w["yaw"] * .3, S[:, HALF.start:TZ.stop], cling, (torch.sigmoid(w["stuck"]) > u[:, 6:]).to(S.dtype), a, w["refused"].clamp(0, 1), S[:, SPEED]], 1), hand1

    def step(self, S, T, a, who=None, luck=True, hand=None):
        """who: which member speaks for each row (n). -> next state, reward, chance that it ends here, chance that the cube is in its bin by it, hand"""
        w = self.say(S, T, a, hand); i = torch.arange(len(S), device=S.device); who = torch.randint(0, self.k, (len(S),), device=S.device) if who is None else who; w = {k: v[who, i] for k, v in w.items()}; noise = torch.randn(len(S), 24, device=S.device) if luck else None; S1, hand1 = self.put(S, a, w, noise, hand); win = torch.sigmoid(w["win"][:, 0]); return S1, w["reward"][:, 0] + GRIP_BONUS * win, torch.sigmoid(w["end"][:, 0]), win, hand1

    def miss(self, S, T, a, S1, r, end, win, hand=None, weight=1., judged=None):
        """how badly the members predicted what really came (one number), and the parts. judged (n): 0 where nobody wrote down reward, end and success (recordings of the real arm)"""
        w = self.say(S, T, a, hand); n = len(S); x, R, _ = self.arm(S[:, M_]) if hand is None else hand; x1, R1, _ = self.arm(S1[:, M_]); E, E1 = S[:, EST].view(n, 6, 3), S1[:, EST].view(n, 6, 3); c = torch.cat([S[:, CLING], torch.zeros_like(S[:, CLING])], 1)[:, :, None]
        with torch.no_grad(): rigid = x1[:, None] + torch.einsum("nij,nkj->nki", R1, torch.einsum("nji,nkj->nki", R, E - x[:, None])); move = torch.einsum("nji,nkj->nki", R, E1 - E - c * (rigid - E)).reshape(n, 18) / CM; dm = (S1[:, M_] - S[:, M_]) / VSTEP; told = (S1[:, TOLD] - self.target(S, a)) / VSTEP; sd = torch.log(S1[:, SD] / S[:, SD]); seen = (S1[:, AGE] < .5).float(); quarter = torch.pi / 2; dy = ((S1[:, YAW] - S[:, YAW] + quarter / 2) % quarter - quarter / 2) / .3
        nll = lambda m, s, y: (.5 * ((y - m) * torch.exp(-s))**2 + s).clamp(max=60)  # noqa: E731
        L = dict(dm=nll(w["dm"], w["dm_s"].clamp(-6, 1), dm).mean(-1), move=nll(w["move"], w["move_s"].clamp(-6, 1.5), move).mean(-1), told=2 * F.smooth_l1_loss(w["told"], told.expand_as(w["told"]), reduction="none").mean(-1), sd=F.smooth_l1_loss(w["sd"], sd.expand_as(w["sd"]), reduction="none").mean(-1), seen=.3 * F.binary_cross_entropy_with_logits(w["seen"], seen.expand_as(w["seen"]), reduction="none").mean(-1), yaw=.3 * F.smooth_l1_loss(w["yaw"], dy.expand_as(w["yaw"]), reduction="none").mean(-1), cling=F.binary_cross_entropy_with_logits(w["cling"], S1[:, CLING].expand_as(w["cling"]), reduction="none").mean(-1), stuck=F.binary_cross_entropy_with_logits(w["stuck"], S1[:, STUCK].expand_as(w["stuck"]), reduction="none").mean(-1),
                 refused=F.smooth_l1_loss(w["refused"], S1[:, REFUSED].expand_as(w["refused"]), reduction="none").mean(-1), reward=F.smooth_l1_loss(w["reward"][..., 0], (r - GRIP_BONUS * win).expand(self.k, n), reduction="none"), end=F.binary_cross_entropy_with_logits(w["end"][..., 0], end.expand(self.k, n), reduction="none"), win=F.binary_cross_entropy_with_logits(w["win"][..., 0], win.expand(self.k, n), reduction="none"))
        if judged is not None: L.update({k: L[k] * judged for k in ("reward", "end", "win")})
        return sum((v * weight).mean() for v in L.values()), {k: float(v.mean()) for k, v in L.items()}
