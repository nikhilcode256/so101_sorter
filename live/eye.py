"""The eye: one picture of either camera -> where the six known things are, in the arm's frame, with honest doubts. About a hundredth of a second instead of SAM's second.

    eye = Eye("live/out/eye.pt")
    for o in eye.look(rgb, cam=dict(R=R, t=t, f=f), tz=0.): o["i"], o["p"], o["place"], o["sd"] ...

rgb: 480 x 640 x 3, uint8, straightened, middle of the picture at (320, 240). cam: columns of R are the camera's axes (x right, y down, z forward) in the arm's base frame, t its place (m),
f its focal length (pixels). tz: height of the table. Without a camera (cam=None) only what can be said in pixels comes back.

Each answer: i 0..5 (cube red green blue, bin red green blue), p chance that it is visible in this picture, here chance that it is visible AND at uv (within 18 pixels or half its apparent radius; act on this one: p can be high because such a thing is nearly always somewhere), uv the pixel of its
middle (bins: of the middle of the underside), place = where the ray through uv meets the height at which such a thing stands on the table, sd the standard deviation of that place along x and
along y, cov the same as a 3 x 3 matrix (the doubt is longer along the line of sight), size half edge or inner half width at the rim, height (bins), yaw (cubes, square bins: modulo 90 degrees, else None),
and beyond the agreed format: size_sd, height_sd, yaw_sd, lift and lift_sd (how far the picture says it is above that height: in a hand, on another thing), best and best_sd (the place with that
lift), depth, vis (share of it that can be seen), square and upright (chances, bins). eye.seg is what each cell of 4 x 4 pixels shows: 0 rest, 1-3 cubes, 4-6 bins, 7 arm, 8 loose things and people; eye.chance how the chance is spread over the cells (pictures, 6, 120, 160): two peaks mean two places that look alike.

One picture does not tell how high a thing is. The pixel is as good for a raised cube as for one on the table, but place takes it to stand on the table and lift, best and their doubts miss most of the
height: held cubes in the simulator were 146 mm (place) and 75 mm (best) off for the phone, 98 and 25 mm for the hand camera, and only 30 to 65 % of best lay within two best_sd. For a cube that is held or
stands on something use at_height(o["uv"], cam, z) with the height of its middle from elsewhere (the fingers, the size of the cube beneath): 8 and 3 mm.
on_table (cubes) is the warning: False when lift + 2 lift_sd is over 4 mm. It caught 80 and 97 % of the raised cubes for the phone (drawn pictures and simulator; false alarm for 15 and 13 % of those on the
table), and 95 and 100 % for the hand camera (56 and 61 %). True is no proof.

sd is about the picture only. How well the camera's own place is known has to be added by whoever knows it: cam may carry it as sd, in metres (on this arm's real pictures 0.003 was right), and Eye(wide=..) widens the
doubt for a world that looks unlike the drawn one.
The weights are frozen; nothing here learns or adapts while the arm works.
"""
from pathlib import Path

import numpy as np
import torch

try: from live.eye_net import BIN, CELL, CUBE, GH, GW, LIFT0, PX, SIZE0, EyeNet, fold, said
except ImportError: from eye_net import BIN, CELL, CUBE, GH, GW, LIFT0, PX, SIZE0, EyeNet, fold, said

HERE = Path(__file__).resolve().parent
THINGS = ("cube_red", "cube_green", "cube_blue", "bin_red", "bin_green", "bin_blue")
C = np.array([320., 240.])
BIG = 80., 250.                                  # pixels: from this apparent width on a cube, a bin counts as near; near and far things have their own factors for the doubts
TURNS = np.arange(24) * np.pi / 48               # directions tried, modulo 90 degrees
CORNERS = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
RIM = np.concatenate([np.array([[1, a, 0], [-a, 1, 0], [-1, -a, 0], [a, -1, 0]]) for a in (-1., -.5, 0., .5)])
SHAPES = np.stack([np.stack([np.cos(a) * RIM[:, 0] - np.sin(a) * RIM[:, 1], np.sin(a) * RIM[:, 0] + np.cos(a) * RIM[:, 1], RIM[:, 2]], -1) for a in TURNS] + [np.stack([np.cos(np.arange(16) * np.pi / 8), np.sin(np.arange(16) * np.pi / 8), np.zeros(16)], -1)]).astype(np.float32)          # 24 turned squares and a circle, 16 points each
WIDER, NEARER = np.repeat([.88, .94, 1., 1.06, 1.12], 3).astype(np.float32), np.tile([-.1, 0., .1], 5).astype(np.float32)


def spot(uv, R, t, f, z):
    """where rays through pixels (.., 2) meet the height z: place (.., 3) and depth; far away instead of behind the camera when a ray does not go down"""
    d = np.concatenate([(uv - C) / f, np.ones((*uv.shape[:-1], 1))], -1) @ R.T; k = (t[2] - z) / np.maximum(-d[..., 2], .02); return t + k[..., None] * d, k


K = np.stack(np.meshgrid(np.arange(GW // 2) * 8. + 4, np.arange(GH // 2) * 8. + 4), -1).reshape(-1, 2) - C          # middles of the 8 x 8 cells


def maps(R, t, f, tz):
    """eye_net.sight for one camera, in a fifth of the time -> (8, 60, 80)"""
    R, t = np.asarray(R, float), np.asarray(t, float); d = (K / f) @ R[:, :2].T + R[:, 2]; L = np.sqrt((d * d).sum(1)); down, high = -d[:, 2], max(t[2] - tz, .02); s = f * down / high; w = f * R[2, :2] - K * R[2, 2]; w = w / np.sqrt((w * w).sum(1) + (.1 * f)**2)[:, None]; k = high / np.maximum(down, .02)
    p = np.clip((t[:2] + k[:, None] * d[:, :2] - [.2, 0.]) / .3, -3, 3) * (down > .02)[:, None]; return np.stack([down / L, np.log(np.maximum(s, 100.) / 1000.), np.clip(s / 5000., -.5, 2.), w[:, 0], w[:, 1], p[:, 0], p[:, 1], np.ones(len(d))]).reshape(8, GH // 2, GW // 2).astype(np.float32)


def aim(uv, R, f):
    """as in eye_net.aim, for one camera"""
    d = uv - C; w = f * R[2, :2] - d * R[2, 2]; A = f * R[:2, :2].T - d[..., :, None] * R[:2, 2]; return w, np.arctan2(A[..., 0, 1] + A[..., 1, 0], A[..., 0, 0] - A[..., 1, 1])


def read(M, P, R, t, f, few):
    """mean log-odds of the map M (120 x 160) at the drawn points P (.., k, 3), as far as they are in the picture; -9 when fewer than `few` are"""
    v = (P - t) @ R; z = np.maximum(v[..., 2], .01); x, y = (320 + f * v[..., 0] / z) / CELL - .5, (240 + f * v[..., 1] / z) / CELL - .5; ok = (v[..., 2] > .02) & (x > -.5) & (x < GW - .5) & (y > -.5) & (y < GH - .5); m = ok.sum(-1)
    x, y = np.clip(x, 0, GW - 1.001), np.clip(y, 0, GH - 1.001); a, b = x.astype(int), y.astype(int); x, y = x - a, y - b; w = (M[b, a] * (1 - x) + M[b, a + 1] * x) * (1 - y) + (M[b + 1, a] * (1 - x) + M[b + 1, a + 1] * x) * y; return np.where(m >= few, (np.clip(w, -8, 4) * ok).sum(-1) / np.maximum(m, 1), -9.), m


def turned(M, size, middle, R, t, f):
    """for every direction tried: how well the drawn corners of a cube at this place agree with the map M of corners -> (24,), None when too few of them are in the picture"""
    P = CORNERS * size; c, s = np.cos(TURNS)[:, None], np.sin(TURNS)[:, None]; L, m = read(M, np.stack([c * P[:, 0] - s * P[:, 1], s * P[:, 0] + c * P[:, 1], np.broadcast_to(P[:, 2], (len(TURNS), len(P)))], -1) + middle, R, t, f, 3); return None if m.min() < 3 else L


def shape(M, size, height, place, R, t, f):
    """the rim of a bin, drawn as a circle and as a square in every direction, also a little smaller, bigger, nearer and farther, against the map M of rims -> how much better the best square fits than the best circle, and the 24 directions of that square; None when too little of it is in the picture"""
    e = np.append(place[:2] - t[:2], 0.); e /= max(np.linalg.norm(e), 1e-6); c, g = ((q @ R).astype(np.float32) for q in (place + [0, 0, height] - t, e * size)); v = (SHAPES @ R.astype(np.float32) * np.float32(size)) * WIDER[:, None, None, None] + (c + g * NEARER[:, None])[:, None, None]; z = np.maximum(v[..., 2], np.float32(.01))
    x, y = (np.rint((m + f * v[..., j] / z) / CELL - .5).astype(np.int32) for j, m in ((0, 320), (1, 240))); ok = (v[..., 2] > .02) & (x >= 0) & (x < GW) & (y >= 0) & (y < GH); n = ok.sum(-1); w = np.append(np.clip(M, -8, 4).astype(np.float32), np.float32(0)).take(np.where(ok, y * GW + x, GW * GH)).sum(-1); L = np.where(n >= 6, w / np.maximum(n, 1), -9.); k = L[:, :24].max(1).argmax()          # the nearest cell is good enough here
    return None if L.min(1).max() <= -9 else (float(L[k, :24].max() - L[:, 24].max()), L[k, :24])


def group(bin_, px):
    """0 far cube, 1 near cube, 2 far bin, 3 near bin"""
    return 2 * int(bin_) + int(px > BIG[int(bin_)])


def at_height(uv, cam, z):
    """the point at height z (m, in the arm's frame: of a cube's middle, of a bin's underside) on the ray through pixel uv; None when that ray does not get there. For things that are held or stand on something, whose height is known from elsewhere"""
    d = np.asarray(cam["R"], float) @ np.array([(uv[0] - C[0]) / cam["f"], (uv[1] - C[1]) / cam["f"], 1.]); t = np.asarray(cam["t"], float); s = (z - t[2]) / d[2] if abs(d[2]) > 1e-6 else -1.; return t + s * d if s > 0 else None


def solve(row, R, t, f, tz, honest=None, extra=0., wire=None):
    """rows of numbers from the network (6, 17) -> lengths. honest: factors for the doubts, found on pictures that were not used for training, for each of the four groups; turn: (how sharp, share of directions that are plain wrong), square: (steepness, level)"""
    out = []; R, t = np.asarray(R, float), np.asarray(t, float); high = max(t[2] - tz, .02); H = dict(dict(uv=(1.,) * 4, size=(1.,) * 4, rim=(1.,) * 4, lift=(1.,) * 4, floor=0., turn=((8., .1),) * 4, square=((4., 0.),) * 4), **(honest or {}))
    for i in range(6):
        b = i >= 3; s = said(row[i], b); uv = np.array(s["uv"], float); w, beta = aim(uv, R, f); W = np.linalg.norm(w); e = w / max(W, 1e-6); n = np.array([-e[1], e[0]]); r2 = np.sqrt(2.); px = SIZE0 * float(np.exp(np.clip(s["size"], -4, 4))); g = group(b, px)
        su, sn = r2 * PX * np.exp(np.clip(s["off_b"], -7, 5)) * H["uv"][g]; ss = r2 * float(np.exp(np.clip(s["size_b"], -7, 3))) * H["size"][g]; lift, sl = LIFT0 * float(s["lift"]), r2 * LIFT0 * float(np.exp(np.clip(s["lift_b"], -7, 3))) * H["lift"][g]; o = dict(i=i, p=float(s["p"]), here=float(s["near"]), uv=uv.copy(), vis=float(1 / (1 + np.exp(-s["vis"]))))
        dz = ((uv[0] - C[0]) * R[2, 0] + (uv[1] - C[1]) * R[2, 1]) / f + R[2, 2]; a = 0. if b else px / (2 * f)
        def at(q, up=0., k=1.):                                             # the place for a pixel, a height above the usual one and a factor on the size
            d = R @ np.array([(q[0] - C[0]) / f, (q[1] - C[1]) / f, 1.]); z = (high - up) / max(a * k - d[2], .02); return t + z * d, z
        P, z = at(uv); J = [(at(uv + e * su)[0] - at(uv - e * su)[0]) / 2, (at(uv + n * sn)[0] - at(uv - n * sn)[0]) / 2, *([] if b else [(at(uv, k=1 + ss)[0] - at(uv, k=max(1 - ss, .3))[0]) / 2])]; S = sum(np.outer(j, j) for j in J) + np.eye(3) * (extra**2 + H["floor"]**2)
        B, zb = at(uv, up=np.clip(lift, -.02, high - .03)); step = (at(uv, up=np.clip(lift + sl, -.02, high - .03))[0] - at(uv, up=np.clip(lift - sl, -.02, high - .03))[0]) / 2; far = B - P; T = S + np.outer(far, far) + np.outer(step, step)          # the ray is known better than how far along it the thing is
        o.update(place=P, sd=float(np.sqrt((T[0, 0] + T[1, 1]) / 2)), cov=T, lift=lift, lift_sd=sl, on_table=None if b else bool(lift + 2 * sl < .004), best=B, best_sd=float(np.sqrt((S[0, 0] + S[1, 1] + step[0]**2 + step[1]**2) / 2)), depth=float(z), px=px)
        o["size"], o["height"], o["height_sd"] = a * z, None, None; o["size_sd"] = o["size"] * ss
        if b:
            D, sd = max(float(s["rim"]) * PX, 0.), r2 * PX * float(np.exp(np.clip(s["rim_b"], -7, 5))) * H["rim"][g]; low = max(W - D * R[2, 2], .15 * W + 1e-6); h = D * z / low; zr = max(z + h * R[2, 2], .02); o["height"], o["height_sd"] = float(h), float(z * W / low**2 * sd)
            o["size"] = px * zr / (2 * f); o["size_sd"] = float(np.hypot(o["size"] * ss, px / (2 * f) * R[2, 2] * o["height_sd"])); o["square"], o["upright"] = (float(1 / (1 + np.exp(-s[k]))) for k in ("square", "upright"))
        c, q = np.array(s["turn"], float); L = c * np.cos(4 * (beta - TURNS)) + q * np.sin(4 * (beta - TURNS)); o["yaw"] = o["yaw_sd"] = None
        if b and wire is not None and o["p"] > .1:                          # round or square: from how circle and square fit the rim; the network's own word for it is worth little
            m = shape(wire[1], o["size"], o["height"], P, R, t, f)
            if m is not None: o["square"] = float(1 / (1 + np.exp(-H["square"][g][0] * m[0] - H["square"][g][1]))); L = L + H["turn"][g][0] * m[1]
        if o["p"] > .1 and (not b or o["square"] > .5):
            m = turned(wire[0], o["size"], P if lift < 2 * sl + .004 else B, R, t, f) if wire is not None and not b else None
            if m is not None: L = L + H["turn"][g][0] * m
            L = np.exp(L - L.max()); m = (L * np.exp(4j * TURNS)).sum() / L.sum(); r = min(abs(m) * (1 - H["turn"][g][1]), .9999); v = float(np.sqrt(-2 * np.log(max(r, 1e-6))) / 4)
            if v < .27: o["yaw"], o["yaw_sd"] = float((np.angle(m) / 4 + np.pi / 4) % (np.pi / 2) - np.pi / 4), v
        o["sees_down"] = bool(dz < -.02); out.append(o)
    return out


def at_place(r, c):
    """rows (6,17) of one picture and the spread of the chances over the cells (6,120,160): column 1 becomes the chance that the thing is visible and at the place named: within 18 pixels of it, or half its apparent radius when it looks bigger"""
    for i in range(6): w = max(18., SIZE0 * float(np.exp(np.clip(r[i, 6], -4, 4))) / 4) / CELL; x, y = r[i, 2] / CELL - .5, r[i, 3] / CELL - .5; r[i, 1] = c[i, int(np.clip(np.ceil(y - w), 0, GH - 1)):int(np.clip(y + w, 0, GH - 1)) + 1, int(np.clip(np.ceil(x - w), 0, GW - 1)):int(np.clip(x + w, 0, GW - 1)) + 1].sum()


class All(torch.nn.Module):
    """picture and maps in, all numbers in one piece out: one way to the chip and one way back"""
    def __init__(self, net): super().__init__(); self.net = net

    def forward(self, x, g):
        n = len(x); o = self.net(x, g); a, q = self.net.answer(o, True); return torch.cat([a.float().reshape(n, -1), o["seg"].argmax(1).float().reshape(n, -1), o["wire"].float().reshape(n, -1), q.reshape(n, -1)], 1)


class Eye:
    def __init__(self, weights=HERE / "out/eye.pt", device=None, half=None, trace=True, wide=(1., 1., 1., 1.)):
        """device: mps when there is one, else cpu; half: numbers of 16 bits (default: on the graphics chip); trace: run the recorded list of operations, a little faster and to the last digit the same;
        wide: more doubt about the place than the drawn pictures ask for, as factors for far cubes, near cubes, far bins, near bins. On real pictures and in another simulator the far bins needed about 1.9"""
        self.dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")); k = torch.load(weights, map_location="cpu", weights_only=True); self.net = EyeNet(**k["kw"]); self.net.load_state_dict(k["net"]); self.honest, self.info = dict(k.get("honest") or {}), k.get("info"); self.honest["uv"] = tuple(a * b for a, b in zip(self.honest.get("uv", (1.,) * 4), wide))
        self.type = torch.float16 if (self.dev.type != "cpu" if half is None else half) else torch.float32; self.net = fold(self.net.float()).to(self.dev, self.type).requires_grad_(False); self.seg = None; self.all, self.trace, self.run = All(self.net).eval(), trace, {}
        for n in (1, 2, 1, 2): self.rows(np.zeros((n, 480, 640, 3), np.uint8), None)                     # the first looks are slow

    @torch.inference_mode()
    def rows(self, rgb, cams, tz=0.):
        """pictures (n,480,640,3) -> numbers (n,6,17), what the cells show, where corners and rims are, and how the chance of each thing is spread over the cells"""
        n = len(rgb); x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.dev).permute(0, 3, 1, 2).to(self.type) / 255; g = torch.from_numpy(np.zeros((n, 8, GH // 2, GW // 2), np.float32) if cams is None else np.stack([maps(c["R"], c["t"], float(c["f"]), tz) for c in cams])).to(self.dev, self.type)
        if n not in self.run: self.run[n] = torch.jit.freeze(torch.jit.trace(self.all, (x, g), check_trace=False)) if self.trace else self.all
        v = self.run[n](x, g).cpu().numpy(); m = GH * GW; k = v.shape[1] - 9 * m; a, q = v[:, :k].reshape(n, 6, -1).copy(), v[:, k + 3 * m:].reshape(n, 6, GH, GW)
        for r, c in zip(a, q): at_place(r, c)
        return a, v[:, k:k + m].reshape(n, GH, GW).astype(np.uint8), v[:, k + m:k + 3 * m].reshape(n, 2, GH, GW), q

    def look(self, rgb, cam=None, tz=0.): return self.looks([rgb], None if cam is None else [cam], tz)[0]

    def looks(self, rgb, cams, tz=0.):
        """several pictures at once (both cameras: hardly slower than one)"""
        a, self.seg, wire, self.chance = self.rows(np.stack(rgb), cams, tz)
        if cams is None: return [[dict(i=i, p=float(r[i, 0]), here=float(r[i, 1]), uv=r[i, 2:4].astype(float)) for i in range(6)] for r in a]
        return [solve(r, c["R"], c["t"], float(c["f"]), tz, self.honest, float(c.get("sd", 0.)), w) for r, c, w in zip(a, cams, wire)]
