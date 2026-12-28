"""Calibrates the camera on the hand and the phone together, from the pictures of live/recalibrate.py. Nothing moves, nothing is changed: it writes arms/<name>/runs/<run>/cameras.json as a proposal.

  python live/two_cameras.py [run]        the newest run of recalibrate.py if none is named

1. the phone, from the arm's own outline in pictures of many poses (armsight.refine)
2. every look of the hand's camera and the phone's picture are laid out as seen from above, and small patches are matched by their detail alone: no colours, no shapes, no list of things
3. one adjustment of everything at once: how the camera sits on the hand (shift, turn, how its mount gives way), where the phone stands, small play of the joints. The height of every patch is left
   free, so the height of the table comes out by itself and can be compared with the one that was touched"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import armfile  # noqa: E402
HEIGHTS = np.arange(-.008, .057, .008)            # m: planes on which the pictures are laid out for matching
CELL, WIDE = .0006, .13                           # m per pixel seen from above, half width of the area around the spot
HALF, BIG, FAR = 28, 50, 34                       # pixels: half a patch between two looks of the hand, half a patch against the phone (which sees less detail), how far it may lie beside where it is expected
LIKE, LEAD = .55, .08
HAND_PX, PHONE_PX = 2.5, 1.2                      # pixels by which a matched place is wrong
MOUNT = np.r_[[.006] * 3, np.radians([2.] * 3), np.radians(1.)]          # how far the hand's camera may sit from where it is believed: shift, turn, giving way of its mount
LOOSE = np.r_[[.004] * 3, [.006] * 3, .005]        # phone: how far its place from the arm's outline can be wrong beyond what that fit says of itself (in nine simulated runs it put things 2 to 10 mm beside their place on the table)
TOUCH = .0015                                     # m: how well the height of the table is known from touching it
PLAY = np.radians(.25)                            # play of a joint from pose to pose


def pix(c, L):
    """camera frame -> pixels. L: f, cx, cy, k1, k2"""
    x, y = c[..., 0] / c[..., 2], c[..., 1] / c[..., 2]; r = x * x + y * y; k = 1 + L[3] * r + L[4] * r * r; return np.stack([L[0] * k * x + L[1], L[0] * k * y + L[2]], -1)


def rays(u, L):
    """pixels -> directions in the camera frame"""
    a = (np.asarray(u, float) - [L[1], L[2]]) / L[0]; x = a.copy()
    for _ in range(8): r = (x**2).sum(-1, keepdims=True); x = a / (1 + L[3] * r + L[4] * r * r)
    d = np.concatenate([x, np.ones((*x.shape[:-1], 1))], -1); return d / np.linalg.norm(d, axis=-1, keepdims=True)


class Run:
    """what a run has left behind"""
    def __init__(self, D, lens=None):
        self.D = D = Path(D); K = json.loads((D / "known.json").read_text()); self.phone0, self.tz = K["phone"], K["tz"]; self.off = armfile.OFFSET.copy(); self.result = json.loads((D / "result.json").read_text())
        T = np.array([json.loads(l)[:7] for l in open(D / "ticks.jsonl")]); _, u = np.unique(T[:, 0], return_index=True); self.T = T[u]; self.L = np.array(lens if lens is not None else json.loads((armfile.DIR / "hand_camera.json").read_text())["lens"], float)
        self.files = {n: sorted((float(Path(f).name.split("_")[0]), f) for f in glob.glob(str(D / f"pictures/*_{n}.jpg"))) for n in ("wrist", "phone")}

    def at(self, t):
        """joints at a time: model angles (rad), share open"""
        r = np.array([np.interp(t, self.T[:, 0], c) for c in self.T[:, 1:].T]); return np.append(np.radians(r[:5] + self.off), r[5] / 100)

    def looks(self):
        """-> [(joints, mean picture)] of the times it held still"""
        out = []
        for a, b in self.result["looks"]:
            F = [f for t, f in self.files["wrist"] if a <= t <= b]
            if F: out.append((self.at((a + b) / 2), np.mean([cv2.imread(f).astype(np.float32) for f in F[-12:]], 0)))
        return out

    def poses(self, n=12):
        """pictures of the phone with the arm in poses that differ much -> [(joints, rgb)]"""
        F = [x for x in self.files["phone"] if self.T[0, 0] <= x[0] <= self.T[-1, 0]]; M = np.array([self.at(t) for t, _ in F]); I = [0]; N = np.array([.25, .25, .25, .35, .7, 9.])
        v = np.array([np.abs(self.at(t + .1) - self.at(t - .1))[:5].max() for t, _ in F]); quiet = v < np.radians(1.)                # while it moves, the time of a picture is not known well enough
        I = [int(np.flatnonzero(quiet)[0])] if quiet.any() else [0]
        while len(I) < min(n, int(quiet.sum())): d = np.array([min(np.abs((M[j] - M[i]) / N).max() for i in I) if quiet[j] else -1 for j in range(len(F))]); I.append(int(d.argmax()))
        return [(M[i], cv2.resize(cv2.imread(F[i][1]), (640, 480), interpolation=cv2.INTER_AREA)[..., ::-1].copy()) for i in dict.fromkeys(I)]

    def scene(self):
        """the phone's picture without the moving arm"""
        F = self.files["phone"]; F = [F[int(i)] for i in np.linspace(0, len(F) - 1, min(15, len(F)))]; return np.median(np.stack([cv2.imread(f) for _, f in F]), 0).astype(np.float32)


# ------------------------------------------------------------------------------------------------ the phone alone
def phone_from_arm(run):
    from robust import hw
    hw.attach()
    from live.armsight import FLIP, LENS, ArmSight, refine
    from live.eye import Eye
    from live.eyes import WIDE as FIELD
    from robust.calib_cam import ArmSil
    k = run.phone0; C0 = dict(R=np.asarray(k["R"], float) @ FLIP, t=np.asarray(k["t"], float), f=float(k["f"])); eye = Eye(ROOT / "live/out/eye_real.pt", wide=FIELD); S = ArmSight(ArmSil()); shots = []
    for m, rgb in run.poses(): eye.look(rgb); shots.append((eye.seg[0].copy(), m, rgb))
    shots = [s for s in shots if (s[0] == 7).sum() >= 60]; C, P = refine(S, shots, C0, (.04, .08, LENS[0])); return C0, C, P, len(shots), [float(np.mean([S.fits(rgb, g, m, c) for g, m, rgb in shots])) for c in (C0, C)]


# ------------------------------------------------------------------------------------------------ matching
class Rig:
    """all cameras for one set of numbers. x: mount 7, phone 7, play 5 per look"""
    def __init__(self, looks, phone, L):
        from live.model import Arm
        from live.view import CAM_R, CAM_T
        self.arm, self.q, self.ph, self.L = Arm(), np.array([m[:5] for m, _ in looks]), phone, L; self.R0, self.t0 = CAM_R, CAM_T; self.n = len(looks); self.size = 14 + 5 * self.n

    def hands(self, x):
        """-> R (n, 3, 3), p (n, 3) of the hand's camera at every look"""
        import torch
        q = self.q + x[14:].reshape(self.n, 5)
        with torch.no_grad(): p, R, _ = self.arm(torch.as_tensor(np.c_[q, np.full(self.n, .5)], dtype=torch.float32))
        p, R = p.double().numpy(), R.double().numpy(); down = -R[:, 2]; bend = Rot.from_rotvec(x[6] * np.cross(np.tile([0, 1., 0], (self.n, 1)), down)).as_matrix(); own = Rot.from_rotvec(x[3:6]).as_matrix(); return R @ bend @ self.R0 @ own, p + R @ (self.t0 + x[:3])

    def phone(self, x):
        from live.armsight import moved
        return moved(self.ph, x[7:14])


def laid(im, R, p, L, X, blind=None):
    """picture as seen from above at the places X (h, w, 3) -> picture, where it shows them"""
    c = (X - p) @ R; ok = c[..., 2] > .05; u = np.where(ok[..., None], pix(np.where(ok[..., None], c, 1.), L), -99.).astype(np.float32); h, w = im.shape[:2]; o = cv2.remap(im, u[..., 0], u[..., 1], cv2.INTER_LINEAR); ok &= (u[..., 0] > 6) & (u[..., 1] > 6) & (u[..., 0] < w - 7) & (u[..., 1] < h - 7)
    if blind is not None: ok &= blind[np.clip(u[..., 1], 0, h - 1).astype(int), np.clip(u[..., 0], 0, w - 1).astype(int)] == 0
    return o, ok


def detail(im, soft=1.8):
    """how strongly the picture changes at each place, in any colour and direction, evened out over the neighbourhood"""
    im = cv2.GaussianBlur(np.log(im.astype(np.float32) + 8), (0, 0), soft); g = np.sqrt(sum(cv2.Sobel(im[..., c], cv2.CV_32F, 1, 0)**2 + cv2.Sobel(im[..., c], cv2.CV_32F, 0, 1)**2 for c in range(3))); return g / (cv2.GaussianBlur(g, (0, 0), 25) + .02)


def top(S):
    """best place in a map of likenesses, to a fraction of a pixel, and its lead over any other place"""
    y, x = np.unravel_index(S.argmax(), S.shape); T = S.copy(); T[max(0, y - 9):y + 10, max(0, x - 9):x + 10] = -1; lead = float(S[y, x] - T.max())
    if not (0 < x < S.shape[1] - 1 and 0 < y < S.shape[0] - 1): return None
    f = lambda a, b, c: .5 * (a - c) / (a - 2 * b + c) if abs(a - 2 * b + c) > 1e-9 else 0.  # noqa: E731
    return x + f(*S[y, x - 1:x + 2]), y + f(*S[y - 1:y + 2, x]), float(S[y, x]), lead


def tracks(run, rig, looks, scene, x, far=FAR, step=26):
    """patches found again in the other pictures -> obs: (track, camera, pixel); camera 0.. are the looks, the last one is the phone (pixels at 640 x 480)"""
    s = run.result["spot"]; n = int(2 * WIDE / CELL); g = np.arange(n) * CELL - WIDE; gx, gy = np.meshgrid(g + s[0], g + s[1]); R, p = rig.hands(x); C = rig.phone(x); fp = scene.shape[1] / 640; LP = np.array([C["f"] * fp, scene.shape[1] / 2, scene.shape[0] / 2, 0, 0]); blind = np.zeros((480, 640), np.uint8); blind[325:, 90:550] = 1
    cams = [(im, R[i], p[i], run.L, blind) for i, (_, im) in enumerate(looks)] + [(scene, C["R"], C["t"], LP, None)]; M = {}
    for h in HEIGHTS:
        X = np.stack([gx, gy, np.full(gx.shape, run.tz + h)], -1); M[h] = [(lambda o: (detail(o[0]), o[1], detail(o[0], 2.7)))(laid(im, a, b, L, X, bl)) for im, a, b, L, bl in cams]
    out = []; k = 0; m = BIG + far; last = len(looks)
    for a in range(len(looks)):
        for i in range(m, n - m, step):
            for j in range(m, n - m, step):
                best = None
                for h in HEIGHTS:
                    A, ok, soft = M[h][a]
                    if not ok[i - HALF:i + HALF, j - HALF:j + HALF].all(): continue
                    t = A[i - HALF:i + HALF, j - HALF:j + HALF]; F = []
                    if t.std() < .12: continue
                    for b in range(len(cams)):
                        if b == a: continue
                        B, okb, Bs = M[h][b]; w = BIG if b == last else HALF; e = w + far
                        if okb[i - w:i + w, j - w:j + w].mean() < .98 or ok[i - w:i + w, j - w:j + w].mean() < .98: continue
                        q = top(cv2.matchTemplate((Bs if b == last else B)[i - e:i + e, j - e:j + e], soft[i - w:i + w, j - w:j + w] if b == last else t, cv2.TM_CCOEFF_NORMED))
                        if q and q[2] > LIKE and q[3] > LEAD: F.append((b, q[0] - far, q[1] - far, q[2]))
                    v = sum(f[3] for f in F)
                    if F and (best is None or v > best[0]): best = v, h, F
                if best is None: continue
                _, h, F = best; at = lambda dx, dy: np.array([gx[i, j] + dx * CELL, gy[i, j] + dy * CELL, run.tz + h])  # noqa: B023,E731
                for b, dx, dy in [(a, 0., 0.)] + [f[:3] for f in F]:
                    im, Rb, pb, L, _ = cams[b]; u = pix((at(dx, dy) - pb) @ Rb, L); out.append((k, b, *(u / fp if b == len(looks) else u), i, j))
                k += 1
    return np.array(out)


# ------------------------------------------------------------------------------------------------ all together
class Fit:
    def __init__(self, run, rig, O, P):
        self.run, self.rig, self.t, self.c, self.u, self.n = run, rig, *(np.unique(O[:, 0], return_inverse=True)[1], O[:, 1].astype(int), O[:, 2:4]), len(np.unique(O[:, 0])); self.far = self.c == rig.n; self.dh = rays(self.u, run.L); self.P = np.linalg.cholesky(np.linalg.inv(P)).T; self.O = O

    def beams(self, x):
        R, p = self.rig.hands(x); C = self.rig.phone(x); R, p = np.concatenate([R, C["R"][None]]), np.concatenate([p, C["t"][None]]); d = self.dh.copy(); d[self.far] = rays(self.u[self.far], [C["f"], 320, 240, 0, 0]); return p[self.c], np.einsum("nij,nj->ni", R[self.c], d), C["f"]

    def points(self, o, d, w):
        """for every track the place nearest to all its lines of sight"""
        A = (np.eye(3) - d[:, :, None] * d[:, None]) * w[:, None, None]; N = np.zeros((self.n, 3, 3)); b = np.zeros((self.n, 3)); np.add.at(N, self.t, A); np.add.at(b, self.t, np.einsum("nij,nj->ni", A, o)); N += np.eye(3) * 1e-3 * w.min(); b += 1e-3 * w.min() * np.array([*self.run.result["spot"], self.run.tz + .02]); return np.linalg.solve(N, b[..., None])[..., 0]

    def miss(self, x):
        """by how many of its own errors each line of sight passes its place (n, 3), and the places"""
        o, d, f = self.beams(x); far = np.linalg.norm(o - [*self.run.result["spot"], self.run.tz], axis=1); w = (np.where(self.far, f / PHONE_PX, self.run.L[0] / HAND_PX) / far)**2; X = self.points(o, d, w); r = X[self.t] - o; r = r - (r * d).sum(1)[:, None] * d; return r * np.sqrt(w)[:, None], X

    def solve(self, free=("hand", "phone"), rounds=3, lie=None):
        """lie: tracks (bool) that are known to lie on the touched table"""
        on = np.zeros(self.rig.size, bool); on[:7] = "hand" in free; on[7:14] = "phone" in free; on[14:] = True; scale = np.r_[MOUNT, [.004] * 3, [.006] * 3, .005, np.full(5 * self.rig.n, PLAY)]; k = np.ones(self.n)

        def res(y):
            x = np.zeros(self.rig.size); x[on] = y * scale[on]; r, X = self.miss(x); e = np.linalg.norm(r, axis=1); on_table = np.zeros(0) if lie is None else [(np.median(X[lie, 2]) - self.run.tz) / TOUCH]; r = r * (k[self.t] / np.sqrt(np.sqrt(1 + (e / 2)**2)))[:, None]; return np.r_[r.ravel() / 2, x[:7] / MOUNT, self.P @ x[7:14], x[14:] / PLAY, on_table]          # / 2: patches overlap, so they are not independent
        y = np.zeros(on.sum())
        for _ in range(rounds):
            s = least_squares(res, y, method="trf", x_scale=1., max_nfev=15); y = s.x; x = np.zeros(self.rig.size); x[on] = y * scale[on]; e = np.zeros(self.n); np.maximum.at(e, self.t, np.linalg.norm(self.miss(x)[0], axis=1)); k = (e < max(3., 3 * np.median(e))).astype(float)
        C = np.linalg.inv(s.jac.T @ s.jac + 1e-9 * np.eye(on.sum())); sd = np.zeros(self.rig.size); sd[on] = np.sqrt(np.diag(C)) * scale[on]; return x, sd, float(2 * s.cost), k > 0


def apart(fit, x, keep=None):
    """how far the phone and the hand's camera put the same patch from each other on the table (mm): the place by the hand's looks alone, seen again by the phone"""
    o, d, _ = fit.beams(x); w = np.where(fit.far, 1e-9, 1.); X = fit.points(o, d, w); n = np.bincount(fit.t[~fit.far], minlength=fit.n); i = np.flatnonzero(fit.far & (n[fit.t] > 1)); i = i if keep is None else i[keep[fit.t[i]]]; at = o[i] + d[i] * ((X[fit.t[i], 2] - o[i][:, 2]) / d[i][:, 2])[:, None]; return 1e3 * np.linalg.norm((at - X[fit.t[i]])[:, :2], axis=1)


def table(fit, x, ok):
    """height of the lowest broad layer of patches (m), and how many lie in it"""
    X = fit.miss(x)[1]; n = np.bincount(fit.t, minlength=fit.n); z = X[ok & (n > 2), 2]
    if len(z) < 8: return None, 0, None
    c = [((z > a) & (z < a + .008)).sum() for a in np.arange(z.min(), z.max(), .002)]; i = next(i for i, v in enumerate(c) if v >= .6 * max(c[:max(1, int(np.argmax(c)) + 1)]) or v >= .25 * len(z)); a = np.arange(z.min(), z.max(), .002)[i]; s = z[(z > a - .002) & (z < a + .010)]; return float(np.median(s)), len(s), ok & (n > 2) & (X[:, 2] > a - .002) & (X[:, 2] < a + .010)


def calibrate(D, lens=None, say=print, tz=None):
    run = Run(D, lens); run.tz = run.tz if tz is None else tz; looks = run.looks(); C0, C, P, n, f = phone_from_arm(run); say(f"phone from the arm's outline in {n} poses: moved {np.round(1e3 * (C['t'] - C0['t']), 1).tolist()} mm; outline on edges {100 * f[0]:.0f} % -> {100 * f[1]:.0f} %")
    say(f"the outline fit believes itself to {np.round(1e3 * np.sqrt(np.diag(P))[:3], 2).tolist()} mm, {np.round(np.degrees(np.sqrt(np.diag(P))[3:6]), 2).tolist()} deg"); P = P + np.diag(LOOSE**2); rig = Rig(looks, C, run.L); scene = run.scene(); x = np.zeros(rig.size)
    for far in (FAR, 16):                                                    # matched once more from the first answer, with less room for wrong matches
        O = tracks(run, rig, looks, scene, x, far); fit = Fit(run, rig, O, P); x, sd, cost, ok = fit.solve()
    say(f"{fit.n} patches, {int(fit.far.sum())} of them also seen by the phone, {100 * ok.mean():.0f} % agree"); zero = np.zeros(rig.size); q = (O[:, 4] > np.median(O[:, 4])).astype(int) * 2 + (O[:, 5] > np.median(O[:, 5])); side = np.zeros(fit.n, int); side[fit.t] = q; held = []; before = []
    for k in range(4):                                                       # honest check: a quarter of the area is left out and predicted
        I = side[fit.t] != k; y = Fit(run, rig, O[I], P).solve()[0]; y[14:] = 0; held += apart(fit, y, side == k).tolist(); before += apart(fit, zero, side == k).tolist()
    many = len(held) >= 8; say(f"phone against hand on parts left out: {np.median(before):.1f} mm before, {np.median(held):.1f} mm after (90 % under {np.quantile(held, .9):.1f}), {len(held)} patches" if many else f"phone against hand on parts left out: only {len(held)} patches are seen by both, too few to say")
    alone = {n: fit.solve(free)[2] for n, free in (("only the hand's camera moved", ("hand",)), ("only the phone moved", ("phone",)))}; say(f"misfit with both {cost:.0f}; " + "; ".join(f"{n} {v:.0f}" for n, v in alone.items()))
    z, m, lie = table(fit, x, ok); say(f"camera on the hand: shifted {np.round(1e3 * x[:3], 1).tolist()} mm (sure to {np.round(1e3 * sd[:3], 1).tolist()}), turned {np.round(np.degrees(x[3:6]), 2).tolist()} deg (sure to {np.round(np.degrees(sd[3:6]), 2).tolist()}), mount gives way {np.degrees(x[6]):.2f} deg"); say(f"phone: moved further by {np.round(1e3 * x[7:10], 1).tolist()} mm, {np.round(np.degrees(x[10:13]), 2).tolist()} deg"); say(f"table as the cameras see it: {'not enough patches' if z is None else f'{1e3 * z:.1f} mm ({m} patches)'}; believed so far {1e3 * run.tz:.1f} mm")
    seen = z is not None and abs(z - run.tz) < .012
    if seen: x, sd = fit.solve(lie=lie)[:2]; say(f"with the touched table: camera on the hand shifted {np.round(1e3 * x[:3], 1).tolist()} mm (sure to {np.round(1e3 * sd[:3], 1).tolist()}), turned {np.round(np.degrees(x[3:6]), 2).tolist()} deg (sure to {np.round(np.degrees(sd[3:6]), 2).tolist()}), mount gives way {np.degrees(x[6]):.2f} deg")
    why = []                                                                 # what speaks against using it. Only checks that need no truth
    if not many: why.append(f"only {len(held)} patches are seen by both cameras")
    elif np.median(held) > min(6., np.median(before)): why.append(f"the cameras still disagree by {np.median(held):.1f} mm on parts left out")
    if not seen: why.append("the cameras do not find the table where it was touched")
    if ok.mean() < .8: why.append(f"only {100 * ok.mean():.0f} % of the patches agree")
    if len(looks) < 4: why.append(f"only {len(looks)} looks")
    say("USABLE by its own checks" if not why else "DO NOT USE: " + "; ".join(why))
    from live.armsight import FLIP
    new = rig.phone(x); own = Rot.from_rotvec(x[3:6]).as_matrix(); o = dict(run=str(D), usable=not why, why=why, hand=dict(R=(rig.R0 @ own).tolist(), t=(rig.t0 + x[:3]).tolist(), bend=float(x[6]), sure=sd[:7].tolist()), phone=dict(R=(new["R"] @ FLIP).tolist(), t=new["t"].tolist(), f=new["f"], sure=sd[7:14].tolist()), table=z, apart_mm=dict(before=float(np.median(before)), after=float(np.median(held)), patches=len(held)) if many else None, misfit=dict(both=cost, **alone), patches=int(fit.n)); (Path(D) / "cameras.json").write_text(json.dumps(o, indent=1)); return o, x, rig, run


if __name__ == "__main__":
    A = [a for a in sys.argv[1:] if not a.startswith("-")]; R = armfile.RUNS; D = R / A[0] if A else max((f.parent for f in R.glob("*/result.json") if '"recalibrate"' in f.read_text()), default=None)
    if D is None: sys.exit("no run of recalibrate.py was found")
    print(D.name); calibrate(D); print(f"written as a proposal: {D / 'cameras.json'}. Nothing else was changed")
