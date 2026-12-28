"""Where are the blocks, and how big are they, from ONE ordinary picture. No depth sensor, and no block size is given.

What replaces depth:
  * the camera pose relative to the arm (from the kit's `calibrate`) and the table height,
  * the assumption that a thing is a block with upright sides that stands flat on the table or on another block.
The outline of such a block has enough corners to solve for its position, its turn and its three edge lengths.
Things that are not upright blocks (balls, bowls, tilted blocks) are measured wrongly or reported as "not a clean block".
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

SGN = np.array([[x, y, z] for z in (0, 1) for x in (-.5, .5) for y in (-.5, .5)], float)     # 4 bottom corners, then 4 top corners


class Cam:
    """Phone camera. c = camera.json of the kit: R camera->base in MuJoCo axes, t in metres, f in pixels at 640x480."""

    def __init__(self, c, wh=(640, 480)):
        self.R = np.asarray(c["R"], float); self.t = np.asarray(c["t"], float); self.w, self.h = wh; self.f = float(c["f"]) * wh[0] / 640

    def project(self, P):
        q = (np.asarray(P, float) - self.t) @ self.R; z = np.minimum(q[..., 2], -1e-3); return np.stack([self.w / 2 - self.f * q[..., 0] / z, self.h / 2 + self.f * q[..., 1] / z], -1)

    def ray(self, u, v):
        d = self.R @ np.array([(u - self.w / 2) / self.f, -(v - self.h / 2) / self.f, -1.]); return d / np.linalg.norm(d)

    def on_plane(self, u, v, z):
        d = self.ray(u, v); s = (z - self.t[2]) / d[2] if abs(d[2]) > 1e-6 else -1
        return self.t + d * s if s > 0 else None


def corners(x, z0):
    """x = (cx, cy, yaw, w, d, h) -> 8 corners, bottom four first"""
    c, s = np.cos(x[2]), np.sin(x[2]); g = SGN * [x[3], x[4], x[5]]; return np.c_[x[0] + c * g[:, 0] - s * g[:, 1], x[1] + s * g[:, 0] + c * g[:, 1], z0 + g[:, 2]]


def poly_dist(H, p):
    """signed distance (px, outside positive) of points p to the convex polygon H (n x 2, either direction)"""
    a, b = H, np.roll(H, -1, 0); e = b - a; L = np.maximum(np.einsum("ij,ij->i", e, e), 1e-9); v = p[:, None] - a[None]; s = np.clip(np.einsum("nij,ij->ni", v, e) / L, 0, 1)
    w = v - s[..., None] * e; D = np.sqrt(np.einsum("nij,nij->ni", w, w)); i = D.argmin(1); d = D[np.arange(len(p)), i]
    cr = e[None, :, 0] * v[..., 1] - e[None, :, 1] * v[..., 0]; inside = (cr >= 0).all(1) | (cr <= 0).all(1); return np.where(inside, -d, d)


def outline(mask, other, margin=3):
    """outline points (pixel centres) that show the thing's own edge: not where another thing, the arm or the picture border cuts it off"""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=len)[:, 0]; h, w = mask.shape
    near = cv2.dilate(other.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8)) > 0; ok = ~near[c[:, 1], c[:, 0]] & (c[:, 0] > 2) & (c[:, 1] > 2) & (c[:, 0] < w - 3) & (c[:, 1] < h - 3); return c[ok] + .5, len(c)          # + .5: pixel centres


def fit_block(cam, mask, other, z0, known=None):
    """-> dict(xy, yaw, size=(w, d, h), z0, err = median outline error in px, seen = share of the outline that is visible). known = size measured earlier."""
    p, n = outline(mask, other)
    if len(p) < 25: return None
    p = p[::max(1, len(p) // 160)]; ys, xs = np.nonzero(mask); g = cam.on_plane(xs.mean(), ys.max(), z0)
    if g is None: return None
    away = (g - cam.t)[:2]; away /= np.linalg.norm(away); s0 = np.ptp(xs) * np.linalg.norm(g - cam.t) / cam.f / 1.25; best = None
    full = lambda x: x if known is None else np.r_[x, known]

    def res(x):
        C = cam.project(corners(full(x), z0)); H = cv2.convexHull(C.astype(np.float32))[:, 0].astype(float)
        # outline points must lie on the hull, and hull corners must lie on the visible outline
        r = poly_dist(H, p) + .5; j = np.sqrt(((H[:, None] - p[None]) ** 2).sum(-1)).min(1); vis = np.array([0 <= int(a) < cam.w and 0 <= int(b) < cam.h and not other[int(b), int(a)] for a, b in H]); return np.r_[r, np.sqrt(len(p) / 8.) * np.r_[np.where(vis, np.minimum(j, 25), 0), np.zeros(8)][:8]]
    for a0 in np.radians((0, 22.5, 45, 67.5)):
        c = g[:2] + away * s0 * .6; x0 = np.r_[c, a0, s0, s0, s0] if known is None else np.r_[c, a0]
        lo, hi = np.r_[c - .15, -9, [.008] * 3], np.r_[c + .15, 9, [.12] * 3]; k = len(x0); x0 = np.clip(x0, lo[:k] + 1e-4, hi[:k] - 1e-4)
        try: o = least_squares(res, x0, bounds=(lo[:k], hi[:k]), loss="soft_l1", f_scale=1.5, x_scale=np.r_[.01, .01, .2, .01, .01, .01][:k], diff_step=1e-4, max_nfev=60)
        except ValueError: continue
        if best is None or o.cost < best[0]: best = (o.cost, full(o.x))
    if best is None: return None
    x = best[1]; H = cv2.convexHull(cam.project(corners(x, z0)).astype(np.float32))[:, 0].astype(float); yaw = (x[2] + np.pi / 2) % np.pi - np.pi / 2
    # how firmly does the VISIBLE part of the outline fix the position? With a corner hidden, quite different blocks fit equally well.
    n = 6 if known is None else 3; f = lambda y: poly_dist(cv2.convexHull(cam.project(corners(y, z0)).astype(np.float32))[:, 0].astype(float), p); J = np.array([(f(x + e) - f(x - e)) / 2e-4 for e in np.eye(6)[:n] * [[1e-4]]]).T
    J = np.nan_to_num(J); doubt = 1e3 * float(np.sqrt(np.linalg.eigvalsh((np.linalg.inv(J.T @ J + 1e-3 * np.eye(n)) * 8 * .5 ** 2)[:2, :2]).max()))
    return dict(doubt=doubt, xy=x[:2].copy(), yaw=float(yaw), size=tuple(float(v) for v in x[3:6]), z0=float(z0), err=float(np.median(np.abs(poly_dist(H, p)))), seen=len(outline(mask, other)[0]) / n, cost=float(best[0]))


def colour_masks(rgb, ignore=None, chroma=26, min_px=150, max_share=.06):
    """Strongly coloured blobs, when no detector is connected. Glare and wood grain can fool it, so the detector is preferred."""
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 1).astype(np.float32) / 255, cv2.COLOR_RGB2Lab); ref = np.median(lab[..., 1:].reshape(-1, 2), 0); ab = lab[..., 1:] - ref; c = np.hypot(ab[..., 0], ab[..., 1]); hue = np.degrees(np.arctan2(ab[..., 1], ab[..., 0])) % 360
    ok = c > chroma; out = []
    if ignore is not None: ok &= ~ignore
    for a, b in ((345, 60), (105, 190), (225, 320), (62, 103)):          # red, green, blue, yellow (Lab hue angle)
        m = ok & ((hue >= a) & (hue <= b) if a < b else (hue >= a) | (hue <= b)); m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            if min_px < st[i, 4] < max_share * m.size: out.append((float(st[i, 4]), fill(lab_ == i)))
    return [m for _, m in sorted(out, key=lambda o: -o[0])]


def fill(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); o = np.zeros(m.shape, np.uint8); cv2.drawContours(o, [max(cs, key=cv2.contourArea)], -1, 1, -1); return o > 0


def detector_masks(seg, rgb, ignore=None, prompts=("cube", "small colored block")):
    """SAM 3 through the kit's detector (robust/detector_server.py), without duplicates and without the robot"""
    r = seg(rgb, prompts); keep = []
    for s, m in sorted((d for p in prompts for d in r[p]), key=lambda d: -d[0]):
        if m.sum() < 120 or m.sum() > .06 * m.size or (ignore is not None and (m & ignore).sum() > .4 * m.sum()): continue
        if all((m & k).sum() / min(m.sum(), k.sum()) < .5 for k in keep): keep.append(fill(m))
    return keep


def still_fits(cam, old, b):
    """does the block, where it was measured before, explain the outline seen now?"""
    p, _ = outline(b["mask"], b["other"])
    return len(p) > 25 and np.median(np.abs(poly_dist(cv2.convexHull(cam.project(corners(np.r_[old["xy"], old["yaw"], old["size"]], old["z0"])).astype(np.float32))[:, 0].astype(float), p))) < 1.2


def look_at(cam, rgb, masks, tz, arm=None, memory=()):
    """All blocks in the picture. memory: blocks measured earlier (colour + size), used to steady a half-hidden block. -> list of block dicts"""
    arm = np.zeros(rgb.shape[:2], bool) if arm is None else arm; lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab); B = []
    for i, m in enumerate(masks):
        other = arm.copy()
        for j, k in enumerate(masks):
            if j != i: other |= k
        px = lab[m]; col = np.median(px[:, 1:], 0); mem = sorted(((np.linalg.norm(o["colour"] - col), o) for o in memory), key=lambda o: o[0]); mem = mem[0][1]["size"] if mem and mem[0][0] < 14 else None
        B.append(dict(mask=m, other=other, colour=col, mem=mem, low=int(np.nonzero(m)[0].max())))
    B.sort(key=lambda b: -b["low"]); done = []                     # nearest to the table edge of the picture first, so supports come before what stands on them
    for b in B:
        sup = None
        for s in done:                                               # does b cover the place where the top face of s must be?
            T = np.zeros(b["mask"].shape, np.uint8); c = corners(np.r_[s["xy"], s["yaw"], s["size"]], s["z0"])[4:]; cv2.fillConvexPoly(T, cv2.convexHull(cam.project(c).astype(np.float32)).astype(np.int32), 1); T = T > 0
            if T.sum() > 20 and (T & b["mask"]).sum() > .3 * T.sum() and b["low"] < s["low"] - 4 and (sup is None or s["z0"] > sup["z0"]): sup = s
        z0 = tz if sup is None else sup["z0"] + sup["size"][2]; f = fit_block(cam, b["mask"], b["other"], z0)
        if f is None: done_bad = dict(b, xy=None); continue
        if b["mem"] is not None:                                     # same block as measured before: keep the earlier size unless it clearly does not fit
            g = fit_block(cam, b["mask"], b["other"], z0, known=np.array(b["mem"]))
            if g and g["err"] < f["err"] + .8: f = g
        done.append(b | f | dict(on=sup)); 
    for i, b in enumerate(done): b["clean"] = bool(b["err"] < 2.0 and b["doubt"] < 2.5 and b["seen"] > .35 and .012 < min(b["size"]) and max(b["size"]) < .10)
    return done


def spread(cam, b, n=12, px=.7, seed=0):
    """How far the fitted middle moves if the outline is off by about px pixels (1 sigma, mm). Camera pose error is not included."""
    r = np.random.default_rng(seed); x = np.r_[b["xy"], b["yaw"], b["size"]]; J = []; f0 = cam.project(corners(x, b["z0"]))
    for i in range(6): e = np.zeros(6); e[i] = 1e-4; J.append((cam.project(corners(x + e, b["z0"])) - f0).ravel() / 1e-4)
    C = np.linalg.pinv(np.array(J) @ np.array(J).T) * px ** 2; return 1e3 * np.sqrt(np.diag(C)[:2])
