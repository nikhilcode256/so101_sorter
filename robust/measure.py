"""How big is it? Cubes of any size, bins of any size, round or square, from a few pictures with known camera places.

The general point-cloud program (cloud.py) asks what is there at all. Here that is known: SAM has said which pixels are the red cube or the blue bin, and the
table height is measured (table_plane.py). What is left is a handful of numbers per object, so the outline of a cube or of a tapered round / square bin is fitted
to all pictures at once. One picture from above cannot tell a small near thing from a large far one; standing on the table it can, and several sides give height.

view: (cam, mask, ignore)   ignore: pixels where the object could be hidden (hand, other objects, no picture)
"""
import cv2
import numpy as np

from robust import localize as LO

SUB = 16                       # sub-pixel steps of the outline drawing
ANG = np.linspace(0, 2 * np.pi, 28, endpoint=False)
SQ = np.pi / 4 + np.pi / 2 * np.arange(4)


def bin_pts(x, square, tz):
    """x: x, y, r (half the width at the rim), base / rim width, h, yaw"""
    a, k = (SQ + x[5], np.sqrt(2)) if square else (ANG, 1.); ring = lambda r, z: np.stack([x[0] + k * r * np.cos(a), x[1] + k * r * np.sin(a), np.full(len(a), z)], -1)  # noqa: E731
    return np.concatenate([ring(x[2], tz + x[4]), ring(x[2] * x[3], tz)])


def cube_pts(x, tz): return LO.cube_pts([x[0], x[1], tz + x[3]], x[2], x[3])


class View:
    """one picture, cut to the object and made small"""

    def __init__(self, cam, mask, ignore, size=96, pad=.35):
        ys, xs = np.nonzero(mask); H, W = mask.shape; w = max(xs.max() - xs.min(), ys.max() - ys.min()) * pad + 6
        self.o = np.array([xs.min() - w, ys.min() - w]); e = np.array([xs.max() + w, ys.max() + w]); self.s = min(1., size / (e - self.o).max()); self.wh = tuple(((e - self.o) * self.s).astype(int) + 1); self.cam = cam
        M = np.float32([[self.s, 0, -self.o[0] * self.s], [0, self.s, -self.o[1] * self.s]]); k = max(1, int(round(1 / self.s)))
        soft = lambda a, v: cv2.warpAffine(cv2.blur(a.astype(np.float32), (k, k)), M, self.wh, flags=cv2.INTER_LINEAR, borderValue=v)  # noqa: E731
        edge = np.ones(mask.shape, np.float32); self.m = soft(mask, 0.) > .5; self.know = (soft(ignore & ~mask, 1.) < .5) & (soft(edge, 0.) > .9); self.weight = np.sqrt(mask.sum())

    def score(self, P):
        uv, z = LO.project(self.cam, P)
        if (z < .02).any() or np.abs(uv).max() > 9000: return 0.
        h = np.zeros(self.wh[::-1], np.uint8); cv2.fillConvexPoly(h, cv2.convexHull(((uv - self.o) * self.s * SUB).round().astype(np.int32)), 1, shift=4); h = h > 0
        return (h & self.m & self.know).sum() / max(1, ((h | self.m) & self.know).sum())


def search(V, pts, x0, sd, lo, hi, n=70, iters=11, keep=9, seed=0):
    """cross-entropy search for the numbers whose outline overlaps best in all pictures together -> (x, mean overlap)"""
    r = np.random.default_rng(seed); m, s = np.asarray(x0, float), np.asarray(sd, float); best, bs = m, -1.; w = np.array([v.weight for v in V]); w = w / w.sum()
    for _ in range(iters):
        X = np.clip(np.r_[[best], m + r.normal(size=(n, len(m))) * s], lo, hi); f = np.array([sum(a * v.score(pts(x)) for a, v in zip(w, V)) for x in X]); i = np.argsort(-f)[:keep]
        if f[i[0]] > bs: best, bs = X[i[0]], float(f[i[0]])
        m = X[i].mean(0); s = .9 * X[i].std(0) + .06 * np.asarray(sd) * .7 ** _
    return best, bs


def _start(V, z):
    """rough place and half width from the picture in which the object is seen best"""
    v = max(V, key=lambda v: v.weight * (v.know.mean() + .1)); ys, xs = np.nonzero(v.m); uv = np.array([xs.mean(), ys.mean()]) / v.s + v.o; p = LO.ray_plane(v.cam, uv, z); d = LO.project(v.cam, p)[1]; return p[:2], float(np.sqrt(v.m.sum() / np.pi) / v.s * d / v.cam["f"])


def spread(V, run, x):
    """how much the answer changes when one picture is left out: an honest uncertainty, None from fewer than three pictures"""
    if len(V) < 3: return None
    X = np.array([run([v for v in V if v is not u], x) for u in V[:6]]); n = len(X); return np.sqrt((n - 1) / n * ((X - X.mean(0)) ** 2).sum(0))


def cube(views, tz, sure=False):
    """-> dict(xy, yaw, half, iou, sure (m, of half) or None)"""
    V = [View(*v) for v in views]; p, r = _start(V, tz + .018); pts = lambda x: cube_pts(x, tz); lo, hi = [-9, -9, -9, .007], [9, 9, 9, .032]; h0 = float(np.clip(r * .85, .010, .027))  # noqa: E731
    x, f = max((search(V, pts, [*p, y, h0], [.012, .012, .3, .004], lo, hi) for y in (0., .78)), key=lambda q: q[1])
    s = spread(V, lambda U, x: search(U, pts, x, [.004, .004, .1, .0015], lo, hi, n=30, iters=5, keep=6)[0], x) if sure else None
    return dict(xy=x[:2], yaw=float((x[2] + np.pi / 4) % (np.pi / 2) - np.pi / 4), half=float(x[3]), iou=f, sure=None if s is None else float(s[3]))


def bin_(views, tz, sure=False, prefer_round=.004):
    """-> dict(xy, r, base, h, square, yaw, iou, sure (m: r, h) or None). r: half the width at the rim"""
    V = [View(*v) for v in views]; lo, hi = [-9, -9, .025, .45, .006, -9], [9, 9, .110, 1.1, .16, 9]; out = []
    for sq in (False, True):
        for h0 in (.03, .075):
            p, r = _start(V, tz + h0)
            for y0 in ((.4, 1.2) if sq else (0.,)):
                x, f = search(V, lambda x: bin_pts(x, sq, tz), [*p, np.clip(r * (.9 if sq else 1.), .03, .1), .75, h0, y0], [.02, .02, .012, .15, .025, .3 if sq else 0.], lo, hi, n=60, iters=9); out.append((f - prefer_round * sq, f, sq, x))
    _, f, sq, x = max(out, key=lambda q: q[0]); x, f = search(V, lambda x: bin_pts(x, sq, tz), x, [.004, .004, .004, .05, .006, .06 if sq else 0.], lo, hi, n=60, iters=7)
    s = spread(V, lambda U, x: search(U, lambda x: bin_pts(x, sq, tz), x, [.004, .004, .004, .06, .008, .06 if sq else 0.], lo, hi, n=36, iters=5, keep=6)[0], x) if sure else None
    return dict(xy=x[:2], r=float(x[2]), base=float(x[3]), h=float(x[4]), square=bool(sq), yaw=float(x[5] % (np.pi / 2)), iou=f, sure=None if s is None else (float(s[2]), float(s[4])))


# ---------------------------------------------------------------- everything at once: table height, all sizes and places, and the small error of every picture's place
ANGLE, SHIFT, EDGE = np.radians(.30), .0020, .8    # how far a picture's place is off (joint play, sag, picture delay), and a mask's edge (pixels)


class Seen:
    """object `o` in picture `v`: points on the outline of its mask that are really its outline (not where the hand or another thing covers it)"""

    def __init__(self, v, o, mask, ignore, n=44):
        self.v, self.o = v, o; c, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(c, key=cv2.contourArea)[:, 0].astype(float); h, w = mask.shape
        near = cv2.dilate((ignore & ~mask).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; i = c.astype(int); ok = ~near[i[:, 1], i[:, 0]] & (c[:, 0] > 2) & (c[:, 1] > 2) & (c[:, 0] < w - 3) & (c[:, 1] < h - 3)
        k = max(1, len(c) // 200) | 1; c = np.stack([np.convolve(np.r_[c[-k:, j], c[:, j], c[:k, j]], np.ones(2 * k + 1) / (2 * k + 1), "valid") for j in (0, 1)], 1)[:len(ok)]; c = c[ok]; self.p = c[np.linspace(0, len(c) - 1, min(n, len(c))).astype(int)] if len(c) else c; self.share = float(ok.mean())


def _outline_error(cam, P, p):
    """signed distance (pixels, + outside) of the points p from the outline of the solid with corners P"""
    uv, z = LO.project(cam, P)
    if (z < .02).any(): return np.full(len(p), 60.)
    h = cv2.convexHull(uv.astype(np.float32))[:, 0].astype(float); e = np.roll(h, -1, 0) - h; l = np.linalg.norm(e, axis=1); e, h = e[l > 1e-3] / l[l > 1e-3, None], h[l > 1e-3]; n = np.stack([e[:, 1], -e[:, 0]], 1)
    if ((uv.mean(0) - h) * n).sum(1).mean() > 0: n = -n
    return np.einsum("pkc,kc->pk", p[:, None] - h[None], n).max(1)


def _moved(cam, g):
    R = cv2.Rodrigues(np.asarray(g[:3], float))[0] @ cam["R"]; return dict(cam, R=R, t=-R @ (-cam["R"].T @ cam["t"] + g[3:]))


CENTRE, SLOPE = np.array([.24, 0.]), .010      # the table's height is given at this place; how much it may lean against the arm's base (rad)


def bundle(cams, seen, kinds, x0, z0=0., loose=(), prior=None, rounds=30, slope0=(0., 0.), lift=None):
    """cams: the pictures' places; seen: [Seen]; kinds: "cube" | "round" | "square" per object; x0: first guess per object (as cube_pts / bin_pts want it, heights from the table);
    lift: per object, how far its foot may be above the table (m; 0: it stands on it). The table is a plane through the feet of all things: z = height + slope . (place - CENTRE). prior: what is known of it already, (height, slope a, b) and their
    uncertainties; without one the arm's own foot stands on it: 0 +- 12 mm. loose: pictures whose place is known less well (the phone: five times). -> dict(z, sure, x [per object], sx [their uncertainty], rms)"""
    nz = 4 + len(kinds); lift = np.zeros(len(kinds)) if lift is None else np.asarray(lift, float); no = [4 if k == "cube" else 5 if k == "round" else 6 for k in kinds]; at = nz + np.r_[0, np.cumsum(no)]; nv = at[-1] + 6 * np.arange(len(cams)); N = at[-1] + 6 * len(cams); X = np.zeros(N); X[0] = z0; X[2:4] = slope0; m0, s0 = prior or ((0., 0., 0.), (.012, SLOPE, SLOPE))
    sd = np.ones(N) * 1e3; sd[:4] = [s0[0], EDGE, s0[1], s0[2]]; sd[4:nz] = np.maximum(lift, 1e-6); step = np.zeros(N); step[:4] = [2e-4, .05, 1e-3, 1e-3]; step[4:nz] = 2e-4
    for o, k in enumerate(kinds):
        X[at[o]:at[o + 1]] = np.asarray(x0[o], float)[:no[o]]; step[at[o]:at[o + 1]] = [2e-4, 2e-4, .01, 2e-4] if k == "cube" else [2e-4, 2e-4, 2e-4, .01, 2e-4, .01][:no[o]]
        if k != "cube": sd[at[o] + 3] = .35
    for v in range(len(cams)): f = 5. if v in loose else 1.; sd[nv[v]:nv[v] + 6] = [ANGLE * f] * 3 + [SHIFT * f] * 3; step[nv[v]:nv[v] + 6] = [2e-4] * 3 + [2e-4] * 3
    mean = X.copy(); mean[:] = 0; mean[0], mean[2], mean[3] = m0; pts = [(lambda x, z: cube_pts(x, z)) if k == "cube" else (lambda x, z, q=k == "square": bin_pts([*x, 0.][:6], q, z)) for k in kinds]  # noqa: E731
    for o, k in enumerate(kinds):
        if k != "cube": mean[at[o] + 3] = .8
    S = [s for s in seen if len(s.p) >= 8]
    def one(s, X): return _outline_error(_moved(cams[s.v], X[nv[s.v]:nv[s.v] + 6]), pts[s.o](X[at[s.o]:at[s.o + 1]], X[0] + X[4 + s.o] + X[2:4] @ (X[at[s.o]:at[s.o] + 2] - CENTRE)), s.p) - X[1]
    def weights(r, s): return 1 / (1 + (r / 2.5) ** 2) / (EDGE * 1.2) ** 2 / max(1., len(s.p) / 14)   # neighbouring outline points share their error: about 14 independent ones
    def cost(X): return sum(float((np.log1p((one(s, X) / 2.5) ** 2) * 2.5 ** 2 / (EDGE * 1.2) ** 2 / max(1., len(s.p) / 14)).sum()) for s in S) + float((((X - mean) / sd) ** 2).sum())
    lam, c = 1e-2, cost(X)
    for it in range(rounds):
        H, b = np.diag(1 / sd ** 2), -(X - mean) / sd ** 2
        for s in S:
            J = [0, 1, 2, 3, 4 + s.o, *range(at[s.o], at[s.o + 1]), *range(nv[s.v], nv[s.v] + 6)]; r = one(s, X); D = np.zeros((len(r), len(J)))
            for n, j in enumerate(J): Y = X.copy(); Y[j] += step[j]; D[:, n] = (one(s, Y) - r) / step[j]
            w = weights(r, s); H[np.ix_(J, J)] += D.T @ (D * w[:, None]); b[J] -= D.T @ (w * r)
        for _ in range(6):
            Y = X + np.linalg.solve(H + lam * np.diag(np.diag(H)), b); cy = cost(Y)
            if cy < c: break
            lam *= 6
        else: break
        gain = c - cy; X, c, lam = Y, cy, max(lam / 5, 1e-7)
        if gain < 1e-3 * max(c, 1.): break
    C = np.linalg.inv(H); q = np.sqrt(np.diag(C)); r = np.concatenate([one(s, X) for s in S]); k = max(1., float(np.sqrt(np.mean(np.minimum(r ** 2, 36.)))) / (EDGE * 1.2))
    A = np.zeros((len(kinds), N)); A[np.arange(len(kinds)), 4 + np.arange(len(kinds))] = 1; A[:, 0] = 1
    for o in range(len(kinds)): A[o, 2:4] = X[at[o]:at[o] + 2] - CENTRE
    return dict(cost=c, slope=X[2:4].copy(), lift=X[4:nz].copy(), feet=A @ np.where(np.arange(N) < nz, X, 0.), sfeet=np.sqrt(np.einsum("ij,jk,ik->i", A, C, A)) * k, z=float(X[0]), sure=float(q[0] * k), x=[X[at[o]:at[o + 1]].copy() for o in range(len(kinds))], sx=[q[at[o]:at[o + 1]] * k for o in range(len(kinds))], rms=float(np.sqrt(np.mean(np.minimum(r ** 2, 100.)))), off=[float(np.median(np.concatenate([np.abs(one(s, X)) for s in S if s.o == o] or [np.full(1, 99.)]))) for o in range(len(kinds))], rounds=it + 1, cams=[_moved(cams[v], X[nv[v]:nv[v] + 6]) for v in range(len(cams))])


def ground(P, z, sd, slope=.02, own=None):
    """Which of the feet stand on the table? As the ground plane was found from a person's soles in the V2D work: a plane by consensus, a lifted foot is an outlier. Here a
    lifted foot is a cube on another cube or inside a bin. Things can be raised but never sunk, so of two equally good planes the lower one is the table.
    P: places (n, 2), z: heights of the feet, sd: their uncertainties, own: a height known otherwise (z, sd) -> on the table (n,) bool"""
    n = len(z); tol = np.maximum(2.2 * sd, .004); best = np.ones(n, bool), -9.; T = [()] + [(i,) for i in range(n)] + [(i, j, k) for i in range(n) for j in range(i) for k in range(j)]
    for t in T:
        if not t:
            if own is None: continue
            h = np.full(n, own[0]); cost = 0.
        elif len(t) == 1: h = np.full(n, z[t[0]]); cost = 0.
        else:
            A = np.c_[np.ones(3), P[list(t)]]
            if abs(np.linalg.det(A)) < 6e-3: continue                          # three feet almost in line say nothing about the lean
            q = np.linalg.solve(A, z[list(t)]); cost = .5
            if np.hypot(*q[1:]) > slope: continue
            h = q[0] + P @ q[1:]
        on = np.abs(z - h) < tol; v = on.sum() - cost - 1.5 * (z < h - tol).sum() - .2 * (np.abs(z - h)[on] / tol[on]).sum() - 20. * max(0., float(h.mean()) - (own[0] if own else 0.) - .012)
        if v > best[1]: best = on, v
    return best[0]


def scene(cams, sights, plane=None, loose=(), passes=2, pool=None):
    """The whole setup in one go. sights: [(picture number, "cube" | "bin", colour, mask, ignore)]; plane: table_plane.from_points(...) if the table has a pattern;
    pool: optional executor for the first guesses -> dict(tz, slope, sure, cubes {colour: xy, yaw, half, sure}, bins {colour: xy, r, base, h, square, yaw, sure}, rms,
    cams [the corrected places], raised {thing: how far its foot is above the table})"""
    G = {}
    for v, k, c, m, ig in sights: G.setdefault((k, c), []).append((v, m, ig))
    for c in {k[1] for k in G if k[0] == "bin" and G.get(("cube", k[1]))}:  # a big cube can pass for a box in some pictures: where the cube's own outline explains the "bin", it is the cube
        _, x, good = _first(("cube", [(cams[v], m, ig) for v, m, ig in G["cube", c]], 0. if plane is None else plane["z"])); P = cube_pts(x, 0. if plane is None else plane["z"])
        if good.sum() < 2: continue
        same = [View(cams[v], m, ig).score(P) > .55 for v, m, ig in G["bin", c]]; G["cube", c] += [q for q, y in zip(G["bin", c], same) if y and q[0] not in {o[0] for o in G["cube", c]}]; G["bin", c] = [q for q, y in zip(G["bin", c], same) if not y]
    G = {k: v for k, v in G.items() if v}; keys = [k for k, v in G.items() if len(v) >= 2 or k[0] == "cube"]; best = None
    if not keys: return None
    n = len(keys); prior = None if plane is None else ((plane["z"], *plane["slope"]), (max(plane["sure"], .0012), .004, .004)); z, sl, C = 0. if plane is None else plane["z"], np.zeros(2) if plane is None else np.array(plane["slope"]), list(cams)
    seen = [Seen(v, i, m, ig) for i, k in enumerate(keys) for v, m, ig in G[k]]; free = np.array([.03 if len(G[k]) >= 2 else .004 for k in keys])
    for _ in range(passes):  # every foot has its own height at first; the second time the first guesses are made with the corrected places
        F = list((pool.map if pool else map)(_first, [(k[0], [(C[v], m, ig) for v, m, ig in G[k]], z) for k in keys])); use = [x for i in range(n) for x, g in zip([x for x in seen if x.o == i], F[i][2]) if g or F[i][2].sum() < 2]; B = bundle(cams, use, [f[0] for f in F], [f[1] for f in F], z, loose, prior, slope0=sl, lift=free); v = B["cost"] + 40. * (len(seen) - len(use))
        if best is None or v < best[2]: best = B, [f[0] for f in F], v, use
        z, C = best[0]["z"], best[0]["cams"]
        if max(B["off"]) < 1.6: break
    B, kinds, _, seen = best; fits = np.array(B["off"]) < max(2., 2.2 * np.median(B["off"])); P = np.array([x[:2] for x in B["x"]]) - CENTRE
    on = ground(P, B["feet"], B["sfeet"], own=None if plane is None else (plane["z"], plane["sure"])); on = on & fits if (on & fits).any() else on
    B = bundle(cams, seen, kinds, B["x"], float(np.median(B["feet"][on])), loose, prior, lift=np.where(on, 0., .06)); bad = [i for i in range(n) if not on[i]]
    out = dict(tz=B["z"], slope=B["slope"], raised={keys[i]: float(B["lift"][i]) for i in bad}, sure=B["sure"], rms=B["rms"], cubes={}, bins={}, cams=B["cams"])
    for (k, c), t, x, s, off, l in zip(keys, kinds, B["x"], B["sx"], B["off"], B["lift"]):  # l: the outline of a rounded bowl ends some mm above the table; its height is that of the rim above the table
        # ok: the outline really fits, and the pictures pin the size down. Otherwise the object needs another look
        ok = off < 2. and sum(x.o == keys.index((k, c)) for x in seen) >= 2 and (s[3] < .003 and .006 < abs(x[3]) < .033 if k == "cube" else s[2] < .005 and s[4] < .008 and .02 < x[2] < .12 and .004 < x[4] < .17)
        if k == "cube": out["cubes"][c] = dict(ok=bool(ok), off=off, xy=x[:2], yaw=float((x[2] + np.pi / 4) % (np.pi / 2) - np.pi / 4), half=float(abs(x[3])), sure=float(s[3]), views=sum(x.o == keys.index((k, c)) for x in seen))
        else: out["bins"][c] = dict(ok=bool(ok), off=off, xy=x[:2], r=float(x[2]), base=float(x[3]), h=float(x[4] + max(0., float(l))), square=t == "square", yaw=float(x[5] % (np.pi / 2)) if t == "square" else 0., sure=(float(s[2]), float(s[4])), views=sum(x.o == keys.index((k, c)) for x in seen))
    for c, b in out["bins"].items():  # a bin its own cube does not fit into was something else
        if c in out["cubes"] and out["cubes"][c]["ok"] and b["r"] < 1.2 * out["cubes"][c]["half"]: b["ok"] = False
    return out


def _first(a):
    """first guess for one object; a mask that merged with something else, or belongs to another thing, disagrees with the other pictures and is left out"""
    kind, V, z = a; make, pts = (cube, lambda o: cube_pts([*o["xy"], o["yaw"], o["half"]], z)) if kind == "cube" else (bin_, lambda o: bin_pts([*o["xy"], o["r"], o["base"], o["h"], o["yaw"]], o["square"], z)); W = V[:6]  # noqa: E731
    o = make(W, z); f = np.array([View(*v).score(pts(o)) for v in W])
    if len(W) >= 3 and f.min() < .8:  # which pictures agree with each other? every picture may be the odd one out
        T = [[w for j, w in enumerate(W) if j != i] for i in range(len(W))]; O = [make(t, z) for t in T]; F = [np.array([View(*v).score(pts(q)) for v in W]) for q in O]; k = int(np.argmax([np.minimum(q, .93).sum() - 3 * max(0, 2 - (q > .85).sum()) for q in F]))
        if np.minimum(F[k], .93).sum() > np.minimum(f, .93).sum(): o, f = O[k], F[k]
        keep = [w for w, q in zip(W, f) if q > .8]
        if 2 <= len(keep) < len(W): o = make(keep, z); f = np.array([View(*v).score(pts(o)) for v in W])
    good = np.array([View(*v).score(pts(o)) for v in V]) > .6 if len(V) > 2 else np.ones(len(V), bool)
    if kind == "cube": return "cube", [*o["xy"], o["yaw"], o["half"]], good
    return "square" if o["square"] else "round", [*o["xy"], o["r"], o["base"], o["h"], o["yaw"]], good
