"""Masks + camera pose -> object state in the arm's base frame.

Each object is found by matching the outline of its known shape (cube / bowl) to its mask, over position, yaw and
support height (on the table, on another cube, inside a bowl). Pixels hidden behind other detected objects or the arm
are ignored instead of counted against the fit, so a half-covered cube still lands in the right place.

camera: dict(R=3x3 world->cam (OpenCV: x right, y down, z forward), t=3, f=pixels, cx, cy)
"""
import itertools

import cv2
import numpy as np

BOWL = dict(r_rim=.055, r_base=.0315, h=.035)  # the real bowls, from their outlines in v3 (scene_real.BOWL)


def project(cam, P):
    q = np.asarray(P) @ np.asarray(cam["R"]).T + cam["t"]
    return np.stack([cam["f"] * q[..., 0] / q[..., 2] + cam["cx"], cam["f"] * q[..., 1] / q[..., 2] + cam["cy"]], -1), q[..., 2]


def ray_plane(cam, uv, z):
    R = np.asarray(cam["R"]); d = R.T @ np.array([(uv[0] - cam["cx"]) / cam["f"], (uv[1] - cam["cy"]) / cam["f"], 1.]); o = -R.T @ np.asarray(cam["t"])
    return o + d * (z - o[2]) / d[2]


def cube_pts(p, yaw, half):
    c, s = np.cos(yaw), np.sin(yaw); g = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T * half
    return g @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + p


_A = np.linspace(0, 2 * np.pi, 24, endpoint=False)


def bowl_pts(xy, tz, b=BOWL):
    ring = lambda r, z: np.stack([xy[0] + r * np.cos(_A), xy[1] + r * np.sin(_A), np.full(24, tz + z)], -1)  # noqa: E731
    return np.concatenate([ring(b["r_rim"], b["h"]), ring(b["r_base"], 0)])


def hull_mask(uv, box, s):
    m = np.zeros((box[3], box[2]), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(((uv - box[:2]) * s).round().astype(np.int32)), 1)
    return m.astype(bool)


def fit(cam, mask, ignore, pts_fn, x0, scales, iters=5, n=60, rng=None):
    """Sampled refinement of the parameters x that maximise outline IoU outside `ignore`. -> (x, iou)"""
    rng = rng or np.random.default_rng(0); ys, xs = np.nonzero(mask); pad = 14
    if len(xs) < 20: return np.asarray(x0, float), 0.                    # nothing of it is visible (behind the fingers): no fit
    x1, y1, x2, y2 = xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad; s = min(1., 70 / max(x2 - x1, y2 - y1))
    box = (np.array([x1, y1]), None, int((x2 - x1) * s) + 1, int((y2 - y1) * s) + 1); H, W = mask.shape
    M = np.float32([[s, 0, -x1 * s], [0, s, -y1 * s]]); warp = lambda a, v: cv2.warpAffine(a.astype(np.uint8), M, (box[2], box[3]), flags=cv2.INTER_NEAREST, borderValue=v) > 0  # noqa: E731
    m, ig = warp(mask, 0), warp(ignore & ~mask, 1)  # outside the image counts as unknown
    def score(x):
        uv, z = project(cam, pts_fn(x))
        if (z < .02).any(): return 0.
        h = np.zeros((box[3], box[2]), np.uint8); cv2.fillConvexPoly(h, cv2.convexHull(((uv - box[0]) * s).round().astype(np.int32)), 1); h = h > 0
        return (h & m).sum() / max(1, ((h | m) & ~ig).sum())
    best, bs = np.asarray(x0, float), score(x0); sc = np.asarray(scales, float)
    for _ in range(iters):
        for x in best + rng.normal(size=(n, len(best))) * sc:
            v = score(x)
            if v > bs: best, bs = x, v
        sc = sc * .5
    return best, bs


STACKED = .05   # a cube on top of another must fit this much better than the same cube standing on the table: behind a neighbour both look alike

ENOUGH = .3     # share of a cube that must show, or the fit counts for less: a sliver beside the arm or a bin fits many places perfectly. In a bin a third of that will do, there it has no other place
BEHIND = .5     # what a place behind a bin loses, if the whole cube is seen through that bin's opening


def shape_of(b):
    """bin size in any of our notations -> r (half the width at the rim), base (share of it at the foot), h, square, yaw"""
    b = b or {}; r = b.get("r", b.get("r_rim", BOWL["r_rim"])); return float(r), float(b["base"] if "base" in b else b.get("r_base", r * BOWL["r_base"] / BOWL["r_rim"]) / r), float(b.get("h", BOWL["h"])), bool(b.get("square", False)), float(b.get("yaw", 0.))


def resting(b, half):
    """heights (m above the table) at which a cube can come to rest in a bin (shape_of): on its floor, and where a bin that narrows downwards holds it by its corners"""
    r, base, h, _, _ = b; jam = h * (1.414 * half / r - base) / max(1 - base, .02)
    return [.006] + ([float(min(jam, h))] if jam > .012 else []) + ([.3 * h, .6 * h, h] if 1.414 * half > .8 * r * base else [])  # a tight one can also catch it askew at any height


def reachable(cam, tz, hw=(480, 640), far=.42, high=.11, pan=(.0388, 0.)):
    """pixels of the phone's picture that show the part of the table the hand can get to, and what stands on it"""
    a = np.radians(np.linspace(-100, 100, 41)); P = np.array([[pan[0] + r * np.cos(v), pan[1] + r * np.sin(v), z] for z in (tz, tz + high) for r in (.08, far) for v in a])
    uv, z = project(cam, P); uv = uv[z > .03]; m = np.zeros(hw, np.uint8)
    if len(uv) < 20: return np.ones(hw, bool)
    cv2.fillConvexPoly(m, cv2.convexHull(np.clip(uv, -4000, 4000).round().astype(np.int32)), 1); return m > 0


def localize(cam, det, tz, half, arm_mask=None, bins=None, slope=(0., 0.), centre=(.24, 0.)):
    """det = perception.perceive(...). half: {colour: half size}, bins: {colour: measured size, see measure.scene}; what is missing is measured from this one picture (cubes)
    or taken to be our bowl. The table is tz high at `centre` and leans by `slope`.
    -> dict(cubes {colour: pos, yaw, iou, support, half}, bins {colour: xy, iou, yaw})"""
    from robust import measure as M
    some = next(iter([*det["bins"].values(), *det["cubes"].values()]), None)
    if some is None: return dict(cubes={}, bins={})
    zero = np.zeros_like(some["mask"]); arm = zero if arm_mask is None else arm_mask; bins = bins or {}; half = dict(half or {}); tab = lambda xy: tz + slope[0] * (xy[0] - centre[0]) + slope[1] * (xy[1] - centre[1])  # noqa: E731
    allm = {("c", k): d["mask"] for k, d in det["cubes"].items()} | {("b", k): d["mask"] for k, d in det["bins"].items()}
    others = lambda key: arm | np.any([m for k, m in allm.items() if k != key] or [zero], axis=0)  # noqa: E731
    out = dict(cubes={}, bins={}); S = {c: shape_of(bins.get(c)) for c in det["bins"]}
    for c, d in det["bins"].items():
        r, base, h, sq, yaw = S[c]; ys, xs = np.nonzero(d["mask"]); x0 = ray_plane(cam, (xs.mean(), ys.mean()), tz + .7 * h)[:2]; ig = others(("b", c))
        if sq: x, iou = max((fit(cam, d["mask"], ig, lambda x: M.bin_pts([x[0], x[1], r, base, h, x[2]], True, tab(x)), [*x0, y], [.02, .02, .3], n=70) for y in (yaw, yaw + .78)), key=lambda q: q[1])
        else: x, iou = fit(cam, d["mask"], ig, lambda x: M.bin_pts([x[0], x[1], r, base, h, 0.], False, tab(x)), x0, [.02, .02])
        out["bins"][c] = dict(xy=x[:2], iou=float(iou), yaw=float(x[2] % (np.pi / 2)) if sq else 0.)
    for c, d in det["cubes"].items():
        if c not in half: half[c] = float(np.clip(M.cube([(cam, d["mask"], others(("c", c)))], tz)["half"], .008, .030))
    near = dict(out["bins"])  # bins a cube can be in: also one that is not seen now, because the cube covers it, where it was before
    for c, b in bins.items():
        if c not in near and b.get("xy") is not None: S[c] = shape_of(b); near[c] = dict(xy=np.asarray(b["xy"], float), yaw=S[c][4])
    C = {}; seen = list(det["cubes"]); eye = -np.asarray(cam["R"]).T @ np.asarray(cam["t"]); far = lambda p: np.linalg.norm(np.asarray(p)[:2] - eye[:2]); rims = {}  # noqa: E731
    for k, b in near.items():  # where the picture looks into a bin
        r, base, bh, sq, _ = S[k]; uv, _ = project(cam, M.bin_pts([*b["xy"], r, base, bh, b["yaw"]], sq, tab(b["xy"]))[:4 if sq else len(M.ANG)]); rims[k] = np.zeros_like(some["mask"], np.uint8); cv2.fillConvexPoly(rims[k], cv2.convexHull(uv.round().astype(np.int32)), 1)
    for c, d in det["cubes"].items():
        h = half[c]; ys, xs = np.nonzero(d["mask"]); ig = others(("c", c)); C[c] = []; rest = [o for o in seen if o != c]; room = {k: max(.72 * S[k][0], S[k][0] - h) for k in rims}; share = {k: float(((m > 0) & d["mask"]).sum() / d["mask"].sum()) for k, m in rims.items()}
        under = [("table", (), 0.)] + [("stack1", (o,), 2 * half[o]) for o in rest] + ([("stack2", tuple(rest), 2 * half[rest[0]] + 2 * half[rest[1]])] if len(rest) == 2 else [])
        for name, on, up, k in [(*u, None) for u in under] + [("bowl", (), up, k) for k in rims if share[k] > .25 for up in resting(S[k], h)]:
            z = tz + up + h; p0 = ray_plane(cam, (xs.mean(), ys.mean()), z)[:2]
            def at(x):  # inside a bin it stays between its walls
                if k is None: return x[:2]
                m = near[k]["xy"]; v = np.asarray(x[:2]) - m; return m + v * min(1., .98 * room[k] / max(np.linalg.norm(v), 1e-9))
            for y0 in (0., .8):
                x, iou = fit(cam, d["mask"], ig, lambda x: cube_pts([*at(x), tab(at(x)) + up + h], x[2], h), [*at(p0), y0], [.012, .012, .4], iters=4, n=40); xy = at(x)
                if k is None and any(np.linalg.norm(b["xy"] - xy) < room[j] for j, b in near.items()): continue  # low support inside a bin's footprint is the bin's floor
                hidden = max([share[j] for j, b in near.items() if far(xy) > far(b["xy"])] or [0.]) if k is None else 0.  # behind a bin it could not be seen through the opening
                full = cv2.contourArea(cv2.convexHull(project(cam, cube_pts([*xy, tab(xy) + up + h], x[2], h))[0].astype(np.float32))); iou *= min(1., float(d["mask"].sum()) / max(full, 1.) / (ENOUGH if k is None else ENOUGH / 3))
                C[c].append((iou - STACKED * len(on) - BEHIND * hidden, iou, name, np.array([*xy, tab(xy) + up + h]), x[2], on))
    best = {}; use = [c for c, v in C.items() if v]
    for combo in itertools.product(*[[max((q for q in C[c] if (q[2], q[5]) == n), key=lambda q: q[0]) for n in {(q[2], q[5]) for q in C[c]}] for c in use]):
        at = dict(zip(use, combo)); ok = all(all(o in at and np.linalg.norm(at[o][3][:2] - q[3][:2]) < 1.15 * half[o] and at[o][3][2] < q[3][2] and c not in at[o][5] for o in q[5]) for c, q in at.items())
        clash = any(np.linalg.norm(at[a][3] - at[b][3]) < .75 * (half[a] + half[b]) for i, a in enumerate(use) for b in use[:i])  # two cubes cannot share a place
        v = sum(q[0] for q in combo) - (0 if ok else 1) - clash
        if not best or v > best["v"]: best = dict(v=v, combo=combo)
    for c, (_, iou, name, p, yaw, _) in zip(use, best.get("combo", ())):
        out["cubes"][c] = dict(pos=p, yaw=float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4), iou=float(iou), support=name, half=half[c])
    return out
