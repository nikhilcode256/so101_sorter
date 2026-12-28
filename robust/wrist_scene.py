"""Calibrate the wrist camera without a marker: the arm's own movement is the ruler.

The arm stops at 30 poses above a table that keeps still and has some detail on it (a newspaper, objects). Every picture is
redrawn as seen from straight above, using the current idea of the camera, so the same spot looks alike in all of them and
can be matched. One fit then finds the lens and where the camera sits on the gripper so that all views of a spot agree.
No object size, colour or shape is used. Then:
  check()   measures spots from 3 views the fit never saw, against the other views: the error to expect on real objects.
  phone()   compares where the wrist camera and the calibrated phone see the same objects.

Same frames, units and parameter order as wrist_cam.py; the board's six numbers are simply left at zero.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from robust.wrist_cam import ray, split, to_px, tool

# Model angles (deg). Lowest point of the arm 8.7 cm above the table, hand 2 cm from the rest of the arm, on every move in this order.
POSES = [[15, -31, 28, 60, -100, 5], [-11, -56, 42, 63, -76, 5], [11, -62, 44, 75, -80, 5], [12, -69, 31, 82, -106, 5], [24, -37, 14, 76, -136, 5], [12, -27, -3, 89, -125, 5],
         [-8, -12, -14, 92, -103, 5], [11, -5, -10, 89, -81, 5], [-4, -1, -4, 91, -60, 5], [2, -22, 5, 64, -73, 5], [13, -20, 22, 61, -55, 5], [-12, -35, 20, 60, -43, 5],
         [-11, 21, -37, 84, -57, 5], [1, 25, -45, 87, -66, 5], [10, 26, -37, 81, -99, 5], [-8, 25, -42, 96, -102, 5], [14, 16, -27, 95, -123, 5], [16, 9, -35, 96, -135, 5],
         [-5, -5, -5, 87, -129, 5], [13, -47, 23, 95, -141, 5], [18, -52, 21, 97, -170, 5], [-1, -6, 0, 94, -209, 5], [2, 14, -25, 91, -176, 5], [20, 9, -23, 90, -173, 5],
         [-8, -10, -2, 95, -249, 5], [15, -100, 71, 57, -131, 5], [17, -100, 84, 47, -84, 5], [10, -101, 52, 81, -65, 5], [-5, -101, 81, 47, -43, 5], [-3, -53, 59, 33, -103, 5]]
# Where to start looking: read off this arm's camera mount. A few cm and about 10 degrees off is fine.
START_T, START_R = (.075, .002, -.062), ((0., -.82, -.57), (1., 0., 0.), (0., -.57, .82))
FINGERS = (100, 335, 520, 480)  # part of the picture hidden by the gripper: x0, y0, x1, y1
MM = .0004  # one pixel of a from-above picture, m
PRIOR = np.array([15, 15, .3, .3])


def start(f=700.): return np.r_[f, 320, 240, 0, 0, Rot.from_matrix(np.array(START_R)).as_rotvec(), START_T, np.zeros(6), np.zeros(3)]


def eyes(p, Q, kin):
    """-> camera centres [n,3] and camera-to-base rotations [n,3,3] for joint angles Q."""
    _, RX, tX, _, _, dq = split(p); T = [tool(kin, q, dq) for q in Q]; return np.array([x + R @ tX for x, R in T]), np.array([R @ RX for _, R in T])


# ------------------------------------------------------------------ matching
def from_above(gray, o, R, lens, tz):
    """Redraw the picture as the table seen from straight above. -> image, valid mask, base x,y of its corner"""
    b = np.array([(x, y) for x in np.linspace(0, 639, 9) for y in np.linspace(0, 479, 7)]); d = ray(b, lens) @ R.T; s = (tz - o[2]) / np.minimum(d[:, 2], -1e-3); h = (o + s[:, None] * d)[(d[:, 2] < -.2) & (s * np.linalg.norm(d, axis=1) < .45), :2]
    if len(h) < 6: return None
    lo, hi = np.maximum(h.min(0), [.05, -.32]), np.minimum(h.max(0), [.55, .32]); n = np.ceil((hi - lo) / MM).astype(int)
    if (n < 100).any(): return None
    gx, gy = np.meshgrid(lo[0] + MM * np.arange(n[0]), lo[1] + MM * np.arange(n[1])); c = (np.stack([gx, gy, np.full_like(gx, tz)], -1).reshape(-1, 3) - o) @ R; u = to_px(c, lens).astype(np.float32).reshape(n[1], n[0], 2)
    im = cv2.remap(gray, u[..., 0], u[..., 1], cv2.INTER_LINEAR); x0, y0, x1, y1 = FINGERS; x, y = u[..., 0], u[..., 1]
    ok = (c[:, 2].reshape(x.shape) > .03) & (x > 6) & (x < 633) & (y > 6) & (y < 473) & ~((x > x0) & (x < x1) & (y > y0) & (y < y1)); return im, cv2.erode(ok.astype(np.uint8) * 255, np.ones((9, 9))), lo


def spots(I, Q, p, kin, tz):
    """Per picture: spots on the table plane (base x,y), their pixels in the original picture, descriptors."""
    O, R = eyes(p, Q, kin); sift = cv2.SIFT_create(900, contrastThreshold=.012); cl = cv2.createCLAHE(3, (8, 8)); out = []
    for im, o, r in zip(I, O, R):
        v = from_above(cl.apply(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (0, 0), .8)), o, r, p[:5], tz); k = []
        if v is not None: k, d = sift.detectAndCompute(v[0], v[1])
        if len(k) < 10: out.append(None); continue
        xy = v[2] + MM * np.array([a.pt for a in k]); d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-6)).astype(np.float32); out.append(dict(xy=xy, ang=np.array([a.angle for a in k]), px=to_px((np.c_[xy, np.full(len(xy), tz)] - o) @ r, p[:5]), d=d))
    return out, O, R


def pairs(S, O, R, near=9):
    F = np.array([np.r_[o / .08, r[:, 2] / .4] for o, r in zip(O, R)]); P = set()
    for i in range(len(S)):
        for j in np.argsort(np.linalg.norm(F - F[i], axis=1))[1:near + 1]:
            if S[i] and S[j]: P.add((min(i, int(j)), max(i, int(j))))
    return sorted(P)


def match(a, b, gate):
    """Mutual best match among spots that lie within `gate` metres of each other and are turned alike."""
    f = np.float32; A, B = a["xy"].astype(f), b["xy"].astype(f); near = (np.abs(A[:, None, 0] - B[None, :, 0]) < gate) & (np.abs(A[:, None, 1] - B[None, :, 1]) < gate); t = np.abs((a["ang"].astype(f)[:, None] - b["ang"].astype(f)[None] + 180) % 360 - 180)
    s = np.where(near & (t < 35), a["d"] @ b["d"].T, f(-1)); i = np.arange(len(A)); j = s.argmax(1); best = s[i, j].copy(); back = s.argmax(0)[j] == i; s[i, j] = -1; second = s.max(1)
    k = np.flatnonzero(back & (best > .75) & (np.sqrt(np.maximum(2 - 2 * best, 0)) < .82 * np.sqrt(np.maximum(2 - 2 * second, 1e-6)))); return k, j[k]


def rough(I, Q, p, kin, tz):
    """First fit: treat matched spots as lying on the table. Only has to get close."""
    S, O, R = spots(I, Q, p, kin, tz); L = []
    for i, j in pairs(S, O, R):
        a, b = match(S[i], S[j], .05)
        if len(a) < 12: continue
        _, ok = cv2.findHomography(1e3 * S[i]["xy"][a], 1e3 * S[j]["xy"][b], cv2.USAC_MAGSAC, 2.5)
        if ok is None or ok.sum() < 10: continue
        k = np.flatnonzero(ok.ravel())[:40]; L.append((i, j, S[i]["px"][a[k]], S[j]["px"][b[k]]))
    if len(L) < 15: raise RuntimeError(f"too little detail to match: only {len(L)} pairs of pictures fit together. Put a newspaper on the table and turn the lights on")
    vi, vj = np.concatenate([np.full(len(a), i) for i, _, a, _ in L]), np.concatenate([np.full(len(a), j) for _, j, a, _ in L]); A, B = np.vstack([l[2] for l in L]), np.vstack([l[3] for l in L]); base = p.copy()

    def res(x):
        q = base.copy(); q[:11] = x[:11]; o, r = eyes(q, Q, kin); d = np.einsum("nij,nj->ni", r[vi], ray(A, q[:5])); W = o[vi] + ((x[11] - o[vi][:, 2]) / np.minimum(d[:, 2], -.05))[:, None] * d
        return np.r_[(to_px(np.einsum("nji,nj->ni", r[vj], W - o[vj]), q[:5]) - B).ravel(), (x[1:5] - [320, 240, 0, 0]) / PRIOR * 5, (x[11] - tz) / .003]
    r = least_squares(res, np.r_[p[:11], tz], x_scale=np.r_[100, 10, 10, .1, .1, [.1] * 3, [.01] * 3, .005], loss="cauchy", f_scale=4., max_nfev=60); q = p.copy(); q[:11] = r.x[:11]
    return q, float(r.x[11]), len(L)


def tracks(I, Q, p, kin, tz, tol, most=700):
    """Chains of matches through many pictures -> track number, view number, pixel."""
    S, O, R = spots(I, Q, p, kin, tz); n = np.cumsum([0] + [len(s["xy"]) if s else 0 for s in S]); up = np.arange(n[-1])

    def root(k):
        while up[k] != k: up[k] = up[up[k]]; k = up[k]
        return k
    for i, j in pairs(S, O, R):
        a, b = match(S[i], S[j], .04)
        if len(a) < 6: continue
        da, db = ray(S[i]["px"][a], p[:5]) @ R[i].T, ray(S[j]["px"][b], p[:5]) @ R[j].T; base = O[j] - O[i]; nrm = np.cross(da, base); far = np.abs((db * nrm).sum(1)) / np.maximum(np.linalg.norm(nrm, axis=1) * np.linalg.norm(db, axis=1), 1e-9) * p[0]  # px off the epipolar line
        for x, y in zip(a[far < tol], b[far < tol]): up[root(n[i] + x)] = root(n[j] + y)
    T, X, g = [], [], {}
    for i, s in enumerate(S):
        for k in range(len(s["xy"]) if s else 0): g.setdefault(root(n[i] + k), []).append((i, s["px"][k]))
    for l in g.values():
        v = [i for i, _ in l]
        if len(v) >= 3 and len(set(v)) == len(v): T.append(v); X.append([x for _, x in l])
    keep = sorted(range(len(T)), key=lambda k: -len(T[k]))[:most]  # the longest chains say the most
    return np.array([n for n, k in enumerate(keep) for _ in T[k]], int), np.array([v for k in keep for v in T[k]], int), np.array([x for k in keep for x in X[k]], float).reshape(-1, 2)


# ------------------------------------------------------------------ fit
def points(p, O, R, T, V, X, n):
    """Best 3-D point per track. -> points [n,3], widest angle between its views (deg)"""
    d = np.einsum("nij,nj->ni", R[V], ray(X, p[:5])); d /= np.linalg.norm(d, axis=1, keepdims=True); M = np.eye(3) - d[:, :, None] * d[:, None]; o = O[V]; w = np.ones(len(T))
    for _ in range(2):
        A, b = np.zeros((n, 3, 3)), np.zeros((n, 3)); np.add.at(A, T, w[:, None, None] * M); np.add.at(b, T, w[:, None] * np.einsum("nij,nj->ni", M, o)); P = np.linalg.solve(A + 1e-9 * np.eye(3), b[..., None])[..., 0]; w = 1 / np.maximum(np.linalg.norm(P[T] - o, axis=1), .02)**2
    m = np.zeros((n, 3)); c = np.bincount(T, minlength=n); np.add.at(m, T, d); m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9); a = np.zeros(n); np.maximum.at(a, T, np.degrees(np.arccos(np.clip((d * m[T]).sum(1), -1, 1)))); a[c < 2] = 0
    return P, 2 * a


def error(p, Q, kin, T, V, X, n):
    O, R = eyes(p, Q, kin); P, _ = points(p, O, R, T, V, X, n); return to_px(np.einsum("nji,nj->ni", R[V], P[T] - O[V]), p[:5]) - X


def bundle(p, Q, kin, T, V, X, free, nfev=40):
    ix = list(range(11)) + [17, 18, 19] * free; n = T.max() + 1; s = np.r_[100, 10, 10, .1, .1, [.1] * 3, [.01] * 3, [1.] * 3][:len(ix)]; base = p.copy()
    if not free: base[17:] = 0

    def res(x): q = base.copy(); q[ix] = x; return np.r_[error(q, Q, kin, T, V, X, n).ravel(), (q[1:5] - [320, 240, 0, 0]) / PRIOR * 3, q[17:] / .7 * 3]
    base[ix] = least_squares(res, base[ix], x_scale=s, loss="soft_l1", f_scale=2., max_nfev=nfev, ftol=1e-5, xtol=1e-6).x; return base


def renumber(T, *a): u, T = np.unique(T, return_inverse=True); return (T, *a)


def prune(p, Q, kin, T, V, X):
    e = np.linalg.norm(error(p, Q, kin, T, V, X, T.max() + 1), axis=1); k = e < max(3., 3.5 * np.median(e)); T, V, X = T[k], V[k], X[k]; k = np.bincount(T)[T] >= 3; return renumber(T[k], V[k], X[k])


def check(p, Q, kin, T, V, X, free, rounds=12, seed=0):
    """Fit without 3 views, measure with only those 3, compare with what the other views say. -> errors in mm"""
    rng = np.random.default_rng(seed); n = T.max() + 1; E, H, S = [], [], []; used = np.unique(V); sub = rng.permutation(n)[:450]; keep = np.isin(T, sub); T, V, X = renumber(T[keep], V[keep], X[keep]); n = T.max() + 1; Z = np.zeros((n, len(Q)), bool); Z[T, V] = True
    for _ in range(rounds):
        for _ in range(60):  # three views that share enough
            a = rng.choice(used, 3, replace=False)
            if (Z[:, a].sum(1) >= 2).sum() >= 12: break
        o = np.isin(V, a); q = bundle(p, Q, kin, *renumber(T[~o], V[~o], X[~o]), free, 8); O, R = eyes(q, Q, kin); A, aa = points(q, O, R, T[~o], V[~o], X[~o], n); B, ab = points(q, O, R, T[o], V[o], X[o], n); k = np.flatnonzero((aa > 15) & (ab > 15)); e = B[k] - A[k]
        E += list(np.linalg.norm(e, axis=1)); H += list(np.abs(e[:, 2])); D = np.linalg.norm(A[k][:, None] - A[k][None], axis=2); D2 = np.linalg.norm(B[k][:, None] - B[k][None], axis=2); S += list(np.abs(D - D2)[(D > .02) & (D < .06)])
    if len(E) < 40: return None
    return {m: [round(1e3 * float(v), 1) for v in np.percentile(e, [50, 90])] for m, e in (("position", E), ("height", H), ("size", S or [np.nan]))} | dict(n=len(E))


def table(P, tz):
    """Plane through the lowest layer of points near the expected table height."""
    k = np.abs(P[:, 2] - tz) < .02
    if k.sum() < 20: return None
    h = np.sort(P[k, 2]); w = max(10, len(h) // 4); j = int(np.argmin(h[w - 1:] - h[:len(h) - w + 1])); m = np.median(h[j:j + w]); c = np.array([0, 0, m])
    for t in (.006, .004, .003, .003): k = np.abs(P[:, 2] - P[:, :2] @ c[:2] - c[2]) < t; c = np.linalg.lstsq(np.c_[P[k, :2], np.ones(k.sum())], P[k, 2], rcond=None)[0]
    return dict(z=float(c @ [.27, 0, 1]), tilt_deg=float(np.degrees(np.arctan(np.hypot(*c[:2])))), plane=c.tolist(), points=int(k.sum()))


def calibrate(I, Q, kin, tz=-.008, say=print):
    """I: RGB pictures from the wrist camera, Q: model joint angles (deg) at each of them."""
    Q = np.asarray(Q, float); best = None
    for f in (700., 900., 550.):
        try: p, z, n = rough(I, Q, start(f), kin, tz)
        except RuntimeError as e: err = e; continue
        if best is None or n > best[2]: best = (p, z, n)
        if n >= 60: break
    if best is None: raise err
    p, z, n = best; say(f"  {n} pairs of pictures fit together")
    for tol in (12., 4.):
        T, V, X = tracks(I, Q, p, kin, z, tol)
        if len(np.unique(T)) < 60: raise RuntimeError(f"only {len(np.unique(T))} spots were recognised in 3 or more pictures. Put a newspaper on the table and turn the lights on")
        p = bundle(p, Q, kin, T, V, X, False, 25); T, V, X = prune(p, Q, kin, T, V, X); p = bundle(p, Q, kin, T, V, X, False, 25)
    say(f"  {T.max() + 1} spots followed through {len(np.unique(V))} pictures")
    if len(np.unique(V)) < 12: raise RuntimeError(f"only {len(np.unique(V))} pictures could be used, 12 are needed")
    a, ca = p, check(p, Q, kin, T, V, X, False); b = bundle(p, Q, kin, T, V, X, True); cb = check(b, Q, kin, T, V, X, True)
    if ca is None or cb is None: raise RuntimeError("the pictures overlap too little to check the result")
    free = cb["position"][0] < .85 * ca["position"][0] and np.abs(b[17:]).max() < 3; p, c = (b, cb) if free else (a, ca); O, R = eyes(p, Q, kin); P, ang = points(p, O, R, T, V, X, T.max() + 1); t = table(P[ang > 12], z); lens, RX, tX, _, _, dq = split(p); e = np.linalg.norm(error(p, Q, kin, T, V, X, T.max() + 1), axis=1)
    return dict(method="scene", lens=lens.tolist(), R=RX.tolist(), t=tX.tolist(), joint_fix_deg=dq.tolist(), used=len(np.unique(V)), dropped=len(I) - len(np.unique(V)), spots=int(T.max() + 1), px=[round(float(v), 2) for v in np.percentile(e, [50, 90])], error_mm=c, other_mm=ca if free else cb,
                table_z=t["z"] if t else None, table_tilt_deg=t["tilt_deg"] if t else None, table_plane=t["plane"] if t else None), p


# ------------------------------------------------------------------ the phone
def things(seg, rgb, names):
    """Middle (pixel) of every whole object the detector finds under these names."""
    from robust.perception import dedupe
    r = seg(rgb, tuple(names)); out = []
    for _, m in dedupe([d for n in names for d in r[n]]):
        y, x = np.nonzero(m)
        if x.min() > 3 and y.min() > 3 and x.max() < 636 and y.max() < 476 and m.mean() < .4: out.append((x.mean(), y.mean()))
    return np.array(out).reshape(-1, 2)


def phone(seg, front, cam, I, Q, p, kin, tz, names, n=9):
    """Locate objects from wrist pictures alone, then see how far the phone's view of them is off. Objects are paired by place, not by look."""
    F = things(seg, front, names); O, R = eyes(p, Q, kin); L = []
    for i in np.linspace(0, len(I) - 1, n).round().astype(int):
        for u in things(seg, I[i], names):
            d = ray(u[None], p[:5])[0] @ R[i].T
            if d[2] < -.1 and not (FINGERS[0] < u[0] < FINGERS[2] and u[1] > FINGERS[1]): L.append((O[i], d / np.linalg.norm(d)))
    solve = lambda l: np.linalg.solve(sum(np.eye(3) - np.outer(d, d) for _, d in l), sum((np.eye(3) - np.outer(d, d)) @ o for o, d in l))  # noqa: E731
    off = lambda x, o, d: np.linalg.norm((x - o) - ((x - o) @ d) * d)  # noqa: E731
    out = []
    while L:  # take the spot most lines of sight pass through
        c = [(o + d * (tz + .02 - o[2]) / d[2]) for o, d in L]; k = max(range(len(L)), key=lambda k: sum(np.linalg.norm(c[k] - x) < .03 for x in c)); g = [i for i, x in enumerate(c) if np.linalg.norm(c[k] - x) < .04]; l = [L[i] for i in g]; L = [x for i, x in enumerate(L) if i not in g]
        if len(l) < 3: continue
        x = solve(l); l = [a for a in l if off(x, *a) < .015]
        if len(l) >= 3 and min(a[1] @ b[1] for a in l for b in l) < np.cos(np.radians(12)): out.append(solve(l))
    from robust.localize import project
    res = []
    for x in out:
        u, z = project(cam, x[None])
        if len(F) and np.linalg.norm(F - u[0], axis=1).min() < 60: k = int(np.argmin(np.linalg.norm(F - u[0], axis=1))); res.append(dict(at=x.round(3).tolist(), off_mm=round(1e3 * float(np.linalg.norm(F[k] - u[0]) * z[0] / cam["f"]), 1), shift_px=(F[k] - u[0]).round(1).tolist()))
    return dict(objects=res, seen_by_phone=len(F), seen_by_wrist=len(out), median_mm=round(float(np.median([r["off_mm"] for r in res])), 1) if res else None)
