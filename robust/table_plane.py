"""How high is the table? From wrist pictures taken at the calibration poses. No fixed number, no marker, no touching.

from_points()   patterned table: points matched between pictures, triangulated, plane by RANSAC -> height and tilt
from_objects()  the things that stand on it have sharp outlines on any table, plain or patterned: seen from several sides their places only agree at the right height
table_height()  the same with the table's own pattern, where it has one

Cut down from the general point-cloud program (cloud.py) to the one question we have. Every picture is laid on a trial height. If the height is wrong, the
same spot of the table lands in different places in pictures from different directions, and by how much says how wrong it was. Two things may fail and are
noticed: too little structure on the table, and pictures that all look from the same side. Then the answer is None, and the caller must feel the table instead.
"""
import cv2
import numpy as np

CELL, TILE, REACH = .0015, 44, 12        # metres per cell of the laid-out pictures; tile and search range in cells (66 mm, +-18 mm)
X, Y = (.08, .46), (-.32, .32)
PLAY = .0022                             # metres: a picture's place on the table is this uncertain (joint play, picture delay)


def lay(rgb, cam, free, z):
    """picture -> its view of the plane at height z on a common grid (fine structure only, brightness taken out), and where it is valid"""
    nx, ny = int((X[1] - X[0]) / CELL), int((Y[1] - Y[0]) / CELL); gx, gy = np.meshgrid(X[0] + CELL * np.arange(nx), Y[0] + CELL * np.arange(ny))
    R, t = np.asarray(cam["R"]), np.asarray(cam["t"]); q = np.stack([gx, gy, np.full_like(gx, z)], -1) @ R.T + t; ok = q[..., 2] > .06; d = np.where(ok, q[..., 2], 1.)
    u, v = (cam["f"] * q[..., 0] / d + cam["cx"]).astype(np.float32), (cam["f"] * q[..., 1] / d + cam["cy"]).astype(np.float32); ok &= q[..., 2] < .50
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.6); p = cv2.remap(g, u, v, cv2.INTER_LINEAR, borderValue=0); m = ok & (cv2.remap(free.astype(np.uint8), u, v, cv2.INTER_NEAREST, borderValue=0) > 0)
    w = m.astype(np.float32); s = 5.; blur = lambda a: cv2.GaussianBlur(a, (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)  # noqa: E731
    h = (p - blur(p * w)) * w; sd = np.sqrt(blur(h * h)); return h / np.maximum(sd, 1.2), cv2.erode(m.astype(np.uint8), np.ones((5, 5))) > 0


def pairs(L, views, z, least=.50):
    """[(i, j, where, displacement of j against i, sharpness)] for tiles that two pictures share"""
    out = []; T, S = TILE, REACH; c = [v["c"] for v in views]
    for i in range(len(L)):
        for j in range(len(L)):
            if i == j or np.linalg.norm(c[i] - c[j]) < .03: continue
            A, ma = L[i]; B, mb = L[j]; both = ma & mb
            if i > j or both.sum() < T * T: continue
            I = cv2.integral(both.astype(np.uint8)); ny, nx = both.shape
            for y in range(S, ny - T - S, T // 2):
                for x in range(S, nx - T - S, T // 2):
                    if I[y + T, x + T] - I[y, x + T] - I[y + T, x] + I[y, x] < .97 * T * T: continue
                    a = A[y:y + T, x:x + T]
                    if a.std() < .55: continue
                    r = cv2.matchTemplate(B[y - S:y + T + S, x - S:x + T + S], a, cv2.TM_CCOEFF_NORMED); _, top, _, (px, py) = cv2.minMaxLoc(r)
                    if top < least or not (0 < px < 2 * S and 0 < py < 2 * S): continue
                    q = r.copy(); q[max(0, py - 3):py + 4, max(0, px - 3):px + 4] = -1
                    if q.max() > .82 * top: continue  # a second place fits nearly as well: noise, or a repeating pattern
                    fx = .5 * (r[py, px - 1] - r[py, px + 1]) / (r[py, px - 1] - 2 * top + r[py, px + 1] - 1e-9); fy = .5 * (r[py - 1, px] - r[py + 1, px]) / (r[py - 1, px] - 2 * top + r[py + 1, px] - 1e-9)
                    out.append((i, j, np.array([X[0] + CELL * (x + T / 2), Y[0] + CELL * (y + T / 2)]), CELL * np.array([px - S + fx, py - S + fy]), top))
    return out


def table_height(pics, cams, free, z0=0., rounds=4, say=None):
    """pics: straightened wrist pictures; cams: their places (OpenCV style); free: pixels that show neither the hand nor nothing, one mask or one per picture (leave out
    the objects if they are known). -> dict(z, sure, tiles, pictures) in metres, or None"""
    free = [free] * len(pics) if isinstance(free, np.ndarray) else free; views = [dict(c=-np.asarray(c["R"]).T @ np.asarray(c["t"])) for c in cams]; z, o = z0, None
    for k in range(rounds):
        L = [lay(p, c, f, z) for p, c, f in zip(pics, cams, free)]; P = pairs(L, views, z)
        if say: say(f"  round {k}: height {1e3 * z:.1f} mm, {len(P)} matching tiles")
        if len(P) < 12: return None
        N = len(pics); used = sorted({i for p in P for i in p[:2]}); at = {i: n for n, i in enumerate(used)}
        # a point that is dz higher than the trial plane appears dz * (sideways / down) of the viewing ray further away from the camera
        lean = lambda i, q: (q - views[i]["c"][:2]) / max(views[i]["c"][2] - z, .03)  # noqa: E731
        A = np.zeros((2 * len(P), 1 + 2 * len(used))); b = np.zeros(2 * len(P))
        for n, (i, j, q, d, _) in enumerate(P):
            s = lean(j, q) - lean(i, q); A[2 * n:2 * n + 2, 0] = s; A[[2 * n, 2 * n + 1], [1 + 2 * at[j], 2 + 2 * at[j]]] = 1; A[[2 * n, 2 * n + 1], [1 + 2 * at[i], 2 + 2 * at[i]]] = -1; b[2 * n:2 * n + 2] = d
        prior = np.diag(np.r_[1e-6, np.full(2 * len(used), (.0012 / PLAY) ** 2)]); w = np.ones(len(P))
        for _ in range(12):
            W = np.repeat(w, 2); H = A.T @ (A * W[:, None]) + prior; x = np.linalg.solve(H, A.T @ (W * b)); e = np.linalg.norm((A @ x - b).reshape(-1, 2), axis=1); w = 1 / (1 + (e / .0015) ** 2) ** 2
        # tiles of the same two pictures share their error: count picture pairs, not tiles
        good = w > .25; n_pairs = len({p[:2] for p, g in zip(P, good) if g}); s2 = np.linalg.inv(H)[0, 0] * .0012 ** 2 * max(1., good.sum() / max(n_pairs, 1)); step = float(np.clip(x[0], -.02, .02)); z += step; o = dict(z=z, sure=float(np.sqrt(s2)), tiles=int(good.sum()), tried=len(P), pictures=len(used), step=step)
        if abs(step) < 2e-4: break
    return o if o["tiles"] >= 12 and o["tiles"] > .35 * o["tried"] and o["sure"] < .003 and abs(o["step"]) < .003 else (dict(o, z=None) if say else None)


def from_objects(S, z0, noise=.0020, least=5):
    """S: [(thing, xy of its foot fitted with the table at z0, xyz of the camera)], several per thing. -> dict(z, sure, views, things) or None.
    A table dz higher than assumed moves each place away from its camera by dz * (sideways / down), a different way for every direction."""
    names = [n for n in dict.fromkeys(s[0] for s in S) if sum(s[0] == n for s in S) >= 3]; S = [s for s in S if s[0] in names]
    if len(S) < least: return None
    A = np.zeros((2 * len(S), 1 + 2 * len(names))); b = np.zeros(2 * len(S))
    for i, (n, q, c) in enumerate(S): k = 1 + 2 * names.index(n); A[2 * i:2 * i + 2, 0] = (np.asarray(q)[:2] - c[:2]) / max(c[2] - z0, .03); A[2 * i, k] = A[2 * i + 1, k + 1] = 1; b[2 * i:2 * i + 2] = np.asarray(q)[:2]
    w = np.ones(len(S))
    for _ in range(15):
        W = np.repeat(w, 2); H = A.T @ (A * W[:, None]) + 1e-9 * np.eye(A.shape[1]); x = np.linalg.solve(H, A.T @ (W * b)); e = np.linalg.norm((A @ x - b).reshape(-1, 2), axis=1); w = 1 / (1 + (e / (2 * noise)) ** 2) ** 2
    n = max(noise, float(np.sqrt((w * e ** 2).sum() / max(w.sum(), 1) / 2)) * 1.2); sure = float(n * np.sqrt(np.linalg.inv(H)[0, 0])); return dict(z=z0 + float(x[0]), sure=sure, views=int((w > .25).sum()), things=len(names), scatter=float(np.median(e)))


# ---------------------------------------------------------------- patterned table: 3-D points, then RANSAC
def _rays(cam, uv):
    d = np.c_[(uv[:, 0] - cam["cx"]) / cam["f"], (uv[:, 1] - cam["cy"]) / cam["f"], np.ones(len(uv))] @ np.asarray(cam["R"]); return -np.asarray(cam["R"]).T @ np.asarray(cam["t"]), d / np.linalg.norm(d, axis=1, keepdims=True)


def matches(pics, cams, free, z0=0., slack=.03, n=900):
    """[(i, j, uv in i, uv in j)]. A match must lie where a point between z0 - slack and z0 + slack could appear: cheap, and it removes most wrong ones."""
    det = cv2.SIFT_create(n, contrastThreshold=.012, edgeThreshold=14); K = []
    for p, f in zip(pics, free):
        g = cv2.createCLAHE(3., (8, 8)).apply(cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY), (0, 0), .8)); k, d = det.detectAndCompute(g, cv2.erode(f.astype(np.uint8), np.ones((9, 9))) * 255)
        K.append((np.array([q.pt for q in k], float).reshape(-1, 2), None if d is None else np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-6)).astype(np.float32)))
    out = []
    for i in range(len(pics)):
        for j in range(i + 1, len(pics)):
            (a, da), (b, db) = K[i], K[j]
            if da is None or db is None or min(len(a), len(b)) < 8: continue
            o, d = _rays(cams[i], a); R, t = np.asarray(cams[j]["R"]), np.asarray(cams[j]["t"]); E = []
            if np.linalg.norm(o + R.T @ t) < .025: continue                       # too little sideways motion to say anything about height
            for z in (z0 - slack, z0 + slack): q = (o + d * ((z - o[2]) / np.minimum(d[:, 2], -1e-3))[:, None]) @ R.T + t; E.append(cams[j]["f"] * q[:, :2] / np.maximum(q[:, 2:], 1e-3) + [cams[j]["cx"], cams[j]["cy"]])
            e = E[1] - E[0]; l = (e ** 2).sum(1) + 1e-9; w = b[None] - E[0][:, None]; u = np.clip((w * e[:, None]).sum(-1) / l[:, None], 0, 1); near = np.linalg.norm(w - u[..., None] * e[:, None], axis=-1) < 7.
            S = np.where(near, da @ db.T, -1.); k = S.argmax(1); top = S[np.arange(len(a)), k]; T = S.copy(); T[np.linalg.norm(b[None] - b[k][:, None], axis=-1) < 4] = -1; ok = (top > .86) & (np.sqrt(np.maximum(1 - top, 0)) < .85 * np.sqrt(np.maximum(1 - T.max(1), 1e-6))) & (S.argmax(0)[k] == np.arange(len(a)))
            if ok.sum() >= 5: out.append((i, j, a[ok], b[k[ok]]))
    return out


def ransac(X, thr=.005, rounds=400, seed=0, steep=np.radians(8)):
    """plane z = h + a x + b y through most of the points; steeper than 8 degrees is not a table -> (h, a, b), inliers"""
    r = np.random.default_rng(seed); best = np.zeros(len(X), bool)
    for _ in range(rounds):
        q = X[r.choice(len(X), 3, replace=False)]; n = np.cross(q[1] - q[0], q[2] - q[0]); l = np.linalg.norm(n)
        if l < 2e-4 or abs(n[2]) / l < np.cos(steep): continue
        k = np.abs((X - q[0]) @ (n / l)) < thr
        if k.sum() > best.sum(): best = k
    if best.sum() < 3: return None, best
    for _ in range(3): A = np.c_[np.ones(best.sum()), X[best, :2]]; p = np.linalg.lstsq(A, X[best, 2], rcond=None)[0]; best = np.abs(X[:, 2] - p[0] - X[:, :2] @ p[1:]) < thr
    return p, best


def from_points(pics, cams, free, z0=0., centre=(.24, 0.), least=40, say=None):
    """-> dict(z (height at `centre`), sure, tilt (deg), slope (a, b), points, of, pairs) or None if the table has too little pattern.
    RANSAC finds which points lie on the table; then height, tilt and the small error of every picture's place are solved together from those."""
    free = [free] * len(pics) if isinstance(free, np.ndarray) else free; M = matches(pics, cams, free, z0); X, W = [], []
    for m, (i, j, a, b) in enumerate(M):
        (o, d), (q, e) = _rays(cams[i], a), _rays(cams[j], b); c = (d * e).sum(1); w = o - q; den = np.maximum(1 - c * c, 1e-9); s = (c * (e @ w) - d @ w) / den; t = (e @ w - c * (d @ w)) / den; P, Q = o + d * s[:, None], q + e * t[:, None]
        ok = (np.degrees(np.arccos(np.clip(c, -1, 1))) > 8) & (np.linalg.norm(P - Q, axis=1) < .006) & (s > .05) & (t > .05); X.append((P[ok] + Q[ok]) / 2); W += [(m, k) for k in np.flatnonzero(ok)]
    X = np.concatenate(X) if X else np.zeros((0, 3))
    if say: say(f"  {sum(len(m[2]) for m in M)} matches between {len(M)} pairs of pictures, {len(X)} points in space")
    if len(X) < least: return None
    p, on = ransac(X)
    if p is None or on.sum() < least or on.mean() < .35: return None
    c = np.asarray(centre); n = len(cams); L = [W[k] for k in np.flatnonzero(on)]; by = {}
    for m, k in L: by.setdefault(m, []).append(k)
    if len(by) < 4: return None
    # height, slope, and per picture a turn and a shift with the usual priors (as in measure.bundle)
    x = np.zeros(3 + 6 * n); x[0] = p[0] + p[1:] @ c; x[1:3] = p[1:]; sd = np.r_[.03, .03, .03, np.tile([.0052] * 3 + [.002] * 3, n)]; mean = np.zeros_like(x); step = np.r_[1e-4, 1e-3, 1e-3, np.tile([1e-4] * 3 + [1e-4] * 3, n)]; mean[0] = z0
    def move(cam, g): R = cv2.Rodrigues(g[:3])[0] @ cam["R"]; return dict(cam, R=R, t=-R @ (-np.asarray(cam["R"]).T @ cam["t"] + g[3:]))
    def res(m, x):
        i, j, a, b = M[m]; k = by[m]; ci, cj = move(cams[i], x[3 + 6 * i:9 + 6 * i]), move(cams[j], x[3 + 6 * j:9 + 6 * j]); o, d = _rays(ci, a[k]); s = (x[0] + x[1:3] @ (o[:2] - c) - o[2]) / (d[:, 2] - d[:, :2] @ x[1:3]); q = (o + d * s[:, None]) @ cj["R"].T + cj["t"]
        return (cj["f"] * q[:, :2] / q[:, 2:] + [cj["cx"], cj["cy"]] - b[k]).ravel()
    for it in range(8):
        H, g = np.diag(1 / sd ** 2), -(x - mean) / sd ** 2; tot = []
        for m in by:
            i, j = M[m][:2]; J = [0, 1, 2, *range(3 + 6 * i, 9 + 6 * i), *range(3 + 6 * j, 9 + 6 * j)]; r = res(m, x); D = np.stack([(res(m, x + step[v] * (np.arange(len(x)) == v)) - r) / step[v] for v in J], 1); w = 1 / (1 + (r / 2.) ** 2) / 1.2 ** 2 / max(1., len(r) / 24); H[np.ix_(J, J)] += D.T @ (D * w[:, None]); g[J] += -D.T @ (w * r); tot.append(np.abs(r))
        dx = np.linalg.solve(H, g); x = x + dx
        if np.abs(dx[:3]).max() < 2e-5: break
    e = np.concatenate(tot); C = np.linalg.inv(H); k = max(1., float(np.median(e)) / .8); o = dict(z=float(x[0]), sure=float(np.sqrt(C[0, 0]) * k), tilt=float(np.degrees(np.arctan(np.hypot(*x[1:3])))), slope=(float(x[1]), float(x[2])), points=int(on.sum()), of=len(X), pairs=len(by), off=float(np.median(e)), ransac=float(p[0] + p[1:] @ c))
    if say: say(f"  RANSAC alone {1e3 * o['ransac']:.1f} mm from {o['points']} of {o['of']} points; with corrected pictures {1e3 * o['z']:.1f} +- {1e3 * o['sure']:.1f} mm, tilt {o['tilt']:.1f} deg, {o['off']:.1f} px left over")
    return o if o["off"] < 2.5 and o["sure"] < .006 else None
