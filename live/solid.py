"""Where are the cubes, really? From their outlines (SAM) to place, height, direction and tilt of each, all together. There is no list of ways in which a cube can stand.

1. shape(): an outline fixes a cube's direction, its tilt and the line on which it lies. A bigger cube farther away looks exactly the same, so size and distance stay open together: one number per cube.
2. settle(): that number comes from what holds for all things: cubes measured before keep their size, nothing goes through anything else, and nothing hangs in the air. Table, bowls and cubes are all just surfaces.

  shape(mask, free, cam, half) -> [dict(p, R, half, err, sd)] the best few explanations, best first.   cam: dict(R columns = the camera's axes x right, y down, z forward; t; f px; c px)
  cubes(things, room) -> both for the outlines of one picture, with only what can be trusted
  settle(shapes, eye, half, half_sd, tz, bowls) -> [dict(p, R, half, sd, gap)]   bowls: [(x, y, z of the foot, radius, height)]"""
import itertools

import cv2
import numpy as np

CORNERS = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
WAYS = np.arange(72) * np.pi / 36; SIDE = np.c_[np.cos(WAYS), np.sin(WAYS)]   # directions in the picture in which an outline's reach is compared
SURE = 1.5                                                                  # px in a picture 1000 wide: SAM's outline is off by so much
ASKEW = 25.                                                                 # how much better, at most, a tilted cube must fit
ALIKE, UNLIKE, MIXED = .025, .25, 25.                                       # how much (share) the cubes of a set differ in size, usually; and in a set of different sizes; how much better that must fit
FALL, HIGH = 2.5, .16                                                        # things lie low more often than high: what 40 mm more height must be better in; and higher than this over the table nothing is looked for (m)
TOUCH, INTO = .003, .002                                                    # m: how well "it rests on something" and "it does not go through" hold for outlines this exact


def turns(v):
    a = np.sqrt((v * v).sum(-1))[..., None, None]; K = np.zeros((*v.shape[:-1], 3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]; K = K - np.swapaxes(K, -1, -2)
    return np.eye(3) + np.sinc(a / np.pi) * K + .5 * np.sinc(a / 2 / np.pi)**2 * K @ K


def reach(p, R, h, cam, side):
    X = (p[..., None, :] + h * CORNERS @ np.swapaxes(R, -1, -2) - cam["t"]) @ cam["R"]; U = cam["c"] + cam["f"] * X[..., :2] / np.maximum(X[..., 2:], .02); return (U @ side.T).max(-2)


def shape(mask, free, cam, half, keep=3):
    C = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not C or len(c := max(C, key=cv2.contourArea)[:, 0]) < 24: return []
    # Two things are asked. Everywhere: the cube reaches at least as far as its outline. And at every point where the outline ends at the background, not at a nearer thing or the picture's edge: exactly as far.
    H, W = mask.shape; P = c + .5; tol = SURE * cam["f"] / 850.; m = max(4, int(.09 * np.sqrt(mask.sum()))); n = np.roll(P, -m, 0) - np.roll(P, m, 0); n = np.c_[n[:, 1], -n[:, 0]]; n *= np.sign(((P - P.mean(0)) * n).sum()) / np.maximum(np.hypot(*n.T), 1e-6)[:, None]
    q = np.round(c + 3.5 * n).astype(int); y = (q[:, 0] > 1) & (q[:, 1] > 1) & (q[:, 0] < W - 2) & (q[:, 1] < H - 2); shut = np.ones(len(c), bool); shut[y] = ~free[q[y, 1], q[y, 0]]; near = np.convolve(np.r_[shut[-m:], shut, shut[:m]], np.ones(2 * m + 1), "valid") > 0
    out_ = np.einsum("ij,ij->i", P, n); hull = (P @ n.T).max(0) - out_ < 1.7 * tol; K = np.flatnonzero(~near & hull); K = K[np.linspace(0, len(K) - 1, min(len(K), 60)).astype(int)] if len(K) else K
    if len(K) < 12: return []
    side = np.r_[SIDE, n[K]]; far = np.r_[(P @ SIDE.T).max(0), out_[K]] + .5; ok = np.r_[np.zeros(len(SIDE), bool), np.ones(len(K), bool)]
    mid = P.mean(0); a = np.sqrt(max(mask.sum(), 1) / np.pi); d = cam["R"] @ np.r_[(mid - cam["c"]) / cam["f"], 1.]; T = [(0., 0.)] + [(.45 * np.cos(b), .45 * np.sin(b)) for b in np.arange(6) * np.pi / 3]
    R0 = np.concatenate([turns(np.array([[*t, 0.]])) @ turns(np.c_[np.zeros((6, 2)), np.arange(6) * np.pi / 12]) for t in T]); x = np.zeros((len(R0), 6)); x[:, :3] = cam["t"] + d * cam["f"] * half * 1.3 / a; E = np.eye(6) * np.array([2e-4] * 3 + [3e-3] * 3); lam = np.full(len(x), 1e-2)

    def off(x, R0): r = (reach(x[..., :3], turns(x[..., 3:]) @ R0, half, cam, side) - far) / tol; return np.where(ok, r, .7 * np.minimum(r + 1., 0.))
    def lean(x, R0): u = 1 - np.abs((turns(x[..., 3:]) @ R0)[..., 2, :]).max(-1); return ASKEW * u / (u + 1 - np.cos(np.radians(12.)))          # most things lie flat on something: a tilted cube must fit clearly better
    wide = lambda r: np.sqrt(1 + (r / 3)**2)  # noqa: E731
    cost = lambda r: (18 * (wide(r) - 1)).sum(-1)  # noqa: E731
    r = off(x, R0); c0 = cost(r) + lean(x, R0)
    for n in range(26):
        J = (off(x[:, None] + E, R0[:, None]) - r[:, None]) / np.diag(E)[None, :, None]; w = 1 / wide(r); A = np.einsum("kam,km,kbm->kab", J, w, J); g = np.einsum("kam,km,km->ka", J, w, r) + (lean(x[:, None] + E, R0[:, None]) - lean(x, R0)[:, None]) / np.diag(E) / 2; y = x - np.linalg.solve(A + lam[:, None, None] * (A * np.eye(6)) + 1e-6 * np.eye(6), g[:, :, None])[:, :, 0]; q = off(y, R0); c1 = cost(q) + lean(y, R0); up = c1 < c0
        x[up], r[up], c0[up] = y[up], q[up], c1[up]; lam = np.where(up, lam / 4, lam * 5)
        if n == 9: s = np.argsort(c0)[:12]; x, r, c0, lam, R0 = x[s], r[s], c0[s], lam[s], R0[s]
    J = (off(x[:, None] + E, R0[:, None]) - r[:, None]) / np.diag(E)[None, :, None]; A = np.einsum("kam,kbm->kab", J, J); out = []
    for k in np.argsort(c0):
        R = turns(x[k, 3:]) @ R0[k]; p = x[k, :3]
        if any(np.hypot(*(p - o["p"])[:2]) < .004 and abs(np.abs(np.einsum("ab,ac->bc", R, o["R"])).max(0).min()) > .995 for o in out): continue
        V = np.linalg.inv(A[k] + np.diag([1 / .3**2] * 3 + [1.] * 3)) * max(1., (r[k][ok]**2).mean()) * 3; ray = (p - cam["t"]) / np.linalg.norm(p - cam["t"]); out.append(dict(p=p.copy(), R=R, half=half, cost=float(c0[k]), err=float(np.sqrt((r[k][ok]**2).mean()) * tol), sd=float(np.sqrt(ray @ V[:3, :3] @ ray) / np.linalg.norm(p - cam["t"])), tilt=float(np.degrees(np.arccos(min(np.abs(R[2]).max(), 1.)))), n=int(ok.sum())))
        if len(out) == keep: break
    return out


def ground(X, tz, bowls):
    """the height of what is there anyway: table and bowls"""
    z = np.full(len(X), tz)
    for x, y, foot, r, h, *_ in bowls: d = np.hypot(X[:, 0] - x, X[:, 1] - y) / r; z = np.where(d < 1.02, np.maximum(z, foot + .004 + (h - .004) * np.clip((d - .5) / .5, 0, 1)**2), z)
    return z


def surfaces(P, R, h, X):
    """bottom and top of many cubes over the grid points X (inf, -inf: not there)"""
    o = np.einsum("nxa,nab->nxb", np.concatenate([np.broadcast_to(X, (len(P), *X.shape)), np.zeros((len(P), len(X), 1))], 2) - P[:, None], R); d = R[:, None, 2]; d = np.where(np.abs(d) < 1e-6, 1e-6, d); a, b = (-h[:, None, None] - o) / d, (h[:, None, None] - o) / d
    lo, hi = np.minimum(a, b).max(2), np.maximum(a, b).min(2); no = lo >= hi; return np.where(no, np.inf, lo).astype(np.float32), np.where(no, -np.inf, hi).astype(np.float32)


def weigh(H, half, half_sd, alike, tz, bowls, cell, touch, into):
    """H: per cube the explanations tried [(shape, log of the size against what was thought)]. -> the energy of every combination (as many axes as cubes)"""
    E, n = [], len(H); Q = []
    for i, hs in enumerate(H): k = np.array([np.exp(l) * half[i] / s["half"] for s, l in hs]); eye = hs[0][0]["eye"]; Q.append((eye + k[:, None] * (np.array([s["p"] for s, _ in hs]) - eye), np.array([s["R"] for s, _ in hs]), k * np.array([s["half"] for s, _ in hs])))
    lo = np.min([(q[0][:, :2] - 1.75 * q[2][:, None]).min(0) for q in Q], 0); up = np.max([(q[0][:, :2] + 1.75 * q[2][:, None]).max(0) for q in Q], 0); X = np.stack(np.meshgrid(*[np.arange(a, b + cell, cell) for a, b in zip(lo, up)], indexing="ij"), -1).reshape(-1, 2)
    Z = [surfaces(*q, X) for q in Q]; g = ground(X, tz, bowls).astype(np.float32); area = [cell**2 / (4 * q[2]**2) for q in Q]; shp = lambda i, v: v.reshape([-1 if k == i else 1 for k in range(n)])  # noqa: E731
    E = np.zeros([len(h) for h in H]); gap = []; loose = np.full(len(X), into, np.float32)          # a bowl's place is known less well than the outlines: its wall gives way by as much as it may stand elsewhere. The table does not
    for x, y, _, r, h, *sd in bowls: loose = np.where(np.hypot(X[:, 0] - x, X[:, 1] - y) < 1.02 * r, np.maximum(loose, 1.2 * min(sd[0] if sd else .01, .015)), loose)
    for i in range(n):
        z = Q[i][0][:, 2] - Q[i][2] * np.abs(Q[i][1][:, 2]).sum(1) - tz; E += shp(i, FALL * np.clip(z / .04, 0, 1.5)); d = Z[i][0] - g; gap.append(shp(i, d.min(1)) * np.ones(E.shape, np.float32)); deep = (np.maximum(-np.where(np.isfinite(d), d, 0), 0) / np.where(g > tz + .001, loose, into)).sum(1) * area[i]; E += shp(i, deep**2 + np.array([(s["cost"] - s["least"]) / 3 for s, _ in H[i]]))
    for i, j in itertools.combinations(range(n), 2):
        box = [[(q[:, :2] - 1.75 * h[:, None]).min(0), (q[:, :2] + 1.75 * h[:, None]).max(0)] for q, _, h in (Q[i], Q[j])]; a, b = np.maximum(box[0][0], box[1][0]), np.minimum(box[0][1], box[1][1]); m = ((X >= a) & (X <= b)).all(1)
        if not m.any(): continue
        (la, ha), (lb, hb) = [(z[0][:, m], z[1][:, m]) for z in (Z[i], Z[j])]; up_ = np.empty((len(la), len(lb)), np.float32); dn = up_.copy(); deep = up_.copy()
        for k in range(len(la)): up_[k] = (la[k] - hb).min(1); dn[k] = (lb - ha[k]).min(1); deep[k] = np.maximum(np.minimum(ha[k], hb) - np.maximum(la[k], lb), 0).sum(1)
        ax = [1] * n; ax[i], ax[j] = up_.shape; E = E + ((deep * cell**2 / (4 * Q[i][2][:, None] * Q[j][2][None])) / into).reshape(ax)**2
        # only what is underneath carries: a thing beside another does not hold it
        gap[i] = np.minimum(gap[i], np.where(up_ > -2.5 * touch, up_, 9.).reshape(ax)); gap[j] = np.minimum(gap[j], np.where(dn > -2.5 * touch, dn, 9.).reshape(ax))
    for v in gap: E = E + np.minimum((np.maximum(v, 0) / touch)**2, 60.)
    # one set of cubes: all may be bigger or smaller than thought, but rather together
    w = [1 / (np.array([s["sd"] for s, _ in h])**2 + .004**2 + alike**2) for h in H]; l = [np.array([q for _, q in h]) for h in H]; A = sum(shp(i, w[i]) for i in range(n)) + 1 / half_sd**2; B = sum(shp(i, w[i] * l[i]) for i in range(n)); return E + sum(shp(i, w[i] * l[i]**2) for i in range(n)) - B**2 / A, gap


def settle(shapes, eye, half, half_sd, tz, bowls=()):
    """the best places of all cubes together: as cubes of one size, or, if that fits clearly better, each of its own size"""
    A = one(shapes, eye, half, half_sd, tz, bowls, ALIKE); E = max((q["energy"] for q in A if q), default=0.)
    if E < MIXED or sum(bool(s) for s in shapes) < 2: return A
    B = one(shapes, eye, half, half_sd, tz, bowls, UNLIKE); return B if max(q["energy"] for q in B if q) + MIXED < E else A


def one(shapes, eye, half, half_sd, tz, bowls=(), alike=.025, wide=None):
    """shapes: per cube the list of shape(). half, half_sd: what is known of the cubes' size (sd as a share of it, .5 when nothing is known); alike: ... of how much cubes of one set differ. -> per cube the best place, or None"""
    I = [i for i, s in enumerate(shapes) if s]; out = [None] * len(shapes)
    if not I: return out
    for i in I:
        for s in shapes[i]: s["eye"] = eye; s["least"] = shapes[i][0]["cost"]
    h = [half[i] for i in I]; wide = min(2.2 * np.hypot(half_sd, alike) + .03, .75) if wide is None else wide; n = min(int(np.ceil(wide / .02)), 18); L = np.arange(-n, n + 1) * wide / n; H = [[(s, l) for s in shapes[i][:3 if len(I) < 3 else 2] for l in L] for i in I]
    low = lambda i, s, l: (eye + np.exp(l) * h[i] / s["half"] * (s["p"] - eye))[2] - np.exp(l) * h[i] * np.abs(s["R"][2]).sum() - tz  # noqa: E731
    H = [[q for q in x if -.018 < low(a, *q) < HIGH] for a, x in enumerate(H)]                                                      # nothing is under the table
    if not all(H): keep = [i for i, x in zip(I, H) if x]; return one([s if i in keep else [] for i, s in enumerate(shapes)], eye, half, half_sd, tz, bowls, alike, wide) if keep else out
    E, _ = weigh(H, h, half_sd, alike, tz, bowls, .006, .009, .007); best, seen = None, []
    for k in np.argsort(E, None)[:4000]:
        k = np.unravel_index(k, E.shape)
        if any(all(H[a][x][0] is H[a][y][0] and abs(H[a][x][1] - H[a][y][1]) < 1.7 * wide / n for a, (x, y) in enumerate(zip(k, q))) for q in seen): continue
        seen.append(k); F = [[(H[a][x][0], H[a][x][1] + d) for d in np.linspace(-1.1, 1.1, 12) * wide / n] for a, x in enumerate(k)]; e, gap = weigh(F, h, half_sd, alike, tz, bowls, .003, TOUCH, INTO); m = np.unravel_index(e.argmin(), e.shape)
        if best is None or e[m] < best[0]: best = (e[m], F, m, e, gap)
        if len(seen) >= 6: break
    e0, F, m, e, gap = best; W = np.exp(-.5 * np.minimum(E - E.min(), 700))
    for a, i in enumerate(I):
        s, l = F[a][m[a]]; w = W.sum(tuple(b for b in range(len(I)) if b != a)); q = np.array([x[1] for x in H[a]]); k = np.exp(l) * h[a] / s["half"]; f = np.linalg.norm(s["p"] - eye) * k
        # the winner alone does not tell how close the second was ("on the table" or "wedged between two bowls"): how well every height fits, the other cubes staying where they are
        t = np.linspace(-wide, wide, 61); G = [[F[b][m[b]]] if b != a else [(s, x) for x in t] for b in range(len(I))]; u = weigh(G, h, half_sd, alike, tz, bowls, .003, TOUCH, INTO)[0].ravel(); z = eye[2] + np.exp(t) * h[a] / s["half"] * (s["p"] - eye)[2]; every = (np.r_[z, eye[2] + k * (s["p"] - eye)[2]], np.maximum(np.r_[u, e0] - min(u.min(), e0), 0.))
        out[i] = dict(every=every, p=eye + k * (s["p"] - eye), R=s["R"], half=k * s["half"], tilt=s["tilt"], err=s["err"], sd=float(np.sqrt((w * (q - l)**2).sum() / w.sum()) * f), gap=float(gap[a][m]), energy=float(e0))
    return out


WORST = 1.7                                                                 # px in a picture 1000 wide: an outline that no cube fits better than this is not that of a whole cube (often only its top face)


def before(bowl, cam, wh):
    """the part of the picture where a bowl is in front of what lies in it: all below the near half of its rim"""
    x, y, z, r, h = bowl[:5]; w = np.arange(48) * np.pi / 24; c = np.c_[np.cos(w), np.sin(w)]; see = lambda P: (lambda X: cam["c"] + cam["f"] * X[:, :2] / np.maximum(X[:, 2:], .05))((P - cam["t"]) @ cam["R"])  # noqa: E731
    u = see(np.c_[[x, y] + r * c, np.full(48, z + h)]); f = see(np.c_[[x, y] + .55 * r * c, np.full(48, z)]); a, b = np.zeros(wh[::-1], np.uint8), np.zeros(wh[::-1], np.uint8); fill = lambda m, q: cv2.fillConvexPoly(m, np.clip(q, -4000, 4000).round().astype(np.int32), 1)  # noqa: E731
    fill(a, cv2.convexHull(np.r_[u, f].astype(np.float32))[:, 0]); m = u.mean(0); fill(b, m + (u - m) * (1 - .004 * wh[0] / max(np.linalg.norm(u - m, axis=1).max(), 1.))); return (a > 0) & ~(b > 0)


def names(masks, seg, rgb):
    """which outline is which cube? The quick eye's word counts most. Where it is silent, the colour does, against the light of the whole picture and against the other cubes. -> {cube: outline}"""
    light = np.median(rgb.reshape(-1, 3)[::7], 0) + 8.; s = np.full((len(masks), 3), -9.)
    for a, m in enumerate(masks):
        q = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; q = q if q.sum() > 30 else m; c = np.log((np.median(rgb[q], 0) + 8.) / light); eye = np.array([(seg[m] == k).mean() for k in (1, 2, 3)])
        for k in range(3): s[a, k] = 3 * eye[k] + np.clip(c[k] - max(c[j] for j in range(3) if j != k), -1, 1)
    # all together: of two that look green to the quick eye, one can be the blue cube
    few = np.argsort(-s.max(1))[:9]; w = np.where(s > 0., s, -9.); best = max(itertools.permutations([*few, -1, -1, -1], 3), key=lambda q: sum(w[a, k] for k, a in enumerate(q) if a >= 0)) if len(masks) else (); return {k: masks[a] for k, a in enumerate(best) if a >= 0}


def cubes(things, room, rgb):
    """things: [(word, score, mask)] of one picture. room: dict(cam (see shape), seg (what the quick eye sees where, 1..3 the cubes), arm (bool: the arm is there), bowls, tz, half (3), half_sd, clear (score that counts)).
    -> per cube dict(p, half, tilt, err, gap, up: how far off the height may be, m, every: (heights, how much worse each fits than the best, as -2 log)) or None"""
    cam, half = room["cam"], room["half"]; m0 = things[0][2] if things else np.zeros((480, 640), bool); H, W = m0.shape; big = lambda m: cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)  # noqa: E731
    arm, seg = big(room["arm"]) > 0, big(room["seg"]); M = []
    for _, s, m in sorted((x for x in things if x[0] == "cube"), key=lambda x: -x[1]):
        n = m.sum()
        if s < room["clear"] or n < 60 or (m & ~arm).sum() < .6 * n or any((m & q).sum() > .5 * min(n, q.sum()) for q in M): continue
        M.append(m)
    mine = names(M, seg, rgb)
    front = arm.copy(); L = [[], [], []]
    for b in room["bowls"]: front |= before(b, cam, (W, H))
    for k, m in mine.items():
        o = front & ~m
        for q in M: o |= q & ~m if q is not m else False                         # any other outline can be in front, also one that nobody can name
        L[k] = shape(m, ~(cv2.dilate(o.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0), cam, half[k])
    # an outline that is not that of a whole cube says nothing, and must not push the others about either
    tol = WORST * cam["f"] / 850.; L = [s if s and s[0]["err"] < tol else [] for s in L]; Q = settle(L, cam["t"], half, room["half_sd"], room["tz"], room["bowls"]); edge = half * np.exp(-min(2.2 * np.hypot(room["half_sd"], .025) + .03, .75) + .02)
    return [None if q is None or q["half"] < edge[i] or q["gap"] > .012 else dict({k: q[k] for k in ("p", "half", "tilt", "err", "gap", "every")}, up=float(q["sd"] * abs(q["p"][2] - cam["t"][2]) / np.linalg.norm(q["p"] - cam["t"]))) for i, q in enumerate(Q)]
