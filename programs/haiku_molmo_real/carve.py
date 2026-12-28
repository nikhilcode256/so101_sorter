"""Place, width and height of a thing from its outlines in several pictures, taken from known places. No shapes, no learned depth.

Every outline says: the thing is nowhere outside it. The phone sees from low at the side, so its outline limits the height; the
wrist camera's pictures on the way to the thing limit it from above and from other sides. What no picture excludes is the thing
(a little too big at corners). Outlines cannot show a hollow, and seen from one low side a thing seems to rise towards the camera: where Molmo's depth lies clearly below, that is used (`hollow`).
Frame: z = 0 on the table. Lengths in metres.
"""
import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

CELL = .002
WALL = .007          # as far from a seen surface, material is taken for certain in things with an inside
PIT = .010           # this deep, a dip in the surface counts as an inside
CLEAR = .006         # Molmo must see at least this much below the outlines' top before that is believed


def pixels(cam, P, hw):
    """-> pixel (column, row), in front of the camera and inside the picture"""
    c = (P - cam["t"]) @ np.asarray(cam["R"]); z = -c[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"): u = np.c_[hw[1] / 2 + cam["f"] * c[:, 0] / z, hw[0] / 2 - cam["f"] * c[:, 1] / z]
    ok = (z > .02) & (u >= 0).all(1) & (u[:, 0] < hw[1]) & (u[:, 1] < hw[0]); return np.where(ok[:, None], u, 0).astype(int), ok


def whole(m, hidden):
    """Is the thing wholly in the picture, so that nothing of it is outside? Not if its outline ends at the picture's edge, or at a blank strip or an arm that reaches that edge"""
    b = np.pad(hidden, 1, constant_values=True).astype(np.uint8); b[1:4], b[-4:-1], b[:, 1:4], b[:, -4:-1] = 1, 1, 1, 1; _, lab = cv2.connectedComponents(b); edge = (lab == lab[0, 0])[1:-1, 1:-1]
    return not (edge & (cv2.dilate(m.astype(np.uint8), np.ones((7, 7))) > 0)).any()


def own_part(P, looks):
    """Another thing in front hides this one, so its pixels exclude nothing. But where more pictures show another thing than this one, it IS the other thing: without
    this rule two things that touch become one (24 Dec: yarn leaning on a bowl; the hand was sent to the bowl)."""
    mine, theirs = np.zeros(len(P), int), np.zeros(len(P), int)
    for k in looks:
        if k.get("other") is None: continue
        i, ok = pixels(k["cam"], P, k["mask"].shape); mine += ok & k["mask"][i[:, 1], i[:, 0]]; theirs += ok & k["other"][i[:, 1], i[:, 0]]
    return theirs <= mine


def carve(looks, about, reach=.05, tall=.20, cell=CELL):
    """looks: [dict(cam (R, t, f), mask, hidden (pixels that say nothing: arm, other things), other (those of them that are other things; may be left out), off (metres its place may be wrong))]
    about: points roughly on the thing. -> centres of the cells left (N, 3), on a grid of `cell`; empty if the outlines contradict each other"""
    lo, hi = about.min(0)[:2] - reach, about.max(0)[:2] + reach; n = np.minimum(np.ceil((hi - lo) / cell).astype(int), 150); g = np.indices((n[0], n[1])).reshape(2, -1).T; xy = np.floor(lo / cell) * cell + (g + .5) * cell; P = None
    for z in np.arange(cell / 2, tall, cell):
        L = np.c_[xy, np.full(len(xy), z)]
        for k in looks:
            if "grown" not in k:                        # the outline, wider by what the camera's place may be off, seen at this distance
                d = np.linalg.norm(about.mean(0) - k["cam"]["t"]); r = 1 + int(round(k["cam"]["f"] * k["off"] / d)); k["grown"] = (cv2.dilate(k["mask"].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0) | k["hidden"]; k["whole"] = whole(k["mask"], k["hidden"])
            i, ok = pixels(k["cam"], L, k["mask"].shape); L = L[(~ok & (not k["whole"])) | (ok & k["grown"][i[:, 1], i[:, 0]])]
        if not len(L): break                            # outlines are cut from the table upwards: nothing above an empty layer
        P = L if P is None else np.vstack([P, L])
    if P is None: return np.zeros((0, 3))
    P = P[own_part(P, looks)]
    if not len(P): return P
    i = np.floor(P / cell).astype(int); i -= i.min(0); G = np.zeros(i.max(0) + 1, bool); G[tuple(i.T)] = True; lab, n = ndimage.label(G); own = lab[tuple(i.T)]                    # separate leftovers behind the arm or other things are not it: keep the piece where it was believed to be
    if n > 1: from_ = np.floor(about / cell).astype(int) - np.floor(P / cell).astype(int).min(0); ok = ((from_ >= 0) & (from_ < G.shape)).all(1); v = np.bincount(lab[tuple(from_[ok].T)], minlength=n + 1); v[0] = 0; v = v if v.any() else np.bincount(own); P = P[own == v.argmax()]
    return P


def beside(P, cam, mask):
    """metres that points P, seen by cam, lie beside an outline on average (0: all inside); None if the camera hardly sees them"""
    i, ok = pixels(cam, P, mask.shape)
    if ok.sum() < max(5, .25 * len(P)) or not mask.any(): return None
    return float(np.minimum(cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)[i[ok, 1], i[ok, 0]], 400).mean() * np.linalg.norm(P.mean(0) - cam["t"]) / cam["f"])


def which(P, cam, masks, most=.016):
    """number of the outline that belongs to the thing at P, or None if none is near or two are about equally near"""
    d = [beside(P, cam, m) for m in masks]; o = sorted((x, i) for i, x in enumerate(d) if x is not None)
    if not o or o[0][0] > most or len(o) > 1 and o[1][0] < 1.5 * o[0][0] + .003: return None
    return o[0][1]


def covers(P, look):
    """how much of an outline the cells explain (0..1): low means the pictures do not belong to the same thing, or a camera's place is wrong"""
    i, ok = pixels(look["cam"], P, look["mask"].shape); m = np.zeros(look["mask"].shape, np.uint8); m[i[ok, 1], i[ok, 0]] = 1; m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15))) > 0; return float((m & look["mask"]).sum() / max(look["mask"].sum(), 1))


def lowest(P, looks, slack=.01, step=.002):
    """Outlines seen from above do not say how high a thing goes: the cells left reach far above it. Of all heights the lowest that still explains every outline as well is the
    right one: cut lower, a rim or a cap is missing. -> the cells below it"""
    if not len(P): return P
    full = [covers(P, k) for k in looks]; ok = lambda h: (Q := P[P[:, 2] < h + 1e-6]).size and all(covers(Q, k) >= f - slack for k, f in zip(looks, full)); a, b = 0, int(np.ceil(P[:, 2].max() / step))
    while b - a > 1: c = (a + b) // 2; a, b = (a, c) if ok(c * step) else (c, b)
    return P[P[:, 2] < b * step + 1e-6]


def fit_depth(seen, eye, P):
    """Depth from one picture is right in form but too near or too far as a whole. The outlines and the table say where a surface can be: too near, and it
    sticks out of the shape P they leave; too far, and it sinks through the table or the sides. -> (points moved along their rays, factor, share inside)"""
    q = seen[::max(1, len(seen) // 1500)] - eye; T = cKDTree(P); F = np.arange(.85, 1.151, .004); s = np.array([(T.query(eye + q * f, distance_upper_bound=.0025)[0] < .0025).mean() for f in F]); f = float(np.median(F[s > s.max() - .01])); return eye + (seen - eye) * f, f, float(s.max())


def hollow(P, seen, clear=CLEAR):
    """lowers the top where depth points `seen` lie clearly deeper: the inside of anything open at the top"""
    if not len(seen) or not len(P): return P
    i = np.floor(P[:, :2] / (2 * CELL)).astype(int); j = np.floor(seen[:, :2] / (2 * CELL)).astype(int); lo = np.minimum(i.min(0), j.min(0)); w = (np.maximum(i.max(0), j.max(0)) - lo + 1)[1]; key = lambda k: (k[:, 0] - lo[0]) * w + k[:, 1] - lo[1]; a, b = key(i), key(j); n = max(a.max(), b.max()) + 1
    top = np.full(n, -np.inf); np.maximum.at(top, a, P[:, 2]); o = np.argsort(b); u, s = np.unique(b[o], return_index=True); z = np.full(n, np.inf); z[u] = [np.median(v) for v in np.split(seen[o, 2], s[1:])]; deep = z < top - clear; P, a = (lambda k: (P[k], a[k]))(P[:, 2] < np.percentile(seen[:, 2], 99) + clear); return P[~deep[a] | (P[:, 2] <= z[a])]


def shell(P, seen, wall=WALL):
    """If the measured surface has a pit (an inside), the space under and behind it is unknown: no camera can see the underside of a sloping wall. Outlines
    count it as filled, which would make every rim far too thick to hold. So only what lies within `wall` of the pit or of a seen surface counts as
    material. Things without a pit stay as they are. If the wall is thicker after all, the fingers feel it."""
    if len(P) < 30: return P
    c = .004; i = np.floor(P / c).astype(int); lo = i.min(0) - 2; i -= lo; H = np.zeros(i.max(0)[:2] + 3); np.maximum.at(H, tuple(i[:, :2].T), P[:, 2]); H = ndimage.median_filter(H, 3)
    full = H.copy(); full[1:-1, 1:-1] = H.max()                                    # water poured in from above stays only in pits
    while True:
        n = np.maximum(H, ndimage.minimum_filter(full, footprint=ndimage.generate_binary_structure(2, 1)))
        if np.array_equal(n, full): break
        full = n
    pit = full - H > PIT
    if pit.sum() < 6: return P
    G = np.zeros((*H.shape, int(full.max() / c) + 2), bool); zz = (np.arange(G.shape[2]) + .5) * c; G[pit] = (zz > H[pit][:, None]) & (zz < full[pit][:, None]); W = (np.argwhere(G) + lo * [1, 1, 0]) * c + [c / 2, c / 2, c / 2]
    return P[cKDTree(np.vstack([W, seen]) if len(seen) else W).query(P, distance_upper_bound=wall)[0] < wall]


def coarse(P, cell):
    """the same shape in bigger cells, holes and free space below overhangs kept"""
    if not len(P): return P
    i, n = np.unique(np.floor(P / cell).astype(int), axis=0, return_counts=True); return (i[n > .3 * (cell / CELL) ** 3] + .5) * cell


def first_hit(eye, d, S, near=.006):
    """where a line of sight first meets the points S -> 3D point, or None"""
    if not len(S): return None
    r = np.linalg.norm(S.mean(0) - eye); L = eye + d / np.linalg.norm(d) * np.arange(r - .2, r + .2, .001)[:, None]; g, k = cKDTree(S).query(L); on = np.flatnonzero(g < near)
    if not len(on): return None
    j = on[0]; j += int(g[j:j + 8].argmin()); return S[k[j]]


def skin(P):
    """the outer cells only: what a camera going round would see"""
    if len(P) < 30: return P
    i = np.floor(P / CELL).astype(int); i -= i.min(0) - 1; G = np.zeros(i.max(0) + 2, bool); G[tuple(i.T)] = True; return P[~ndimage.binary_erosion(G)[tuple(i.T)]]
