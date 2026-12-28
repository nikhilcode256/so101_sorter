"""Where does the thing really lie (agree), how well would a grip from here hold (score), which small move makes it better (mend), and has the thing come along (came_along)?
Geometry only: no models, no colours, nothing about objects. Lengths in metres. Cameras as elsewhere here: dict(R, t, f), MuJoCo axes (looking along -z).
(A search for the thing's outline in the edges of the picture stood here on 23 Dec. It took a shape measured a little too large for one farther away, moved
everything 1 to 2 cm down and made grips worse: 8 of 18 held instead of 14. SAM 3's outlines do it better.)
"""
import cv2
import numpy as np

from carve import whole

TRUST = .85             # if a shape explains less of any outline than this, the pictures do not show the same thing: nothing is corrected by them
CLEARER = .03           # a corrected place must explain the outlines this much better to count
BESIDE = .012           # a finger is about this thick: that much room must be free where it comes down
HOLDS = .41, 1.66, -1.87, -2.84        # from 911 simulated lifts of random boxes, sticks, bowls and bottles (23 Dec): 1, contact / 15 mm, too high / 15 mm, lean / 45 deg.
                        # On 368 other lifts: scores of 0-.2, .2-.4, .4-.6, .6-.8, over .8 were held 13, 48, 59, 83, 95 times in 100. It is a score: the real arm may differ
BETTER = .08            # a move must raise the score this much to be worth making


def to_pixels(cam, X, hw):
    c = (X - cam["t"]) @ np.asarray(cam["R"]); z = np.minimum(c[..., 2], -1e-3); return np.stack([hw[1] / 2 - cam["f"] * c[..., 0] / z, hw[0] / 2 + cam["f"] * c[..., 1] / z], -1), -c[..., 2]


# ---------------------------------------------------------------- on the way down: where is it really?
class Outline:
    """One outline in one picture, a quarter of its size. cells: points in that camera's axes"""
    Q = 4

    def __init__(self, cam, m, hidden):
        self.R, self.t, self.f, (self.m, self.h) = np.asarray(cam["R"]), cam["t"], cam["f"] / self.Q, (x[2::4, 2::4] for x in (m, hidden)); self.full = m; self.hw = self.m.shape; self.ok = ((cv2.dilate(self.m.astype(np.uint8), np.ones((3, 3))) > 0) | self.h).ravel(); self.need = self.m & ~self.h; self.n = max(int(self.need.sum()), 1); self.whole = whole(self.m, self.h)

    def axes(self, X): return (X - self.t) @ self.R

    def at(self, c):
        """-> (pixel of every cell, -1 outside the picture; may it belong to the thing by this picture?)"""
        h, w = self.hw; z = np.maximum(-c[:, 2], .01); i, j = np.floor(h / 2 - self.f * c[:, 1] / z).astype(int), np.floor(w / 2 + self.f * c[:, 0] / z).astype(int); k = np.where((i >= 0) & (i < h) & (j >= 0) & (j < w) & (c[:, 2] < -.02), i * w + j, -1); return k, np.where(k >= 0, self.ok[np.clip(k, 0, None)], not self.whole)

    def lack(self, k):
        """share of the outline that cells at these pixels leave unexplained"""
        g = np.zeros(self.hw[0] * self.hw[1], np.uint8); g[k[k >= 0]] = 1; return 1 - float(((cv2.morphologyEx(g.reshape(self.hw), cv2.MORPH_CLOSE, np.ones((7, 7))) > 0) & self.need).sum()) / self.n


def agree(cells, looks, pics, most=.021, step=.003):
    """How far does the thing lie beside where it is believed to be, across the line of sight of the newest picture? The place where ONE shape explains the outlines it was
    measured by and those on the way down together. cells (what the first ones left of the space) are an upper limit of the thing: what sticks out of a new outline is cut off
    and proves nothing; what is then missing in any outline, old or new, speaks against that place.
    looks: [dict(cam, mask, hidden)]; pics: [dict(cam, hand, M: outlines found)], newest last; all where the thing is believed to be.
    -> (metres, base axes; 0 if the believed place explains them about as well; None if it is not recognised), share of the worst outline explained there"""
    cells = (np.unique(np.floor(cells / .004).astype(int), axis=0) + .5) * .004; A = [Outline(k["cam"], k["mask"], k["hidden"]) for k in looks]; at = [a.at(a.axes(cells))[0] for a in A]; was = [a.lack(k) for a, k in zip(A, at)]; B = []
    for y in pics:
        O = [Outline(y["cam"], m, y["hand"]) for m in y["M"] if (m & y["hand"]).sum() <= .93 * m.sum()]                       # else a finger
        if O: B.append(min(O, key=lambda o: o.lack(o.at(o.axes(cells))[0]))); y["it"] = B[-1].full
        elif y is pics[-1]: return None, 0.
    R = np.asarray(pics[-1]["cam"]["R"]); g = np.arange(-most, most + 1e-6, step); D = [np.array([a, b]) for a in g for b in g]; far = np.array([np.linalg.norm(d) for d in D]); o = int(far.argmin()); C = [(b, b.axes(cells), b.R.T @ R[:, :2]) for b in B]; S, W = np.full(len(D), 9.), np.ones(len(D))
    for n, d in enumerate(D):
        P = [b.at(c + T @ d) for b, c, T in C]; keep = np.all([p[1] for p in P], 0)
        if keep.sum() < 20: continue
        new, old = [b.lack(p[0][keep]) for b, p in zip(B, P)], [max(0., a.lack(k[keep]) - w) for a, k, w in zip(A, at, was)]; S[n], W[n] = np.mean(new) + np.mean(old), max(new + old)
    i = int((S + far).argmin())                                                 # of two places that explain them alike the nearer one (1 % for 1 cm)
    if W[i] > 1 - TRUST: return None, 1 - W[i]
    return (np.zeros(3), 1 - W[o]) if S[o] - S[i] < CLEARER else (R[:, :2] @ D[i], 1 - W[i])


def shown(X, pics, slack=.004):
    """Which of these points can belong to the thing by the pictures agree() has just recognised it in? A shape measured from a few sides is an upper limit, and where it is
    too long or too high only a picture from another side shows it. A point is ruled out if some picture sees past it, by more than slack; behind a finger or another thing it is not."""
    keep = np.ones(len(X), bool)
    for y in pics:
        if y.get("it") is None: continue
        m, hw = y["it"], y["it"].shape; other = y["hand"] | np.any([np.zeros(hw, bool)] + [o for o in y["M"] if o is not m], 0); q, z = to_pixels(y["cam"], X, hw); i = np.floor(q).astype(int); ok = (i >= 0).all(1) & (i[:, 0] < hw[1]) & (i[:, 1] < hw[0]); i = np.clip(i, 0, [hw[1] - 1, hw[0] - 1])
        off = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)[i[:, 1], i[:, 0]] * z / y["cam"]["f"]; keep &= np.where(z < .02, True, np.where(ok, (off <= slack) | other[i[:, 1], i[:, 0]], not whole(m, y["hand"])))
    return keep


def filled(cam, M, H, R, opening, span=None):
    """Is anything between the open fingers? Straight from the picture, whatever shape was measured: the space between the fingertips is drawn into it, in slices from one finger to
    the other, and an outline has to cover them. M: outlines found. -> share of the best 4 mm of it that is covered (what is really there covers all of its slices), or None if too little of it is in the picture
    span: only this part of the way from one finger to the other (metres)"""
    y = np.arange(.003, max(opening - .002, .008), .002); y = y if span is None else y[np.argsort(np.maximum(np.maximum(span[0] - y, y - span[1]), 0), kind="stable")[:max(4, int(((y >= span[0]) & (y <= span[1])).sum()))]]; y.sort(); X = np.stack(np.meshgrid([-.005, 0, .005], y, np.linspace(-.010, .006, 7), indexing="ij"), -1); q, _ = to_pixels(cam, H + X @ R.T, (hw := M[0].shape) if M else (480, 640))
    if not M: return None
    i = np.floor(q).astype(int); ok = (i >= 0).all(-1) & (i[..., 0] < hw[1]) & (i[..., 1] < hw[0]); i = np.clip(i, 0, [hw[1] - 1, hw[0] - 1]); n = ok.sum((0, 2)); use = n >= .4 * ok.shape[0] * ok.shape[2]
    if use.sum() < 3: return None
    return max(float(np.convolve(((m[i[..., 1], i[..., 0]] & ok).sum((0, 2)) / np.maximum(n, 1))[use], [.5, .5], "valid").max()) for m in M)


def seen_there(views, P, H, R, opening):
    """Will the thing be between the fingertips, by its measured shape P and by every picture taken? The shape is an upper limit, so a grip can look good on a part of it that is not
    there; one picture that shows the table in that place is enough to know. views: [(cam, outline together with what hides it, how far the hand is beside H for that camera)]
    -> the least share any picture shows covered of the space where the shape says it is; .3 if even the shape has nothing at the fingertips (then they would not close, see NEED)"""
    L = (P - H) @ R; y = L[(np.abs(L[:, 0]) < .008) & (L[:, 2] > -.012) & (L[:, 2] < .008) & (L[:, 1] > 0) & (L[:, 1] < opening), 1]
    return .3 if len(y) < 4 else min((f for f in (filled(c, [m], H + d, R, opening, (y.min(), y.max())) for c, m, d in views) if f is not None), default=1.)


# ---------------------------------------------------------------- the grip
def apart(R, T):
    """degrees between two hands; which of the two fingers is on which side makes no difference"""
    return min(float(np.degrees(np.arccos(np.clip((np.trace(R.T @ T @ np.diag(d)) - 1) / 2, -1, 1)))) for d in ((1., 1, 1), (-1., -1, 1)))


def marks(P, H, R, opening, tip=.008):
    """What decides whether a grip holds, measured on the shape for a hand at H, R that closes there (the grip chooser goes by the same things).
    -> dict: on: a finger comes down on it; touch: mm of finger over which both touch; high: mm the fingertips end above where they should reach
    (its middle, or 20 mm below its top); lean: degrees between the closing direction and its surface where the fingers meet it (world.lean)"""
    from world import lean, touch
    L = (P - H) @ R; N = L[(np.abs(L[:, 0]) < .04) & (L[:, 1] > -.03) & (L[:, 1] < opening + .03) & (L[:, 2] < tip) & (L[:, 2] > tip - .045)]; near = np.abs(N[:, 0]) < .008; low = near & (N[:, 2] < tip - .003); on = lambda a, b: (low & (N[:, 1] > a) & (N[:, 1] < b)).sum(); M = N[near & (N[:, 1] > -.002) & (N[:, 1] < opening + .002)]
    out = dict(on=bool(on(-BESIDE, -.002) > 4 or on(opening + .002, opening + BESIDE) > 4), touch=0., high=20., lean=90.)
    if len(M) < 6: return out
    both = touch(N, opening)[0]; lo, hi = np.percentile(M[:, 1], [2, 98]); tips = [(H + R @ [0, y, tip])[2] for y in (lo, hi)]; mid = H + R @ [0, (lo + hi) / 2, 0]; Q = P[np.linalg.norm(P[:, :2] - M.mean(0) @ R.T[:, :2] - H[:2], axis=1) < .02]; Q = Q if len(Q) > 5 else M @ R.T + H; top, bot = np.percentile(Q[:, 2], [97, 3])
    return dict(out, touch=both, lean=lean(N, opening), high=1e3 * max(0., max(tips) - max((top + bot) / 2, top - .020)))


def score(P, H, R, opening):
    """0 .. about .7: how well a grip from here holds, see HOLDS. 0 if a finger comes down on it or it is not between them"""
    m = marks(P, H, R, opening); return 0. if m["on"] or m["touch"] <= 0 else float(1 / (1 + np.exp(-np.dot(HOLDS, [1, min(m["touch"], 15.) / 15, min(m["high"], 15.) / 15, min(m["lean"], 45.) / 45]))))


AROUND = .008 * np.array([(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, .7), (0, 0, -.7)]), np.full(7, 1 / 7)         # where the thing may be beside where it is believed to be, and how likely


def sturdy(P, H, R, opening, odds=None):
    """the score a grip can be expected to have, over all the places the thing may be at: the grip that is good in most of them is the one to try"""
    P = P[np.linalg.norm(P - H, axis=1) < .1]; return float(np.dot([score(P + d, H, R, opening) for d in (odds or AROUND)[0]], (odds or AROUND)[1]))


def after_a_miss(P, H, R, opening, landed, odds=None):
    """A grip has failed: at which places would the thing have to be for that to happen? landed: a finger came down on it; else the fingers closed and did not get hold of it.
    -> (offsets, odds) for the next try. The thing may well be where it was believed to be, with a grip that was simply not good: that stays one of the possibilities"""
    if odds is None:
        a = np.radians(np.arange(0, 360, 45)); X = np.array([(0, 0, 0)] + [(r * np.cos(b), r * np.sin(b), 0) for r in (.006, .012) for b in a] + [(0, 0, .006), (0, 0, -.006)]); odds = X, np.exp(-.5 * (np.linalg.norm(X, axis=1) / .007) ** 2)
    X, w = odds; Q = P[np.linalg.norm(P - H, axis=1) < .1]; fits = np.array([(.9 if marks(Q + d, H, R, opening)["on"] else .15) if landed else 1 - .95 * score(Q + d, H, R, opening) for d in X]); w = w * fits; return X, w / w.sum()


def mend(places, H, R, opening, floor, tip=.008, rounds=3):
    """The small move of the open hand that raises the score most, over all places the thing may be at: across the fingers, beside them, a turn about its own axis, deeper; found step by step
    -> dict(score, move (x, y, z in the hand frame), turn (degrees), H, R); staying where it is counts as a move too"""
    c = H + R @ [0, opening / 2, 0]; Q = [P[np.linalg.norm(P - c, axis=1) < .085] for P in places]; seen = {}
    def rate(m):
        if m not in seen:
            x, y, z, g = m; a = np.radians(g); G = R @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.]]); o = np.array([0, opening / 2, 0]); X = H + R @ (o + np.array([x, y, z]) / 1e3) - G @ o; ok = not any(m) or min((X + G @ [0, k, tip])[2] for k in (0, opening)) >= floor
            s = float(np.mean([score(P, X, G, opening) for P in Q])) if ok else 0.; seen[m] = s - .02 * (abs(x) / 10 + abs(y) / 10 + z / 12 + abs(g) / 20) if ok else -1., dict(score=s, move=np.array([x, y, z]) / 1e3, turn=float(g), H=X, R=G)
        return seen[m][0]
    at = (0, 0, 0, 0)
    for _ in range(rounds):
        x, y, z, g = at; to = max([at] + [(v, y, z, g) for v in (-12, -8, -4, 0, 4, 8, 12)] + [(x, v, z, g) for v in range(-20, 21, 4)] + [(x, y, v, g) for v in (0, 6, 12)] + [(x, y, z, v) for v in (-40, -20, 0, 20, 40)], key=rate)
        if to == at: break
        at = to
    return seen[at][1]


# ---------------------------------------------------------------- after closing: lift a little and look
def came_along(m0, cam0, m1, cam1, hide, grip, reach=.05):
    """Has the thing come up with the hand? The camera sits on the hand, so the outline of what is held stays where it was in the picture; that of a thing left behind
    moves, and by how much is known. Only pixels near the fingers where the two would differ decide. Outlines and not colours, because the hand's shadow moves with the hand.
    m0, m1: its outline when the fingers had closed and a little higher; hide: the fingers in either picture; grip: the place between the fingertips at m0.
    -> True, False, or None if the pictures do not tell. A thin thing the fingers cannot feel shows here too"""
    o = moved_with(m0, cam0, m1, cam1, hide, grip, reach); o = o if o["same"] is not None else moved_with(m0, cam0, m1, cam1, hide, grip, 2 * reach)
    if o["same"] is None: return None
    if o["same"] < .7 or o["n"] >= 60 and o["along"] < .25: return False
    return True if o["same"] > .85 and o["n"] >= 60 and o["along"] > .75 else None


def moved_with(m0, cam0, m1, cam1, hide, grip, reach):
    """-> dict: along: share of the deciding pixels that say it came along; n: how many decide; same: how much of the outline near the fingers is as it was (1 = all), None: hardly any of it is seen"""
    hw = m0.shape; R0, R1 = np.asarray(cam0["R"]), np.asarray(cam1["R"]); n = R0[:, 2]; v, u = np.mgrid[0:hw[0]:2, 0:hw[1]:2].reshape(2, -1)
    ray = np.c_[(u + .5 - hw[1] / 2) / cam1["f"], -(v + .5 - hw[0] / 2) / cam1["f"], -np.ones(len(u))] @ R1.T; X = cam1["t"] + ray * (((grip - cam1["t"]) @ n) / np.minimum(ray @ n, -1e-3))[:, None]      # as if all of it were as far away as the fingertips
    q, _ = to_pixels(cam0, X, hw); i = np.floor(q).astype(int); ok = (np.linalg.norm(X - grip, axis=1) < reach) & (i >= 0).all(1) & (i[:, 0] < hw[1]) & (i[:, 1] < hw[0]) & ~hide[v, u]; i = np.clip(i, 0, [hw[1] - 1, hw[0] - 1]); ok &= ~hide[i[:, 1], i[:, 0]]
    held, left, now = m0[v, u], m0[i[:, 1], i[:, 0]], m1[v, u]; both = (held | now) & ok; same = float((held & now)[both].mean()) if both.sum() > 60 else None; ok &= held != left; return dict(along=float((now == held)[ok].mean()) if ok.any() else .5, n=int(ok.sum()), same=same)
