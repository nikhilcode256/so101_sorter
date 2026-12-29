"""Both cameras -> lines of sight for the belief. The newest picture of each camera is looked at once; its joints are those at the moment it was taken."""
import cv2
import numpy as np

from live.armsight import ARM, FLIP, moved
from live.belief import PHONE, PHONES, WRIST
from live.rims import rims
from live.view import CAM_F, CAM_R, CAM_T

SURE = .25                                                                  # chance that an answer is right above which it is told to the belief
RIGHT = (1., 1.3), (1.1, .5), (.9, .4), (.7, -.5)                           # how often the eye is right when it says `here`, in a world it was not trained in (log odds: a line for phone and cubes, phone and bins, hand and cubes, hand and bins)
NEAR = np.array([.56, .54, .14, -.34, -1.81])                               # how often a bin's outline is right: by what rims() says, what the eye says about the same bin (log odds), how far apart the two put it, how exact the place is (logs). Fitted in the drawn world
CAMERA = .003                                                               # m: doubt about every place for reasons that are not in the picture (joints, late pictures)
WIDE = (1., 1., 1.9, 1.)                                                    # the eye's doubts about far cubes, near cubes, far bins and near bins times this: what real pictures and the other simulator asked for

GROWN, AHEAD, FEW, LIES = 3, .03, 3, .6                                     # what the arm hides: its drawn outline grown by so many pixels (of 320), where it is so much nearer than the thing (m); so few cells (of 160 x 120) that a thing shows beside it are none; share of the drawn arm that the eye must take for arm too, or the outline is not believed


FAINT = 16.                                                                 # grey levels between the bright and the dark parts of a picture, noise averaged away: with less there is nothing to see in it. When the light in the room went out the hand's camera gave 8 to 12, else 60 to 180


def blind(rgb):
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (80, 60), interpolation=cv2.INTER_AREA); a, b = np.percentile(g, (5, 95)); return b - a < FAINT


class Eyes:
    """source.frame("phone" | "wrist") -> None or something with .t (when it was taken) and .rgb(); eye: live/eye.py; phone: dict(R, t, f), as found at the start"""
    beside = True                                                           # answers without anything to see beside the arm are withdrawn (False: as before, for comparing)

    def __init__(self, source, eye, phone, sight=None):
        """sight: live/armsight.py, finds the phone's place from the arm's own outline while the arm works"""
        self.src, self.eye, self.phone, self.sight, self.t, self.last, self.knocks = source, eye, phone, sight, dict(phone=-1., wrist=-1.), {}, 0

    def new(self, at, hand, tz, b=None):
        """at(t): joints at time t; hand(joints): place and rotation of the hand; b: the belief. -> what Belief.picture wants, one entry per new picture; arm: what Belief.outline wants"""
        out = []
        for cam, name in ((PHONE, "phone"), (WRIST, "wrist")):
            f = self.src.frame(name)
            if f is None or f.t <= self.t[name]: continue
            self.t[name] = f.t; m = at(f.t); x, R, _ = hand(m); C = self.phone if cam == PHONE else dict(R=R @ CAM_R, t=x + R @ CAM_T, f=CAM_F); D = dict(C if cam == WRIST or b is None else moved(C, b.y[PHONES]), sd=CAMERA); rgb = f.rgb()
            if cam == WRIST and blind(rgb): continue          # in mere noise the eye finds whatever it likes
            seen = self.eye.look(rgb, cam=D, tz=tz)
            if cam == PHONE and self.sight is not None and self.beside: seen = unhidden(seen, self.eye.seg[0], *self.drawn(m, D), D)
            if cam == PHONE: self.eye_phone = np.array(self.eye.seg[0])          # what the quick eye took every cell for: for the second opinion
            if cam == WRIST: self.eye_wrist = np.array(self.eye.seg[0])          # for the page only
            self.last[name] = (f, D, seen); arm = None          # C: the camera as told at the start, D: as believed now
            near = rims(self.eye.seg[0], seen, D, tz, known(b), rgb) if cam == WRIST and b is not None else {}          # seen from close by a bin fills the picture: its outline tells more than the eye's one point
            if cam == PHONE and self.sight is not None and b is not None:
                if b.knocks != self.knocks: self.knocks = b.knocks; self.sight.poses.clear()          # the phone has been moved: all poses are new again
                arm = self.sight.measure(self.eye.seg[0], m, C, b.y[PHONES], b.P[np.ix_(PHONES, PHONES)], rgb=rgb)
            out.append(dict(cam=cam, t=f.t, hand=(x, R), shows=shows(self.eye.seg[0], D, cam), arm=arm, axis=np.asarray(C["R"], float)[:, 2] if cam == PHONE else None, **lines(seen, C, D, cam, near, tz)))
        return out

    def drawn(self, m, C):
        """the arm in this pose as the phone C sees it: how far away it is in every cell (m, inf: not there), exactly and grown a little (cables, late pictures, play of the joints)"""
        from arm_model import jaw_rad
        D, Z = self.sight.sil.render(np.append(m[:5], jaw_rad(100 * m[5])), np.asarray(C["R"], float) @ FLIP, np.asarray(C["t"], float), float(C["f"]), 240, True); Z = np.where(D, Z, np.inf).astype(np.float32); return Z[::2, ::2], cv2.erode(Z, np.ones((2 * GROWN + 1,) * 2, np.uint8), borderValue=np.inf)[::2, ::2]


def unhidden(seen, seg, Z, near, C):
    """the arm's own parts can look like a thing (a blue motor holder like a blue cube). Where the arm stands before a thing the picture says nothing about it, neither for it nor against it. So an answer that lies
    on the arm stays only if the thing itself shows beside the arm: a cube in the fingers or a bin half behind them does. What is withdrawn is unknown, not absent: its cells become arm in seg (120, 160).
    Z, near: Eyes.drawn(); C: the phone"""
    there = np.isfinite(Z)
    if there.sum() < 60 or (seg[there] == ARM).mean() < LIES: return seen
    out = []; R, t = np.asarray(C["R"], float), np.asarray(C["t"], float)
    for o in seen:
        hides = near < float((o["place"] - t) @ R[:, 2]) - AHEAD; u = np.asarray(o["uv"], float) / 4; x, y = int(np.clip(u[0], 0, 159)), int(np.clip(u[1], 0, 119))
        if hides[y, x]:
            b, a = np.nonzero(seg == o["i"] + 1); own = np.hypot(a + .5 - u[0], b + .5 - u[1]) < max(.75 * o["px"], 16.) / 4; b, a = b[own], a[own]; behind = hides[b, a]
            if (~behind).sum() < FEW: seg[b[behind], a[behind]] = ARM; continue
        out.append(o)
    return out


def known(b):
    """what the belief b knows about each bin, as rims() wants it"""
    return [dict(place=b.est[3 + i], cov=b.P[9 + 3 * i:11 + 3 * i, 9 + 3 * i:11 + 3 * i], r=b.br[i], r_sd=np.sqrt(b.P[31 + i, 31 + i]), h=b.bh[i], h_sd=np.sqrt(b.high_var[i]), square=b.sq[i]) for i in range(3)]


def right(o, cam):
    """chance that this answer of the eye is right"""
    a, b = RIGHT[2 * cam + (o["i"] > 2)]; h = min(max(o.get("here", o["p"]), 1e-3), 1 - 1e-3); return min(1 / (1 + np.exp(-a * np.log(h / (1 - h)) - b)), .998)


def lines(seen, C, D=None, cam=PHONE, near={}, tz=0.):
    """answers of the eye -> directions with doubts, as if the camera stood where it was told to be (C), though the eye used the better place D. near: answers of rims(), which count more than the eye's"""
    S = [o for o in seen if right(o, cam) > SURE and o["i"] - 3 not in near]
    if near: return outlined(lines(S, C, D, cam), {o["i"]: o for o in seen}, D or C, near, tz)
    e = np.asarray(C["t"], float); k = len(S)
    if not k: return dict(eye=e, way=np.zeros((0, 3)), things=[], sd=np.zeros(0), size=np.zeros(0))
    uv = np.array([o["uv"] for o in S], float); d = np.c_[(uv - [320., 240.]) / C["f"], np.ones(k)] @ np.asarray(C["R"], float).T; n = d / np.linalg.norm(d, axis=1)[:, None]; W = np.array([o["place"] for o in S]) - np.asarray((D or C)["t"], float); L = np.linalg.norm(W, axis=1); V = np.array([np.trace(o["cov"]) - u @ o["cov"] @ u for o, u in zip(S, W / L[:, None])]) / 2; none = lambda v: np.nan if v is None else v  # noqa: E731
    return dict(eye=e, way=n, things=[o["i"] for o in S], sd=np.sqrt(np.maximum(V, 1e-7)) + .001, size=np.array([o["size"] for o in S]) / L, size_sd=np.array([min(o["size_sd"] / max(o["size"], 1e-4), .5) for o in S]), high=np.array([none(o["height"]) if cam == PHONE else np.nan for o in S], float), high_sd=.2, yaw=np.array([none(o["yaw"]) for o in S], float), square=np.array([none(o.get("square")) for o in S], float), sure=np.array([right(o, cam) for o in S]))


def outlined(L, eye, C, near, tz):
    """L: lines(); near: places of the bins by their outlines, with their own doubts -> L with these added"""
    k = len(L["things"]); I = [3 + i for i in near]; n = len(I); P = np.array([[*near[i]["xy"], tz] for i in near]); V = P - np.asarray(C["t"], float); far = np.linalg.norm(V, axis=1); o = [eye.get(i, {}) for i in I]; get = lambda key, bad=np.nan: np.array([bad if q.get(key) is None else q[key] for q in o], float)  # noqa: E731
    if not k: L = dict(L, size_sd=np.zeros(0), high=np.zeros(0), high_sd=.2, yaw=np.zeros(0), square=np.zeros(0), sure=np.zeros(0))
    raw = np.array([near[i]["cov"] for i in near]); apart = np.linalg.norm(np.array([q["place"] if q else p for q, p in zip(o, P)], float)[:, :2] - P[:, :2], axis=1); logit = lambda p: np.log(np.clip(p, 1e-3, .999) / (1 - np.clip(p, 1e-3, .999))); true = 1 / (1 + np.exp(-NEAR @ np.stack([np.ones(n), logit(np.array([near[i]["right"] for i in near])), logit(get("here", .01)), np.log(np.clip(apart, .003, .3) / .02), np.log(np.clip(np.sqrt(np.trace(raw, axis1=1, axis2=2) / 2), .002, .06) / .008)])))  # noqa: E731
    cov = raw + np.eye(2) * CAMERA**2; size, there = get("size", .05), np.array([right(q, WRIST) if q else 0. for q in o]) > SURE          # how large it is the outline does not say: it was told
    return dict(L, way=np.r_[L["way"], V / far[:, None]], things=[*L["things"], *I], sd=np.r_[L["sd"], np.sqrt(np.trace(cov, axis1=1, axis2=2) / 2)], cov=np.r_[np.full((k, 2, 2), np.nan), cov], size=np.r_[L["size"], size / far], size_sd=np.r_[L["size_sd"], np.where(there, np.minimum(get("size_sd", .02) / np.maximum(size, 1e-4), .5), 9.)],
                high=np.r_[L["high"], np.full(n, np.nan)], yaw=np.r_[L["yaw"], np.full(n, np.nan)], square=np.r_[L["square"], [np.nan if near[i]["square"] is None else near[i]["square"] for i in near]], sure=np.r_[L["sure"], true])


class shows:
    """what the eye takes each part of the picture for, as Belief.picture wants it: places on the table -> 0 bare table, 1..6 one of the things, 7 the arm, 8 something else, 9 outside the picture"""
    def __init__(self, seg, C, cam): self.seg, self.R, self.e, self.f, self.cam = np.asarray(seg), np.asarray(C["R"], float), np.asarray(C["t"], float), float(C["f"]), cam

    def __call__(self, P):
        v = (P - self.e) @ self.R; z = np.maximum(v[:, 2], 1e-3); u, w = 320 + self.f * v[:, 0] / z, 240 + self.f * v[:, 1] / z; ok = (v[:, 2] > .02) & (u > 12) & (u < 628) & (w > 12) & (w < 468); code = np.full(len(P), 9); code[ok] = self.seg[(w[ok] / 4).astype(int), (u[ok] / 4).astype(int)]
        if self.cam == WRIST: code[ok & (np.abs(u - 310) < 215) & (w > 330)] = 7          # the fingers
        return code
