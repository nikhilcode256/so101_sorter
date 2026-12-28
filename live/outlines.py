"""Where is every thing NOW? Outlines at camera rate, from a camera that does not move.

SAM 3 says what is what, but its answer is 0.4 to 5 s old when it comes. This file carries its outlines through the pictures in between, on the CPU, some 10 ms per picture.
Nothing about cubes, bowls, table, light or room is known beforehand: everything is learned from SAM's outlines and from the pictures of this very scene.

  eye = Eye(arm=f)                      f(joints) -> bool mask of the arm in the picture (see armcloud.py). Without it the arm is only 'something else':
                                        a thing of the arm's colour can be lost to it, and most of what the arm covers is judged wrongly
  eye.feed(rgb, t, joints)              every picture of the camera, as it comes; t = when it was taken (s), joints = the reading at that time or None
  eye.feed_slow_answer(t, things, arm)  SAM's answer about the picture taken at t: [dict(name=..., mask=bool HxW, score=...)], arm = SAM's mask of the arm if it was asked for. May come from another thread
  eye.latest() -> {name: dict(outline   (n, 2) px, the whole outline as far as it was ever seen, also where something covers it
                              middle    (x, y) px of that outline
                              confidence  how often a place with these signs was right (within a quarter of the thing's size) in made movies with exact truth
                                        (.95 and more: right in 98 to 100 % everywhere it was tried; .85 to .95: 97 % on the table it was made on, only 67 to 81 % elsewhere)
                              state     'seen': it is there. 'hidden': something is in front, the place is the last known one. 'away': the place shows what lies behind it, so it has gone, nobody knows where
                              hidden    share of it that something covers (0..1)
                              age       s since it was last seen
                              leap      it was found somewhere else by its colours and SAM has not confirmed that yet
                              cut       share of its rim along which SAM's outline ended at something else: the outline may be only a part
                              v, clear  evidence now as a share of that in SAM's own picture; and that in SAM's picture, in nats per pixel (under 1: hardly to be told from what is round it)
                              size, t)}

How a pixel is judged. Three explanations compete for every pixel in and round an outline: the thing itself (it looks exactly as it did in SAM's picture, or has the colours of that part of
the thing); what is behind it (the scene's memory = the last quiet picture of every pixel, in light or in shadow; the colours round the thing; another known thing that lies behind); something
else in front (arm, hand, cable, another known thing in front). The balance of the first two says how sure the thing is here, the third how much of it is hidden. The place with the best balance
wins: first the old place, then where it was heading, then near by, then the whole picture. Who is in front of whom is taken from SAM's masks, or from whose look the shared pixels have.
Covered is not gone: a thing that stood somewhere has left only if that place, as far as it can be seen, shows what lies behind it; until then a doubtful sight elsewhere does not count, and what
still looks there exactly as it did is still there. Once its place has been seen empty it must be somewhere: then a place that shows something new since it was last seen, of its size and nearest to its
colours, is enough, although light and shade have changed them, and its look is learned anew there.
SAM's late answer is judged with the picture it is about (the last seconds are kept) and then brought to the present: to the same place, to where our own eye has followed the thing, or picture by
picture. An answer that shows only a part of a thing (something was in front) does not replace the whole outline; when more of a thing comes out than SAM saw, the outline grows.
All of it is measured against the balance in SAM's own picture (= 1), so the limits below mean the same for a clear thing on a plain table and for a faint one on a patterned one.

What it cannot do: tell two things of the same look apart when they cross behind something; see a thing without contrast to what is round it (it says 'hidden' or keeps the place); follow a thing
that turns another side to the camera for long without a new answer of SAM; work with a camera that moves.
"""
import threading
import time
from collections import deque

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

# ---- choices. No measurement of a room, a cube or a bowl is among them, but they were tried out on made movies and on 26 public recordings (report: what is still tuned)
WORK = 40          # px: things are looked at in a size of 20 to 40 px, whatever their size in the picture
EXACT = 100.       # how much more a pixel says that looks exactly as before than one that could have any colour
CAP = 60.          # no colour alone says more than this for or against anything
SHADE = 8.         # the same for a pixel of the background that only got darker or lighter
ROUND = 2.         # the colours round a thing in SAM's picture say at most this much for 'background' farther away, where the scene's memory knows what lies behind
TOL = .05          # brightness and colour of an unmoved surface may differ by this share (JPEG, small shadows) besides the camera's noise, which is measured
PART = .1          # what a colour of the thing still counts where another part of the thing should be (it may have turned)
STAY = .3          # share of the evidence in SAM's picture that is enough to believe that a thing is still where it was, for the part of it that nothing covers
LEAST = .15        # a thing of which less than this share is open to the eye is called hidden
NEAR, FAR = .40, .55  # share of the evidence of its colours that a new place needs: near by, anywhere (.2 more as long as its old place shows no background)
LOW = .35, .25     # the same for a thing whose old place has been seen empty, at a place that shows something new; and if that lies still and has the size of the thing
QUIET = .7         # s without change before a pixel goes into the scene's memory
KEEP = 4.          # s of pictures kept for late answers
OUT = (0, 1, 1, -1)  # (thing, behind it, something else, arm; -1 = not in the picture) outside of the picture: nothing is seen there, and a thing does not go there for nothing

_NR, _NY = 28, 10; NB = _NR * _NR * _NY; F32 = np.float32


def _colour_code():
    """6 bits of R, G, B -> bin of hue-and-saturation (shares of red and blue, steady under more or less light) and brightness"""
    v = np.arange(64) * 4 + 2.; R, G, B = np.meshgrid(v, v, v, indexing="ij"); s = R + G + B + 36; f = lambda x: np.clip((x - .05) / .85 * _NR, 0, _NR - 1).astype(np.int32)  # noqa: E731
    return (np.clip((R + G + B) / 765 * _NY, 0, _NY - 1).astype(np.int32) * _NR * _NR + f((R + 12) / s) * _NR + f((B + 12) / s)).ravel().astype(np.int32)


CODE = _colour_code()


def bins(rgb):
    p = (rgb >> 2).astype(np.int32); return CODE.take((p[..., 0] << 12) | (p[..., 1] << 6) | p[..., 2])


def colours(b, paint=0.):
    """bins of some pixels -> how much more often than by chance each colour occurs, blurred by the width of noise and shading. paint: share given to the same paint in any light"""
    h = np.bincount(b, minlength=NB).astype(F32).reshape(_NY, _NR, _NR); h = gaussian_filter(h, (1.2, .8, .8), mode="nearest")
    if paint: h = (1 - paint) * h + paint * gaussian_filter1d(h, 3., axis=0, mode="nearest")
    return np.minimum(h * (NB / max(1, len(b))), CAP).ravel().astype(F32)


class Pic:
    """one picture in three sizes, brought to the light of the scene's memory"""
    __slots__ = ("t", "lev", "arm", "_a", "_b", "say")

    def __init__(self, rgb, t, gain, arm):
        self.t, self.arm, self._a, self._b, self.say = t, arm, {0: arm}, {}, {}
        if np.abs(gain - 1).max() > .01: rgb = cv2.LUT(rgb, np.clip(np.arange(256)[:, None] / gain[None], 0, 255).round().astype(np.uint8).reshape(1, 256, 3))
        half = cv2.resize(rgb, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); self.lev = rgb, half, cv2.resize(half, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)

    def armat(self, k):
        if k not in self._a: self._a[k] = cv2.resize(self.arm, self.lev[k].shape[1::-1], interpolation=cv2.INTER_NEAREST)
        return self._a[k]

    def code(self, k, y0, y1, x0, x1):
        """colour bins of a piece; the small sizes are done once for all things"""
        if k == 0: return bins(self.lev[0][y0:y1, x0:x1])
        if k not in self._b: self._b[k] = bins(self.lev[k])
        return self._b[k][y0:y1, x0:x1]


def warp(im, k, c, A, uv0, wh, flags=cv2.INTER_LINEAR, border=cv2.BORDER_REPLICATE, o=(0, 0), value=0):
    """the window (w, h) of a thing at c (full px), turned and scaled by A, out of level k of a picture (or out of a piece of it that begins at o)"""
    s = 2. ** -k; x, y = (c[0] + .5) * s - .5 - o[0], (c[1] + .5) * s - .5 - o[1]; u, v = uv0; Q = np.array([[A[0, 0], A[0, 1], x - A[0, 0] * u - A[0, 1] * v], [A[1, 0], A[1, 1], y - A[1, 0] * u - A[1, 1] * v]])
    return cv2.warpAffine(im, Q, wh, flags=flags | cv2.WARP_INVERSE_MAP, borderMode=border, borderValue=value)


class Thing:
    """what SAM showed (or what was drawn anew since), and how to know it again"""

    def __init__(self, name, mask, pic, others, scene, score=1., old=None, whole=None):
        self.name, self.score, self.since = name, score, pic.t; ys, xs = np.nonzero(mask); self.area = len(xs); self.size = float(np.sqrt(self.area)); self.k = k = int(np.clip(np.ceil(np.log2(self.size / WORK)), 0, 2)); s = 2. ** -k; self.s = self.size * s
        self.c = self.born = np.array([xs.mean(), ys.mean()]); self.c0 = self.c if old is None else old.c0; self.A = np.eye(2); whole = whole if old is None else old.whole; self.cut = _cut(mask, others, pic.arm, xs, ys, 1 << k)
        pad = 3 + max(.38, 1.1 * np.sqrt(whole) / self.size - 1 if whole else .9 * (self.cut > .5)) * self.s; x0, y0 = (xs.min() - self.c[0]) * s - pad, (ys.min() - self.c[1]) * s - pad
        w, h = int(np.ceil((np.ptp(xs) + 1) * s + 2 * pad)), int(np.ceil((np.ptp(ys) + 1) * s + 2 * pad)); self.uv0, self.wh = np.array([-x0, -y0]), (w, h); near = cv2.INTER_NEAREST; const = cv2.BORDER_CONSTANT
        soft = mask.astype(F32); soft = warp(cv2.resize(soft, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if k else soft, k, self.c, self.A, self.uv0, self.wh, border=const); out = warp(np.ones(pic.lev[k].shape[:2], np.uint8), k, self.c, self.A, self.uv0, self.wh, near, const) == 0
        full = lambda m: warp(m.astype(np.uint8), 0, self.c, self.A / s, self.uv0, self.wh, near) > 0  # noqa: E731
        I = soft > .5; far = cv2.distanceTransform((~I).astype(np.uint8), cv2.DIST_L2, 3); I &= ~out; armed = full(pic.arm) if pic.arm is not None else np.zeros_like(I); G = (far > 1.5) & (far < 2.5 + .28 * self.s) & ~out; front = armed | (full(others) if others is not None else False)
        G = G & ~armed if (G & ~armed).sum() > .3 * G.sum() else G; self.In, self.Ring = I, G; P = warp(pic.lev[k], k, self.c, self.A, self.uv0, self.wh); self.T = P.astype(F32)
        g = cv2.cvtColor(P, cv2.COLOR_RGB2GRAY); edge = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(F32); self.W = (1. / (3 * (scene.noise ** 2 + 4. + (TOL * self.T.mean(-1)) ** 2 + (.25 * edge) ** 2))).astype(F32)
        r = max(1, round(.06 * self.s)); e = np.ones((2 * r + 1,) * 2, np.uint8); self.lo, self.hi = cv2.erode(P, e).astype(F32), cv2.dilate(P, e).astype(F32); self.Wp = (1. / (3 * (8. + .15 * self.T.mean(-1)) ** 2)).astype(F32)      # the colours found near this place on the thing
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); q = max(cs, key=len)[:, 0].astype(float); self.pts = q[::max(1, len(q) // 60)] - self.c
        b = bins(P); r = G & ~front; r = r if r.sum() > 20 else G if G.any() else ~I; core = cv2.erode(I.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; core = core if core.sum() > 12 else I
        self.whole = self.area if self.cut <= .1 else whole      # its size in the picture when nothing cut it off, as far as known
        self.Hob, self.Hbg = colours(b[core], .3), colours(b[r], .3); self.nI, self.nG = max(1, int(I.sum())), max(1, int(G.sum())); self.wt = I.astype(F32) - .5 * self.nI / self.nG * G; self.If = np.ascontiguousarray(I.astype(F32) / self.nI); self.fresh = 0
        if old is not None: self.Hob = .5 * self.Hob + .5 * old.Hob; self.vel, self.tseen, self.votes, self.miss, self.claim, self.small, self.since = old.vel, old.tseen, old.votes, old.miss, old.claim, 0, old.since
        else: self.vel, self.tseen, self.votes, self.miss, self.claim, self.small = np.zeros(2), pic.t, 1, 0, None, 0
        self.leap = None if old is None else old.leap                      # when it was found somewhere else by its colours, as long as SAM has not said that this was right
        self.home, self.v, self.hidden, self.t, self.state, self.lost, self.still, self.K = self.c, 1., 0., pic.t, "seen", 0, None, {}; self.odd, self.base = 0, (self.c, self.A)      # base: the last place where it stood in plain sight, as long as nobody has seen that place empty
        scene.own(self); R = scene.explain(self, pic, k, self.box(pic, self.c, 0, k)); a = self.judge(pic, self.c, self.A, R); self.ref, self.con0, self.full = max(a["S"], 1e-3), a["con"], max(.2, a["ob"]); Q = warp(R[0], k, self.c, self.A, self.uv0, self.wh, border=const, o=R[1], value=OUT)
        self.col = max(float((np.log((Q[..., 0] + Q[..., 2]) / (Q[..., 1] + Q[..., 2])) * self.wt).sum()), .05 * self.ref)             # the evidence of its colours alone: all that a new place can show

    # ---- how well does the picture agree with 'the thing is at c'?
    def judge(self, pic, c, A, R):
        """S: evidence; con: what speaks against it (background inside the outline, the thing's look just outside); ob, bg, ot: shares of the outline that show the thing, what is behind it, something else;
        same: share that looks exactly as in SAM's picture; U: evidence for choosing between places, where the exact look counts more"""
        P = warp(pic.lev[self.k], self.k, c, A, self.uv0, self.wh); Q = warp(R[0], self.k, c, A, self.uv0, self.wh, border=cv2.BORDER_CONSTANT, o=R[1], value=OUT); d = (P := P.astype(F32)) - self.T; ob, bg, ot, arm = Q[..., 0], Q[..., 1], Q[..., 2], Q[..., 3]; r = np.maximum(np.maximum(P - self.hi, self.lo - P), 0)
        inside, arm = 1 + np.minimum(arm, 0), np.maximum(arm, 0); same = np.exp(-.5 * np.einsum("ijk,ijk->ij", d, d) * self.W) * inside * (1 - .9 * arm); ob = ob * np.where(self.In, PART + (1 - PART) * np.exp(-.5 * np.einsum("ijk,ijk->ij", r, r) * self.Wp), 1.) + EXACT * same; free = 1 - .5 * arm; q = np.log((ob + ot) / (bg + ot)) * self.wt * free; f = free * self.If / (ob + bg + ot)
        S, o, b, e = float(q.sum()), float(np.vdot(ob, f)), float(np.vdot(bg, f)), float(np.vdot(same, self.If)); return dict(S=S, U=S + 2 * self.nI * e, con=.5 * (float(np.abs(q).sum()) - S), ob=o, bg=b, ot=1 - o - b, same=e, c=np.asarray(c, float), A=A)

    def holds(self, a):
        """does the picture show the thing there?"""
        open = 1 - a["ot"]; return open > LEAST and (a["same"] > .5 * open or a["same"] > STAY * open and a["S"] > .1 * open * self.ref or a["S"] > STAY * open * self.ref and (a["ob"] > a["bg"] or a["S"] > .5 * self.ref))

    def stays(self, a, b):
        """is b no better than a, the place where it was? What is covered is not moved about, and what looks exactly as before at its old place, with nothing that speaks against it, has not moved"""
        return self.holds(a) and (b["U"] < a["U"] + (.03 + .15 * a["ot"]) * max(self.ref, 3. * self.nI) or a["same"] > max(.2, b["same"]) or (a["same"] > .4 * (1 - a["ot"]) and a["con"] < self.con0 + .03 * self.ref))

    def box(self, pic, c, reach, k):
        """piece of the picture at level k that holds the thing's window anywhere within reach (full px) of c"""
        s = 2. ** -k; H, W = pic.lev[k].shape[:2]; w, h = (np.array(self.wh) * 2. ** (self.k - k) * .5 + 2 + reach * s); x, y = (np.asarray(c) + .5) * s; x0, y0, x1, y1 = int(max(0, x - w)), int(max(0, y - h)), int(min(W, x + w + 1)), int(min(H, y + h + 1)); return None if x1 - x0 < 4 or y1 - y0 < 4 else (x0, y0, x1, y1)

    def better(self, pic, a, R, step=1., turn=False, least=.25):
        """the best place near a: steps in four directions, halved until they no longer matter; then small turns and changes of size"""
        s = 2. ** self.k
        while step >= least:
            for d in ((step, 0), (-step, 0), (0, step), (0, -step)):
                b = self.judge(pic, a["c"] + np.array(d) * s, a["A"], R)
                if b["U"] > a["U"]: a = b; break
            else:
                if turn and step <= 1.:
                    for f in (_turn(.12 * step), _turn(-.12 * step), np.eye(2) * (1 + .05 * step), np.eye(2) / (1 + .05 * step)):
                        B = f @ a["A"]
                        if not .85 < np.sqrt(abs(np.linalg.det(B))) < 1.18: continue
                        b = self.judge(pic, a["c"], B, R)
                        if b["U"] > a["U"] + .01 * self.ref: a = b; break
                step *= .5
        return a

    def places(self, pic, scene, c, reach, k, most=3):
        """the evidence of its colours for every place within reach of c -> the best of them [(share of what SAM's picture had, c)]"""
        q = self.box(pic, c, reach, k)
        if q is None: return []
        s = 2. ** -k; m, (x0, y0) = scene.explain(self, pic, k, q); K, off = self.kernel(k); kh, kw = K.shape; L = np.log((m[..., 0] + m[..., 2]) / (m[..., 1] + m[..., 2])); L = cv2.copyMakeBorder(L, kh // 2, kh // 2, kw // 2, kw // 2, cv2.BORDER_CONSTANT, value=0.)
        R = cv2.matchTemplate(L, K, cv2.TM_CCORR); out = []; unit = self.col / self.nI
        for _ in range(most):
            _, v, _, (x, y) = cv2.minMaxLoc(R)
            if v <= .15 * unit: break
            dx, dy = _peak(R, x, y); out.append((v / unit, (np.array([x + dx + x0 + (0 if kw % 2 else -.5), y + dy + y0 + (0 if kh % 2 else -.5)]) + off + .5) / s - .5)); cv2.circle(R, (x, y), int(max(2, .5 * self.size * s)), -1e9, -1)
        return out

    def kernel(self, k):
        """+ inside the outline, - in the ring round it, at level k; and from the middle of that window to the middle of the thing"""
        if k not in self.K:
            q = 2. ** (self.k - k); I, G = self.In.astype(F32), self.Ring.astype(F32); w, h = self.wh; A = np.diag([1 / q, 1 / q]); w2, h2 = int(np.ceil(w * q)), int(np.ceil(h * q)); mid = np.array([(w2 - 1) / 2, (h2 - 1) / 2])
            if q != 1: Q = np.c_[A, np.array([(w - 1) / 2, (h - 1) / 2]) - A @ mid]; I, G = (cv2.warpAffine(cv2.blur(x, (int(1 / q),) * 2) if q < 1 else x, Q, (w2, h2), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for x in (I, G))
            self.K[k] = (I / max(I.sum(), 1e-6) - .5 * G / max(G.sum(), 1e-6)).astype(F32), (self.uv0 - np.array([(w - 1) / 2, (h - 1) / 2])) * q
        return self.K[k]

    def redraw(self, pic, a, R):
        """SAM saw only a part of it, the rest has come out since: what clearly looks like the thing round the best place is added. -> mask of the whole picture or None"""
        Q = warp(R[0], self.k, a["c"], a["A"], self.uv0, self.wh, border=cv2.BORDER_CONSTANT, o=R[1], value=OUT); ob, bg, ot = Q[..., 0], Q[..., 1], Q[..., 2]; e = cv2.GaussianBlur(np.log((ob + ot) / (bg + ot)), (0, 0), .8)
        N = ((e > .7) & (Q[..., 3] < .5) | self.In).astype(np.uint8); N = cv2.morphologyEx(N, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, lb, st, _ = cv2.connectedComponentsWithStats(N, connectivity=4)
        if n < 2: return None
        j = 1 + int(np.argmax([(lb[self.In] == i).sum() for i in range(1, n)])); N = (lb == j).astype(np.uint8); cs, _ = cv2.findContours(N, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); q = max(cs, key=len); N[:] = 0; cv2.fillPoly(N, [q], 1); m = N > 0; r = m.sum() / self.nI
        if not 1.12 < r < (1.25 * self.whole / self.area if self.whole else 2.5 if self.cut <= .5 else 7.) or m.sum() < .78 * cv2.contourArea(cv2.convexHull(q)) or float(e[m].sum() - e[self.In].sum()) < .1 * self.col or (m[[0, -1]].sum() + m[:, [0, -1]].sum()) > .15 * len(q): return None
        s = 2. ** self.k; p = (((q[:, 0] - self.uv0) @ a["A"].T) * s + a["c"]).round().astype(np.int32); M = np.zeros(pic.lev[0].shape[:2], np.uint8); cv2.fillPoly(M, [p], 1); return M > 0

    def outline(self): return self.c + self.pts @ self.A.T

    def snap(self): return dict(c=self.c.copy(), A=self.A.copy(), v=self.v, hidden=self.hidden, state=self.state, pts=self.pts)


def _cut(mask, others, arm, xs, ys, r):
    """share of the rim of SAM's outline along which it ended at something else"""
    q = np.s_[max(0, ys.min() - 3 * r):ys.max() + 3 * r + 1, max(0, xs.min() - 3 * r):xs.max() + 3 * r + 1]; m = mask[q]; rim = (cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * r + 1,) * 2)) > 0) & ~m; f = np.zeros_like(rim)
    if others is not None: f |= others[q] > 0
    if arm is not None: f |= arm[q] > 0
    return float((f & rim).sum() / max(1, rim.sum()))


def _turn(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s], [s, c]])


def _peak(R, x, y):
    """where the top lies between the pixels"""
    h, w = R.shape; f = lambda a, b, c: 0. if (d := a - 2 * b + c) >= -1e-9 else float(np.clip(.5 * (a - c) / d, -.5, .5))  # noqa: E731
    return (f(R[y, x - 1], R[y, x], R[y, x + 1]) if 0 < x < w - 1 else 0.), (f(R[y - 1, x], R[y, x], R[y + 1, x]) if 0 < y < h - 1 else 0.)


class Scene:
    """the last quiet picture of every pixel (half size), and whose pixel it was"""

    def __init__(self): self.M, self.names, self.any, self.noise, self.things, self.Harm, self.tarm, self.order, self.world = None, [], np.ones(NB, F32), 2., {}, None, -9., {}, np.zeros(NB, F32)

    def start(self, pic, arm):
        h, w = pic.lev[1].shape[:2]; self.M = pic.lev[1].copy(); self.owner = np.zeros((h, w), np.uint8); self.last, self.calm, self.tlast = self.M.copy(), np.zeros((h, w), F32), pic.t; self.small = None; self.old, self.oldown, self.news = self.M.copy(), self.owner.copy(), np.full((h, w), -1e9, F32)
        if arm is not None: self.owner[cv2.resize(arm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0] = 255

    def learn(self, pic, masks):
        """what colours other things here have: those of the whole picture, and any; and what may lie where nothing but the arm has ever been seen: the colours of the room"""
        b = pic.code(2, 0, 9999, 0, 9999); self.any = (.5 + .5 * np.minimum(colours(b.ravel()), 6.)).astype(F32); o = np.zeros(b.shape, bool)
        for m in masks.values(): o |= m[1::4, 1::4]
        if (~o).sum() > 1000: self.world = np.minimum(colours(b[~o]), SHADE)

    def learn_arm(self, pic, arm):
        """the arm's own colours, wherever it is known to be (from the joints, or from SAM)"""
        a = cv2.erode(cv2.resize(arm.astype(np.uint8), pic.lev[2].shape[1::-1], interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8)); self.tarm = pic.t
        for t in self.things.values():
            if t.state == "seen": cv2.fillPoly(a, [((t.outline() + .5) * .25 - .5).round().astype(np.int32)], 0)
        if a.sum() > 60: h = colours(pic.code(2, 0, 9999, 0, 9999)[a > 0], .3); self.Harm = h if self.Harm is None else .7 * self.Harm + .3 * h

    def id(self, name):
        if name not in self.names: self.names.append(name)
        return self.names.index(name) + 1

    def top(self, a, b): return (q := self.order.get((a, b) if a < b else (b, a))) is not None and q[0] == a

    def pairs(self):
        """all pairs of things whose outlines meet (half size)"""
        L = [(t, (t.outline() + .5) * .5 - .5) for t in self.things.values()]; L = [(t, p, p.min(0), p.max(0)) for t, p in L]
        for i, (s, p, l0, h0) in enumerate(L):
            for t, q, l1, h1 in L[:i]:
                k = (s.name, t.name) if s.name < t.name else (t.name, s.name); lo, hi = np.maximum(l0, l1), np.minimum(h0, h1)
                if (hi - lo < 1).any(): self.order.pop(k, None)
                else: yield k, s, t, p, q, np.maximum(0, np.floor(lo)).astype(int), np.ceil(hi).astype(int) + 1

    def sort(self, pic, masks=None):
        """who is in front where two outlines meet? SAM's masks say it (the smaller one, if both have the pixels); after one of the two has moved: the one whose look the shared pixels have now;
        as long as that cannot be told: the one that moved last"""
        I = pic.lev[1]; H, W = I.shape[:2]
        for k, s, t, p, q, (x0, y0), (x1, y1) in self.pairs():
            new = k not in self.order
            if new: self.order[k] = (s if (s.since, -s.size) > (t.since, -t.size) else t).name, -1.
            if masks is None and not new and (max(s.since, t.since) <= self.order[k][1] or (s.still is not None and t.still is not None)): continue
            x1, y1 = min(x1, W), min(y1, H)
            if x1 - x0 < 3 or y1 - y0 < 3: continue
            z = np.zeros((2, y1 - y0, x1 - x0), np.uint8); cv2.fillPoly(z[0], [(p - (x0, y0)).round().astype(np.int32)], 1); cv2.fillPoly(z[1], [(q - (x0, y0)).round().astype(np.int32)], 1); both = (z[0] & z[1]) > 0; sl = np.s_[y0:y1, x0:x1]; least = max(12, .02 * min(s.size, t.size) ** 2)
            if masks is not None:
                if s.name not in masks or t.name not in masks or max(s.since, t.since) > pic.t or both.sum() < least: continue
                a, b = (masks[g.name][::2, ::2][sl][both].mean() for g in (s, t))
                if max(a, b) > .3: self.order[k] = ((s if s.size < t.size else t) if abs(a - b) < .3 else s if a > b else t).name, pic.t
                continue
            if pic.arm is not None: both &= pic.armat(1)[sl] == 0
            n = both.sum()
            if n < least: continue
            P, o = I[sl][both], self.owner[sl][both]; same = np.abs(P.astype(np.int16) - self.M[sl][both]).max(1) < 8 + 2 * self.noise + TOL * P.mean(1); c = pic.code(1, y0, y1, x0, x1)[both]; v = [np.where((o == self.id(g.name)) & same, 1., np.minimum(g.Hob.take(c), SHADE) / SHADE * .6).sum() for g in (s, t)]
            if max(v) > .3 * n and abs(v[0] - v[1]) > .15 * n: self.order[k] = (s if v[0] > v[1] else t).name, self.order[k][1]

    def like(self, th):
        """does it lie on or in another thing of its own colours? Then where it ends cannot be told from colours"""
        for t in self.things.values():
            if t is not th and t.state == "seen" and np.abs(t.c - th.c).max() < t.size and cv2.pointPolygonTest(t.outline().astype(F32), tuple(map(float, th.c)), False) >= 0 and np.sqrt(th.Hob * t.Hob).sum() > .4 * np.sqrt(th.Hob.sum() * t.Hob.sum()): return True
        return False

    def layers(self):
        """the things from the back to the front"""
        L = sorted(self.things.values(), key=lambda t: -t.size)
        for i in range(len(L)):
            for j in range(len(L) - 1, i, -1):
                if self.top(L[i].name, L[j].name): L.insert(j, L.pop(i)); break
        return L

    def own(self, th):
        """these pixels of the memory show this thing"""
        i = self.id(th.name); self.owner[self.owner == i] = 0; self.small = None; z = np.zeros_like(self.owner); half = lambda t: [((t.outline() + .5) * .5 - .5).round().astype(np.int32)]; cv2.fillPoly(z, half(th), 1)  # noqa: E731
        for n, t in self.things.items():
            if n != th.name and self.top(n, th.name): cv2.fillPoly(z, half(t), 0)
        self.owner[z > 0] = i

    def explain(self, th, pic, k, box):
        """(thing, behind it, something else, arm) for every pixel of a piece of the picture"""
        x0, y0, x1, y1 = box; b = pic.code(k, y0, y1, x0, x1); ob, bg, ot = th.Hob.take(b), th.Hbg.take(b), self.any.take(b); w, h = x1 - x0, y1 - y0
        if k == 1: M, o = self.M[y0:y1, x0:x1], self.owner[y0:y1, x0:x1]
        elif k == 0: X0, X1, Y0, Y1 = x0 // 2, (x1 + 1) // 2, y0 // 2, (y1 + 1) // 2; a = x0 - 2 * X0, y0 - 2 * Y0; up = lambda z, f: cv2.resize(z[Y0:Y1, X0:X1], None, fx=2, fy=2, interpolation=f)[a[1]:a[1] + h, a[0]:a[0] + w]; M, o = up(self.M, cv2.INTER_LINEAR), up(self.owner, cv2.INTER_NEAREST)  # noqa: E731
        else:
            if self.small is None: self.small = cv2.resize(self.M, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), self.owner[::2, ::2]
            M, o = self.small[0][y0:y1, x0:x1], self.small[1][y0:y1, x0:x1]
        if th.state != "seen" and (n := (self.news > th.tseen) & (self.oldown != self.id(th.name))).any():      # what has come to rest since it was last seen may be the thing itself: then what was there before is what lies behind it
            if k == 0: n, M0, o0 = up(n.astype(np.uint8), cv2.INTER_NEAREST) > 0, up(self.old, cv2.INTER_LINEAR), up(self.oldown, cv2.INTER_NEAREST)
            else: n, M0, o0 = (z[::k, ::k][y0:y1, x0:x1] for z in (n, self.old, self.oldown))
            M, o = np.where(n[..., None], M0, M), np.where(n, o0, o)
        P, M = pic.lev[k][y0:y1, x0:x1].astype(F32), M.astype(F32); d = P - M; mm = np.einsum("ijk,ijk->ij", M, M) + 30.; var = 3 * (self.noise ** 2 + (9. if k else 16.) + TOL ** 2 * mm / 3); g = np.einsum("ijk,ijk->ij", P, M) / mm; r = P - g[..., None] * M
        m = EXACT * np.exp(-.5 * np.einsum("ijk,ijk->ij", d, d) / var) + SHADE * np.exp(-.5 * np.einsum("ijk,ijk->ij", r, r) / var) * ((g > .4) & (g < 1.25)); near = np.outer(*(np.abs(np.arange(a, b) - ((v + .5) * 2. ** -k - .5)) < 1.2 * th.size * 2. ** -k for a, b, v in ((y0, y1, th.born[1]), (x0, x1, th.born[0])))); behind, front = np.ones(256, F32), np.zeros(256, F32); behind[[255, self.id(th.name)]] = 0
        for n, t in self.things.items():                                  # a known thing explains its colours at its own place. One that came later is in front of this one: it hides it, but does not speak against it
            if n == th.name: continue
            j = self.id(n); top = self.top(n, th.name); behind[j], front[j] = 1 - top, top
            if t.state != "seen": continue
            p = ((t.outline() + .5) * 2. ** -k - .5 - (x0, y0)); lo, hi = p.min(0), p.max(0)
            if hi[0] < 0 or hi[1] < 0 or lo[0] >= w or lo[1] >= h: continue
            z = np.zeros((h, w), np.uint8); cv2.fillPoly(z, [p.round().astype(np.int32)], 1); c = t.Hob.take(b); c = z * np.where(o == j, np.minimum(c, SHADE), c)
            if top: ot = ot + c
            else: bg = bg + c
        bg = np.where(near | (o == 255) | (o == self.id(th.name)), bg, np.minimum(bg, ROUND)) + behind.take(o) * m + (o == 255) * self.world.take(b)
        if front.any(): ot = ot + front.take(o) * m
        arm = np.zeros((h, w), F32)
        if pic.arm is not None:
            a = pic.armat(k)[y0:y1, x0:x1] > 0
            if a.any(): arm[a] = 1.; ot = ot + 3. * cv2.dilate(arm, np.ones((5, 5), np.uint8)); bg = np.where(a, .1 * bg, bg); ot = np.where(a, ot + (2 * self.Harm.take(b) if self.Harm is not None else 0.), ot)
        elif self.Harm is not None: ot = ot + .5 * self.Harm.take(b)       # nobody says where the arm is: its colours may be anywhere
        return cv2.merge([ob.astype(F32), bg.astype(F32), ot.astype(F32), arm]), (x0, y0)

    def update(self, pic):
        """pixels that have not changed for a while become part of the memory"""
        dt = pic.t - self.tlast
        if dt < .14: return
        I = pic.lev[1]; d = cv2.absdiff(I, self.last); d = cv2.max(cv2.max(d[..., 0], d[..., 1]), d[..., 2]); self.calm = np.where(d < 6 + 2 * self.noise, self.calm + dt, 0.).astype(F32); self.last, self.tlast = I, pic.t; new = self.calm >= QUIET
        if pic.arm is not None: new &= pic.armat(1) == 0
        o = np.zeros(I.shape[:2], np.uint8)
        for th in self.layers():                                          # a thing in plain sight that has come to rest belongs to its pixels; round one that is unsure nothing is written down
            p = [((th.outline() + .5) * .5 - .5).round().astype(np.int32)]
            if th.v > .5 and th.state == "seen": cv2.fillPoly(o, p, self.id(th.name)); cv2.polylines(o, p, True, self.id(th.name), 2)
            else: b = np.zeros_like(o); cv2.fillPoly(b, p, 1); new &= b == 0
        ch = new & ((self.owner != o) | (d > 3) | (cv2.absdiff(self.M, I).max(-1) > 3))
        if not ch.any(): return
        w = self.owner[ch]; P, news = I[ch], self.news[ch]; other = (o[ch] == 0) & (self.differ(P, self.M[ch]) | (w == 255)); first = other & (news < 0); z = np.nonzero(ch); f = z[0][first], z[1][first]; self.old[f], self.oldown[f] = self.M[f], self.owner[f]
        self.news[ch] = np.where(other & (self.differ(P, self.old[ch]) | (self.oldown[ch] == 255)), pic.t, np.where(other | (o[ch] > 0), -1e9, news)); self.M[ch] = P; self.owner[ch] = o[ch]; self.small = None

    def differ(self, P, M):
        """is this another surface than that, not the same one in more or less light?"""
        P, M = P.astype(F32), M.astype(F32); d = P - M; mm = np.einsum("...k,...k->...", M, M) + 30.; var = 3 * (self.noise ** 2 + 9. + TOL ** 2 * mm / 3); g = np.einsum("...k,...k->...", P, M) / mm; r = P - g[..., None] * M
        return (np.einsum("...k,...k->...", d, d) > 9 * var) & ((np.einsum("...k,...k->...", r, r) > 9 * var) | (g < .4) | (g > 1.25))

    def newcomer(self, th, pic, c, A):
        """-> share of the open part of its outline there that shows something else than when it was last seen; and the mask of what is new there, if that lies still and has its size"""
        p = ((c + th.pts @ A.T) + .5) * .5 - .5; q = max(2, int(.15 * th.size)); I = pic.lev[1]; H, W = I.shape[:2]; x0, y0 = np.maximum(0, p.min(0) - 2 * q - 2).astype(int); x1, y1 = np.minimum((W, H), p.max(0) + 2 * q + 3).astype(int)
        if x1 - x0 < 6 or y1 - y0 < 6: return 0., None
        sl = np.s_[y0:y1, x0:x1]; me = self.id(th.name); n = (self.news[sl] > th.tseen) & (self.oldown[sl] != me); M, o = np.where(n[..., None], self.old[sl], self.M[sl]), np.where(n, self.oldown[sl], self.owner[sl]); know = (o != 255) & (o != me); new = self.differ(I[sl], M) & know
        if pic.arm is not None: free = pic.armat(1)[sl] == 0; new &= free; know &= free
        i = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillPoly(i, [(p - (x0, y0)).round().astype(np.int32)], 1); k = (know & (i > 0)).sum()
        if k < .3 * i.sum(): return 0., None
        share = float((new & (i > 0)).sum() / k); n, lb = cv2.connectedComponents(cv2.morphologyEx((new & (self.calm[sl] > .2)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), connectivity=4)
        if n < 2: return share, None
        j = 1 + int(np.argmax([((lb == z) & (i > 0)).sum() for z in range(1, n)])); b = (lb == j).astype(np.uint8)
        if (b & i).sum() < .6 * i.sum() or b.sum() > 1.7 * i.sum() or b[[0, -1]].any() or b[:, [0, -1]].any(): return share, None
        cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); g = max(cs, key=len); m = np.zeros(pic.lev[0].shape[:2], np.uint8); cv2.fillPoly(m, [((g[:, 0] + (x0, y0) + .5) * 2 - .5).round().astype(np.int32)], 1); return share, cv2.dilate(m, np.ones((2, 2), np.uint8)) > 0


class Eye:
    def __init__(self, arm=None): self.arm = arm; self.scene = Scene(); self.things = self.scene.things; self.past = deque(); self.lock = threading.RLock(); self.gain = np.ones(3); self.n = self.waiting = 0

    # ---- camera rate
    def feed(self, frame, t, joints=None):
        arm = None if self.arm is None or joints is None else self.arm(joints)
        while self.waiting: time.sleep(.001)                               # an answer of SAM waits in another thread: it goes first
        with self.lock:
            pic = Pic(frame, t, self.light(frame), None if arm is None else arm.astype(np.uint8)); self.past.append(pic); self.n += 1
            while self.past and t - self.past[0].t > KEEP: self.past.popleft()
            for i, n in enumerate(list(self.things)): self.step(self.things[n], pic, i); pic.say[n] = self.things[n].snap()
            if self.scene.M is not None: self.scene.sort(pic); self.scene.update(pic)
            if pic.arm is not None and t - self.scene.tarm > .45: self.scene.learn_arm(pic, pic.arm)
        return self

    def light(self, rgb):
        """brightness of every colour channel against the scene's memory: the middle ratio over the pixels, so that what has changed hardly counts"""
        sc = self.scene
        if sc.M is None: return np.ones(3)
        a = rgb[4::12, 4::12]; m = sc.M[2::6, 2::6]; h, w = min(a.shape[0], m.shape[0]), min(a.shape[1], m.shape[1]); a, m = a[:h, :w].reshape(-1, 3), m[:h, :w].reshape(-1, 3); ok = (m.min(1) > 12) & (m.max(1) < 245) & (a.max(1) < 250)
        if ok.sum() > 100: self.gain = np.median(a[ok].astype(F32) / m[ok], 0)
        return self.gain

    def step(self, th, pic, i=0):
        """one thing in one picture"""
        sc = self.scene; dt = max(1e-3, pic.t - th.t); P = warp(pic.lev[th.k], th.k, th.c, th.A, th.uv0, th.wh)
        if th.still is not None and cv2.absdiff(P, th.still[0]).mean() < th.still[1]: th.t = th.tseen = pic.t; return    # nothing in its window has changed since it was last judged
        moving = np.abs(th.vel).max() * dt > .02 * th.size; R = sc.explain(th, pic, th.k, th.box(pic, th.c + .5 * th.vel * dt, .35 * th.size + np.abs(th.vel).max() * dt, th.k) or (0, 0, 8, 8)); a = best = th.judge(pic, th.c, th.A, R); low = a["S"] < .9 * th.ref; con = (a["con"] - th.con0) / th.ref
        if moving: b = th.judge(pic, th.c + th.vel * dt, th.A, R); best = b if b["U"] > best["U"] else best
        if (low or moving or con > .03) and (a["ob"] > .03 or th.lost < 2): best = th.better(pic, best, R, 1., turn=moving)
        if a["S"] < .55 * th.ref:                                         # it may have gone behind something it was in front of
            for k, s, t, *_ in list(sc.pairs()):
                if th.name not in k or not sc.top(th.name, k[k[0] == th.name]): continue
                was = sc.order[k]; sc.order[k] = (k[k[0] == th.name], was[1]); Rb = sc.explain(th, pic, th.k, th.box(pic, th.c, .35 * th.size, th.k) or (0, 0, 8, 8)); b = th.judge(pic, th.c, th.A, Rb)
                if th.holds(b) and b["S"] > max(a["S"], best["S"]) + .1 * th.ref: a = best = b; R = Rb
                else: sc.order[k] = was
        here = th.holds(best); came = None
        if (best["S"] < .55 * th.ref or th.leap is not None and self.n % 3 == i % 3) and (th.lost < 3 or (self.n + i) % 2 == 0):    # not convincing: where else could it be?
            f = 1 if self.n % 3 == i % 3 and (th.lost > 3 or con > .3 or th.leap is not None) else 0; k = min(2, th.k + (th.s > 22)); C = [(v, c, NEAR) for v, c in th.places(pic, sc, best["c"], th.size * min(1.2 + 6 * (pic.t - th.tseen), 3.), k)]
            if f: C += [(v, c, FAR) for v, c in th.places(pic, sc, np.array(pic.lev[0].shape[1::-1]) / 2, 1e4, 2 if th.size >= 28 else 1, 2)]
            for v, c, need in sorted(C, key=lambda q: -q[0])[:3]:
                lost = th.base is None and th.state != "seen"             # its old place has been seen empty: it must be somewhere
                if v < (.2 if lost else .8 * need) or np.linalg.norm(c - best["c"]) < .1 * th.size: continue
                Rc = sc.explain(th, pic, th.k, th.box(pic, c, .35 * th.size, th.k) or (0, 0, 8, 8)); b = th.better(pic, th.judge(pic, c, th.A, Rc), Rc, 1.); new = np.linalg.norm(b["c"] - th.c) > .6 * th.size or th.lost
                need = need if a["bg"] > .25 or th.base is None else need + .2         # it stood there, and nothing shows that it has left: then it has to be seen clearly
                if b["S"] > (max(need * th.col, .7 * th.nI) if new else .25 * th.col) and b["S"] > best["S"] + .05 * th.col and b["ob"] > (.5 * th.full if new else b["bg"]): best, R, here, came = b, Rc, True, None if not lost else sc.newcomer(th, pic, b["c"], b["A"])[1]
                elif lost and b["S"] > LOW[1] * th.col and b["ob"] > b["bg"] and b["S"] > best["S"] + .05 * th.col:
                    new, m = sc.newcomer(th, pic, b["c"], b["A"])
                    if new > .7 and b["S"] > LOW[m is not None] * th.col and self.nearest(th, b, pic): best, R, here, came = b, Rc, True, m
        if here and best is not a and th.stays(a, best): best = a
        if th.base is not None and not (here and np.linalg.norm(best["c"] - th.base[0]) < .1 * th.size): best, here, R = self.left(th, pic, best, here, R)
        self.write(th, best, here, pic, dt); m = None
        if came is not None and here: self.renew(th, came, pic); return     # its look in the light of the new place
        if here and th.cut > .1 and best["S"] > .3 * th.col:              # has more of it come out? Two pictures have to say so
            m = None if sc.like(th) else th.redraw(pic, best, R); th.fresh = th.fresh + 1 if m is not None else 0
            if th.fresh >= 2: self.renew(th, m, pic); return
        th.still = (P, 1.2 + .5 * sc.noise) if here and best is a and not low and not moving and m is None else None

    def nearest(self, th, a, pic):
        """would no other thing that is gone fit there better?"""
        for t in self.things.values():
            if t is th or t.state == "seen" or t.base is not None: continue
            R = self.scene.explain(t, pic, t.k, t.box(pic, a["c"], .35 * t.size, t.k) or (0, 0, 8, 8))
            if t.judge(pic, a["c"], np.eye(2), R)["S"] / t.col > a["S"] / th.col: return False
        return True

    def left(self, th, pic, best, here, R):
        """has it left the place where it stood? Only if the part of that place which it has uncovered shows what lies behind it. As long as something covers that place, a doubtful sight elsewhere does not count"""
        c, A = th.base; Rb = self.scene.explain(th, pic, th.k, th.box(pic, c, 2., th.k) or (0, 0, 8, 8)); b = th.judge(pic, c, A, Rb)
        if th.holds(b) and b["same"] > .4 * (1 - b["ot"]) and (not here or b["U"] > best["U"] or b["same"] > best["same"]): return b, True, Rb                                      # there it stands, as before
        Q = warp(Rb[0], th.k, c, A, th.uv0, th.wh, border=cv2.BORDER_CONSTANT, o=Rb[1], value=OUT); D = th.In.astype(np.uint8)
        if here: cv2.fillPoly(D, [(((best["c"] + th.pts @ best["A"].T - c) @ np.linalg.inv(A).T) * 2. ** -th.k + th.uv0).round().astype(np.int32)], 0)
        D = D > 0; w = Q[D] / Q[D][:, :3].sum(1, keepdims=True); ob = bg = 0.
        if len(w) > .1 * th.nI:
            d = warp(pic.lev[th.k], th.k, c, A, th.uv0, th.wh)[D].astype(F32) - th.T[D]; ob, bg = w[:, :2].mean(0)
            if np.exp(-.5 * np.einsum("ij,ij->i", d, d) * th.W[D]).mean() > .25: th.c, th.A = c, A; return b, th.holds(b), Rb      # a good part of it still looks there exactly as it did
        if bg > .5: th.base = None; return best, here, R
        if here and (best["S"] > .7 * th.ref or ob < .5 and not th.lost and np.linalg.norm(best["c"] - th.c) < .6 * th.size): return best, here, R
        th.c, th.A = c, A; return b, False, Rb

    def renew(self, th, mask, pic):
        o = np.zeros(mask.shape, np.uint8)
        for t in self.things.values():
            if t is not th and t.state == "seen" and not self.scene.top(th.name, t.name): cv2.fillPoly(o, [t.outline().round().astype(np.int32)], 1)
        n = Thing(th.name, mask, pic, o > 0, self.scene, th.score, old=th)
        if n.col > .5 * th.col * n.nI / th.nI:
            n.v, n.hidden = th.v, th.hidden; self.things[th.name] = n; B = np.linalg.inv(th.A); n.base = None if th.base is None else (th.base[0] + th.base[1] @ B @ (n.c - th.c), th.base[1] @ B)
            for p in self.past:                                            # what is known of its outline now holds for the stored pictures too: a late answer is compared with that
                if (w := p.say.get(th.name)): w["A"] = w["A"] @ B; w["c"] = w["c"] + w["A"] @ (n.c - th.c); w["pts"] = n.pts

    def write(self, th, a, here, pic, dt):
        if here:
            d = a["c"] - th.c; far = np.linalg.norm(d); th.leap = pic.t if far > .6 * th.size or th.lost > 3 and far > .1 * th.size else th.leap; th.vel = np.zeros(2) if th.lost or far > 1.5 * th.size or far < .01 * th.size else .4 * th.vel + .6 * d / dt; th.c, th.A = a["c"], a["A"]; th.lost = 0; th.tseen = pic.t; th.state = "seen"
            if np.linalg.norm(th.c - th.home) > max(1.5, .05 * th.size): th.home, th.since = th.c, pic.t
            elif pic.t - th.since > QUIET and (th.base is None or np.linalg.norm(th.c - th.base[0]) < .3 * th.size): th.base = th.c, th.A      # the old place counts until it has been seen empty
        else: th.lost += 1; th.vel = np.zeros(2); th.state = "away" if a["bg"] > .5 and a["bg"] > 2 * a["ot"] and a["S"] < -.2 * th.nI else "hidden"
        th.v = max(0., min(1.2, a["S"] / th.ref)); th.hidden = float(np.clip(1 - (a["ob"] + a["bg"] * (a["ob"] > a["bg"])) / max(th.full, .5), 0, 1)) if here else 1.; th.t = pic.t

    # ---- SAM
    def feed_slow_answer(self, t, things, arm=None):
        """things: [dict(name, mask, score)] about the picture taken at t. arm: SAM's mask of the arm in it, if it was asked for"""
        self.waiting += 1
        with self.lock:
            self.waiting -= 1
            if not self.past: return self
            i = int(np.argmin([abs(p.t - t) for p in self.past])); pic = self.past[i]; sc = self.scene
            if sc.M is None: sc.noise = self.noise(i); sc.start(pic, pic.arm if pic.arm is not None else arm)
            masks = {d["name"]: d["mask"] for d in things}; sc.learn(pic, masks); small = {n: m[::2, ::2].astype(np.uint8) for n, m in masks.items()}; sc.sort(pic, masks)
            for d in things:
                n = d["name"]; o = np.zeros_like(d["mask"]) if arm is None else arm.copy(); rim = (cv2.dilate(small[n], np.ones((5, 5), np.uint8)) > 0) & (small[n] == 0); q = max(1, rim.sum())
                for m in masks:                                            # what is all round it lies behind it (a cube in a bowl); what touches it on one side may cover it
                    if m != n and small[m][rim].sum() < .6 * q: o |= masks[m]
                self.answer(d, pic, o & ~d["mask"], i)
            sc.sort(pic, masks)
            if arm is not None and pic.arm is None: sc.learn_arm(pic, arm)
            for n, th in self.things.items():                             # in plain sight for us, but not for SAM
                if n not in masks and (w := pic.say.get(n)) and w["state"] == "seen" and w["hidden"] < .3: th.miss += 1
        return self

    def noise(self, i):
        """how much a quiet pixel changes from one picture to the next"""
        P = list(self.past)
        if len(P) < 2: return 2.
        a, b = (P[i], P[i - 1]) if i else (P[0], P[1]); d = cv2.absdiff(a.lev[0][::3, ::3], b.lev[0][::3, ::3]); return float(np.clip(1.5 * np.median(d), 1., 8.))

    def answer(self, d, pic, others, i):
        name, mask, sc = d["name"], d["mask"], self.scene
        if mask.sum() < 40: return
        old, was, now, same = self.things.get(name), pic.say.get(name), self.past[-1], False
        if old is not None and was is not None:                           # SAM shows only what is not covered. Its outline replaces ours when it is not just a part of it
            ours = np.zeros(mask.shape, np.uint8); cv2.fillPoly(ours, [(was["c"] + was["pts"] @ was["A"].T).round().astype(np.int32)], 1); ours = ours > 0; both = (ours & mask).sum(); same = both > .4 * min(mask.sum(), ours.sum())
            if same: old.votes += 1; old.miss = 0; old.claim = None; old.score = d.get("score", 1.); old.leap = old.leap if old.leap is not None and old.leap > pic.t else None
            elif was["state"] == "seen" and was["v"] > .7 and was["hidden"] < .3 and old.votes >= 2 and old.claim is None and old.leap is None: old.claim = pic.t; return      # we still see it clearly somewhere else: one answer is not enough
            if both > .8 * mask.sum() and mask.sum() < .88 * ours.sum() and old.small < 2: old.small = 0 if was["hidden"] > .1 else old.small + 1; return
            if same and old.base is not None and was["v"] < .5 and both > .75 * (mask.sum() + ours.sum() - both): old.odd += 1      # the same place, but not its look: has SAM taken what lies on it for a part of it?
            else: old.odd = 0
            if 0 < old.odd < 3: return
        new = Thing(name, mask, pic, others, sc, d.get("score", 1.), whole=None if old is None else old.whole)
        if old is not None:
            if same and new.cut > .1 and old.cut <= .1 and new.area < .88 * old.area: return                           # something covers a part of it, and we know the whole
        if old is not None and same: new.votes, new.vel, new.since, new.leap, new.base = old.votes, old.vel, old.since, old.leap, None if old.base is None else new.base
        if now is not pic:                                                # to the present: the same place, or where our own eye went since; else picture by picture
            tries = [(new.c, new.A)]
            if same and np.linalg.norm(old.c - was["c"]) > .02 * new.size: B = old.A @ np.linalg.inv(was["A"]); tries.append((old.c + B @ (new.c - was["c"]), B))
            best = None
            for c, A in tries:
                q = new.box(now, c, .35 * new.size, new.k)
                if q is None: continue
                sc.own(new); R = sc.explain(new, now, new.k, q); a = new.judge(now, c, A, R)
                if a["S"] < .9 * new.ref: b = new.better(now, a, R); a = a if new.stays(a, b) else b
                best = a if best is None or a["U"] > best["U"] + .02 * new.ref else best
            follows = same and old.state == "seen"
            if best is not None and (best["same"] > .5 or best["S"] > (min(.5, max(.05, .7 * old.v)) if follows else .5) * new.ref): leap = new.leap; self.write(new, best, True, now, max(1e-3, now.t - pic.t)); new.vel, new.leap = old.vel if same else np.zeros(2), leap
            else:
                L = list(self.past)[i + 1:]; L = L if len(L) <= 10 else [L[int(j)] for j in np.linspace(0, len(L) - 1, 10).round()]; self.things[name] = new
                for p in L: self.step(self.things[name], p)
                new = self.things[name]
                if follows and new.state != "seen": new = old              # our own eye has not lost it
        self.things[name] = new; sc.own(new); now.say[name] = new.snap()

    # ---- what is known
    def latest(self):
        with self.lock:
            now = self.past[-1].t if self.past else 0.
            return {n: dict(outline=th.outline(), middle=th.c.copy(), confidence=self.sure(th, now), hidden=th.hidden, age=now - th.tseen, state=th.state, cut=th.cut, v=th.v, t=th.t, size=th.size, clear=th.ref / th.nI, leap=th.leap is not None) for n, th in self.things.items()}

    @staticmethod
    def sure(th, now):
        """how often a place with these signs was right (within a quarter of the thing's size) in made movies with exact truth"""
        if th.state == "seen": p = min(1 - .6 * np.exp(-th.v / .12), .92 if th.leap is not None else 1.)
        else: p = .1 + (.55 * np.exp(-((now - th.tseen) / 1.2) ** 2) if th.leap is None and th.state == "hidden" else 0.)
        return float(p * .8 ** th.miss)
