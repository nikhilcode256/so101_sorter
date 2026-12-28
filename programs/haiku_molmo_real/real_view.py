"""A real RGB-D view for haiku_molmo, from one phone picture, SAM 3 and Molmo. No motors, no object shapes, no task knowledge.

haiku_molmo reads the world only through a View (picture + depth + camera place). In the simulator the depth is perfect;
here it is made like this:
  table    known from the camera calibration: every pixel's ray is cut with the table plane
  things   outlined by SAM 3, using names the planner gives; Molmo's /depth says how far their pixels are, given a
           few table points whose depth is known. Molmo puts a whole thing 5-25 mm too near or too far, but keeps its form.
           So each thing is shifted as a whole until the edge where it meets the table lies on the table.
A thing whose lower edge is hidden, or that does not stand on the table (stacked, held), cannot be corrected that way:
it keeps Molmo's own depth and is marked, so that nothing relies on it to a few millimetres.

World frame of the View: the arm's base frame, with z = 0 on the table, as in haiku_molmo.
"""
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "haiku_molmo"))
from haiku_molmo.core.geom import View  # noqa: E402

REACH = .45          # table farther than this from the arm's base is not used and gets no depth
MOST = 64            # points in one question: the Mac answers 80 in 4 s and fails at 120
SIZES = 1., 1.5, 2.  # Molmo answers in steps of 1 cm: asking the same with everything 1.5 and 2 times as far, and averaging, evens that out
LARGEST = .10        # a correction above 10 % means: this thing does not stand on the table (on a 36 mm block it would be 16-19 %)
DEEPER = .012        # the fingers reach up to this much lower than planned, as far as table and palm allow: more finger on the thing holds better,
                     # and a measured top can be several mm too high


def patient(ask, tries=3, pause=3.):
    """One question to a model on the Mac over a Wi-Fi that drops out: asked again if the answer does not come. What the model itself refuses is not asked again."""
    for n in range(tries):
        try: return ask()
        except urllib.error.HTTPError: raise
        except OSError as e:                                                  # no connection, connection lost, no answer in time
            if n == tries - 1: raise
            print(f"  the Mac did not answer ({type(e).__name__}), asking again ...", flush=True); time.sleep(pause)


class Molmo:
    def __init__(self, url, token=""): self.url, self.token = url.rstrip("/"), token

    def ask(self, path, **body):
        q = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json", "X-Token": self.token})
        def once():
            with urllib.request.urlopen(q, timeout=60) as r: return json.loads(r.read())
        return patient(once)

    def wake(self, rgb, f):
        """SAM 3 and Molmo share the Mac's memory: right after SAM 3 ran, Molmo's first question can fail. Ask a tiny one until it answers."""
        h, w = rgb.shape[:2]
        for n in range(3):
            try: return self.depth(rgb, f, [[w / 2, h / 2]], [[w / 3, h / 2, .5], [w / 2, h / 3, .6]])
            except (RuntimeError, urllib.error.HTTPError, TimeoutError) as e: last = e; time.sleep(1)
        raise RuntimeError(f"Molmo does not answer: {last}")

    def depth(self, rgb, f, points, known):
        """camera z (m) at the points; known: [[u, v, z], ...]"""
        if len(points) > MOST: return np.concatenate([self.depth(rgb, f, points[i:i + MOST], known) for i in range(0, len(points), MOST)])
        h, w = rgb.shape[:2]; png = base64.b64encode(cv2.imencode(".png", rgb[..., ::-1])[1].tobytes()).decode()
        inside = lambda p: np.clip(np.asarray(p, float), 0, [w - 1, h - 1] + [np.inf] * (np.shape(p)[1] - 2)).tolist()          # the middle of the last column is 639.5, but Molmo takes nothing beyond 639 and refuses the whole question
        try: z = self.ask("/depth", image=png, points=inside(points), known=inside(known), K=[[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])["depths"]
        except urllib.error.HTTPError as e: raise RuntimeError(f"Molmo refused the question: {e.read().decode(errors='replace')[:200]}") from None
        return np.array([np.nan if x is None else x for x in z], float)


def table_depth(cam, table_z, hw):
    """camera z of the table at every pixel (0 where the ray misses it or it is out of reach)"""
    h, w = hw; v, u = np.mgrid[0:h, 0:w]; R, t = np.asarray(cam["R"], float), np.asarray(cam["t"], float)
    d = np.stack([(u + .5 - w / 2) / cam["f"], -(v + .5 - h / 2) / cam["f"], -np.ones(u.shape)], -1) @ R.T
    with np.errstate(divide="ignore", invalid="ignore"): z = (table_z - t[2]) / d[..., 2]
    P = t + d * z[..., None]; return np.where((z > .05) & (z < 5) & (np.hypot(P[..., 0], P[..., 1]) < REACH), z, 0.)


def outlines(seg, rgb, names, robot, largest=.3):
    """one mask per thing -> [(name, mask)]. The same thing found under two names is kept once, under the first name if it was found by it."""
    found = seg(rgb, tuple(names)); keep = []
    for s, n, m in sorted(((s, n, m) for n in names for s, m in found[n]), key=lambda x: (x[1] != names[0], -x[0])):
        if s < .5: continue                                               # SAM 3 is not sure of it: often a part of the arm
        m = m & ~robot; k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        if k < 2: continue
        m = lab == 1 + st[1:, 4].argmax()
        if 100 < m.sum() < largest * m.size and all((m & o).sum() / min(m.sum(), o.sum()) < .5 for _, o in keep): keep.append((n, m))
    both = np.sum([m for _, m in keep], 0) > 1 if keep else None                 # where two outlines overlap nobody knows which of the two it is: neither gets it
    return [(n, m & ~both) for n, m in keep]


def foot(mask, blocked):
    """pixels where the thing meets what it stands on: the lowest pixel of each column, away from its two ends"""
    c = np.flatnonzero(mask.any(0)); c = c[int(.1 * len(c)):max(int(.9 * len(c)), 1)]; h = mask.shape[0]; out = []
    for u in c[np.unique(np.linspace(0, len(c) - 1, 12).astype(int))]:
        v = np.flatnonzero(mask[:, u]).max()
        if v < h - 6 and not blocked[v + 1:v + 6, u].any(): out.append((u + .5, v - 1.))
    return out


def measure(rgb, cam, table_z, seg, molmo, names, robot, per_thing=50, sets=3, seed=0, side=True, sizes=SIZES, M=None, skip=()):
    """Everything that needs the two models. seg: SAM 3, called as seg(rgb, names) -> {name: [(score, mask), ...]}. robot: mask of the arm.
    M: outlines, if they are known already. skip: numbers of the outlines Molmo is not asked about.
    side: the camera looks from the side, so the lowest edge of a thing in the picture is where it meets the table.
    -> what surface() needs: outlines, the points asked in each and Molmo's answers."""
    h, w = rgb.shape[:2]; T = table_depth(cam, table_z, (h, w)); M = outlines(seg, rgb, names, robot, .3 if side else .8) if M is None else M; rng = np.random.default_rng(seed); every = robot.copy()
    for _, m in M: every |= m
    free = (T > 0) & ~(cv2.dilate(every.astype(np.uint8), np.ones((15, 15))) > 0); free[:6] = free[-6:] = False; free[:, :6] = free[:, -6:] = False
    ys, xs = np.nonzero(free)
    if len(ys) < 200: raise RuntimeError("too little free table in the picture to measure depth from")
    ask, own = [], []
    for i, (_, m) in enumerate(M):
        if i in skip: own.append(None); continue
        for n in (7, 5, 3, 1):                                              # well inside: an outline is a pixel or two off, and just beside it lies the table far behind
            e = cv2.erode(m.astype(np.uint8), np.ones((n, n))) > 0
            if e.sum() > max(60, .35 * m.sum()): break
        y, x = np.nonzero(e); step = max(1, int(np.sqrt(len(y) / per_thing))); g = (y % step == step // 2) & (x % step == step // 2)
        others = robot.copy()
        for j, (_, o) in enumerate(M): others |= o & (j != i)
        a, b = np.c_[x[g] + .5, y[g] + .5], foot(m, others) if side else []; own.append((len(ask), len(a), len(b))); ask += a.tolist() + [list(p) for p in b]
    Z = []
    if ask: molmo.wake(rgb, cam["f"])
    for i in range(sets if ask else 0):                                   # each set: 8 free table points, spread from near to far
        k = rng.permutation(len(ys))[:32]; k = k[np.argsort(T[ys[k], xs[k]])][rng.integers(4) + 4 * np.arange(8)]; c = sizes[i % len(sizes)]; Z.append(molmo.depth(rgb, cam["f"], ask, np.c_[xs[k] + .5, ys[k] + .5, c * T[ys[k], xs[k]]]) / c)
    return dict(rgb=rgb, cam=cam, table_z=table_z, robot=robot, M=M, ask=ask, own=own, Z=Z)


def surface(p, z, fp, fz, q, smooth):
    """smooth surface through noisy depths z at pixels p and exact ones fz at fp, read at pixels q. In 1/z a flat face is flat in the picture."""
    c, s = p.mean(0), 30.; P = np.vstack([p, fp]) if len(fp) else p; v = np.r_[1 / z, 1 / fz] if len(fp) else 1 / z; soft = np.r_[np.full(len(p), smooth), np.full(len(fp), smooth * .05)]
    P, k = np.unique(P, axis=0, return_index=True); return 1 / RBFInterpolator((P - c) / s, v[k], kernel="linear", degree=1, smoothing=soft[k])((q - c) / s)


def strays(p, z, most=.02):
    """depths that do not fit those around them (their pixel probably missed the thing)"""
    if len(p) < 9: return np.zeros(len(p), bool)
    k = np.argsort(np.linalg.norm(p[:, None] - p[None], axis=2), 1)[:, 1:8]; return np.abs(z - np.median(z[k], 1)) > most


def real_view(m, name="top_cam", smooth=1.):
    """measure() -> (View, things). things: name, mask, sure (its distance is corrected on the table), shift_mm, why"""
    rgb, cam, Z, ask = m["rgb"], m["cam"], m["Z"], m["ask"]; T = table_depth(cam, m["table_z"], rgb.shape[:2]); D = T.copy(); D[m["robot"]] = 0; things = []
    for (n, mask), o in zip(m["M"], m["own"]):
        if o is None: D[mask] = 0; things.append(None); continue
        s, a, b = o
        z = np.array([q[s:s + a] for q in Z]); p = np.array(ask[s:s + a]).reshape(-1, 2); fp = np.array(ask[s + a:s + a + b]).reshape(-1, 2); why = ""; r = np.ones(len(Z)); true = T[fp[:, 1].astype(int), fp[:, 0].astype(int)] if b else np.zeros(0); on = true > 0
        if on.sum() < 4: why = "its lower edge is hidden"
        else:
            r = np.array([np.nanmean(true[on]) / np.nanmean(q[s + a:s + a + b][on]) for q in Z])
            if not np.isfinite(r).all() or abs(np.median(r) - 1) > LARGEST: why, r = "it does not seem to stand on the table", np.ones(len(Z))
        z = np.nanmean(z * r[:, None], 0); ok = np.isfinite(z); ok[ok] = ~strays(p[ok], z[ok]); D[mask] = 0; info = dict(name=n, mask=mask, sure=not why, why=why, shift_mm=[round(1e3 * float(np.nanmedian(z) * (x - 1))) for x in r]); things.append(info)
        if ok.sum() < 6: info.update(sure=False, why="Molmo gave no depth on it"); continue
        yy, xx = np.nonzero(mask); f = surface(p[ok], z[ok], *((fp[on], true[on]) if not why else (fp[:0], true[:0])), np.c_[xx + .5, yy + .5], smooth); known = np.r_[z[ok], true[on]] if not why else z[ok]; f = np.clip(np.where(np.isfinite(f) & (f > 0), f, known.max()), known.min() - .01, known.max() + .01)      # its rim lies about as far as the rest, wherever the surface would run on to
        D[yy, xx] = np.minimum(f, np.where(T[yy, xx] > 0, T[yy, xx], 9))      # nothing lies below the table
    return View(name=name, rgb=rgb, depth=D, fx=cam["f"], fy=cam["f"], pos=np.asarray(cam["t"], float) - [0, 0, m["table_z"]], R=np.asarray(cam["R"], float), meta=dict(things=things)), things


def roomier(ik, g, cloud, room, most):
    """the same grip with `room` more space beside each finger, if that can be reached and hits nothing"""
    from haiku_molmo.so101 import ang
    g.g = min(g.g, most); R = ik.R(g.pitch, g.turn, ik.az(g.q1)); P, wide = g.P - R[:, 1] * room, min(most, g.g + 2 * room); q, _, _, ok = ik.solve(P - R[:, 2] * .05, g.pitch, g.turn, q0=g.q1, seeds=2)
    if not ok: return
    L, ok, _ = ik.line((P, g.pitch, g.turn), q)
    if ok and not ik.hits(L[-1], ang(wide)) and not ik.hits(q, ang(wide)) and ik.cloud_hits(L[-1], wide, cloud) + ik.cloud_hits(q, wide, cloud) <= 4: g.P, g.q1, g.g = P, q, wide


def square(ik, X, cloud, want=60, k=8, room=.008, most=.070, bite=.020, tries=40):
    """Grips on the part at X, for any shape, by three things that can be measured: across its narrow side, both fingertips equally high, and past its
    middle (or `bite` past its top if it is tall). A finger that touches above the middle of something round squeezes it out; one that comes diagonally turns it.
    The hand goes as low as the table lets both fingers, on the whole way until they are closed. -> (grips, best first; reasons for the others)"""
    from haiku_molmo.so101 import REF, ang
    from types import SimpleNamespace as NS
    N = cloud[np.linalg.norm(cloud - X, axis=1) < .06]; az = np.arctan2(X[1] - ik.st.pan[1], X[0] - ik.st.pan[0]); C, rej = [], {}; no = lambda w: rej.__setitem__(w, rej.get(w, 0) + 1)
    M = cloud[np.linalg.norm(cloud[:, :2] - X[:2], axis=1) < .02]
    if len(N) < 8 or len(M) < 4: return [], {"few depth points there": 1}
    top, low = np.percentile(M[:, 2], 97), min(np.percentile(M[:, 2], 3), X[2]); need = max((top + max(low - .004, 0)) / 2, top - bite)
    for pitch in (90, 75, 60, 45):
        for turn in range(-165, 181, 15):
            R = ik.R(pitch, turn, az); L = (N - X) @ R; o = np.sort(L[(np.abs(L[:, 0]) < .008) & (np.abs(L[:, 2]) < .02), 1])
            if len(o) < 4: no("nothing between the fingers"); continue
            i = int(np.abs(o).argmin()); b = np.flatnonzero(np.diff(o) > .009); lo = o[b[b < i][-1] + 1] if (b < i).any() else o[0]; hi = o[b[b >= i][0]] if (b >= i).any() else o[-1]; w = hi - lo
            if w > most - .016: no("too wide for the jaw"); continue
            g = min(most, w + 2 * room + .008); P = X + R[:, 1] * (lo - room); off = min(ik.tips(R, x).min() for x in np.linspace(max(w, .004), g, 5)); a = R[:, 2]
            if a[2] > -.3: no("too level to come from above"); continue
            z = max(ik.TABLE, ik.SWING + .001) - off; P = P + a * (P[2] - z) / -a[2]; t = P[2] + ik.tips(R, max(w, .004))
            up = max(0., top - t.max() - bite - .010); P = P - a * (up / -a[2]); t = t + up                    # tall things need not be held at their foot
            if t.max() > top - .005: no("too low to reach past the surface"); continue
            C.append((w, max(0., t.max() - need), abs(R[2, 1]), pitch, turn, P + R[:, 1] * REF, g, t, top - t.max()))      # P was the fixed finger's face; the arm is sent by its grip point
    if not C: return [], rej
    least = min(c[0] for c in C); C.sort(key=lambda c: (c[0] - least) / .010 + c[1] / .003 + 2 * c[2] + abs(np.radians(c[3] - want)) * .4); out = []
    for w, high, slant, pitch, turn, P, g, t, deep in C[:tries]:
        a = ik.R(pitch, turn, az)[:, 2]; back = 0.
        q1, _, _, ok = ik.solve(P - a * .05, pitch, turn, seeds=3)
        if not ok: no("cannot reach above it"); continue
        L, ok, _ = ik.line((P, pitch, turn), q1)
        if not ok: no("cannot reach it"); continue
        if ik.hits(q1, ang(g)): no("the arm would hit the table"); continue
        while back < .013 and (ik.hits(L[-1], ang(g)) or ik.cloud_hits(L[-1], g, cloud) > 4):          # the palm is on it, or something else is in the way: stay a little higher
            back += .003; L, ok, _ = ik.line((P - a * back, pitch, turn), q1)
            if not ok: break
        if not ok or back >= .013 or ik.cloud_hits(q1, g, cloud) > 4: no("the hand would hit things around it"); continue
        out.append(NS(P=P - a * back, pitch=pitch, turn=turn, q1=q1, g=g, w=w, sc=0., high=high + back * -a[2], slant=slant, tips=t + back * -a[2], deep=deep - back * -a[2]))
        if len(out) >= k: break
    return out, rej


def grips(ik, X, cloud, want=60, k=8, room=.008, most=.070):
    """haiku_molmo's propose1, with more space beside the fingers (it leaves 4 mm, real depth is off by about as much) and fingers as deep as they go.
    If then most of the finger that is let in would touch the part on both sides, that is the grip. If not (a sloping wall, a rim), other hand angles
    and depths are tried and the one where both fingers touch it longest is taken. -> (grips, best first; reasons for the others)"""
    from haiku_molmo.so101 import REF, ang, propose1
    from world import touch
    near = cloud[np.linalg.norm(cloud - X, axis=1) < .07]; feel = lambda g, R, d=0.: touch((near - g.P + R[:, 1] * REF - R[:, 2] * d) @ R, g.g); R_ = lambda g: ik.R(g.pitch, g.turn, ik.az(g.q1)); G, no = square(ik, X, cloud, want=want, k=k, room=room, most=most)
    for g in G: g.touch, _ = feel(g, R_(g))
    good = [g for g in G if g.touch >= 5.]
    if good:
        for n, g in enumerate(good): g.rank, g.good = n, True
        return good, no
    G, rej = propose1(ik, X, cloud, k=k, want=want); rej = {**no, **rej}
    for g in G:
        roomier(ik, g, cloud, room, most); R = R_(g)
        for d in np.arange(DEEPER, .001, -.002):
            L, ok, _ = ik.line((g.P + R[:, 2] * d, g.pitch, g.turn), g.q1)
            if ok and not ik.hits(L[-1], ang(g.g)) and ik.cloud_hits(L[-1], g.g, cloud) <= 4: g.P = g.P + R[:, 2] * d; break
        g.touch, bite = feel(g, R); g.good = g.touch >= max(5., .5 * bite)
    N = cloud[np.linalg.norm(cloud - X, axis=1) < .03]                       # fingertips that close above the middle of a round part squeeze it out: such grips come last
    if len(N) > 8: z = np.percentile(N[:, 2], [2, 98]).mean(); G.sort(key=lambda g: max(0, g.P[2] + .008 * R_(g)[2, 2] - z - .002))
    good = [g for g in G if g.good]
    if good:
        for n, g in enumerate(good): g.rank = n
        return good, rej
    G, part = [], cloud[cloud[:, 2] > X[2] - .020]                           # what lies deeper than the fingers reach does not decide how wide the part is; whether the hand hits it is checked below
    for w, C in [(w, cloud) for w in dict.fromkeys((want, 90, 30))] + ([(want, part), (90, part)] if len(part) < .9 * len(cloud) else []):
        g, r = propose1(ik, X, C, k=5, want=w); G += [x for x in g if not any(np.linalg.norm(x.P - y.P) < .003 and x.pitch == y.pitch and x.turn == y.turn for y in G)]; rej = {n: rej.get(n, 0) + r.get(n, 0) for n in {**rej, **r}}
    out = []
    for n, g in enumerate(G):
        roomier(ik, g, cloud, room, most); R = R_(g); best = None
        for d in np.arange(DEEPER, -.0161, -.002):
            v, bite = feel(g, R, d); w = min(v, 10.) + .2 * min(bite, 24.) - .4 * max(0., bite - v - 4)          # finger that goes in without touching only gets in the way
            if best is not None and (bite < 8 or w <= best[0]): continue
            L, ok, _ = ik.line((g.P + R[:, 2] * d, g.pitch, g.turn), g.q1)
            if ok and not ik.hits(L[-1], ang(g.g)) and ik.cloud_hits(L[-1], g.g, cloud) + ik.cloud_hits(g.q1, g.g, cloud) <= 4: best = w, d, v
        if best: g.P = g.P + R[:, 2] * best[1]; g.touch = best[2]; g.rank = 100 - best[0] + 4 * abs(np.radians(g.pitch - want)) + .3 * n; out.append(g)
    return sorted(out, key=lambda g: g.rank), rej


def places(ik, P, want=60, n=24, wide=.05):
    """Where can this thing be held at all? Tries points spread over it with many hand angles, by geometry alone (no arm model yet).
    P: its points, z = 0 on the table -> [(mm that both fingers would touch, point)], best first"""
    from world import touch
    Q = P[P[:, 2] > .008]
    if len(Q) < 20: return []
    top = {}
    for i, z in zip(map(tuple, np.floor(Q[:, :2] / .006).astype(int)), Q): top[i] = z if i not in top or z[2] > top[i][2] else top[i]
    T = np.array(list(top.values())); k = [int(T[:, 2].argmax())]; d = np.full(len(T), 9.)
    while len(k) < min(n, len(T)): d = np.minimum(d, np.linalg.norm(T - T[k[-1]], axis=1)); k.append(int(d.argmax()))
    out = []
    for X in T[k]:
        N = P[np.linalg.norm(P - X, axis=1) < .06] - X; az = np.arctan2(X[1] - ik.st.pan[1], X[0] - ik.st.pan[0]); best = 0.
        for pitch in (90, 75, 60, 45):
            for turn in range(-90, 90, 30):
                R = ik.R(pitch, turn, az); L = N @ R; q = np.sort(L[(np.abs(L[:, 0]) < .006) & (L[:, 2] < .012), 1])
                if len(q) < 4: continue
                i = int(np.argmin(np.abs(q))); g = np.flatnonzero(np.diff(q) > .006); lo = q[g[g < i][-1] + 1] if (g < i).any() else q[0]; hi = q[g[g >= i][0]] if (g >= i).any() else q[-1]
                if hi - lo > wide: continue
                for deep in (.008, .014, .020): best = max(best, min(touch(L - [0, lo - .006, deep - .008], hi - lo + .012)[0], 14.) - abs(pitch - want) / 60)
        out.append((best, X))
    return sorted(out, key=lambda o: -o[0])
