"""Where the phone stands when it has been moved to somewhere quite different: a new room, the other side of the arm. One picture of the arm, nothing moves.

  C, P, on, same = anywhere(sight, rgb, seen, m, f, mask)        mask: the arm in the picture, cut out by SAM (live/slow.py), or None: then what the eye takes for the arm

It begins from places all round the arm and at several distances, lays the drawn arm onto the picture from each, and keeps the place where it fits best. A wrong place can lie on many edges of a picture by chance
(77 % on 27 Dec), so two witnesses that know nothing of each other are asked: the edges of the picture, and how well the drawn arm covers the arm that was cut out."""
import numpy as np

SIDES, FAR, HIGH = np.radians(np.arange(-180, 180, 20)), (.5, .75, 1.1), np.radians((12, 28, 45))       # directions, distances (m) and heights from which it begins; the last pulls go anywhere between them
EDGES, COVER = .72, .80                 # both witnesses at least this good, else the place is not known
APART = .15, 12.                        # m, deg: places further apart than this are two different answers
CLEARER = .05                           # by this much both witnesses together must speak more for the best answer than for any other place that fits


def looking(eye, at):
    z = at - eye; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); return np.c_[x, np.cross(z, x), z]


def cover(sight, m, C, mask):
    """drawn arm against the arm cut out of the picture: what both have, of what either has"""
    from arm_model import jaw_rad
    from live.robot import FLIP
    D = np.asarray(sight.sil.render(np.append(m[:5], jaw_rad(100 * m[5])), np.asarray(C["R"]) @ FLIP, np.asarray(C["t"]), C["f"], 480)) > 0; return float((D & mask).sum() / max((D | mask).sum(), 1))


def differ(A, B):
    return np.linalg.norm(A["t"] - B["t"]) > APART[0] or np.degrees(np.arccos(np.clip((np.trace(A["R"].T @ B["R"]) - 1) / 2, -1, 1))) > APART[1]


def answers(sight, rgb, seen, m, f, mask=None, at=np.array([.12, 0., .10])):
    """-> [(cover, share of the outline on edges, C, P)], the best first, each a different place"""
    from live.armsight import ARM
    import cv2
    seg = np.asarray(seen).copy(); whole = mask if mask is not None else np.kron(seg == ARM, np.ones((4, 4), bool))
    if mask is not None: small = cv2.resize(mask.astype(np.float32), (160, 120), interpolation=cv2.INTER_AREA) > .5; seg[seg == ARM] = 0; seg[small] = ARM
    L = []
    for a in SIDES:
        for d in FAR:
            for e in HIGH:
                p = at + d * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]); o = sight.pull(rgb, seg, m, dict(R=looking(p, at), t=p, f=float(f)), (.12, .25, .01))
                if o[0]["t"][2] > .05 and np.isfinite(o[2]): L.append((cover(sight, m, o[0], whole), float(o[2]), o[0], o[1]))
    L.sort(key=lambda q: -q[0]); L[:8] = [max(((cover(sight, m, o[0], whole), float(o[2]), o[0], o[1]) for o in [sight.pull(rgb, seg, m, C, (.05, .1, .01), False)]), key=lambda q: q[0]) if on < .95 else (c, on, C, P) for c, on, C, P in L[:8]]; L.sort(key=lambda q: -(q[0] + q[1])); out = []
    for q in L:
        if all(differ(q[2], w[2]) for w in out): out.append(q)
    return out


def anywhere(sight, rgb, seen, m, f, mask=None):
    """-> (C, P, share of the outline on edges, cover) or None when the place is not clear"""
    A = answers(sight, rgb, seen, m, f, mask)
    if not A or A[0][1] < EDGES or A[0][0] < COVER or any(q[1] >= EDGES and q[0] + q[1] > A[0][0] + A[0][1] - CLEARER for q in A[1:]): return None
    c, on, C, P = A[0]; return C, P, on, c


def cut_out(rgb, wait=60.):
    """SAM's outline of the arm in one picture, bool 480 x 640, or None: SAM is not installed, takes too long or sees no robot"""
    import time

    from live.slow import PYTHON, Slow
    if not PYTHON.exists(): return None
    s = Slow(words=("robot",), size=1008, breath=False, thr=.3); t = time.time()
    try:
        while not s.ask("phone", 0., rgb):
            if s.dead or time.time() - t > wait: return None
            time.sleep(.1)
        while time.time() - t < wait and not s.dead:
            if A := s.answers(): T = A[0]["things"]; return max(T, key=lambda q: q["score"])["mask"] if T else None
            time.sleep(.05)
    finally: s.close()
    return None
