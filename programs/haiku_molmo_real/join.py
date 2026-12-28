"""Phone view + wrist views -> one point cloud. Works from outlines and depth only: no shapes, colours or tasks.

The phone knows how far things are (their lower edge stands on the table) but sees them from low at the side, so their far edge
smears. The wrist camera sees from above where a thing ends, but Molmo's distances there are off as a whole. So:
  0 a thing whose distance the phone does not know (its foot is hidden) is moved along the phone's rays to where a wrist outline
    covers it best: two cameras fix the distance
  1 each thing in a wrist view is matched to the phone's thing it covers when the phone's points are drawn into the wrist picture
  2 its wrist distance is scaled as a whole until its points agree with the phone's surface
  3 phone points that fall outside its outline in a wrist view are dropped, and the wrist points are added
"""
import numpy as np
from scipy.spatial import cKDTree

from carve import which
from real_view import real_view


def triangulate(phone, P, V, masks, span=.12):
    """factor on the distance from the phone at which the points P fall best into one of the outlines seen by V; None if they never do"""
    S = np.linspace(1 - span, 1 + span, 49); h, w = V.hw; C = np.zeros((len(S), len(masks)))
    for i, s in enumerate(S):
        uv, z = V.project(phone.pos + (P[::3] - phone.pos) * s); k = np.floor(uv).astype(int); ok = (z > .03) & (k >= 0).all(1) & (k[:, 0] < w) & (k[:, 1] < h)
        if ok.sum() > .3 * len(ok): C[i] = [m[k[ok, 1], k[ok, 0]].mean() for m in masks]
    if not len(masks) or C.max() < .6: return None
    c = C[:, C.max(0).argmax()]; return float(S[c > c.max() - .03].mean())


def join(phone, things, wrists, room=2):
    """phone, things: from real_view. wrists: list of measure(..., side=False). room: pixels an outline may be off.
    -> (cloud of everything, report). A thing no wrist view saw keeps its phone points."""
    P = [phone.cloud(t["mask"] & (phone.depth > 0), 1) for t in things]; keep = [np.ones(len(p), bool) for p in P]; add = [[] for _ in P]; rep = []
    for n, w in enumerate(wrists):
        V, W = real_view(w); h, wd = V.hw; at = []
        for b, t in enumerate(things):
            if not t.get("sure", True) and len(P[b]):
                r = triangulate(phone, P[b], V, [x["mask"] for x in W])
                if r: P[b] = phone.pos + (P[b] - phone.pos) * r
        for p in P:
            uv, z = V.project(p); i = np.floor(uv).astype(int); ok = (z > .03) & (i >= 0).all(1) & (i[:, 0] < wd) & (i[:, 1] < h); at.append((np.clip(i, 0, [wd - 1, h - 1]), ok & ~w["robot"][np.clip(i[:, 1], 0, h - 1), np.clip(i[:, 0], 0, wd - 1)]))
        near = [which(p, dict(R=V.R, t=V.pos, f=V.fx), [t["mask"] for t in W]) if len(p) else None for p in P]
        for a, t in enumerate(W):
            b = near.index(a) if near.count(a) == 1 else None                 # one outline, one thing
            if b is None: rep.append(dict(view=n, name=t["name"], match=None)); continue
            q = V.cloud(t["mask"] & (V.depth > 0), 2) - V.pos; tree = cKDTree(P[b]); few = q[::max(1, len(q) // 1500)]; best = min((float(np.median(np.minimum(tree.query(V.pos + few * r)[0], .02))), r) for r in np.arange(.78, 1.27, .005))
            if not .8 < best[1] < 1.245: rep.append(dict(view=n, name=t["name"], match=None, thing=things[b]["name"], raw=V.pos + q)); continue       # no scale fits: its depth is of no use, its outline still is
            i, ok = at[b]; y, x = np.nonzero(t["mask"]); D = np.ones((h, wd), bool); D[t["mask"]] = False
            if room: import cv2; D = ~(cv2.dilate(t["mask"].astype(np.uint8), np.ones((2 * room + 1,) * 2, np.uint8)) > 0)
            keep[b] &= ~(ok & D[i[:, 1], i[:, 0]]); add[b].append(V.pos + q * best[1]); rep.append(dict(view=n, name=t["name"], match=things[b]["name"], thing=things[b]["name"], raw=V.pos + q, points=V.pos + q * best[1], scale=round(float(best[1]), 3), apart_mm=round(1e3 * best[0], 1), dropped=round(float((ok & D[i[:, 1], i[:, 0]]).mean()), 2)))
    out = [np.vstack([p[k], *a]) for p, k, a in zip(P, keep, add)]
    return (np.vstack(out) if out else np.zeros((0, 3))), out, rep