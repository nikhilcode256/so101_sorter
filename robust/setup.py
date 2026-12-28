"""Everything that is measured once, while the arm visits the nine calibration poses: table height and lean, cube sizes, bin sizes and shapes.

The phone needs those poses to learn where it stands. At each of them the wrist camera takes a picture too, so this costs no extra motion; SAM works on the
pictures while the arm is on its way to the next pose. Nothing comes from the training setup.
"""
import json
import time

import cv2
import numpy as np

from robust import measure as M, sim as S, table_plane as TP
from robust.perception import perceive

BIN_WORDS = ("bowl", "cup", "open container", "box", "tray")
SURE = .003     # metres: a table height less certain than this should be felt with the fingertips


def aim(c, centre=(.24, 0.), reach=(.10, .20)):
    """what the wrist camera c looks at: (its place, the point on the table) or None if that is not the work area, or too near or far to measure"""
    p = -c["R"].T @ c["t"]; a = c["R"][2]
    if a[2] > -.5 or not .12 < p[2] < .38: return None                     # looks up or along the table, too near or too far
    g = p[:2] - a[:2] * p[2] / a[2]; return None if abs(g[0] - centre[0]) > reach[0] or abs(g[1] - centre[1]) > reach[1] else (p, g)


def choose(poses, wrist_cam, n=9, centre=(.24, 0.), reach=(.10, .20), first=None):
    """From many allowed arm poses (radians), the n that differ most, for the phone (joints) and for the wrist camera (what it sees, from which side and height).
    wrist_cam(q) -> OpenCV camera"""
    G, keep = [], []
    for q in poses:
        o = aim(wrist_cam(q), centre, reach)
        if o is None: continue
        p, g = o
        G.append([*g * 6., *(p[:2] - g) * 7., p[2] * 4., *(np.asarray(q)[:5] * [.35, .35, .35, .25, .1])]); keep.append(q)
    if not keep: return []
    G = np.array(G); I = [int(np.argmin(np.linalg.norm(G - (G.mean(0) if first is None else G[0]), axis=1)))]; m = np.linalg.norm(G - G[I[0]], axis=1)
    while len(I) < min(n, len(keep)): i = int(m.argmax()); I.append(i); m = np.minimum(m, np.linalg.norm(G - G[i], axis=1))
    return [keep[i] for i in I]


def sights(seg, rgb, hand, k, words=BIN_WORDS, small=700):
    """one straightened wrist picture -> what M.scene wants of it. hand: pixels that show the fingers or nothing"""
    d = perceive(seg, rgb, words); out = []; every = [o["mask"] for v in (d["cubes"], d["bins"]) for o in v.values()]; h, w = hand.shape; edge = np.ones((h, w), bool); edge[3:-3, 3:-3] = False; edge |= cv2.dilate(hand.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for kind, v in (("cube", d["cubes"]), ("bin", d["bins"])):
        for c, o in v.items():
            m = o["mask"] & ~hand
            if m.sum() < small or m.sum() < .6 * o["mask"].sum(): continue               # the red finger itself, or hardly visible
            n, lb, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); m = lb == 1 + st[1:, 4].argmax()
            if kind == "cube" and (m & edge).sum() > 2.5 * np.sqrt(m.sum()): continue    # cut off: its size would be a guess
            ig = np.any([q for q in every if q is not o["mask"]] or [np.zeros_like(m)], axis=0) | hand; out.append((k, kind, c, m, ig & ~m))
    return out


def measured(pics, cams, seg, hand, say=print, pool=None, seen=None, phone=None, far=None):
    """pics: straightened wrist pictures, cams: their places (OpenCV), hand: mask of fingers / no picture; seen: sights already found while the arm was moving;
    phone: (picture, camera, pixels showing the arm) from the freshly calibrated phone: it sees every object, from a very different side
    -> dict(table, slope, sure, cubes, bins, missing [what needs another look], feel [the table should be touched])"""
    t = time.time(); seen = seen if seen is not None else [x for k, p in enumerate(pics) for x in sights(seg, p, hand, k)]; t1 = time.time(); F = []
    for k, p in enumerate(pics): F.append(~cv2.dilate((np.any([x[3] for x in seen if x[0] == k] or [np.zeros(hand.shape, bool)], axis=0) | hand).astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool))
    plane = TP.from_points(pics, cams, F, say=say); n = len(pics)
    if phone is not None: seen = seen + (sights(seg, phone[0], phone[2], n, small=250) if far is None else far); cams = [*cams, phone[1]]
    o = M.scene(cams, seen, plane, loose=(n,), pool=pool)
    if o is None: return None
    miss = [(k, c) for k, n in (("cube", "cubes"), ("bin", "bins")) for c in S.COL if not o[n].get(c, {}).get("ok")]; alike(o)
    say(f"  table {1e3 * o['tz']:+.1f} mm +- {1e3 * o['sure']:.1f}, lean {np.degrees(np.hypot(*o['slope'])):.1f} deg, from {'its pattern and ' if plane else ''}{len(o['cubes'])} cubes and {len(o['bins'])} bins; SAM {t1 - t:.1f} s, sums {time.time() - t1:.1f} s")
    return dict(o, missing=miss, feel=o["sure"] > SURE, pattern=plane is not None)


def alike(o):
    """bins usually come as a set. One that was seen badly takes the size of the others, if those agree and it does not contradict them clearly"""
    good = [b for b in o["bins"].values() if b["ok"]]
    if len(good) == 2 and good[0]["square"] == good[1]["square"] and abs(good[0]["r"] - good[1]["r"]) < .005 and abs(good[0]["h"] - good[1]["h"]) < .008:
        for c in S.COL:
            if not o["bins"].get(c, {}).get("ok"): o["bins"][c] = dict(good[0], ok=True, r=(good[0]["r"] + good[1]["r"]) / 2, h=(good[0]["h"] + good[1]["h"]) / 2, base=(good[0]["base"] + good[1]["base"]) / 2, copied=True, **({"xy": o["bins"][c]["xy"]} if c in o["bins"] else {}))
    return o


def complete(o):
    """fills in what could not be measured from what could, never from the things on our own table. -> what to tell: [(thing, how its size is known)]. ValueError if nothing of a kind was measured"""
    tell = []
    for n, kind in (("cubes", "cube"), ("bins", "bin")):
        D = o[n]; best = [d for d in D.values() if d["ok"]] or list(D.values()); mid = lambda k: float(np.median([d[k] for d in best]))  # noqa: E731
        if not best: raise ValueError(f"no {kind} could be measured")
        for c in S.COL:
            if c not in D: D[c] = dict(best[0], ok=False, copied=True, **(dict(half=mid("half")) if kind == "cube" else dict(r=mid("r"), base=mid("base"), h=max(d["h"] for d in best)))); D[c].pop("xy", None); tell.append((f"{c} {kind}", "not measured, taken to be like the others"))
            elif D[c].get("copied"): tell.append((f"{c} {kind}", "seen badly, taken to be like the others"))
            elif not D[c]["ok"]: tell.append((f"{c} {kind}", "only roughly measured"))
    return tell


def save(o, file):
    f = lambda v: v.tolist() if isinstance(v, np.ndarray) else [f(x) for x in v] if isinstance(v, (list, tuple)) else {k if isinstance(k, str) else " ".join(map(str, k)) if isinstance(k, tuple) else str(k): f(x) for k, x in v.items() if k not in ("cams",)} if isinstance(v, dict) else v.item() if isinstance(v, np.generic) else v  # noqa: E731
    json.dump(dict(f(o), made=time.strftime("%Y-%m-%d %H:%M:%S")), open(file, "w"), indent=1)


def sizes(o):
    """-> half {colour: m}, bin_size {colour: (inner radius, height)}, bins (for localize)"""
    return {c: q["half"] for c, q in o["cubes"].items()}, {c: (max(q["r"] - .0015, .02), q["h"]) for c, q in o["bins"].items()}, dict(o["bins"])
