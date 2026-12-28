"""The wrist camera as a fast ruler: where is ONE cube of known colour, near a predicted place? About 10 ms, no network.

SAM 3 finds the objects and names their colours (about 1 s). While the hand approaches, only small corrections are needed, and those come from here:
colour relative to brightness and to the surroundings of this very picture -> outline -> the same known-shape fit as in localize.py.
Nothing is assumed about the table. If the outline does not look like the cube (IoU below GOOD), the answer is None and SAM decides instead.
"""
import cv2
import numpy as np

from robust import localize as LO
from robust.perception import PROTO

GOOD = .85       # outline overlap needed before a sighting counts
CLEAR = .6      # share of the cube that must be in the picture and clear of the fingers
FAR = .040       # metres: a sighting further than this from the predicted place is another object


def outlines(rgb, col, centre, rad, block, s=2, share=1.):
    """-> candidate full-size masks of the coloured blob nearest `centre` (pixels). A cube often shows a bright pale face and a dark one, so several
    ways to weigh brightness and several thresholds are tried; the known shape decides between them afterwards."""
    h, w = rgb.shape[:2]; im = cv2.GaussianBlur(cv2.resize(rgb, (w // s, h // s), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2Lab); bl = cv2.resize(block.astype(np.uint8), (w // s, h // s), interpolation=cv2.INTER_NEAREST) > 0
    L = lab[..., 0]; ref = np.median(lab[~bl], 0); ab = lab[..., 1:] - ref[1:] * np.minimum(L / max(ref[0], 5.), 1.)[..., None]  # a colour cast fades in the dark
    a = np.radians(PROTO[col]); u = np.array([np.cos(a), np.sin(a)]); lean = ab @ u - .4 * np.abs(ab @ np.array([-u[1], u[0]]))
    yy, xx = np.mgrid[0:h // s, 0:w // s]; far = np.hypot(xx - centre[0] / s, yy - centre[1] / s); near = (far < .6 * rad / s) & ~bl; want = share * np.pi * (rad / s) ** 2; out = []
    if near.sum() < 60: return []
    for dark in (12., 30., 90.):  # small: dark faces count as much as bright ones; large: shadows with a tinge of colour do not
        sc = np.where(bl, -1., lean / (L + dark)); top = float(np.percentile(sc[near], 60))
        if top * (50 + dark) < 4.: continue  # nothing of that colour here
        for t in (.3, .5, .7):
            m = cv2.morphologyEx((sc > t * top).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, lb, st, ce = cv2.connectedComponentsWithStats(m)
            big = [i for i in range(1, n) if .4 * want < st[i, 4] < 2.2 * want]
            if not big: continue
            k = min(big, key=lambda i: np.hypot(*(ce[i] - np.array(centre) / s))); c, _ = cv2.findContours((lb == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(c, key=cv2.contourArea); o = np.zeros((h // s, w // s), np.uint8); full = o.copy(); cv2.fillPoly(full, [c], 1); cv2.fillPoly(o, [cv2.convexHull(c)], 1)
            if full.sum() < .8 * o.sum() or any((o & q).sum() > .96 * (o | q).sum() for q in out): continue  # ragged, or the same again
            out.append(o)
    return [cv2.resize(o, (w, h), interpolation=cv2.INTER_NEAREST) > 0 for o in out]


def fit_cube(cam, mask, pos, yaw, half, block):
    """Known cube at the height pos[2] -> (xyz, yaw, IoU)"""
    b = max((LO.fit(cam, mask, block, lambda x: LO.cube_pts([x[0], x[1], pos[2]], x[2], half), [*pos[:2], y0], [.012, .012, .35], iters=5, n=30) for y0 in (yaw, yaw + .78)), key=lambda b: b[1])
    return np.array([b[0][0], b[0][1], pos[2]]), float((b[0][2] + np.pi / 4) % (np.pi / 2) - np.pi / 4), float(b[1])


def fit_any(cam, mask, pos, yaw, tz, block, half=.019, spread=.006):
    """Cube of unknown size standing on the table at height tz -> (xyz of its middle, yaw, IoU, half size)"""
    b = max((LO.fit(cam, mask, block, lambda x: LO.cube_pts([x[0], x[1], tz + abs(x[3])], x[2], abs(x[3])), [*pos[:2], y0, h0], [.012, .012, .35, spread / 2], iters=6, n=40) for h0 in (half - spread, half + spread) for y0 in (yaw, yaw + .78)), key=lambda b: b[1])
    h = float(abs(b[0][3])); return np.array([b[0][0], b[0][1], tz + h]), float((b[0][2] + np.pi / 4) % (np.pi / 2) - np.pi / 4), float(b[1]), h


def expected(cam, pos, yaw, half, block):
    """predicted middle and radius (pixels), and the share of the cube that is in the picture and clear of the hand; None if behind the camera"""
    uv, z = LO.project(cam, LO.cube_pts(np.asarray(pos, float), yaw, half))
    if (z < .02).any() or np.abs(uv).max() > 4000: return None
    h, w = block.shape; hull = cv2.convexHull(((uv + [w, h]) / 4).round().astype(np.int32)); m = np.zeros((3 * h // 4, 3 * w // 4), np.uint8); cv2.fillConvexPoly(m, hull, 1); a = max(int(m.sum()), 1)
    clear = (m[h // 4:h // 2, w // 4:w // 2] > 0) & ~block[::4, ::4]; return uv.mean(0), float(4 * np.sqrt(a / np.pi)), clear.sum() / a


def glance(rgb, cam, col, pos, yaw, half, block, blank=None, good=GOOD):
    """-> dict(pos, yaw, iou) or None. cam: OpenCV style; pos, yaw: where the cube should be; block: pixels that show the hand or nothing; blank: only the latter."""
    e = expected(cam, pos, yaw, half, block); best = None
    if e is None or e[2] < CLEAR: return None
    rim = np.zeros(rgb.shape[:2], np.uint8) if blank is None else blank.astype(np.uint8); rim = rim.copy(); rim[[0, -1]] = 1; rim[:, [0, -1]] = 1; rim = cv2.dilate(rim, np.ones((7, 7), np.uint8)) > 0
    for m in outlines(rgb, col, e[0], e[1], block, share=e[2]):
        if (m & rim).sum() > 2. * np.sqrt(m.sum()): continue  # cut by the picture's edge: its place would be a guess
        p, y, iou = fit_cube(cam, m, pos, yaw, half, block)
        if best is None or iou > best["iou"]: best = dict(pos=p, yaw=y, iou=iou)
        if iou > .95: break
    return best if best and best["iou"] >= good and np.linalg.norm(best["pos"][:2] - np.asarray(pos)[:2]) < FAR else None
