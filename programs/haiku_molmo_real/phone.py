"""Where does the phone stand, and how strong is its lens? Found from the arm's own outline: no marker, nothing about objects or tasks.

start()      at every start of arm.py --live. The arm goes home, and the phone's picture is compared with the one kept from the
             last calibration: nothing has shifted -> that calibration is used, nothing is calibrated.
             It has slipped a little: fold, small correction (real_tower's phone_moved.py).
             It stands somewhere else, or it is another phone: calibrate().
calibrate()  the arm visits POSES poses of its own choice. Every path is checked first and watched by the guard, and the hand stays
             at least 100 mm above the table. Two halves of the pictures are fitted apart from each other: how far they
             disagree on the table is the honest error of the result, and too much of it means no start.
Moved        while the program runs: has the phone been bumped or carried away since the start?

Results go to phone_camera.json and phone_ref/ in this folder. The kit's and real_tower's own files are only read.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from arm_model import jaw_rad
from motion import Refused
from server import HOME, Bad

HERE = Path(__file__).resolve().parent
import armfile  # noqa: E402
MINE, REF = armfile.DIR / "phone.json", armfile.DIR / "phone_ref"
POSES = 9
EDGE = .2            # rad: the poses stay this far from the end of every joint, where it would push against its own stop
HIGH = .10                    # m: grip point and fingertips stay above this while calibrating
SEEN = .70                    # share of outline overlap from which one picture is good enough to know roughly where the phone is
GOOD = dict(fit=.78, edge=2.5, apart=12., folded=.80)          # mean overlap, pixels, mm between the two halves, overlap in the folded pose (not used for the fit)
GRID = np.array([[x, y] for x in (.14, .22, .30) for y in (-.18, 0., .18)])


class NotFound(Exception): """the phone's place is not known; the arm must not start"""


def outline(seg, rgb):
    from robust.runtime import arm_mask
    return arm_mask(seg, rgb)


def joints(cam, r): return np.r_[np.radians(np.asarray(r, float)[:5] + np.array(cam["joint_offset_deg"][:5])), jaw_rad(r[5])]
def turned(a, b): return float(np.degrees(np.linalg.norm(Rot.from_matrix(np.asarray(a["R"]).T @ np.asarray(b["R"])).as_rotvec())))


def on_table(a, b, z):
    """mm by which camera b puts points of the table beside where camera a has them"""
    from robust.calib_cam import on_plane, project
    X = np.c_[GRID, np.full(len(GRID), z)]; return 1e3 * np.linalg.norm(on_plane(project(X, np.asarray(a["R"]), np.asarray(a["t"]), a["f"]), b, z) - GRID, axis=1)


def fit(sil, M, Q, cam, lens=(1.,), free=False, scale=10.):
    """arm outlines + joint angles -> (camera, overlap of each picture, pixels between the outlines). lens: factors on the focal length to start from"""
    from robust.calib_cam import fit_joint, score
    best = None
    for s in lens:
        f = cam["f"] * s; [(R, t, g)], _ = fit_joint(sil, [(M, np.array(Q))], [(np.asarray(cam["R"], float), np.asarray(cam["t"], float), f)], fix_f=None if free else f, scale0=scale, rounds=10); I, D = score(sil, M, Q, R, t, g)
        if best is None or I.mean() > best[1].mean(): best = dict(cam, R=R.tolist(), t=np.asarray(t).tolist(), f=float(g)), I, D
        if best[1].mean() > .85: break
    return best


def aimed(sil, m, q, cam):
    """the same standpoint, but turned so that the arm is drawn where it is seen: a phone that only looks elsewhere"""
    R, t, f = np.asarray(cam["R"], float), np.asarray(cam["t"], float), cam["f"]; mid = lambda a: np.array([np.nonzero(a)[1].mean(), np.nonzero(a)[0].mean()])
    a = sil.render(q, R, t, f); e = (mid(a) if a.sum() > 50 else np.array([320., 240.])) - mid(m); w = lambda uv: np.array([(uv[0] - 320) / f, -(uv[1] - 240) / f, -1.]) / np.linalg.norm([(uv[0] - 320) / f, (uv[1] - 240) / f, 1.])
    A, B = w(mid(m) + e), w(mid(m)); v = np.cross(B, A); s = np.linalg.norm(v); turn = Rot.from_rotvec(v / s * np.arcsin(min(1., s))) if s > 1e-9 else Rot.identity()
    return dict(cam, R=(R @ turn.as_matrix()).tolist())


def rough(sil, m, q, cam, say=print):
    """one picture of the arm -> (camera, overlap, pixels): near the last place, then the same place but turned, then from all sides. Good enough to visit the poses, no more."""
    best = cam, np.zeros(1), np.full(1, 99.)
    def go(start, lens=(1.,)):
        nonlocal best
        try: b = fit(sil, [m], [q], start, lens, scale=14.)
        except (ValueError, np.linalg.LinAlgError): return                           # nothing of the drawn arm lies near the seen one
        if b[1][0] > best[1][0]: best = b
    go(cam)
    if best[1][0] < SEEN: go(aimed(sil, m, q, cam), (1., .9, 1.1))
    if best[1][0] < SEEN: go(cam, (.85, .92, 1.08, 1.18))
    if best[1][0] < SEEN:
        from robust.calib_cam import fit_coarse
        say("the phone is not near its last place: looking for it from all sides, about a minute ...")
        for _, R, t, f in fit_coarse(sil, [m], np.array([q]), n=400, keep=6, fov=(58, 78)): go(dict(cam, R=R.tolist(), t=np.asarray(t).tolist(), f=float(f)))
    return best


def still(arm):
    """a picture with the arm at rest -> rgb, reading"""
    for _ in range(4):
        a = arm.read(); arm.tick() if arm.sim else time.sleep(.35); rgb = arm.frame("top").copy(); b = arm.read()
        if np.abs(a - b)[:5].max() < .4: break
    return rgb, b


# -------------------------------------------------------------------- the poses
def lowest(k):
    """height above the table of the lowest corner of forearm, wrist and hand, in the pose the arm model was last put in"""
    m, d = k.m, k.d; return min(d.geom_xpos[i][2] + (d.geom_xmat[i].reshape(3, 3) @ m.geom_aabb[i, :3])[2] - np.abs(d.geom_xmat[i].reshape(3, 3)[2]) @ m.geom_aabb[i, 3:] for i in k.near) - k.tz


def poses(E, n=POSES, tries=6000, seed=0):
    """Arm poses that differ as much as possible, high above the table, away from the phone, wholly in the picture -> joint angles, more than needed"""
    k, c = E.k, E.camera; L = E.mv.L; C, F = [], []; R, t = np.asarray(c["R"]), np.asarray(c["t"]); w = np.array([1.2, 1., 1., .6, .3])
    for q in np.random.default_rng(seed).uniform(k.lo + EDGE, k.hi - EDGE, (tries, 5)):
        P = k.pose(q)[0]
        if not (HIGH + .02 < P[2] - k.tz < L.z_top - .02 and L.x[0] + .02 < np.hypot(*P[:2]) and P[0] < L.x[1] - .02 and abs(P[1]) < L.y[1] - .02) or np.linalg.norm(P - t) < .16: continue
        o = k.clearance(q, .3)
        if lowest(k) < HIGH - .02 or o["phone"] < L.phone + .02 or o["self"] < -.0015: continue
        m = E.sil.render(np.r_[q, .3], R, t, c["f"], 240)
        if m[0].sum() + m[-1].sum() + m[:, 0].sum() + m[:, -1].sum() > 6: continue
        C.append(q); F.append(q * w)
        if len(C) >= 160: break
    F, S = np.array(F), []
    if not len(C): return []
    d = np.linalg.norm(F - E.mv.q * w, axis=1)
    while len(S) < min(len(C), 2 * n): i = int(d.argmax()); S.append(i); d = np.minimum(d, np.linalg.norm(F - F[i], axis=1)); d[i] = -1
    return [C[i] for i in S]


def visit(E, seg, say=print):
    """goes to the poses, the nearest one first -> outlines, readings, pictures"""
    stage, E.stage = E.stage, "air"; M, Q, I, left = [], [], [], None
    try:
        try: E.home()
        except Bad as e: raise NotFound(f"the arm cannot rise safely from where it stands: {e}") from e
        P = poses(E); left, spare = P[:POSES], P[POSES:]; say(f"{len(left)} poses to visit, {len(spare)} spare ones")
        while left and len(M) < POSES:
            i = int(np.argmin([np.abs(q - E.mv.q).max() for q in left])); q = left.pop(i)
            try: r = E.joint_go(q, f"camera pose {len(M) + 1}")
            except (Bad, Refused) as e:
                if E.stop_hit(): raise
                say(f"  left out: {e}"); left += spare[:1]; spare = spare[1:]; continue
            if r: raise NotFound(f"stopped on the way: {r}")
            rgb, x = still(E.arm); m = outline(seg, rgb); say(f"  pose {len(M) + 1} of {POSES}: the phone {'sees the arm' if m is not None else 'does NOT see the arm'}")
            if m is None: left += spare[:1]; spare = spare[1:]; continue
            M.append(m); Q.append(x); I.append(rgb)
    finally: E.stage = stage
    return M, Q, I


def solve(sil, M, Q, cam, tz, say=print):
    """outlines -> (camera, report). Position, direction and lens together; pictures that do not go with the rest are dropped"""
    if len(M) < 6: raise NotFound(f"the arm could be seen in only {len(M)} poses")
    Q = [joints(cam, r) for r in Q]; c, I, D = fit(sil, M, Q, cam, (1., .9, 1.1, 1.22), True, 14.); keep = [i for i in range(len(M)) if I[i] > np.median(I) - .08 and D[i] < 6]
    if len(keep) < 6: raise NotFound(f"only {len(keep)} of {len(M)} pictures of the arm go together: the arm may be partly hidden, or the light is poor")
    M, Q = [M[i] for i in keep], [Q[i] for i in keep]; c, I, D = fit(sil, M, Q, c, free=True, scale=4.)
    push = lambda s: dict(c, R=(np.asarray(c["R"]) @ Rot.from_rotvec(np.radians([s, -s, s])).as_matrix()).tolist(), t=(np.asarray(c["t"]) + .012 * s * np.array([1, -1, 1])).tolist(), f=c["f"] * (1 + .03 * s))          # each half starts from its own wrong place: from the finished result it would not move
    H = [fit(sil, M[i::2], Q[i::2], push(s), free=True, scale=8.)[0] for i, s in ((0, 1), (1, -1))]; apart = float(on_table(H[0], H[1], tz).max())
    return c, dict(pictures=len(keep), fit=round(float(I.mean()), 3), edge=round(float(np.median(D)), 2), apart=round(apart, 1), lens=round(c["f"], 1), used=keep)


def drawn(sil, I, Q, cam, f):
    """the pictures with the fitted outline on them, to look at"""
    T = []
    for rgb, r in zip(I, Q):
        a = sil.render(joints(cam, r), np.asarray(cam["R"]), np.asarray(cam["t"]), cam["f"]); s = cv2.findContours(a.astype(np.uint8), 0, 2)[0]; p = rgb[..., ::-1].copy(); cv2.drawContours(p, s, -1, (0, 255, 255), 1); T.append(p)
    T += [np.zeros_like(T[0])] * (-len(T) % 3); cv2.imwrite(str(f), np.vstack([np.hstack(T[i:i + 3]) for i in range(0, len(T), 3)]))


def calibrate(E, seg, out, say=print):
    """E: an episode whose camera is roughly right (within a few cm) -> camera"""
    from robust.calib_cam import ArmSil
    say(f"\nCAMERA CALIBRATION: the arm visits {POSES} poses, the hand at least {1e3 * HIGH:.0f} mm above the table. SPACE stops it."); E.see(); E.k.set_obstacles(E.obstacles()); sil = ArmSil(); M, Q, I = visit(E, seg, say); np.savez_compressed(out / "phone_poses.npz", M=np.array(M), Q=np.array(Q), I=np.array(I))
    say("working out where the phone stands ..."); cam, o = solve(sil, M, Q, E.camera, E.tz, say); drawn(sil, I, Q, cam, out / "phone_poses.png"); say(f"  {o['pictures']} pictures, outline fits {o['fit']}, {o['edge']} px off, lens {o['lens']} px; two halves of the pictures disagree by up to {o['apart']} mm on the table")
    bad = [w for w, b in (("the outline fits badly", o["fit"] < GOOD["fit"]), ("the outline is too far off", o["edge"] > GOOD["edge"]), ("the two halves disagree too much", o["apart"] > GOOD["apart"])) if b]
    if bad: raise NotFound("calibration not good enough: " + ", ".join(bad) + f". Look at {out / 'phone_poses.png'}")
    return dict(cam, made=time.strftime("%Y-%m-%d %H:%M:%S") + " by haiku_molmo_real/phone.py", report=o)


# -------------------------------------------------------------------- has it moved?
def shift(a, free, b, skip=None):
    """points of picture a (where free) looked up in picture b, leaving out what lies in skip there -> how many were looked for, share found again, how far their middle has moved (px)"""
    a, b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) if x.ndim == 3 else x for x in (a, b)); p = cv2.goodFeaturesToTrack(a, 400, .01, 8, mask=free.astype(np.uint8))
    if p is None: return 0, 0., 99.
    if skip is not None: i = p[:, 0].astype(int); p = p[~skip[i[:, 1], i[:, 0]]]
    if not len(p): return 0, 0., 99.
    k = dict(winSize=(21, 21), maxLevel=4); q, s, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **k); r, u, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **k); ok = (s[:, 0] > 0) & (u[:, 0] > 0) & (np.linalg.norm(p - r, axis=2)[:, 0] < 1.)
    return len(p), float(ok.mean()), float(np.linalg.norm(np.median((q - p)[ok, 0], 0))) if ok.any() else 99.


def wide(m): return cv2.dilate(np.asarray(m).astype(np.uint8), np.ones((15, 15))) > 0


def unmoved(rgb, arm, sil, cam, ref=None):
    """Same place as at the last calibration? The room must not have shifted in the picture, and neither may the arm's foot (else the arm slipped on the table).
    A turn of 0.2 deg shows as 2 px; the same place gives 0.1 px. -> (yes/no, sentence)"""
    from robust.calib_cam import project
    try: J = json.loads((REF / "ref.json").read_text()); old = cv2.imread(str(REF / "ref.png"))[..., ::-1].copy() if ref is None else ref
    except (OSError, ValueError, TypeError): return False, "no picture kept from the last calibration"
    R, t = np.asarray(cam["R"]), np.asarray(cam["t"]); was = sil.render(joints(cam, J["reading"]), R, t, cam["f"]); n, share, px = shift(old, ~wide(was), rgb, wide(arm))
    X = np.array([[x, y, z] for x in (-.045, .055) for y in (-.05, .05) for z in (cam.get("table_z", -.008), .03)]); foot = np.zeros(was.shape, np.uint8); cv2.fillConvexPoly(foot, cv2.convexHull(project(X, R, t, cam["f"]).astype(np.float32)).astype(np.int32), 1); nf, sf, pf = shift(old, foot > 0, rgb)
    if n < 60 or share < .4: return False, f"the phone's picture is a different one now ({100 * share:.0f} % of {n} points found again)"
    if px > 1.: return False, f"the phone's picture has shifted by {px:.1f} pixels since its calibration"
    if nf >= 8 and sf >= .4 and pf > 1.5: return False, f"the arm's foot has shifted by {pf:.1f} pixels: the arm has slipped on the table"
    return True, f"the phone has not moved since its calibration ({px:.2f} pixels)"


# -------------------------------------------------------------------- at the start
def camera_file(other):
    """the newest calibration made here, else the one real_tower uses"""
    return MINE if MINE.exists() else other


def start(src, camera, seg, tz, episode, fold, kit_camera, out, say=print):
    """-> camera whose place is known. Raises NotFound. If the phone has not moved, the arm is at home afterwards; else it is folded and the motors hold it.
    episode(camera) -> a live, guarded Episode at the arm's present pose. fold(camera) -> guarded arm, or None if it was folded already."""
    import phone_moved as PM
    from robust.calib_cam import ArmSil, iou
    if REF.exists(): PM.REF = REF
    base = camera if MINE.exists() else kit_camera; sil = ArmSil(); rgb, r = src.frame("top").copy(), src.read(); m = outline(seg, rgb)
    if m is None: raise NotFound("the arm was not recognised in the phone's picture. The whole arm must be visible")
    same, why = unmoved(rgb, m, sil, camera) if MINE.exists() else (False, "no calibration of this phone yet"); 
    if same:                                                                  # the kept calibration is good, so the arm can go home safely; there it is looked at once more
        E = episode(camera); E.stage = "air"
        try: E.see(); E.k.set_obstacles(E.obstacles()); say(E.home()); rgb, r = still(E.arm); m = outline(seg, rgb)
        except Bad as e: raise NotFound(f"the arm cannot go home safely from where it stands: {e}") from e
        finally: E.arm.g.close()
        if m is None: raise NotFound("the arm was not recognised in the phone's picture. The whole arm must be visible")
        same, why = unmoved(rgb, m, sil, camera)
    say(why + (": no calibration needed" if same else ""))
    if same: return camera
    guess, I, D = rough(sil, m, joints(camera, r), camera, say)
    n = turned(base, guess); say(f"phone: arm outline fits {I[0]:.2f}, turned about {n:.1f} deg since its calibration")
    if I[0] < SEEN: raise NotFound(f"the arm's outline does not fit well enough to know even roughly where the phone stands ({I[0]:.2f}, needs {SEEN}). Put it back about where it was, with the whole arm in the picture")
    if n <= PM.LIMITS["turn"] and guess["f"] == camera["f"]:                       # a small slip: the exact way, from points on the folded arm and the table
        a = fold(dict(guess, joint_offset_deg=camera["joint_offset_deg"])); cam, note, ok = PM.refresh(a or src, base, seg, tz, base)
        if a: a.g.close()
        say(note)
        if ok: return cam
    E = episode(guess)
    try: cam = calibrate(E, seg, out, say)
    finally: E.arm.g.close()                                                 # the motors hold; the next guard takes over
    a = fold(cam); arm = a or src
    try: rgb, r = src.frame("top").copy(), arm.read(); m = outline(seg, rgb); v = 0. if m is None else float(iou(m, sil.render(joints(cam, r), np.asarray(cam["R"]), np.asarray(cam["t"]), cam["f"])))
    finally: a and a.g.close()
    say(f"check in the folded pose, which was not used for the fit: outline fits {v:.2f}")
    if v < GOOD["folded"]: raise NotFound(f"the new calibration does not fit the folded arm ({v:.2f}, needs {GOOD['folded']})")
    REF.mkdir(exist_ok=True); cv2.imwrite(str(REF / "ref.png"), rgb[..., ::-1]); (REF / "ref.json").write_text(json.dumps(dict(reading=np.asarray(r, float).round(3).tolist(), camera=cam), indent=1)); MINE.write_text(json.dumps(cam, indent=1)); say(f"kept in {MINE.name}"); return cam


# -------------------------------------------------------------------- while it runs
def evened(g):
    """a grey picture with the light taken out: every small area gets the same brightness and contrast, so a lamp that is switched off changes little"""
    g = g.astype(np.float32); m = cv2.GaussianBlur(g, (0, 0), 12); s = np.sqrt(cv2.GaussianBlur((g - m) ** 2, (0, 0), 12)); return np.clip(128 + 40 * (g - m) / (s + 4), 0, 255).astype(np.uint8)


class Moved:
    """Compares the phone's picture with the one from the start, outside the arm. Things that are moved about on the table do not matter: most points lie elsewhere."""
    FEW, SHIFT = 60, 4.               # points needed to say anything; pixels the middle point may have moved
    SAME = 30                         # marks that must fit one single movement of the picture; two pictures of different places reach about 10 by chance

    def __init__(self, rgb, arm):
        self.a = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); self.arm = arm.copy(); free = (cv2.dilate(arm.astype(np.uint8), np.ones((15, 15))) == 0).astype(np.uint8); p = cv2.goodFeaturesToTrack(self.a, 400, .01, 8, mask=free); self.p = np.zeros((0, 1, 2), np.float32) if p is None else p

    def why(self, rgb, arm):
        """-> None, or what is wrong"""
        i = self.p[:, 0].astype(int); p = self.p[~(cv2.dilate(arm.astype(np.uint8), np.ones((15, 15))) > 0)[i[:, 1], i[:, 0]]] if len(i) else self.p
        if len(p) < self.FEW: return None
        b = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); k = dict(winSize=(21, 21), maxLevel=4); q, s, _ = cv2.calcOpticalFlowPyrLK(self.a, b, p, None, **k); r, t, _ = cv2.calcOpticalFlowPyrLK(b, self.a, q, None, **k)
        ok = (s[:, 0] > 0) & (t[:, 0] > 0) & (np.linalg.norm(p - r, axis=2)[:, 0] < 1.); d = np.linalg.norm(np.median((q - p)[ok, 0], 0)) if ok.any() else 99.
        if ok.mean() < .3 and (m := self.other_light(b, arm)) is not None: d = m      # few points found again: often only the light is different
        elif ok.mean() < .08: return f"the phone sees something else than at the start (only {100 * ok.mean():.0f} % of it was found again)"
        return f"the phone's picture has shifted by {d:.0f} pixels since the start" if d > self.SHIFT else None

    def other_light(self, b, arm):
        """how many pixels the picture has moved, found from marks that do not depend on the light -> None if the two pictures do not show the same place"""
        o = cv2.ORB_create(3000, fastThreshold=5); near = lambda m: (cv2.dilate(m.astype(np.uint8), np.ones((15, 15))) == 0).astype(np.uint8); (k, x), (l, y) = (o.detectAndCompute(evened(g), near(m)) for g, m in ((self.a, self.arm), (b, arm)))
        if x is None or y is None: return None
        M = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(x, y)
        if len(M) < self.SAME: return None
        p, q = np.float32([k[m.queryIdx].pt for m in M]), np.float32([l[m.trainIdx].pt for m in M]); H, i = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=3., maxIters=5000)
        if H is None or i.sum() < self.SAME or np.ptp(p[i[:, 0] > 0], 0).min() < 150: return None                  # all marks in one corner say nothing about the rest
        g = np.float32([(u, v) for u in (100, 320, 540) for v in (80, 240, 400)]); return float(np.median(np.linalg.norm(g @ H[:, :2].T + H[:, 2] - g, axis=1)))
