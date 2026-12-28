"""Self-calibration of a fixed external camera from the arm itself: no markers, no known table.

calibrate(masks, joints) -> camera pose in the arm base frame. masks are arm silhouettes (any segmenter; we use the
frozen SAM 3 prompt "robot"), joints the matching LeRobot readings (5 joints in degrees, gripper 0..100).
Coarse: score many viewpoints by silhouette IoU. Fine: slide the rendered outline onto the observed outline (robust LM,
re-rendered every round). Use 4+ frames with clearly different arm poses: one frame leaves distance/FOV poorly fixed.
Camera convention: MuJoCo (x right, y up, looks along -z); square pixels, principal point at the image centre.
"""
import sys
import threading
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).parent
JN = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
JAW = np.array([-0.17453297762778586, 1.7453291995659765])


def to_rad(q):
    """LeRobot reading (..., 6) -> model joint angles in rad."""
    q = np.asarray(q, float); r = np.radians(q)
    r[..., 5] = JAW[0] + np.clip(q[..., 5], 0, 100) / 100 * (JAW[1] - JAW[0])
    return r


# The printed wrist-camera mount and camera on the real gripper are not in the SO-101 model. Boxes in the gripper body
# frame, fitted to front-image silhouettes (centre good to ~3 mm, tilt not observable): (centre, half size, quat).
MOUNT = [((0, .070, -.0155), (.033, .013, .0145), (1, 0, 0, 0)), ((0, .040, -.012), (.007, .030, .004), (1, 0, 0, 0))]


def add_mount(spec, rgba=(.03, .03, .035, 1)):
    b = next(b for b in spec.bodies if b.name.endswith("gripper"))
    for i, (p, h, q) in enumerate(MOUNT):
        b.add_geom(name=f"cam_mount_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=p, size=h, quat=q, rgba=rgba, contype=0,
                   conaffinity=0, group=2, mass=0)


DRAWING = threading.RLock()          # one thread draws at a time: an ArmSil keeps the joints and the picture it works on in itself


def let_go(r):
    """On a Mac mujoco locks a renderer's drawing context for the thread that makes or uses it, and never unlocks it. The next thread that draws then waits for ever
    (26 December: box_world/flow.py measures beside the program, and both waited for each other). So each of these locks is given back here. Elsewhere nothing is done"""
    if sys.platform == "darwin":
        from mujoco import cgl
        if isinstance(r._gl_context, cgl.GLContext): cgl.cgl.CGLUnlockContext(r._gl_context._context); cgl.cgl.CGLSetCurrentContext(None); cgl._current_context.ref = None
    return r


class ArmSil:
    def __init__(self, size=(480, 640), mount=True):
        s = mujoco.MjSpec.from_file(str(HERE / "so101/so101.xml"))
        if mount: add_mount(s)
        s.visual.global_.offwidth, s.visual.global_.offheight = 640, 480
        s.visual.map.znear = .02
        s.worldbody.add_camera(name="cal", pos=[0, 0, 1])
        self.m = s.compile(); self.d = mujoco.MjData(self.m); self.cam = self.m.camera("cal").id
        self.q = [self.m.joint(j).qposadr[0] for j in JN]; self.r = {}
        self.opt = mujoco.MjvOption(); self.opt.sitegroup[:] = 0
        self.opt.geomgroup[:] = 0; self.opt.geomgroup[0] = 1; self.opt.geomgroup[2] = 1

    def render(self, q, R, t, f, h=480, depth=False):
        """f = focal length in pixels at height 480. -> mask, or (mask, depth in m)"""
        with DRAWING: return self.draw(q, R, t, f, h, depth)

    def draw(self, q, R, t, f, h, depth):
        if h not in self.r: self.r[h] = let_go(mujoco.Renderer(self.m, h, h * 4 // 3))
        r = self.r[h]; self.d.qpos[self.q] = q; mujoco.mj_kinematics(self.m, self.d)
        self.m.cam_fovy[self.cam] = np.degrees(2 * np.arctan(240 / f))
        self.d.cam_xpos[self.cam] = t; self.d.cam_xmat[self.cam] = R.ravel()
        r.enable_depth_rendering(); r.update_scene(self.d, self.cam, self.opt)
        try: z = r.render().copy()
        finally: let_go(r)
        r.disable_depth_rendering()
        m = z < 5
        return (m, z) if depth else m


def look(t, target, roll=0.):
    z = t - target; z /= np.linalg.norm(z); x = np.cross([0, 0, 1.], z); x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1) @ Rot.from_euler("z", roll).as_matrix()


def project(X, R, t, f, wh=(640, 480)):
    c = (X - t) @ R
    return np.stack([wh[0] / 2 + f * c[:, 0] / -c[:, 2], wh[1] / 2 - f * c[:, 1] / -c[:, 2]], 1)


def rays(uv, R, f, wh=(640, 480)):
    uv = np.atleast_2d(uv).astype(float)
    return np.stack([(uv[:, 0] - wh[0] / 2) / f, -(uv[:, 1] - wh[1] / 2) / f, -np.ones(len(uv))], 1) @ R.T


def on_plane(uv, cam, z):
    """Pixels -> xy on the horizontal plane at height z (base frame). cam: dict(R, t, f)."""
    v = rays(uv, np.asarray(cam["R"]), cam["f"]); t = np.asarray(cam["t"])
    return (t + v * ((z - t[2]) / v[:, 2])[:, None])[:, :2]


def iou(a, b): return (a & b).sum() / max(1, (a | b).sum())


def edge(m, border=3):
    e = m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if border: e[:border] = e[-border:] = 0; e[:, :border] = e[:, -border:] = 0
    return e


def fit_joint(sil, groups, cams, dq=None, fit_dq=False, share_f=True, fix_f=None, rounds=8, scale0=8., npts=300, dq_sd=np.radians([6, 6, 6, 6, 12, 1.5]), ignore=None):
    """Align rendered arm outlines with observed ones. groups: [(masks, Q rad)], one per camera pose; cams: [(R, t, f)].
    With fit_dq, one joint offset vector (rad, 6; constant encoder-zero error) shared by all groups is estimated too:
    that needs several arm poses, and is held near the given dq with spread dq_sd. Returns cams, dq."""
    dq = np.zeros(6) if dq is None else np.array(dq, float); dq0 = dq.copy(); rng = np.random.default_rng(0); G = len(groups)
    cams = [(np.asarray(R), np.asarray(t, float), fix_f or f) for R, t, f in cams]
    if share_f and not fix_f: f0 = float(np.median([c[2] for c in cams])); cams = [(R, t, f0) for R, t, f in cams]
    fr = [(g, i) for g in range(G) for i in range(len(groups[g][0]))]
    DT = np.stack([cv2.GaussianBlur(np.minimum(cv2.distanceTransform((~edge(groups[g][0][i])).astype(np.uint8), cv2.DIST_L2, 5), 40), (0, 0), 1) for g, i in fr])
    nf = 0 if fix_f else (1 if share_f else G); jb = [sil.m.joint(j).bodyid[0] for j in JN]; ji = [sil.m.joint(j).id for j in JN]
    for k in range(rounds):
        s = max(1.5, scale0 * .65**k); P, L, J = [], [], []
        for l, (g, i) in enumerate(fr):
            R, t, f = cams[g]; m, z = sil.render(groups[g][1][i] + dq, R, t, f, depth=True); y, x = np.nonzero(edge(m))
            if ignore is not None and ignore[g] is not None: u = ~ignore[g][i][y, x]; y, x = y[u], x[u]
            if len(y) < 20: continue
            j = rng.permutation(len(y))[:npts]; y, x = y[j], x[j]
            X = t + rays(np.stack([x + .5, y + .5], 1), R, f) * z[y, x][:, None]; P.append(X); L.append(np.full(len(X), l))
            if fit_dq:
                own = _owner(sil, X)
                J.append(np.stack([np.cross(sil.d.xaxis[a], X - sil.d.xanchor[a]) * _below(sil, own, b)[:, None] for a, b in zip(ji, jb)], 2))
        P, L = np.concatenate(P), np.concatenate(L); J = np.concatenate(J) if fit_dq else None

        def unpack(p):
            C = []
            for g, (R, t, f) in enumerate(cams):
                v = p[6 * g:6 * g + 6]; lf = 0 if not nf else p[6 * G + (0 if share_f else g)]
                C.append((R @ Rot.from_rotvec(v[:3]).as_matrix(), t + v[3:], f * np.exp(lf)))
            return C, p[6 * G + nf:]

        n = 6 * G + nf + (6 if fit_dq else 0); reg = .3 * np.sqrt(len(P)) / np.asarray(dq_sd); gl = np.array([g for g, _ in fr])[L]; last = {}

        def ev(p):
            if last.get("p") is not None and np.array_equal(p, last["p"]): return last["r"], last["J"]
            C, d = unpack(p); X = P if J is None else P + J @ d; r = np.empty(len(P)); A = np.zeros((len(P), n))
            for g in range(G):
                h = np.nonzero(gl == g)[0]; R, t, f = C[g]; c = (X[h] - t) @ R; iz = -1 / c[:, 2]
                u, v = 320 + f * c[:, 0] * iz - .5, 240 - f * c[:, 1] * iz - .5
                r[h], du, dv = _lookup(DT, L[h], u, v)
                # d(residual)/d(camera-frame point)
                dc = np.stack([du * f * iz, -dv * f * iz, (du * c[:, 0] - dv * c[:, 1]) * f * iz * iz], 1)
                A[h, 6 * g:6 * g + 3] = np.cross(dc, c); A[h, 6 * g + 3:6 * g + 6] = -dc @ R.T
                if nf: A[h, 6 * G + (0 if share_f else g)] = du * f * c[:, 0] * iz - dv * f * c[:, 1] * iz
                if J is not None: A[h, -6:] = np.einsum("ni,nij->nj", dc @ R.T, J[h])
            a = np.sqrt(np.log1p((r / s)**2)) * s  # Cauchy on the outline only; the prior stays quadratic
            A *= (r / (1 + (r / s)**2) / np.maximum(a, 1e-9))[:, None]; r = a
            if J is not None: r = np.r_[r, (dq + d - dq0) * reg]; B = np.zeros((6, n)); B[:, -6:] = np.eye(6) * reg; A = np.vstack([A, B])
            last.update(p=p.copy(), r=r, J=A); return r, A
        p = least_squares(lambda p: ev(p)[0], np.zeros(n), jac=lambda p: ev(p)[1], max_nfev=20,
                          x_scale=np.r_[np.tile([.01, .01, .01, .005, .005, .005], G), [.02] * nf, [.01] * (6 if fit_dq else 0)]).x
        cams, d = unpack(p)
        if fit_dq: dq = dq + d
    return [(R, t, float(f)) for R, t, f in cams], dq


def _lookup(DT, l, u, v):
    """Bilinear value and gradient of image stack DT at float pixels (clamped at the border)."""
    H, W = DT.shape[1:]; ins = (u > 0) & (u < W - 1) & (v > 0) & (v < H - 1); u, v = np.clip(u, 0, W - 1.001), np.clip(v, 0, H - 1.001)
    x, y = u.astype(int), v.astype(int); a, b = u - x, v - y
    p00, p01, p10, p11 = (DT[l, y + i, x + j].astype(float) for i in (0, 1) for j in (0, 1))
    return ((1 - b) * ((1 - a) * p00 + a * p01) + b * ((1 - a) * p10 + a * p11), ins * ((1 - b) * (p01 - p00) + b * (p11 - p10)),
            ins * ((1 - a) * (p10 - p00) + a * (p11 - p01)))


def _owner(sil, X):
    g = [i for i in range(sil.m.ngeom) if sil.m.geom_group[i] == 2]
    c = np.stack([sil.d.geom_xpos[i] for i in g]); Rm = np.stack([sil.d.geom_xmat[i].reshape(3, 3) for i in g])
    loc = np.einsum("gij,ngi->ngj", Rm, X[:, None] - c[None])  # point to geom bounding box distance
    a = sil.m.geom_aabb[g]; d = np.maximum(np.abs(loc - a[None, :, :3]) - a[None, :, 3:], 0)
    return sil.m.geom_bodyid[np.array(g)[np.linalg.norm(d, axis=2).argmin(1)]]


def _below(sil, own, b):
    out = np.zeros(len(own))
    for k, o in enumerate(own):
        while o > 0:
            if o == b: out[k] = 1; break
            o = sil.m.body_parentid[o]
    return out


def score(sil, masks, Q, R, t, f):
    """Per-frame silhouette IoU and median outline distance (px) from rendered to observed outline."""
    I, D = [], []
    for m, q in zip(masks, Q):
        a = sil.render(q, R, t, f); I.append(iou(a, m))
        D.append(float(np.median(cv2.distanceTransform((~edge(m)).astype(np.uint8), cv2.DIST_L2, 5)[edge(a)])) if edge(a).any() else 99.)
    return np.array(I), np.array(D)


def fit_coarse(sil, masks, Q, n=700, keep=4, seed=0, fov=(35, 75), h=96, dist=(.3, 1.2)):
    """Viewpoint search with no prior beyond 'the camera is above the base plane and sees the arm'. fov is horizontal."""
    rng = np.random.default_rng(seed); w = h * 4 // 3
    S = [cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > .5 for m in masks]
    cen = np.array([[np.nonzero(m)[1].mean(), np.nonzero(m)[0].mean()] for m in masks])

    def make(p):
        az, el, r, fx, aim = p[0], p[1], np.exp(p[2]), 320 / np.tan(np.radians(p[3]) / 2), p[4:7]
        c = np.array([.1, 0, .12]); t = c + r * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        return look(t, c + [0, 0, 0]) @ Rot.from_rotvec(aim).as_matrix(), t, fx

    def ev(p, fr):
        """IoU after re-aiming so the silhouette centroid matches: removes 2 of the search dimensions."""
        for _ in range(2):
            R, t, f = make(p); a = [sil.render(Q[i], R, t, f, h) for i in fr]
            if any(x.sum() < 4 for x in a): return -1, p
            c = np.array([[np.nonzero(x)[1].mean(), np.nonzero(x)[0].mean()] for x in a]) * 480 / h; e = (c - cen[fr]).mean(0)
            if np.abs(e).max() < 4: break
            p = p.copy(); p[4] += -e[1] / f; p[5] += -e[0] / f
        R, t, f = make(p); return float(np.mean([iou(sil.render(Q[i], R, t, f, h), S[i]) for i in fr])), p
    few = np.linspace(0, len(masks) - 1, min(3, len(masks))).astype(int); al = np.arange(len(masks))
    C = []
    for _ in range(n):
        p = np.r_[rng.uniform(-np.pi, np.pi), rng.uniform(0.02, 1.2), np.log(rng.uniform(*dist)), rng.uniform(*fov), 0, 0, 0]
        C.append(ev(p, few))
    C.sort(key=lambda c: -c[0]); C = [ev(p, al) for _, p in C[:25]]
    for k in range(5):  # shrinking resample around the best few
        sg = np.array([.35, .15, .15, 5, .01, .01, .05]) * .6**k; new = []
        for s0, p in C[:8]: new += [ev(p + rng.normal(0, 1, 7) * sg, al) for _ in range(8)]
        C = sorted(C + new, key=lambda c: -c[0])[:25]
    out = []
    for s0, p in C:
        if all(abs((p[0] - o[1][0] + np.pi) % (2 * np.pi) - np.pi) > .12 or abs(p[2] - o[1][2]) > .12 for o in out): out.append((s0, p))
    return [(s0, *make(p)) for s0, p in out[:keep]]


def calibrate(masks, joints, init=None, ignore=None, fov=None, joint_offset=None, sil=None, seed=0, log=None):
    """masks: list of HxW bool arm silhouettes (640x480); joints: (N, 6) LeRobot readings of the same frames.
    init: dict(R, t, f) of an earlier calibration (skips the global search); ignore: pixels to leave out (occluders);
    fov: horizontal FOV in degrees if known; joint_offset: 6 rad added to every reading.
    Returns dict(R, t, f, hfov, iou, edge_px, n)."""
    sil = sil or ArmSil(); dq = np.zeros(6) if joint_offset is None else np.asarray(joint_offset); Q = to_rad(joints) + dq
    masks = [np.asarray(m, bool) for m in masks]; ff = 320 / np.tan(np.radians(fov) / 2) if fov else None
    st = [(0, np.asarray(init["R"]), np.asarray(init["t"]), ff or init["f"])] if init else \
        fit_coarse(sil, masks, Q, seed=seed, fov=(fov - .5, fov + .5) if fov else (35, 75))
    best = None
    for s0, R, t, f in st:
        [(R, t, f)], _ = fit_joint(sil, [(masks, Q)], [(R, t, f)], fix_f=ff, scale0=12 if init is None else 8, ignore=None if ignore is None else [ignore])
        I, D = score(sil, masks, Q, R, t, f)
        if log: log(f"  start {s0:.3f} -> IoU {I.mean():.3f} edge {np.median(D):.1f}px t {np.round(t, 3)} hfov {2 * np.degrees(np.arctan(320 / f)):.1f}")
        if best is None or I.mean() > best[0]: best = (I.mean(), R, t, f, I, D)
    _, R, t, f, I, D = best
    return dict(R=R.tolist(), t=t.tolist(), f=f, hfov=float(2 * np.degrees(np.arctan(320 / f))), iou=float(I.mean()), iou_min=float(I.min()),
                edge_px=float(np.median(D)), n=len(masks))
