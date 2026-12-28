"""Robust sorting runtime: calibrate -> perceive -> predict -> act one 0.5 s segment -> look again.

No table, lighting, camera pose or base position is baked into any weight. After moving the phone or the base:
  python robust/arm_test.py calibrate      then      python robust/arm_test.py sort
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robust import plan, sim as S, wm as W  # noqa: E402
from robust.localize import localize  # noqa: E402
from robust.sim import COL, HZ, JN, MAXD, MAXLAG, MAXYAW, SEG, Kin, wrap  # noqa: E402

HALF = dict(red=.019, green=.0195, blue=.018)  # measured with a ruler
HELD_JAW = .09  # v3, commanded shut: 12-18 % open on a cube, 0-3 % on nothing
def held_jaw(half): return float(np.clip(HELD_JAW * half / .019, .05, HELD_JAW))  # a small cube holds the jaw less far open


# readings seen in v3, slightly widened: no command ever leaves this box
SAFE_LO, SAFE_HI = np.array([-70., -105, -98, -50, -171, 0]), np.array([70., 88, 98, 102, 75, 95])
REST = np.array([4., -104, 97, 65, -5, 2])  # median start pose of v3 (readings)
# joints in degrees, gripper 0..100: spread-out arm poses, all well above the table
CALIB_POSES = [[0, -35, 25, 60, -90, 60], [-40, -20, 10, 60, -50, 20], [40, -20, 10, 60, -130, 80], [-20, 10, -20, 50, -30, 60],
               [25, 10, -30, 60, -180, 10], [0, -60, 60, 40, -90, 90], [-55, 0, 0, 40, -90, 50]]


ARM_PROMPTS = ("robot arm", "robot", "robot base")


def arm_mask(seg, rgb):
    """All of the arm in one mask. The detector often returns the arm in pieces, or leaves out the base."""
    o = seg(rgb, ARM_PROMPTS); D = [d for p in ARM_PROMPTS for d in o[p] if d[0] > .4 and 300 < d[1].sum() < .5 * d[1].size]
    if not D: return None
    import cv2
    m = np.any([d[1] for d in D], axis=0); n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8), np.ones((9, 9))))
    k = 1 + int(np.argmax([(m & (lab == q)).sum() for q in range(1, n)])); return m & (lab == k)  # the pieces that hang together


def fit_camera(M, Q, fov=66.3, offset_deg=None, sil=None):
    """Arm masks + joint angles (deg) -> camera. Several starts; pictures that disagree with the rest are dropped."""
    from robust.calib_cam import ArmSil, calibrate
    sil = sil or ArmSil(); kw = dict(fov=fov, joint_offset=None if offset_deg is None else np.radians(np.r_[np.asarray(offset_deg)[:5], 0]), sil=sil); Q = np.asarray(Q)
    E = json.loads((Path(__file__).parent / "v3_cameras.json").read_text())["episodes"]; best = None
    for start in (E["22"], None, 1, 2):  # the pose used in v3, then searches from scratch
        c = calibrate(M, Q, init=start, **kw) if isinstance(start, dict) else calibrate(M, Q, seed=start or 0, **kw)
        if best is None or c["iou"] > best["iou"]: best = c
        if best["iou"] > .7: break
    from robust.calib_cam import score, to_rad
    I = score(sil, M, to_rad(Q) + (0 if kw["joint_offset"] is None else kw["joint_offset"]), np.array(best["R"]), np.array(best["t"]), best["f"])[0]; keep = np.flatnonzero(I > np.median(I) - .08); keep = keep if len(keep) >= 4 else np.argsort(-I)[:4]
    if len(keep) < len(M): best = calibrate([M[i] for i in keep], Q[keep], init=best, **kw)
    return best | dict(used=[int(i) for i in keep])


def self_calibrate(robot, seg, fov=66.3, poses=CALIB_POSES):
    """Find the camera from the arm's own outline in a few poses. fov: the phone's horizontal field of view (66.3 deg in v3)."""
    M, Q = [], []
    for p in poses:
        robot.goto(p); rgb, q = robot.observe(); m = arm_mask(seg, rgb)
        if m is not None: M.append(m); Q.append(q)
    return fit_camera(M, Q, fov)


def arm_sil(c):
    """Joint reading -> where the arm covers the picture, slightly grown."""
    from robust.calib_cam import ArmSil, to_rad
    import cv2
    s = ArmSil(); R, t = np.asarray(c["R"]), np.asarray(c["t"])
    return lambda q6: cv2.dilate(s.render(to_rad(q6), R, t, c["f"]).astype(np.uint8), np.ones((5, 5))) > 0


def cv_cam(c, wh=(640, 480)):
    """calib_cam pose (MuJoCo camera axes, cam->base) -> localize pose (OpenCV, base->cam)"""
    R = (np.asarray(c["R"]) @ np.diag([1., -1., -1.])).T
    return dict(R=R, t=-R @ np.asarray(c["t"]), f=float(c["f"]), cx=wh[0] / 2, cy=wh[1] / 2)


class Tracker:
    """Fuses detections with what the arm knows. Hidden objects keep their last position; a held cube moves with the gripper."""

    def __init__(self, cam, tz, kin, arm_sil=None, half=HALF, bin_size=None):
        self.cam, self.tz, self.kin, self.half, self.sil = cam, tz, kin, dict(half), arm_sil; self.bin_size = {c: (S.BR, S.BH) for c in COL} | dict(bin_size or {})  # inner radius, height
        self.cubes, self.cyaw, self.bins, self.held, self.off = {}, {}, {}, None, None

    def arm_state(self, q6, cmd, grip):
        x, R = self.kin.fk(np.radians(q6[:5])); yaw, tilt = Kin.yaw_tilt(R); xc, Rc = self.kin.fk(cmd); self.R = R
        return dict(tcp=x, yaw=yaw, tilt=tilt, jaw=q6[5] / 100, cmd=xc, cmdyaw=Kin.yaw_tilt(Rc)[0], grip=grip)

    def see(self, det, q6=None):
        arm = self.sil(q6) if self.sil is not None and q6 is not None else None
        r = localize(self.cam, det, self.tz, self.half, arm)
        for c, b in r["bins"].items():
            if b["iou"] > .7 and .1 < np.linalg.norm(b["xy"]) < .5: self.bins[c] = b["xy"] if c not in self.bins else .5 * self.bins[c] + .5 * b["xy"]
        for c, d in r["cubes"].items():
            p = d["pos"]
            if c == self.held or d["iou"] < .6 or not .08 < np.linalg.norm(p[:2]) < .5: continue  # unreachable "cubes" are background
            self.cubes[c] = p if c not in self.cubes or np.linalg.norm(p - self.cubes[c]) > .012 else .5 * self.cubes[c] + .5 * p
            self.cyaw[c] = d["yaw"]
        return r

    def update_held(self, a):
        """Grasp and release are decided from the jaw, not the camera, which the gripper blocks."""
        gripping = a["grip"] < .12 and a["jaw"] > (held_jaw(min(self.half.values())) if self.held is None else held_jaw(self.half[self.held]))
        if gripping and self.held is None and self.cubes:
            c = min(self.cubes, key=lambda k: np.linalg.norm(self.cubes[k] - a["tcp"]))
            if np.linalg.norm(self.cubes[c] - a["tcp"]) < .05: self.held, self.off = c, self.R.T @ (self.cubes[c] - a["tcp"])  # in the frame of the hand: it tilts with the hand
        elif not gripping and self.held is not None:
            c, self.held = self.held, None
            p = self.cubes[c]; inb = any(np.linalg.norm(p[:2] - b) < .87 * self.bin_size[k][0] for k, b in self.bins.items())
            self.cubes[c] = np.array([p[0], p[1], self.tz + self.half[c] + (.006 if inb else 0)])  # fell straight down until seen again
        if self.held is not None:
            self.cubes[self.held] = a["tcp"] + self.R @ self.off

    def state(self, a):
        """World-model state. Colours never seen are parked out of reach so they are not targeted."""
        far = np.array([-.5, 0, self.tz + .02]); f = np.float32
        cubes = np.array([self.cubes.get(c, far + [0, .1 * i, 0]) for i, c in enumerate(COL)], f); bins = np.array([self.bins.get(c, far[:2] + [0, .1 * i]) for i, c in enumerate(COL)], f)
        s = dict(cubes=cubes, cyaw=np.array([self.cyaw.get(c, 0) for c in COL], f), half=np.array([self.half[c] for c in COL], f), held=np.array([c == self.held for c in COL], f), bins=bins, tz=f(self.tz), br=np.array([self.bin_size[c][0] for c in COL], f), bh=np.array([self.bin_size[c][1] for c in COL], f))
        return s | {k: np.asarray(v, f) for k, v in a.items()} | dict(known=np.array([c in self.cubes and c in self.bins for c in COL]))


def segment(kin, cmd, q_act, a, tz):
    """Same command rule as Sim.step: bounded move from the commanded pose, re-anchored if the arm is blocked. -> new q5 (rad), ok"""
    x, R = kin.fk(cmd); xa, _ = kin.fk(q_act)
    if np.linalg.norm(x - xa) > MAXLAG: cmd = np.clip(q_act, kin.lo[:5], kin.hi[:5]); x, R = kin.fk(cmd)
    p = x + np.clip(a[:3], -MAXD, MAXD); p[2] = max(p[2], tz + plan.LOW)
    q, err = kin.ik(p, Kin.yaw_tilt(R)[0] + np.clip(a[3], -MAXYAW, MAXYAW), cmd)
    return cmd, q


def sort_loop(robot, seg, tracker, planner, budget=90, dry=False, log=None, look_every=1, perceive=None, on_step=None):
    """on_step(k, rgb, tracker, info, q6) is called before each move; returning True ends the run."""
    from robust.perception import perceive as pv
    perceive = perceive or pv
    rgb, q6 = robot.observe(); cmd = np.radians(q6[:5]); grip = q6[5] / 100; planner.reset(); kin = tracker.kin; k = 0
    for k in range(budget):
        t0 = time.time(); a = tracker.arm_state(q6, cmd, grip); tracker.update_held(a); r = None
        if tracker.held is None or k % 3 == 0:
            if k % look_every == 0: r = tracker.see(perceive(seg, rgb), q6)
        t1 = time.time(); st = tracker.state(tracker.arm_state(q6, cmd, grip))
        seen = [c for c in COL if c in tracker.cubes and c in tracker.bins]; i = [COL.index(c) for c in seen]
        done = S.sorted_mask(st)
        if len(seen) == 3 and done.all(): break
        act, info = planner.act(st); t2 = time.time()
        rec = dict(step=k, t=time.time(), joints=list(map(float, q6)), state={n: np.asarray(v).tolist() for n, v in st.items()}, action=np.asarray(act).tolist(), seen=seen,
                   **{n: (v.tolist() if isinstance(v, np.ndarray) else v) for n, v in info.items()}, ms=dict(perceive=round(1e3 * (t1 - t0)), plan=round(1e3 * (t2 - t1))), dry=dry)
        if log: log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"[{k:02d}] target {COL[info['target']]:5s} p={info.get('p_success', float('nan')):.2f} held={tracker.held} seen={len(seen)} {rec['ms']}", flush=True) if getattr(robot, "verbose", True) else None
        if on_step and on_step(k, rgb, tracker, info, q6): break
        if dry: rgb, q6 = robot.observe(); continue
        cmd, q = segment(kin, cmd, np.radians(q6[:5]), act, tracker.tz); g = float(np.clip(act[4], 0, 1))
        for j in range(SEG):
            u = min(1, (j + 1) / (SEG - 3)); robot.send(np.r_[np.degrees(cmd + u * (q - cmd)), 100 * (grip + min(1, 2 * u) * (g - grip))])
        cmd, grip = q, g; rgb, q6 = robot.observe()
    return k + 1


def zmq_or_cv(cam):
    if str(cam) == "zmq":  # the phone, through phone_relay.py, as in the recordings
        from lerobot.cameras.zmq import ZMQCameraConfig
        return ZMQCameraConfig(server_address="127.0.0.1", port=5555, camera_name="front", width=640, height=480, fps=30)
    from lerobot.cameras.opencv import OpenCVCameraConfig
    return OpenCVCameraConfig(index_or_path=int(cam) if str(cam).isdigit() else cam, fps=30, width=640, height=480)


class Arm:
    """Real SO-101 follower through LeRobot. Everything outside this class uses model joint angles: model = reading + offset.
    The offset is this arm's encoder-zero error, fitted from arm outlines in v3; arm_test.py calibrate re-checks it."""
    verbose = True

    def __init__(self, port, robot_id="my_follower", front_cam="zmq", max_rel=10., speed=1., offset=None, follower=None, settle=.25, wrist_cam=None):
        if follower is None:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
            follower = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True, max_relative_target=max_rel, cameras={k: zmq_or_cv(c) for k, c in (("front", front_cam), ("wrist", wrist_cam)) if c is not None}))
            follower.connect(calibrate=False)
        self.r, self.speed, self.settle, self.next, self.clamped, self.pace = follower, speed, settle, time.time(), 0, True; self.cmd = None
        self.set_offset(json.loads((Path(__file__).parent / "v3_cameras.json").read_text())["joint_offset_deg"] if offset is None else offset)

    def set_offset(self, deg): self.off = np.r_[np.asarray(deg, float)[:5], 0.]

    def read(self):
        o = self.r.get_observation(); return np.asarray(o["front"]), np.array([float(o[f"{j}.pos"]) for j in JN])

    def joints(self):
        """Joint readings straight from the motors: moving and holding must not depend on a camera that may stall."""
        b = getattr(self.r, "bus", None); o = self.r.get_observation() if b is None else {f"{j}.pos": v for j, v in b.sync_read("Present_Position", num_retry=3).items()}
        return np.array([float(o[f"{j}.pos"]) for j in JN])

    def picture(self, cam, patience=5.):
        """Newest picture of one camera; waits out a short stall."""
        c = getattr(self.r, "cameras", {}).get(cam); t = time.time()
        while True:
            try: return np.asarray(self.r.get_observation()[cam] if c is None else c.read_latest())
            except TimeoutError:
                if time.time() - t > patience: raise
                time.sleep(.1)

    def still(self, cam="wrist", tol=.4):
        """Picture from one camera with the joints reading the same before and after it. -> rgb, reading"""
        for _ in range(3):
            q0 = self.joints(); time.sleep(.15 * self.pace); rgb = self.picture(cam); q1 = self.joints()
            if np.abs(q1 - q0)[:5].max() < tol: break
        return rgb, q1

    def observe(self):
        if self.pace: time.sleep(self.settle)  # let the arm stop and the phone picture catch up
        rgb, q = self.read(); return rgb, q + self.off

    def send(self, q6):
        q = np.asarray(q6, float) - self.off; c = np.clip(q, SAFE_LO, SAFE_HI); self.clamped += bool(np.abs(c - q).max() > 1)
        self.cmd = c; self.r.send_action({f"{j}.pos": float(v) for j, v in zip(JN, c)})
        if self.pace: self.next = max(self.next + 1 / HZ / self.speed, time.time()); time.sleep(max(0, self.next - time.time()))

    def goto(self, q6, deg_per_s=45.):
        """Straight line in joint space, slow enough for the largest joint move."""
        q = self.joints() + self.off; d = np.asarray(q6, float) - q; n = max(8, int(np.abs(d).max() / (deg_per_s * self.speed) * HZ * self.speed))
        for u in np.linspace(0, 1, n): self.send(q + u * d)
        for _ in range(12): self.send(q6)

    def hold(self): self.send(self.joints() + self.off)

    def retreat(self, kin):
        """Straight up first, then folded: never sweeps through the bowls."""
        q = self.joints() + self.off; x, R = kin.fk(np.radians(q[:5])); c = np.radians(q[:5])
        for _ in range(4):
            x, R = kin.fk(c); up = min(.05, max(0, .16 - x[2]))
            if up < .005: break
            c, _e = kin.ik(x + [0, 0, up], Kin.yaw_tilt(R)[0], c); self.goto(np.r_[np.degrees(c), q[5]])
        self.goto(np.r_[CALIB_POSES[0][:5], q[5]]); self.goto(REST + self.off)


if __name__ == "__main__":
    print("Use robust/arm_test.py: it runs every step on the real arm, from checks to full sorts.")
