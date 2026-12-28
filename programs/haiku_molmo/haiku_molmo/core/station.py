"""The bimanual YAM station in MuJoCo: robots/i2rt_yam/scene.xml (two YAMs facing +X, bases at y = +-0.305 on the
table top z = 0, overhead D405 `top_cam`, a D405 on each wrist), its test cubes removed, plus any objects the scenario
attaches. Scenario-specific setup (which objects, their initial state) comes in through `objects` and `init`; the
station itself knows nothing about the task.
"""
from __future__ import annotations

import contextlib
import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .geom import View, min_jerk
from .live import Status

SCENE = Path(__file__).resolve().parents[1] / "models/yam/scene.xml"
ARMS = ("left", "right")
READY = np.array([0.0, 1.047, 1.047, 0.0, 0.0, 0.0])
GRIP_OPEN, GRIP_CLOSED = 0.094, 0.0
CAMS = ("top_cam", "left/wrist_cam", "right/wrist_cam")


@dataclass
class Arm:
    name: str
    joints: list
    qadr: np.ndarray
    vadr: np.ndarray
    act: list
    grip_act: int
    finger_qadr: np.ndarray
    tcp: int
    lo: np.ndarray
    hi: np.ndarray
    bodies: set
    geoms: set
    base: np.ndarray


class Station:
    def __init__(self, objects=(), init=None, control_hz=50, image_hw=(720, 1280), headlight=0.3):
        """objects: [dict(xml=path, prefix='obj/', pos=(x, y, z), quat=(w, x, y, z))]; init(station) sets their
        initial state (called after every reset)."""
        w = mujoco.MjSpec.from_file(str(SCENE))
        for b in ("box_left", "box_right"):
            try:
                w.delete(w.body(b))
            except Exception:
                pass
        for k in list(w.keys):
            w.delete(k)                                      # the scene's keyframes carry the deleted cubes
        for o in objects:
            a = mujoco.MjSpec.from_file(str(o["xml"]))
            fr = w.worldbody.add_frame(pos=list(o.get("pos", (0, 0, 0))), quat=list(o.get("quat", (1, 0, 0, 0))))
            w.attach(a, frame=fr, prefix=o["prefix"])
        H, W = image_hw
        w.visual.global_.offwidth, w.visual.global_.offheight = max(W, 1280), max(H, 960)
        w.visual.headlight.diffuse = [headlight] * 3
        w.visual.headlight.ambient = [headlight * 0.66] * 3
        self.m = m = w.compile()
        self.d = mujoco.MjData(m)
        self.dt = m.opt.timestep
        self.substeps = max(1, round(1.0 / (control_hz * self.dt)))
        self.control_dt = self.substeps * self.dt
        self.image_hw = image_hw
        self.init = init
        self.objects = list(objects)
        self.arms = {}
        for a in ARMS:
            joints = [m.joint(f"{a}/joint{i}").id for i in range(1, 7)]
            bodies = {b for b in range(m.nbody) if m.body(b).name.startswith(a + "/")}
            self.arms[a] = Arm(
                name=a, joints=joints, qadr=np.array([m.jnt_qposadr[j] for j in joints]),
                vadr=np.array([m.jnt_dofadr[j] for j in joints]),
                act=[m.actuator(f"{a}/joint{i}").id for i in range(1, 7)], grip_act=m.actuator(f"{a}/gripper").id,
                finger_qadr=np.array([m.jnt_qposadr[m.joint(f"{a}/joint{i}").id] for i in (7, 8)]),
                tcp=m.site(f"{a}/tcp").id, lo=m.jnt_range[joints, 0].copy(), hi=m.jnt_range[joints, 1].copy(),
                bodies=bodies, geoms={g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies},
                base=np.array([0.0, 0.305 if a == "left" else -0.305, 0.0]))
        self.robot_geoms = set().union(*(A.geoms for A in self.arms.values()))
        self._rend = None
        self.t = 0.0
        self.log = []
        self.lock = threading.RLock()        # the world thread steps under it; readers copy under it
        self.status = Status()
        self.status.t = lambda: self.t
        self.world = None                    # real-time physics thread (start_world); None = stepped by the caller
        self.rec = None
        self._traj, self._traj_k, self._traj_n = None, 0, 0
        self._done = threading.Event()
        self._done.set()
        self._stop = threading.Event()
        self.lag_s = 0.0
        self._rd = mujoco.MjData(m)          # render copy for camera views

    def thinking(self, label=""):
        """Marks agent computation for the status board. With the world thread running, time keeps passing."""
        if label:
            self.status.say(label)
        return contextlib.nullcontext()

    # ------------------------------------------------------------------ the world: real-time physics thread
    def start_world(self, recorder=None):
        """From now on physics runs by itself at wall-clock speed (50 Hz control loop). The agent only sends
        trajectories / gripper commands and waits; it never steps time. Like the real robot."""
        self.rec = recorder
        self._stop.clear()
        sys.setswitchinterval(0.002)
        self.world = threading.Thread(target=self._world_loop, daemon=True, name="world")
        self.world.start()

    def stop_world(self):
        if self.world is not None:
            self._stop.set()
            self.world.join()
            self.world = None

    def _world_loop(self):
        w0 = time.perf_counter()
        k = 0
        while not self._stop.is_set():
            k += 1
            due = w0 + k * self.control_dt
            now = time.perf_counter()
            if due > now:
                time.sleep(due - now)
            else:
                self.lag_s = max(self.lag_s, now - due)
            with self.lock:
                self._apply_traj()
                for _ in range(self.substeps):
                    mujoco.mj_step(self.m, self.d)
                self.t += self.substeps * self.dt
            if self.rec is not None:
                self.rec(self)

    def _apply_traj(self):
        if self._traj is None:
            return
        k = self._traj_k
        for a, qs in self._traj.items():
            self.d.ctrl[self.arms[a].act] = qs[min(k, len(qs) - 1)]
        self._traj_k += 1
        if self._traj_k >= self._traj_n:
            self._traj = None
            self._done.set()

    def abort(self, arms=None):
        """Stop the running trajectory; the moving arms hold where they are."""
        with self.lock:
            arms = arms or (list(self._traj) if self._traj else [])
            self._traj = None
            for a in arms:
                self.d.ctrl[self.arms[a].act] = self.d.qpos[self.arms[a].qadr]
            self._done.set()

    def qpos_snapshot(self):
        with self.lock:
            return self.d.qpos.copy()

    # ------------------------------------------------------------------ state
    def reset(self):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        for A in self.arms.values():
            d.qpos[A.qadr] = READY
            d.ctrl[A.act] = READY
            d.qpos[A.finger_qadr] = GRIP_OPEN / 2
            d.ctrl[A.grip_act] = GRIP_OPEN
        if self.init:
            self.init(self)
        mujoco.mj_forward(m, d)
        self.t = 0.0
        self.log = []

    def q(self, arm):
        with self.lock:
            return self.d.qpos[self.arms[arm].qadr].copy()

    def ctrl(self, arm):
        with self.lock:
            return self.d.ctrl[self.arms[arm].act].copy()

    def opening(self, arm):
        """Finger opening (m), from the two finger joints."""
        with self.lock:
            return float(self.d.qpos[self.arms[arm].finger_qadr].sum())

    def tcp_pose(self, arm, d=None):
        with self.lock:
            d = d or self.d
            T = np.eye(4)
            T[:3, :3] = d.site_xmat[self.arms[arm].tcp].reshape(3, 3)
            T[:3, 3] = d.site_xpos[self.arms[arm].tcp]
            return T

    def proprio(self):
        return {a: dict(q=self.q(a), tcp=self.tcp_pose(a), opening=self.opening(a),
                        grip_cmd=float(self.d.ctrl[self.arms[a].grip_act])) for a in ARMS}

    # ------------------------------------------------------------------ control
    def step(self, n=1):
        """Advance physics by n steps. Only for setup / tests: with the world thread running, time is not ours."""
        assert self.world is None, "the world runs by itself; send commands instead of stepping"
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
        self.t += n * self.dt

    def hold(self, secs, callback=None):
        """Wait `secs` of world time with the current commands."""
        if self.world is not None:
            t_end = self.t + secs
            while self.t < t_end and self.world.is_alive():
                time.sleep(0.005)
            return
        for _ in range(max(1, int(round(secs / self.control_dt)))):
            self.step(self.substeps)
            if callback:
                callback(self)

    def command_state(self, arms):
        """The joint command each arm is at now and its velocity along the trajectory being played (zero if none):
        where a replacement trajectory must start, and how fast, for the arm not to hitch."""
        with self.lock:
            q = {a: self.d.ctrl[self.arms[a].act].copy() for a in arms}
            v = {a: np.zeros(len(q[a])) for a in arms}
            if self._traj is not None:
                for a in arms:
                    if a in self._traj:
                        qs = self._traj[a]
                        i = min(self._traj_k, len(qs)) - 1
                        if i >= 1:
                            v[a] = (qs[i] - qs[i - 1]) / self.control_dt
        return q, v

    def send(self, traj, grip=None):
        """Start, or replace mid-motion, the trajectory the world thread plays (it does not wait). A replacement
        should start where the current command is, so the arm does not jump."""
        with self.lock:
            for a, g in (grip or {}).items():
                self.d.ctrl[self.arms[a].grip_act] = g
            self._traj = {a: np.asarray(v) for a, v in traj.items()}
            self._traj_k, self._traj_n = 0, max(len(v) for v in traj.values())
            self._done.clear()

    def execute(self, traj, grip=None, monitor=None, block_abort=0.20, block_time=0.4, monitor_every=0.1,
                callback=None, replan=None, replan_every=0.25):
        """Run joint trajectories {arm: [q6 per 1/50 s tick]} (other arms keep their commands); grip {arm: opening}
        is applied at the start. Watches for a blocked arm and calls monitor(station) -> reason-or-None every
        `monitor_every` s. replan(station) -> new trajectory or None is called every `replan_every` s while the
        motion runs (closed loop: the world keeps playing the old one while it computes). Returns the stop reason,
        or None when the trajectory finished."""
        if not traj:
            return None
        arms = list(traj)
        blocked = {a: None for a in arms}
        if self.world is None:                                   # caller-stepped (tests)
            for a, g in (grip or {}).items():
                self.d.ctrl[self.arms[a].grip_act] = g
            n = max(len(v) for v in traj.values())
            for k in range(n):
                for a, qs in traj.items():
                    self.d.ctrl[self.arms[a].act] = qs[min(k, len(qs) - 1)]
                self.step(self.substeps)
                if callback:
                    callback(self)
                why = self._watch(arms, blocked, block_abort, block_time)
                if why is None and monitor is not None and k % 5 == 4:
                    why = monitor(self)
                if why:
                    for a in arms:
                        self.d.ctrl[self.arms[a].act] = self.d.qpos[self.arms[a].qadr]
                    return why
            return None
        self.send(traj, grip)
        t_mon = t_re = self.t
        while not self._done.wait(0.02):
            why = self._watch(arms, blocked, block_abort, block_time)
            if why is None and monitor is not None and self.t - t_mon >= monitor_every:
                t_mon = self.t
                why = monitor(self)
            if why:
                self.abort(arms)
                return why
            if replan is not None and self.t - t_re >= replan_every:
                t_re = self.t
                new = replan(self)
                if new and not self._done.is_set():
                    self.send(new)
        return None

    def _watch(self, arms, blocked, block_abort, block_time):
        with self.lock:
            t = self.t
            errs = {a: float(np.abs(self.d.qpos[self.arms[a].qadr] - self.d.ctrl[self.arms[a].act]).max())
                    for a in arms}
        for a, e in errs.items():
            if e > block_abort:
                blocked[a] = t if blocked[a] is None else blocked[a]
                if t - blocked[a] > block_time:
                    return f"{a} arm blocked ({np.degrees(e):.0f} deg behind its command)"
            else:
                blocked[a] = None
        return None

    def servo(self, traj, grip=None, callback=None):
        return self.execute(traj, grip=grip, callback=callback)

    def move_joints(self, targets, duration=None, grip=None, vmax=1.0, callback=None):
        """Min-jerk joint move of each listed arm to its target (duration from the largest joint step / vmax)."""
        starts = {a: self.ctrl(a) for a in targets}
        if duration is None:
            step = max(np.abs(np.asarray(q) - starts[a]).max() for a, q in targets.items()) if targets else 0
            duration = max(0.4, 1.875 * step / vmax)
        n = max(1, int(round(duration / self.control_dt)))
        traj = {a: [starts[a] + (np.asarray(q) - starts[a]) * min_jerk((k + 1) / n) for k in range(n)]
                for a, q in targets.items()}
        return self.execute(traj, grip=grip, callback=callback)

    def set_ctrl(self, arm, q):
        with self.lock:
            A = self.arms[arm]
            self.d.ctrl[A.act] = np.clip(q, A.lo, A.hi)

    def set_grip(self, arm, opening, secs=0.6, callback=None):
        with self.lock:
            self.d.ctrl[self.arms[arm].grip_act] = opening
        self.hold(secs, callback)

    # ------------------------------------------------------------------ cameras
    def renderer(self):
        if self._rend is None:
            self._rend = mujoco.Renderer(self.m, *self.image_hw)
        return self._rend

    def view(self, cam, with_seg=True):
        """One RGB-D (+ segmentation) frame. Rendered from a copy of the state taken under the lock, so the world
        thread is not held up while the GPU renders."""
        m, d = self.m, self._rd
        with self.lock:
            d.qpos[:] = self.d.qpos
            d.time = self.d.time
            t_now = self.t
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        mujoco.mj_tendon(m, d)
        return self._view(cam, with_seg, t_now)

    def _view(self, cam, with_seg=True, t_now=None):
        m, d = self.m, self._rd
        r = self.renderer()
        c = m.camera(cam).id
        r.update_scene(d, camera=c)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(d, camera=c)
        depth = r.render().copy()
        r.disable_depth_rendering()
        seg = None
        if with_seg:
            r.enable_segmentation_rendering()
            r.update_scene(d, camera=c)
            out = r.render()
            seg = np.where(out[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), out[..., 0], -1).astype(np.int32)
            r.disable_segmentation_rendering()
        H, W = self.image_hw
        if m.cam_sensorsize[c][1] > 0:
            fx = m.cam_intrinsic[c][0] / m.cam_sensorsize[c][0] * W
            fy = m.cam_intrinsic[c][1] / m.cam_sensorsize[c][1] * H
        else:
            fy = fx = (H / 2) / math.tan(math.radians(m.cam_fovy[c]) / 2)
        return View(name=cam, rgb=rgb, depth=depth, fx=fx, fy=fy, pos=d.cam_xpos[c].copy(),
                    R=d.cam_xmat[c].reshape(3, 3).copy(), seg=seg, meta=dict(t=t_now))

    def observe(self, cams=CAMS):
        return {c: self.view(c) for c in cams}

    def robot_mask(self, v: View):
        """Pixels showing the robot. On hardware this comes from rendering the arm model at its measured joints;
        here the sim's segmentation gives the same mask."""
        if v.seg is None:
            return np.zeros(v.hw, bool)
        ids = np.fromiter(self.robot_geoms, int)
        return np.isin(v.seg, ids)

    def close(self):
        if self._rend is not None:
            self._rend.close()
            self._rend = None
