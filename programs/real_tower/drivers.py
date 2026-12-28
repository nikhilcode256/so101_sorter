"""The only file that talks to hardware. Three sources with the same calls:

  RealArm       opens the serial port and only READS. It never calls LeRobot's connect(), because that rewrites motor
                settings and switches the torque ON. The arm stays exactly as it was, limp or holding.
                Motion goes through the guard in guarded.py, after the go-ahead typed on the laptop (see server.py).
  SimArm        the kit's simulated copy of this arm and desk, for rehearsal.
  Recording     a folder with frame.png and joints.json, for dry runs without any hardware.

read() -> 6 LeRobot readings.  frame("top"|"wrist") -> RGB picture.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import this_computer
from arm_model import JN, find_kit

KIT = find_kit(); sys.path.insert(0, str(KIT))

class Lost(Exception): """the arm or the camera stopped answering"""


def cam_config(cam, name):
    """'zmq' = the phone through phone_relay.py, as in the recordings; a number = USB camera"""
    if str(cam) == "zmq":
        from lerobot.cameras.zmq import ZMQCameraConfig
        return ZMQCameraConfig(server_address="127.0.0.1", port=5555, camera_name=name, width=640, height=480, fps=30)
    from lerobot.cameras.opencv import OpenCVCameraConfig
    return OpenCVCameraConfig(index_or_path=int(cam) if str(cam).isdigit() else cam, fps=30, width=640, height=480)


class RealArm:
    """The real arm and its cameras. As built it only reads; motion needs server.py --live and the guard's arm()."""
    can_move = True

    def __init__(self, port, robot_id="my_follower", top="zmq", wrist=None):
        from guarded import RealDriver
        from lerobot.cameras.utils import make_cameras_from_configs
        self.kind = "REAL ARM"; self.cams = make_cameras_from_configs({k: cam_config(c, "front" if k == "top" else k) for k, c in dict(top=top, wrist=wrist).items() if c not in (None, "none")})
        self.driver = RealDriver(this_computer.port(port), robot_id); self.same_calibration = True          # the driver refuses to start if file and motors differ
        for c in self.cams.values(): c.connect()

    def sensors(self):
        try: return self.driver.read()
        except Exception as e: raise Lost(f"the arm does not answer: {type(e).__name__}: {str(e)[:120]}") from e

    def read(self): return self.sensors().pos
    def torque(self): return {k: int(v) for k, v in self.driver.bus.sync_read("Torque_Enable", normalize=False, num_retry=2).items()}

    def frame(self, name="top"):
        if name not in self.cams: raise Lost(f"no {name} camera connected")
        try: return np.asarray(self.cams[name].read_latest(max_age_ms=700))
        except Exception as e: raise Lost(f"the {name} camera has no fresh picture: {str(e)[:120]}") from e

    def close(self):
        """Closes the port and leaves the torque switch exactly as it is."""
        for c in self.cams.values():
            try: c.disconnect()
            except Exception: pass  # noqa: BLE001
        self.driver.bus.disconnect(disable_torque=False)


class SimArm:
    """Rehearsal only. cam_error / joint_error: how wrong the calibration handed to the method is."""
    kind, can_move, same_calibration = "SIMULATED ARM", True, True

    def __init__(self, seed=0, cubes=None, surface=None, light=None, cam_error=(0, 0), joint_error=0., table_error=0.):
        import mujoco
        from scipy.spatial.transform import Rotation as Rot
        from robust import scene_real as SR, sim as S
        self.mj, self.S = mujoco, S; r = np.random.default_rng([seed, 9]); self.s = s = SR.RealSim(seed, surface or ("wood", "floral", "white")[seed % 3], light or ("lamp", "dim", "day")[seed % 3])
        self.tz = -.008; self.half = dict(zip(S.COL, s.half)); self.cube_xy = cubes or self.layout(r)
        q = np.r_[np.radians([8, -100, 89, 64, -91]), .1]; s.set_layout(q, {c: [*p, self.tz + self.half[c] + .0005, a] for c, (p, a) in self.cube_xy.items()})
        A = s.act[:5]; self.off = np.r_[SR.CAMS["joint_offset_deg"][:5], 0.] + np.r_[r.normal(0, joint_error, 5) if joint_error else np.zeros(5), 0.]; self.belief_off = np.array(SR.CAMS["joint_offset_deg"][:5])
        c = s.cam_pose(); v = lambda n: (lambda x: x / np.linalg.norm(x) * n)(r.normal(size=3))
        self.camera = dict(R=(np.asarray(c["R"]) @ Rot.from_rotvec(np.radians(v(cam_error[1]))).as_matrix()).tolist(), t=(np.asarray(c["t"]) + v(cam_error[0] / 1e3)).tolist(), f=c["f"], joint_offset_deg=self.belief_off.tolist())
        self.belief_tz = self.tz + table_error; self.lo, self.hi = s.kin.lo[5], s.kin.hi[5]; self.t = 0.; self.driver = SimMotors(self); self.step(30)

    @staticmethod
    def layout(r):
        while True:
            P = [np.array([.039 + d * np.cos(a), d * np.sin(a)]) for a, d in zip(r.uniform(-.75, .75, 3), r.uniform(.15, .25, 3))]
            if min(np.linalg.norm(P[i] - P[j]) for i in range(3) for j in range(i)) > .085: return {c: (p, r.uniform(0, 1.57)) for c, p in zip(("red", "green", "blue"), P)}

    def step(self, n=1):
        for _ in range(10 * n): self.mj.mj_step(self.s.m, self.s.d)          # 240 steps/s, 24 looks/s
        self.t += n * .04

    def read(self): q = self.s.d.qpos[self.s.kin.q]; return np.r_[np.degrees(q[:5]), 100 * (q[5] - self.lo) / (self.hi - self.lo)] - self.off

    def send(self, reading):
        m = np.asarray(reading, float) + self.off; s = self.s; s.buf.append(np.r_[np.radians(m[:5]), self.lo + m[5] / 100 * (self.hi - self.lo)]); s.d.ctrl[s.act] = s.buf.pop(0)

    def frame(self, name="top"): return self.s.render("front" if name == "top" else "wrist")
    def close(self): pass

    def truth(self):
        """Scoring only: (blocks stacked in order green-red-blue, worst middle-to-middle offset in mm)"""
        st = self.s.state(); C = dict(zip(self.S.COL, st["cubes"])); H = self.half; on = lambda lo, hi, a, b: np.linalg.norm(hi[:2] - lo[:2]) < .018 and abs(hi[2] - lo[2] - H[a] - H[b]) < .006
        g, r, b = C["green"], C["red"], C["blue"]; one = g[2] - self.tz - H["green"] < .006 and on(g, r, "green", "red"); two = one and on(r, b, "red", "blue")
        return int(one) + int(two), [round(1e3 * float(np.linalg.norm(r[:2] - g[:2])), 1), round(1e3 * float(np.linalg.norm(b[:2] - r[:2])), 1)]


class SimMotors:
    """the simulated arm in the form the guard expects"""
    real, volt = False, 5.

    def __init__(self, a): self.a, self.goal = a, None
    def joint_range(self): return [-110, -110, -110, -110, -180, 0], [110, 110, 110, 110, 180, 100]
    def prepare(self, lim):
        """the same torque limits as on the real motors; `full` stays the unlimited strength, so load means the same thing"""
        s = self.a.s
        if lim.motor_voltage == "12":                              # the kit's model is the 7.4 V servo on 5 V (stall 1.35 Nm); the 12 V one stalls at about 2.94 Nm
            k = 2.94 / 1.3484; s.m.actuator_gainprm[s.act, 0] *= k; s.m.actuator_biasprm[s.act, 1:3] *= k; s.m.actuator_forcerange[s.act] *= k; s.m.actuator_forcerange[s.act[5]] *= 2; self.volt = 12.   # x 2: the kit's gripper value already is half
        self.full = np.abs(s.m.actuator_forcerange[s.act]).max(1); s.m.actuator_forcerange[s.act] *= np.r_[[lim.arm_torque_pct / 100] * 5, lim.gripper_torque_pct / 100][:, None]

    def torque_on(self): self.goal = self.a.read()
    def torque_off(self): self.goal = None
    def write(self, q): self.goal = np.array(q, float); self.a.send(q)

    def read(self):
        from guarded import Sensors
        s = self.a.s; f = np.abs(s.d.actuator_force[s.act]) / getattr(self, "full", np.abs(s.m.actuator_forcerange[s.act]).max(1)); return Sensors(self.a.read(), np.clip(f, 0, 1), np.full(6, 30.), np.full(6, self.volt))


class Recording:
    """folder/frame.png + folder/joints.json {"reading": [6 numbers]} [+ wrist.png]"""
    kind, can_move, same_calibration = "recording", False, None

    def __init__(self, folder):
        import cv2
        self.d = Path(folder); self.q = np.array(json.loads((self.d / "joints.json").read_text())["reading"], float); self.im = {"top": cv2.imread(str(self.d / "frame.png"))[..., ::-1]}
        if (self.d / "wrist.png").exists(): self.im["wrist"] = cv2.imread(str(self.d / "wrist.png"))[..., ::-1]

    def read(self): return self.q.copy()
    def frame(self, name="top"):
        if name not in self.im: raise Lost(f"no {name} picture in the recording")
        return self.im[name].copy()
    def close(self): pass


def save_recording(folder, rgb, reading, wrist=None):
    import cv2
    d = Path(folder); d.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(d / "frame.png"), rgb[..., ::-1]); (d / "joints.json").write_text(json.dumps(dict(reading=[round(float(v), 3) for v in reading], time=time.strftime("%Y-%m-%d %H:%M:%S"))))
    if wrist is not None: cv2.imwrite(str(d / "wrist.png"), wrist[..., ::-1])
    return d
