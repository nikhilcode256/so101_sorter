"""The watchdog from files.zip (guard/so101_guard.py, unchanged), adapted to this arm.

Changed here, because the original takes joint readings for joint angles. On this arm they differ by up to 86 degrees,
which put its idea of the fingertips 49 mm off on average and up to 65 mm:
  * geometry: readings are converted with this arm's joint offsets, then checked against the real part shapes in MuJoCo
  * wrist roll keeps to the range seen in the recordings (-171..75); the original would allow up to 150, past the stop
  * motor limits go into the volatile Torque_Limit only; the original stores lower limits permanently in the servos,
    which would also slow the arm in your other programs
  * a path may be streamed step by step (follow), so the planner's curved paths work
  * closing on a block is noticed by load AND a slowing gripper; load alone also appears while the gripper just moves
Kept: the watch loop on its own thread (also while idle), stall, heat, voltage, lost-contact handling, stop, lock, reset.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "guard"))
from so101_guard import JOINTS, Guard, LeRobotDriver, Rejected, Sensors  # noqa: E402,F401
from so101_guard import Limits as GuardLimits  # noqa: E402,F401

from arm_model import READ_HI, READ_LO, ArmModel, jaw_rad  # noqa: E402

FINGER, ARM, PHONE = .002, .008, .05          # smallest gaps in metres; a little looser than the planner's, so this is a second, independent net
UP = np.radians([0, -60, 60, 40, -90.])


class ModelGeometry:
    """Same calls as so101_guard.Geometry. Has its own copy of the arm model, so the two threads never share one."""

    def __init__(self, table_z, offset_deg, phone): self.k = ArmModel(table_z, offset_deg, phone); self.lo, self.hi = READ_LO.copy(), READ_HI.copy()
    def tip(self, r): return 1e3 * (self.k.pose(self.k.model(r))[0] - [0, 0, self.k.tz])

    def _worst(self, r):
        """how far each rule is broken; zero or less is fine"""
        r = np.asarray(r, float); c = self.k.clearance(self.k.model(r), jaw_rad(r[5])); return np.r_[self.lo - r, r - self.hi, 1e3 * (FINGER - c["finger"]), 1e3 * (ARM - c["arm"]), 1e3 * (PHONE - c["phone"]), 1e3 * (-c["self"] - .003)]

    NAMES = [f"{j} below its limit" for j in JOINTS] + [f"{j} above its limit" for j in JOINTS] + ["fingers too close to the table", "arm too close to the table", "arm too close to the phone", "arm would hit itself"]

    def check_path(self, path, allow=None):
        w0 = np.maximum(self._worst(path[0]), 0); allow = w0 if allow is None else np.maximum(w0, allow); last = path[0]
        for i, q in enumerate(path[1:], 1):
            if i < len(path) - 1 and np.abs(np.asarray(q) - last).max() < 2: continue
            o = self._worst(q) - allow; last = q
            if o.max() > .3: return self.NAMES[int(o.argmax())]
        return None


class TowerGuard(Guard):
    def __init__(self, driver, limits, table_z, offset_deg, phone, **k):
        super().__init__(driver, limits, **k); g = ModelGeometry(table_z, offset_deg, phone); lo, hi = (np.asarray(v, float) for v in driver.joint_range()); m = np.r_[[3.] * 5, 0.]
        g.lo, g.hi = np.maximum(g.lo, lo + m), np.minimum(g.hi, hi - m); self.geo = g; self.trimmed = False

    def _read(self):
        """A motor also shows load while it simply moves. For the gripper that would look like contact, so its load only counts once it has slowed down."""
        s = super()._read(); g = s.pos[5]; old, self.g_was = getattr(self, "g_was", g), g
        if self.closing and old - g > .15 * self.lim.gripper_speed * self.DT: s.load[5] = 0.
        return s

    def tick(self):
        """The original waits until every joint is within 5 degrees. A servo that carries the arm's weight hangs lower than that, so the end of a path also counts once the arm stands still."""
        super().tick()
        with self._lock:
            done = self.state in ("MOVING", "COOLING") and self.path is not None and self.i >= len(self.path); now = self.clock()
            if not done: self.end_at = None; return
            if self.end_at is None: self.end_at = now
            if now - self.end_at > .6 and (np.abs(self.cmd - self.sens.pos) <= self.lag).all(): self.end_at = None; self._arrived()

    end_at = None

    def begin_follow(self):
        with self._lock: self._need_ready("path"); self.path, self.closing, self.state, self.result = None, False, "MOVING", "moving"; self.best = np.maximum(self.geo._worst(self.cmd), 0)

    def follow(self, r):
        """One step of a checked path. -> False: the arm is behind, send the same step again. Refuses jumps and anything that breaks a rule."""
        with self._lock:
            if self.state != "MOVING": raise Rejected(self.reason or self.result)
            r = np.asarray(r, float); d = np.abs(r - self.cmd); cap = np.r_[[max(1., self.lim.speed_dps * self.DT * 1.6)] * 5, 15.]
            if (d > cap).any(): self.state = "READY"; self.result = "a step was too large"; raise Rejected(self.result)
            e = np.abs(self.cmd - self.sens.pos) / self.lag; now = self.clock()
            if self._held("behind", (e > .8).any(), self.lim.stall_s, now): self._since.pop("behind"); self._stalled(JOINTS[int(e.argmax())], now); raise Rejected(self.reason or self.result)
            if (e > .8).any(): return False
            w = self.geo._worst(r); over = w - self.best
            if over.max() > .3: why = self.geo.NAMES[int(over.argmax())]; self.state, self.result = "READY", why; raise Rejected(why)
            self.best = np.minimum(self.best, np.maximum(w, 0)); self.cmd = r.copy(); self._send()
            if self.state != "MOVING": raise Rejected(self.reason)
            return True

    def set_gripper(self, percent_open):
        with self._lock: super().set_gripper(percent_open)                  # the watch thread uses the same arm model

    def end_follow(self):
        with self._lock:
            if self.state == "MOVING": self.state, self.result = "READY", "arrived"

    def _path_home(self):
        """used when a motor gets hot, and by park: up first, then down to where the arm was switched on"""
        k = self.geo.k; g = self.cmd[5]; up = np.r_[k.reading(np.r_[k.model(self.cmd)[0], UP[1:]]), g]; over = np.r_[self.rest[0], up[1:]]; rest = self.rest.copy(); rest[5] = g if self.holding else rest[5]; allow = self.geo._worst(self.rest)
        for stops in ([up, over, rest], [rest]):
            p = self._via(*stops, allow=allow)
            if p is not None: return p
        return None


class RealDriver(LeRobotDriver):
    """Reads through the zip's driver. Construction and read() never write to the motors."""

    def __init__(self, port, robot_id):
        super().__init__(port, robot_id); self.robot.config.disable_torque_on_disconnect = False     # else LeRobot drops the arm when Python tidies up

    def prepare(self, lim):
        """Volatile torque limits only. Position mode and gains are checked and must already be LeRobot's, as after any normal LeRobot run."""
        want = dict(Operating_Mode=0, P_Coefficient=16, I_Coefficient=0, D_Coefficient=32); bad = [(j, r, self.bus.read(r, j, normalize=False, num_retry=3)) for j in JOINTS for r in want if self.bus.read(r, j, normalize=False, num_retry=3) != want[r]]
        if bad: raise Rejected(f"motor settings differ from LeRobot's usual ones: {bad}. Nothing was changed. Run any LeRobot program with this arm once, or ask before changing them")
        if not hasattr(self, "before"): self.before = {j: self.bus.read("Torque_Limit", j, normalize=False, num_retry=3) for j in JOINTS}
        for j in JOINTS: self.bus.write("Torque_Limit", j, int(10 * (lim.gripper_torque_pct if j == "gripper" else lim.arm_torque_pct)), normalize=False, num_retry=3)


    def restore(self):
        """puts the volatile torque limits back, for the next program"""
        for j, v in getattr(self, "before", {}).items(): self.bus.write("Torque_Limit", j, int(v), normalize=False, num_retry=3)


class GuardedArm:
    """What motion.py talks to: every command passes the guard."""

    def __init__(self, src, limits, table_z, offset_deg, phone, log=None):
        self.src, self.kind, self.lim = src, src.kind, limits; self.sim = src.kind == "SIMULATED ARM"; clock = dict(clock=lambda: src.t) if self.sim else {}
        self.g = TowerGuard(src.driver, limits, table_z, offset_deg, phone, log_path=log, **clock); self.DT = Guard.DT

    def arm_on(self):
        self.g.arm()
        if not self.sim: self.g.start()

    def tick(self):
        """simulation: advance one step and let the guard look at it. Real arm: the guard has its own thread."""
        if self.sim: self.src.step(); self.g.tick()

    def read(self): return self.g.sens.pos.copy()
    def state(self): return self.g.state, self.g.reason or self.g.result
    def frame(self, name="top"): return self.src.frame(name)
    def health(self): return self.g.get_state()
    def frozen(self): return self.g.state in ("LOCKED", "COOLING", "DISARMED")
