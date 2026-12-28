"""SO-101 safety layer.

Everything that wants to move the arm goes through Guard. Guard is the only
code that talks to the motors, it checks the exact path it is about to send,
and it watches the servos the whole time.

States
  DISARMED  torque off, nothing moves
  READY     holding still, accepts commands
  MOVING    following a checked path
  COOLING   a servo got hot: going to rest, then torque off
  LOCKED    a fault happened: only a person can clear it with reset()

This protects the arm. It is not certified safety equipment for people.
"""

from __future__ import annotations

import json
import math
import threading
import time
import tomllib
from collections import deque
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM = JOINTS[:5]
GRIP = 5
READY_POSE = (-45.0, 45.0, 60.0, 0.0)   # lift, elbow, wrist flex, roll: clear of everything


# --------------------------------------------------------------------- limits
@dataclass(frozen=True)
class Limits:
    motor_voltage: str = "unset"      # "7.4" or "12": must be set for a real arm
    speed_dps: float = 30.0           # fastest joint speed, degrees per second
    accel_dps2: float = 60.0          # how quickly it speeds up and slows down
    gripper_speed: float = 60.0       # percent of travel per second
    joint_margin_deg: float = 7.0     # distance kept from each calibrated end stop
    wrist_roll_max_deg: float = 150.0 # stops the cable winding up
    table_z_mm: float = 0.0           # table height relative to the bottom of the base
    table_margin_mm: float = 15.0     # nothing goes closer to the table than this
    self_margin_mm: float = 8.0       # gap kept between the hand and the arm or base
    reach_mm: float = 420.0           # furthest from the pan axis, sideways
    max_height_mm: float = 520.0
    tool_length_mm: float = 0.0       # how far a held object sticks out past the jaws
    max_lag_deg: float = 10.0         # allowed gap between commanded and real position
    max_load: float = 0.60            # fraction of full motor drive
    stall_s: float = 0.5              # how long either may last before it backs off
    grip_load: float = 0.30           # load that counts as "holding something"
    grip_squeeze: float = 3.0         # percent of extra closing used to keep hold
    temp_warn_c: float = 50.0
    temp_max_c: float = 60.0          # go to rest and switch off
    temp_critical_c: float = 65.0     # switch off immediately
    arm_torque_pct: float = 70.0      # stored in the servos
    gripper_torque_pct: float = 50.0  # stored in the servo
    lost_contact_s: float = 0.3       # silence from the servos before locking

    # Nobody can configure past these, even by mistake.
    _HARD = {
        "speed_dps": (1, 90), "accel_dps2": (5, 300), "gripper_speed": (5, 150),
        "joint_margin_deg": (3, 40), "wrist_roll_max_deg": (10, 155),
        "table_z_mm": (-500, 100), "table_margin_mm": (5, 200), "self_margin_mm": (3, 50),
        "reach_mm": (100, 480), "max_height_mm": (100, 600), "tool_length_mm": (0, 200),
        "max_lag_deg": (3, 20), "max_load": (0.2, 0.9), "stall_s": (0.1, 1.5),
        "grip_load": (0.05, 0.5), "grip_squeeze": (0, 8), "temp_warn_c": (30, 60),
        "temp_max_c": (35, 62), "temp_critical_c": (40, 68), "arm_torque_pct": (20, 100),
        "gripper_torque_pct": (10, 60), "lost_contact_s": (0.1, 1.0),
    }

    def __post_init__(self):
        if self.motor_voltage not in ("unset", "7.4", "12"):
            raise ValueError('motor_voltage must be "7.4" or "12"')
        for name, (lo, hi) in self._HARD.items():
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"{name}={v!r} is outside the allowed range {lo} to {hi}")
        if not self.temp_warn_c < self.temp_max_c < self.temp_critical_c:
            raise ValueError("temperatures must rise: temp_warn_c < temp_max_c < temp_critical_c")

    @classmethod
    def load(cls, path) -> "Limits":
        data = tomllib.loads(Path(path).read_text())
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown setting(s) in {path}: {', '.join(sorted(unknown))}")
        return cls(**data)

    @property
    def volts(self):
        # 7.4 V servos are commonly run from 5 V, so the lower end is generous.
        return {"7.4": (4.5, 8.4), "12": (9.5, 13.0), "unset": (4.5, 13.0)}[self.motor_voltage]


# Dataclasses treat only annotated names as fields, so _HARD stays a constant.


# ------------------------------------------------------------------- geometry
def _rot(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


_PI = math.pi
# Joint frames from the official SO-101 model (so101_new_calib.urdf), in mm.
_CHAIN = [(n, np.array(xyz), _rot(*rpy)) for n, xyz, rpy in (
    ("shoulder", (38.8353, 0, 62.4), (_PI, 0, -_PI)),
    ("upper_arm", (-30.3992, -18.2778, -54.2), (-_PI / 2, -_PI / 2, 0)),
    ("forearm", (-112.57, -28.0, 0), (0, 0, _PI / 2)),
    ("wrist", (-134.9, 5.2, 0), (0, 0, -_PI / 2)),
    ("hand", (0, -61.1, 18.1), (_PI / 2, 0.0486795, _PI)),
    ("jaw", (20.2, 18.8, -23.4), (_PI / 2, 0, 0)),
)]
# Box around each part, in its own frame, measured from the official meshes.
_BOX = {
    "base": ((-31, -56, -2), (65, 56, 70)),
    "shoulder": ((-51, -26, -64), (12, 29, 46)),
    "upper_arm": ((-130, -38, -14), (12, 12, 54)),
    "forearm": ((-145, -15, -12), (12, 22, 52)),
    "wrist": ((-20, -66, -9), (16, 12, 53)),
    "hand": ((-35, -28, -104), (30, 24, 1)),
    "jaw": ((-12, -82, -5), (10, 10, 43)),
}
_SELF = [(p, "base") for p in ("forearm", "wrist", "hand", "jaw")]
_SELF += [(p, b) for p in ("wrist", "hand", "jaw") for b in ("shoulder", "upper_arm")]
_SELF += [(p, "forearm") for p in ("hand", "jaw")]


def _grid(lo, hi, step=20.0):
    axes = [np.linspace(a, b, max(2, math.ceil((b - a) / step) + 1)) for a, b in zip(lo, hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


class Geometry:
    """Says how far a pose breaks each rule. Zero or less means it is fine."""

    def __init__(self, lim: Limits, joint_lo, joint_hi):
        self.lim, self.lo, self.hi = lim, np.asarray(joint_lo, float), np.asarray(joint_hi, float)
        self.box = {k: (np.array(a, float), np.array(b, float)) for k, (a, b) in _BOX.items()}
        self.box["hand"][0][2] -= lim.tool_length_mm
        self.pts = {k: _grid(*self.box[k]) for k in ("upper_arm", "forearm", "wrist", "hand", "jaw")}
        self.names = ([f"{j} below its limit" for j in JOINTS] + [f"{j} above its limit" for j in JOINTS]
                      + [f"{p} too close to the table" for p in self.pts]
                      + ["too far out", "too high"]
                      + [f"{p} would hit the {b}" for p, b in _SELF])

    @staticmethod
    def frames(q):
        ang = np.radians(np.array(q, float))
        ang[GRIP] = math.radians(-10 + 1.1 * q[GRIP])  # gripper percent to jaw angle
        R, x, out = np.eye(3), np.zeros(3), {"base": (np.eye(3), np.zeros(3))}
        for (name, p, r), a in zip(_CHAIN, ang):
            c, s = math.cos(a), math.sin(a)
            x = x + R @ p
            R = R @ r @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            out[name] = (R, x)
        return out

    @classmethod
    def tip(cls, q):
        R, x = cls.frames(q)["hand"]
        return x + R @ np.array([-7.9, 0, -98.1])

    def broken(self, q):
        q = np.asarray(q, float)
        L, F = self.lim, self.frames(q)
        world = {k: p @ F[k][0].T + F[k][1] for k, p in self.pts.items()}
        floor = L.table_z_mm + L.table_margin_mm
        out = [self.lo - q, q - self.hi, [floor - w[:, 2].min() for w in world.values()]]
        allp = np.vstack(list(world.values()))
        out.append([np.hypot(allp[:, 0] - 38.8, allp[:, 1]).max() - L.reach_mm, allp[:, 2].max() - L.max_height_mm])
        deep = []
        for part, body in _SELF:
            R, x = F[body]
            lo, hi = self.box[body]
            p = (world[part] - x) @ R
            deep.append(np.minimum(p - lo, hi - p).min(1).max() + L.self_margin_mm)
        out.append(deep)
        return np.concatenate([np.asarray(o, float) for o in out])

    def _worst(self, q):
        """One number per kind of rule: each joint limit, table, reach, height, self-collision."""
        v = self.broken(q)
        t = 12 + len(self.pts)
        return np.array([*v[:12], v[12:t].max(), v[t], v[t + 1], v[t + 2:].max()]), v

    def check_path(self, path, allow=None):
        """None if the path is fine, otherwise the reason it is not.

        If the arm already breaks a rule (resting on the table, say), it may move
        only in ways that never make that worse, so it can always get out.
        """
        best = np.maximum(self._worst(path[0])[0], 0.0)
        extra = 0.0 if allow is None else np.maximum(allow, 0.0)
        for q in path[1:]:
            w, v = self._worst(q)
            over = w - np.maximum(best, extra)
            if over.max() > 0.05:
                k, t = int(over.argmax()), 12 + len(self.pts)
                if k == 12:
                    k = 12 + int(v[12:t].argmax())
                elif k == 15:
                    k = t + 2 + int(v[t + 2:].argmax())
                elif k > 12:
                    k = t + k - 13
                return self.names[k]
            best = np.minimum(best, np.maximum(w, 0.0))
        return None


# --------------------------------------------------------------------- sensors
@dataclass
class Sensors:
    pos: np.ndarray    # degrees, gripper in percent
    load: np.ndarray   # 0 to 1
    temp: np.ndarray   # Celsius
    volt: np.ndarray


class Rejected(Exception):
    """The command was refused. The arm did not move."""


# ----------------------------------------------------------------------- guard
class Guard:
    DT = 0.04  # 25 checks per second

    def __init__(self, driver, limits: Limits, log_path=None, clock=time.monotonic):
        self.driver, self.lim, self.clock = driver, limits, clock
        lo, hi = (np.asarray(v, float) for v in driver.joint_range())
        m = np.array([limits.joint_margin_deg] * 5 + [0.0])
        lo, hi = lo + m, hi - m
        lo[4], hi[4] = max(lo[4], -limits.wrist_roll_max_deg), min(hi[4], limits.wrist_roll_max_deg)
        self.geo = Geometry(limits, lo, hi)
        self.vmax = np.array([limits.speed_dps] * 5 + [limits.gripper_speed])
        self.lag = np.array([limits.max_lag_deg] * 6)
        self._lock = threading.RLock()
        self._log = open(log_path, "a", buffering=1) if log_path else None
        self.state, self.reason, self.result = "DISARMED", "", "nothing yet"
        self.sens = self.cmd = self.rest = None
        self.path, self.i, self.closing = None, 0, False
        self.holding = self.torque = False
        self._stalls = deque()
        self._since = {}
        self._last_good = clock()
        self._thread, self._run = None, False

    # ---- for the LLM. These four are the only things it is given.
    def get_state(self):
        with self._lock:
            s = self.sens
            out = {"state": self.state, "reason": self.reason, "last_result": self.result}
            if s is not None:
                warm = [j for j, t in zip(JOINTS, s.temp) if t >= self.lim.temp_warn_c]
                out |= {
                    "joints_deg": {j: round(float(s.pos[k]), 1) for k, j in enumerate(ARM)},
                    "gripper_percent_open": round(float(s.pos[GRIP]), 1),
                    "tip_mm": dict(zip("xyz", self.geo.tip(s.pos).round().astype(int).tolist())),
                    "temperature_c": dict(zip(JOINTS, s.temp.round().astype(int).tolist())),
                    "load_percent": dict(zip(JOINTS, (s.load * 100).round().astype(int).tolist())),
                    "voltage": round(float(s.volt.min()), 1),
                    "warnings": [f"{j} is warm, let the arm rest" for j in warm],
                }
            out["allowed_deg"] = {j: [round(float(self.geo.lo[k])), round(float(self.geo.hi[k]))]
                                  for k, j in enumerate(ARM)}
            return out

    def move_to(self, joints_deg):
        """Move some or all arm joints, in degrees. Returns once the move has started."""
        if not isinstance(joints_deg, dict) or not joints_deg:
            self._reject("give joints as {name: degrees}", joints_deg)
        for j, v in joints_deg.items():
            if j not in ARM:
                self._reject(f"unknown joint {j!r}; use {', '.join(ARM)}", joints_deg)
            self._number(j, v, joints_deg)
        with self._lock:
            self._need_ready(joints_deg)
            start = self.cmd.copy()
        goal = start.copy()
        for j, v in joints_deg.items():
            k = JOINTS.index(j)
            if not self.geo.lo[k] <= v <= self.geo.hi[k]:
                self._reject(f"{j}={v} is outside {self.geo.lo[k]:.0f} to {self.geo.hi[k]:.0f} degrees", joints_deg)
            goal[k] = float(v)
        path = self._make_path(start, goal)
        why = self.geo.check_path(path)
        if why:
            self._reject(f"unsafe path: {why}", joints_deg)
        self._begin(path, start, f"move_to {joints_deg}")

    def set_gripper(self, percent_open):
        """0 is closed, 100 is open. Closing stops by itself when it touches something."""
        self._number("percent_open", percent_open, percent_open)
        if not 0 <= percent_open <= 100:
            self._reject("percent_open must be 0 to 100", percent_open)
        with self._lock:
            self._need_ready(percent_open)
            start = self.cmd.copy()
        goal = start.copy()
        goal[GRIP] = float(percent_open)
        path = self._make_path(start, goal)
        why = self.geo.check_path(path)
        if why:
            self._reject(f"unsafe path: {why}", percent_open)
        self._begin(path, start, f"set_gripper {percent_open}", closing=goal[GRIP] < start[GRIP])
        if goal[GRIP] > start[GRIP] + 5:
            self.holding = False

    def stop(self):
        """Hold still. Always accepted."""
        with self._lock:
            if self.state == "MOVING":
                self.path, self.state, self.result = None, "READY", "stopped"
            self._note("stop", state=self.state)

    # ---- for the person at the keyboard. Never give these to the LLM.
    def arm(self):
        """Switch torque on. Wherever the arm is now becomes its rest position."""
        with self._lock:
            if self.state != "DISARMED":
                raise Rejected(f"cannot arm while {self.state}")
            if self.driver.real and self.lim.motor_voltage == "unset":
                raise Rejected('set motor_voltage to "7.4" or "12" in limits.toml first')
            self.driver.prepare(self.lim)
            s = self._read()
            self._healthy(s)
            self.driver.torque_on()   # sets the goal to the current position first
            self.torque = True
            s = self._read()
            self.sens, self.cmd, self.rest = s, s.pos.copy(), s.pos.copy()
            self._since.clear()
            self._stalls.clear()
            self.state, self.reason, self.result = "READY", "", "armed"
            self._note("armed", pos=s.pos.round(1).tolist())

    def reset(self):
        """Clear a fault after looking at the arm."""
        with self._lock:
            if self.state != "LOCKED":
                raise Rejected("nothing to reset")
            s = self._read()
            self._healthy(s)
            self.sens = s
            self._since.clear()
            self._stalls.clear()
            self.reason, self.result = "", "reset"
            if self.torque:
                self.cmd = s.pos.copy()
                self.driver.write(self.cmd)
                self.state = "READY"
            else:
                self.state = "DISARMED"
            self._note("reset", state=self.state)

    def park(self):
        """Go back to the rest position. True if it is on its way."""
        with self._lock:
            if self.state not in ("READY", "MOVING"):
                return False
            path = self._path_home()
            if path is None:
                return False
            self.path, self.i, self.closing, self.state = path, 0, False, "MOVING"
            self._note("park")
            return True

    def ready(self):
        """Unfold into a safe working pose, facing the way it already faces."""
        with self._lock:
            self._need_ready("ready")
            pan, grip = self.cmd[0], self.cmd[GRIP]
            for stops in ([[pan, *READY_POSE, grip]], [[pan, -90, 60, 70, 0, grip], [pan, *READY_POSE, grip]],
                          [[pan, -30, 0, 0, 0, grip], [pan, *READY_POSE, grip]]):
                path = self._via(*stops)
                if path is not None:
                    return self._begin(path, self.cmd, "ready")
            self._reject("no safe way to unfold from here; switch off and place the arm by hand", "ready")

    def torque_off(self, why="switched off by the operator"):
        """Cut torque now. The arm will drop."""
        with self._lock:
            self.path = None
            try:
                self.driver.torque_off()
                self.torque = False
            except Exception as e:
                why += f" (torque-off was not confirmed: {e}. Cut the power by hand)"
            self.state, self.reason = "LOCKED", why
            self._note("torque_off", reason=why)

    # ---- the watch loop
    def start(self):
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="so101-guard")
        self._thread.start()

    def close(self):
        self._run = False
        if self._thread:
            self._thread.join(2)

    def _loop(self):
        while self._run:
            t = time.monotonic()
            try:
                self.tick()
            except Exception as e:  # a bug here must freeze the arm, not free it
                with self._lock:
                    self._lock_up(f"internal error: {e!r}")
            time.sleep(max(0.0, self.DT - (time.monotonic() - t)))

    def tick(self):
        with self._lock:
            now, L = self.clock(), self.lim
            try:
                s = self._read()
            except Exception as e:
                # Blind means no new setpoints. The servos keep the last one,
                # which is never more than max_lag_deg from where they are.
                if now - self._last_good > L.lost_contact_s and self.state not in ("LOCKED", "DISARMED"):
                    self._lock_up(f"lost contact with the servos: {e}")
                return
            self._last_good, self.sens = now, s
            if not self.torque:
                return

            # Power
            vlo, vhi = L.volts
            if self._held("overvolt", s.volt.max() > vhi, 0.12, now):
                return self.torque_off(f"voltage too high ({s.volt.max():.1f} V)")
            if self._held("undervolt", s.volt.min() < vlo, 0.2, now) and self.state != "LOCKED":
                return self._lock_up(f"voltage too low ({s.volt.min():.1f} V)")

            # Heat
            hot = JOINTS[int(s.temp.argmax())]
            if self._held("critical", s.temp.max() >= L.temp_critical_c, 0.12, now):
                return self.torque_off(f"{hot} reached {s.temp.max():.0f} C")
            if self._held("hot", s.temp.max() >= L.temp_max_c, 0.2, now) and self.state in ("READY", "MOVING"):
                self._note("overheat", joint=hot, temp=float(s.temp.max()))
                self.path = self._path_home()
                self.i, self.closing, self.reason = 0, False, f"{hot} reached {s.temp.max():.0f} C"
                if self.path is None:
                    return self._lock_up(self.reason + " and there is no clear path to rest")
                self.state = "COOLING"

            # Pushing against something
            err = np.abs(self.cmd - s.pos)
            lagging = err > self.lag
            if self.state == "MOVING" and self.closing:
                touch = s.load[GRIP] > L.grip_load or lagging[GRIP]
                if self._held("grip", touch, 0.12, now):
                    self.cmd[GRIP] = max(0.0, s.pos[GRIP] - L.grip_squeeze)
                    self._send()
                    self.path, self.closing, self.holding = None, False, True
                    self.state, self.result = "READY", f"gripped something at {s.pos[GRIP]:.0f}% open"
                    self._note("gripped", at=float(s.pos[GRIP]))
                    return
            pushing = lagging | (s.load > L.max_load)
            if self._held("stall", pushing.any(), L.stall_s, now):
                self._since.pop("stall", None)
                return self._stalled(JOINTS[int(np.argmax(pushing * (err / self.lag + s.load)))], now)

            # Next small step, only if the arm is keeping up
            if self.path is not None and not lagging.any():
                self.i += 1
                if self.i < len(self.path):
                    self.cmd = self.path[self.i].copy()
                    self._send()
                elif (err < self.lag / 2).all():
                    self._arrived()

    # ---- internals
    def _arrived(self):
        self.path, self.closing = None, False
        if self.state == "COOLING":
            self.torque_off(self.reason + "; parked and switched off to cool")
        else:
            self.state, self.result = "READY", "arrived"
            self._note("arrived")

    def _stalled(self, joint, now):
        # Stop pushing: ask for the position it already has.
        self.cmd = self.sens.pos.copy()
        self._send()
        self.path, self.closing = None, False
        if self.state == "LOCKED":
            return
        self.result = f"stalled: {joint} hit something or is overloaded, so it stopped pushing"
        self._note("stalled", joint=joint, load=self.sens.load.round(2).tolist())
        self._stalls.append(now)
        while now - self._stalls[0] > 600:
            self._stalls.popleft()
        if self.state == "COOLING":
            self._lock_up(self.reason + f"; {joint} stalled on the way to rest")
        elif len(self._stalls) >= 2:
            self._lock_up(f"stalled twice within 10 minutes, last on {joint}")
        else:
            self.state = "READY"

    def _lock_up(self, why):
        self.path, self.closing, self.state, self.reason = None, False, "LOCKED", why
        self._note("locked", reason=why)

    def _held(self, key, cond, secs, now):
        """True once cond has been true for secs without a break."""
        if not cond:
            self._since.pop(key, None)
            return False
        return now - self._since.setdefault(key, now) >= secs - 1e-6

    def _read(self):
        s = self.driver.read()
        for name in ("pos", "load", "temp", "volt"):
            v = np.asarray(getattr(s, name), float)
            if v.shape != (6,) or not np.isfinite(v).all():
                raise IOError(f"unreadable {name}")
            setattr(s, name, v)
        if (np.abs(s.pos[:5]) > 200).any() or (s.temp > 150).any():
            raise IOError("impossible reading")
        return s

    def _healthy(self, s):
        lo, hi = self.lim.volts
        if s.volt.min() < lo or s.volt.max() > hi:
            raise Rejected(f"voltage is {s.volt.min():.1f} to {s.volt.max():.1f} V, expected {lo} to {hi} V")
        if s.temp.max() >= self.lim.temp_warn_c:
            raise Rejected(f"{JOINTS[int(s.temp.argmax())]} is {s.temp.max():.0f} C, let it cool first")

    def _send(self):
        try:
            self.driver.write(self.cmd)
        except Exception as e:
            self._lock_up(f"could not write to the servos: {e}")

    def _make_path(self, a, b):
        """Straight line in joint space, split into one small step per tick."""
        d = b - a
        T = float((np.abs(d) / self.vmax).max())      # seconds at full speed
        if T < 1e-6:
            return np.stack([a, b])
        ramp = min(self.lim.speed_dps / self.lim.accel_dps2, T)
        t = np.arange(0, T + ramp + self.DT, self.DT)
        s = np.where(t < ramp, t * t / (2 * ramp),
                     np.where(t < T, t - ramp / 2, T - (T + ramp - np.minimum(t, T + ramp)) ** 2 / (2 * ramp)))
        s = np.clip(s / T, 0, 1)
        s[-1] = 1.0
        return a + s[:, None] * d

    def _via(self, *stops, allow=None):
        legs, a = [], self.cmd
        for b in stops:
            b = np.array(b, float)
            legs.append(self._make_path(a, b))
            a = b
        path = np.vstack(legs)
        return path if self.geo.check_path(path, allow) is None else None

    def _path_home(self):
        # Keep hold of whatever is gripped, otherwise close the jaws first.
        # Turn the base only once tucked in.
        rest = self.rest.copy()
        if self.holding:
            rest[GRIP] = self.cmd[GRIP]
        grip = rest[GRIP]
        shut = [*self.cmd[:GRIP], grip]
        here = [self.cmd[0], *READY_POSE, grip]
        over = [rest[0], *READY_POSE[:3], rest[4], grip]
        half = [rest[0], -90, 60, 70, rest[4], grip]
        up = [self.cmd[0], -30, 0, 0, 0, grip]
        allow = self.geo._worst(self.rest)[0]
        allow[15] += 3.0   # mm of the self-collision margin; the arm has already been at rest there
        for stops in ([rest], [here, over, rest], [here, over, half, rest], [up, here, over, half, rest]):
            path = self._via(shut, *stops, allow=allow)
            if path is not None:
                return path
        return None

    def _begin(self, path, start, what, closing=False):
        with self._lock:
            self._need_ready(what)
            if not np.array_equal(start, self.cmd):
                self._reject("the arm moved while this was being checked, try again", what)
            self.path, self.i, self.closing = path, 0, closing
            self.state, self.result = "MOVING", "moving"
            self._note("accepted", what=what)

    def _need_ready(self, what):
        if self.state == "MOVING":
            self._reject("still moving; wait or call stop", what)
        if self.state != "READY":
            self._reject(f"arm is {self.state}{': ' + self.reason if self.reason else ''}. A person must sort this out", what)

    def _number(self, name, v, what):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            self._reject(f"{name} must be a plain number", what)

    def _reject(self, why, what):
        self._note("rejected", what=repr(what)[:200], why=why)
        raise Rejected(why)

    def _note(self, event, **kw):
        if self._log:
            self._log.write(json.dumps({"t": time.strftime("%F %T"), "event": event, **kw}) + "\n")


# --------------------------------------------------------------- simulated arm
class SimDriver:
    """Good enough to test the safety logic. Not a physics simulator."""
    real = False

    def __init__(self, pos=(0, -100, 95, 70, 0, 5)):
        self.pos, self.goal = np.array(pos, float), np.array(pos, float)
        self.temp, self.volt = np.full(6, 30.0), np.full(6, 7.4)
        self.on, self.dead, self.walls, self.sent = False, False, {}, []

    def joint_range(self):
        return [-108, -103, -97, -97, -180, 0], [108, 103, 97, 97, 180, 100]

    def prepare(self, lim): pass

    def torque_on(self): self.goal, self.on = self.pos.copy(), True

    def torque_off(self):
        if self.dead: raise IOError("no reply")
        self.on = False

    def write(self, q):
        if self.dead: raise IOError("no reply")
        self.goal = np.array(q, float)
        self.sent.append(self.goal.copy())

    def read(self):
        if self.dead: raise IOError("no reply")
        self.step()
        return Sensors(self.pos.copy(), np.clip(np.abs(self.goal - self.pos) / 15, 0, 1) if self.on else np.zeros(6),
                       self.temp.copy(), self.volt.copy())

    def step(self):
        if self.on:
            self.pos += np.clip((self.goal - self.pos) * 0.5, -8, 8)
            for k, (lo, hi) in self.walls.items():
                self.pos[k] = min(hi, max(lo, self.pos[k]))


# -------------------------------------------------------------------- real arm
class LeRobotDriver:
    """A real SO-101 follower, through LeRobot. Never calibrates by itself."""
    real = True

    def __init__(self, port, robot_id):
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ImportError:  # older LeRobot
            from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
        import armfile
        robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True, calibration_dir=armfile.DIR))   # arms/<name>/motors.json, not LeRobot's own folder
        self.robot = robot   # LeRobot disconnects and drops the arm if this is garbage-collected
        self.bus = robot.bus
        if not robot.calibration:
            raise RuntimeError(f"arms/{armfile.NAME}/motors.json is missing: bash new_arm.sh {armfile.NAME}")
        self.bus.connect()
        if not self.bus.is_calibrated:
            self.bus.disconnect(False)
            raise RuntimeError(f"the motors of this arm do not carry the calibration in arms/{armfile.NAME}/motors.json. Is it another arm (bash use_arm.sh NAME), or was it calibrated anew?")
        half = np.array([(c.range_max - c.range_min) * 180 / 4095
                         for c in (robot.calibration[j] for j in JOINTS)])
        # Real joints cover roughly these. Far off means it was not swept end to end.
        for j, got, want in zip(JOINTS, half, (110, 100, 97, 95)):
            if not 0.7 * want <= got <= 1.25 * want:
                self.bus.disconnect(False)
                raise RuntimeError(f"calibration of {j} looks wrong: +/-{got:.0f} degrees, "
                                   f"expected about +/-{want}; run lerobot-calibrate again")
        self.half = half

    def joint_range(self):
        h = self.half
        return [-h[0], -h[1], -h[2], -h[3], -h[4], 0], [h[0], h[1], h[2], h[3], h[4], 100]

    def prepare(self, lim):
        """Store limits inside the servos, so they still apply if this program dies."""
        want = {}
        for j in JOINTS:
            g = j == "gripper"
            torque = int(10 * (lim.gripper_torque_pct if g else lim.arm_torque_pct))
            want[j] = {
                "Operating_Mode": 0,
                "Max_Torque_Limit": torque, "Torque_Limit": torque,
                "Overload_Torque": 25 if g else max(10, int(lim.arm_torque_pct) - 10),
                "Protective_Torque": 20, "Protection_Time": 200,   # after 2 s, drop to 20%
                "Max_Temperature_Limit": 70,
                "P_Coefficient": 16, "I_Coefficient": 0, "D_Coefficient": 32,
            }
            if g:
                want[j]["Protection_Current"] = 250
        wrong = lambda: [(j, r, v) for j in JOINTS for r, v in want[j].items()
                         if self.bus.read(r, j, normalize=False, num_retry=3) != v]
        todo = wrong()
        if todo:
            self.bus.disable_torque(num_retry=5)
            for j, r, v in todo:
                self.bus.write(r, j, v, normalize=False, num_retry=3)
            if left := wrong():
                raise RuntimeError(f"servo refused its safety settings: {left}")

    def torque_on(self):
        here = self.bus.sync_read("Present_Position", num_retry=3)
        for j, v in here.items():   # otherwise it jumps to an old goal
            self.bus.write("Goal_Position", j, v, num_retry=3)
        goal = self.bus.sync_read("Goal_Position", num_retry=3)
        if any(abs(goal[j] - here[j]) > 3 for j in JOINTS):
            raise RuntimeError("servo did not accept its current position as goal; torque left off")
        self.bus.enable_torque(num_retry=3)

    def torque_off(self): self.bus.disable_torque(num_retry=5)

    def write(self, q): self.bus.sync_write("Goal_Position", dict(zip(JOINTS, map(float, q))))

    def read(self):
        get = lambda r, **k: np.array([v for _, v in sorted(
            self.bus.sync_read(r, **k).items(), key=lambda kv: JOINTS.index(kv[0]))], float)
        load = np.abs(get("Present_Load", normalize=False))
        load = np.where(load >= 1024, load - 1024, load) / 1000   # top bit is direction
        return Sensors(get("Present_Position", num_retry=1), load,
                       get("Present_Temperature", normalize=False), get("Present_Voltage", normalize=False) / 10)
