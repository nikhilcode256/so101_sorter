"""Everything that belongs to one particular arm, in one place: arms/<name>/. The rest of this folder is the same for every SO-101.

  arm.json            names (USB port, camera on the hand), angle offsets, how high the arm stands over the table, what has been checked
  motors.json         LeRobot's calibration of this arm's motors
  hand_camera.json    lens of the camera on the hand and how it sits there
  phone.json          where the phone stood last: only a first guess, the program finds it anew
  limits.toml         limits of the safety guard (speed, motor voltage)
  runs/               what was recorded with this arm

Which arm is in use: the word in arms/current (bash use_arm.sh NAME), or SO101_ARM=NAME for a single command.

Two kinds of angles. A reading is what the motors say; its zero depends on how the arm was calibrated. The model angle is the one the geometry uses: model = reading + offset.
Where the joints may go is written in model angles, because that is the same for every SO-101. The limits in readings follow from it, for each arm."""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = ROOT / "arms"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# The arm everything was developed with ("original"): its offsets, the readings it was allowed, half of what its joints turn in all, its folded pose
OFF0 = np.array([3.874, -0.326, -7.519, -0.966, -86.404])
LO0, HI0 = np.array([-70., -105, -98, -50, -171, 0]), np.array([70., 88, 98, 102, 75, 95])
HALF0 = np.array([107.93, 104.63, 98.30, 102.57, 180.])
REST0 = np.array([4., -104, 97, 65, -5])
WRAP = 178.                      # deg: a reading jumps from 180 to -180


def chosen():
    n = os.environ.get("SO101_ARM") or ((ARMS / "current").read_text().strip() if (ARMS / "current").exists() else ""); return n or "original"


NAME = chosen(); DIR = ARMS / NAME
if not (DIR / "arm.json").exists(): raise SystemExit(f"There is no arm called {NAME!r} in {ARMS}. Make one with  bash new_arm.sh {NAME}")
ARM = json.loads((DIR / "arm.json").read_text())
RUNS = DIR / "runs"
OFFSET = np.array(ARM["angle_offset_deg"], float)
TABLE = float(ARM["table_mm"]) / 1e3                 # m: the table against the bottom of the arm's foot. Minus 20 when the foot stands on a 20 mm board


def halves(motors):
    """half of what every joint turns, from a LeRobot calibration (deg)"""
    return np.array([(motors[j]["range_max"] - motors[j]["range_min"]) * 180 / 4095 for j in JOINTS[:5]])


def shorter(offset, half):
    """by how much each joint must stay further inside than on the original arm, at its lower and its upper end (deg)"""
    s = np.maximum(HALF0 - half, 0.); s[s < .5] = 0.; s[4] = 0.; lo, hi = LO0[:5] + (OFF0 - offset), HI0[:5] + (OFF0 - offset); return np.maximum(s, -WRAP - lo), np.maximum(s, hi - WRAP)


_m = DIR / "motors.json"
SHORT_LO, SHORT_HI = shorter(OFFSET, halves(json.loads(_m.read_text())) if _m.exists() else HALF0)
AWAY = 2.5                       # deg: so far a joint stays away from a stop that was met
for _j, (_a, _b) in ARM.get("stops_deg", {}).items():          # readings at which a joint of this arm runs into something, null: nothing met. The motors' own calibration does not know it for the wrist, which it takes to turn all the way round
    _i = JOINTS.index(_j)
    if _a is not None: SHORT_LO[_i] = max(SHORT_LO[_i], _a + AWAY - (LO0 + np.r_[OFF0 - OFFSET, 0.])[_i])
    if _b is not None: SHORT_HI[_i] = max(SHORT_HI[_i], (HI0 + np.r_[OFF0 - OFFSET, 0.])[_i] - _b + AWAY)
READ_LO, READ_HI = LO0 + np.r_[OFF0 - OFFSET + SHORT_LO, 0.], HI0 + np.r_[OFF0 - OFFSET - SHORT_HI, 0.]
REST_READING = REST0 + OFF0 - OFFSET


def camera():
    """the camera on the hand"""
    return json.loads((DIR / "hand_camera.json").read_text())


def phone():
    """where the phone stood last, with this arm's angle offsets"""
    return dict(json.loads((DIR / "phone.json").read_text()), joint_offset_deg=[*OFFSET.tolist(), 0.])


def settings(): return dict(port=ARM.get("port", "auto"), robot_id="motors", wrist_name=ARM["hand_camera"], detector="", molmo="", token="", table_z=TABLE - .0085)


def keep(**new):
    """writes into arm.json"""
    ARM.update(new); (DIR / "arm.json").write_text(json.dumps(ARM, indent=1))
