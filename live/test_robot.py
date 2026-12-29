"""The whole program live/robot.py, line by line as for the real arm, but the arm, the cameras, the clock and the person at the keyboard come from live/world.py. Finds mistakes in the parts that no
other test touches: finding the phone's place from the arm in its picture, starting, homing, records, coming back, and a second run that knows the phone's place from the first.

  python live/test_robot.py [--seed 62001] [--runs look,live,look] [--phone near|far|told] [--seconds 90] [--method full|hand] [--home]
--phone: where the program believes the phone stands from earlier: a few centimetres and degrees beside (near), somewhere else altogether (far), about right (told)"""
import argparse
import builtins
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class Keyboard:
    """the person at the arm: starts everything, never stops it, says no to folding"""
    def __init__(self): self.hit = threading.Event()
    def start(self): pass
    def clear(self): pass
    def ask(self, q): print(q, "n"); return False


class Source:
    """stands in for haiku_molmo_real.arm.Steady"""
    kind, feed = "SIMULATED ARM", None
    def __init__(self, w): self.w, self.driver, self.cams = w, w.motors, {}
    t = property(lambda s: s.w.t)
    def step(self, n=1): self.w.motors.step(n)
    def sensors(self): return self.w.motors.read()
    def read(self): return self.w.motors.where()
    def torque(self): return {j: int(self.w.motors.on) for j in ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')}
    def close(self): pass


class Shot:
    def __init__(self, f): self.t, self.f = f.t, f
    def rgb(self): return self.f.rgb()


class Cameras:
    """stands in for robot.Cameras: the world's pictures. As long as nobody moves the arm, asking for a picture lets time pass"""
    w = None
    def __init__(self, src, wrist, out=None): self.over = False; self.idle = True
    def frame(self, name):
        if self.idle: self.w.step(2)
        f = self.w.frame(name); return None if f is None else Shot(f)
    def wait(self, name, most=8.):
        t0 = self.w.t; f = None
        while f is None or f.t < t0: self.w.step(1); f = self.w.frame(name)
        return Shot(f)
    true = None
    def silent(self):
        """asked once per decision: writes down what is really there"""
        from live.try_world import real
        if self.true is not None: self.true.write(real(self.w) + "\n")
        return 0.


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument; A("--seed", type=int, default=62001); A("--order", action=argparse.BooleanOptionalAction, default=True); A("--runs", default="look,live,look"); A("--phone", default="near"); A("--seconds", type=float, default=90.); A("--method", default="hand"); A("--desk"); A("--hand"); A("--model"); A("--eye"); A("--home", action="store_true", help="cubes, bowls and phone like the real ones"); A("--out", default="/tmp/robot_runs"); A("--plain", action="store_true", help="simpler pictures, ten times as fast"); a = ap.parse_args()
    from robust import hw
    hw.attach()
    import arm as R, phone as PH, table as TB, this_computer, guarded, motion
    from scipy.spatial.transform import Rotation
    from live import handcam, robot
    from live import armsight
    handcam.held = lambda *_: None          # never the real camera, also when sort.sh is open beside it
    from live.try_world import home
    from live.world import World
    Z, cam = home(a.seed) if a.home else ({}, None); w = World(a.seed, look=dict(plain=a.plain, camera=cam), **Z); [w.step() for _ in range(15)]; r = np.random.default_rng(a.seed); told = w.told["phone"]; V = R.V; robot.RUNS = Path(a.out); robot.RUNS.mkdir(parents=True, exist_ok=True); print("true sizes (mm): cubes", (2e3 * w.half).round(0).tolist(), "bins wide", [round(2e3 * b["r"]) for b in w.bins], "high", [round(1e3 * b["h"]) for b in w.bins], "table", round(1e3 * w.tz, 1))
    stored = dict(R=np.asarray(told["R"]), t=np.asarray(told["t"]), f=float(told["f"]))
    if a.phone == "near": stored["R"] = Rotation.from_rotvec(np.radians(4) * r.normal(0, .7, 3)).as_matrix() @ stored["R"]; stored["t"] = stored["t"] + r.normal(0, .025, 3)
    if a.phone != "far": V.load_camera = lambda *_: dict(R=stored["R"].tolist(), t=stored["t"].tolist(), f=stored["f"], joint_offset_deg=[*w.told["offset"], 0.])
    PH.unmoved = lambda *_: (False, "(test) not compared with the real room's picture"); TB.height = lambda *_: w.told["tz"] + r.normal(0, .003); V.detector = lambda *_: None; R.usb_number = lambda *_: 0; R.Steady = lambda *_: Source(w); real = guarded.GuardedArm; Cameras.w = w; robot.Cameras = Cameras; motion.StopKey = Keyboard; this_computer.wait_for_space = this_computer.stay_awake = lambda *_: None; robot.time = type("clock", (), dict(time=staticmethod(time.time), sleep=staticmethod(lambda s: w.step(max(1, int(s / .04)))), strftime=staticmethod(time.strftime), perf_counter=staticmethod(time.perf_counter)))
    fine = armsight.refine

    def refine(sight, shots, C, sd):
        """the same, and says how far from the truth the phone's place is before and after"""
        off = lambda c: f"{1e3 * np.linalg.norm(np.asarray(c['t']) - w.phone['t']):.0f} mm, {np.degrees(Rotation.from_matrix(np.asarray(c['R']) @ armsight.FLIP @ np.asarray(w.phone['R']).T).magnitude()):.1f} deg, lens {100 * (c['f'] / w.phone['f'] - 1):+.1f} %"; new = fine(sight, shots, C, sd); print(f"(test) the phone's place is wrong by {off(C)} before and {off(new[0])} after"); return new  # noqa: E731
    armsight.refine = refine; cams = []; init = Cameras.__init__; Cameras.__init__ = lambda s, *q: (init(s, *q), cams.append(s))[0]

    def guarded_arm(src, lim, tz, off, phone, log=None): cams[-1].idle = False; w.arm = real(src, lim, tz, off, phone, log); return w.arm

    class Rising(robot.Rising):
        """the same, but it is the world's clock that calls it"""
        def __init__(self, cams, read, off): super().__init__(cams, read, off, now=lambda: w.t)
        def start(self): self.tick = w.arm.tick; w.arm.tick = lambda: (self.tick(), self.note())
        def done(self): w.arm.tick = self.tick; return super().done()
    robot.Rising = Rising; guarded.GuardedArm = guarded_arm; builtins.input = lambda *q: (print(*q, "MOVE"), "MOVE")[1]; sys.stdin = type("tty", (), dict(isatty=lambda s: True))()
    for k in a.runs.split(","):
        print(f"\n================ {k}"); t = time.time(); sys.argv = ["robot.py", *([] if a.order else ["--no-order"]), "--method", a.method, "--seconds", str(a.seconds), *(["--live"] if k == "live" else []), *(q for n in ("hand", "model", "eye", "desk") if getattr(a, n) for q in ("--" + n, getattr(a, n)))]
        Cameras.true = open(Path(a.out) / f"true_{k}.jsonl", "w") if k == "live" else None
        try: robot.main()
        except SystemExit as e: print("ended:", e)
        print(f"---------------- {time.time() - t:.0f} s of computing; truth: in their bins {w.score()}; bowls moved {w.truth()['shoved']}"); time.sleep(1.1)


if __name__ == "__main__": main()
