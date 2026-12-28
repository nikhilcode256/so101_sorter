"""Folds the arm down to its rest pose from wherever it holds, then switches its motors off. Needs no camera, phone or Mac.

  python rest.py          REAL MOTION. Asks for SPACE (the stop key) and MOVE, and at the end for y before the motors go off
  python rest.py --go     REAL MOTION, hands free: the go-ahead was given beforehand, somebody has looked at a picture that the space is clear
  python rest.py --dry    reads the joints and checks the way down, sends nothing
  python rest.py --order stop | clear | end     to an arm.py that runs with --go

The way is the one arm.py takes when it ends (Q): checked first against the table and the arm itself, wrist camera included, and
watched by the guard while it runs. Without the phone it cannot see what stands on the table: the person has to clear the space.
"""
import argparse
import sys
import time
from types import SimpleNamespace as NS

import numpy as np

import arm as A
from arm import V
from arm_model import REST_READING

import armfile  # noqa: E402
LOCK = A.HERE / "logs" / "locked.txt"          # the guard locked the arm in a hands-free run: from then on only a person at the arm may start this
NEAR = 6.            # degrees from the folded pose that still count as folded: the arm lies on its own stops there


def fold(E, say=print):
    """-> None once it is folded, or why it is not"""
    arm, k = E.arm, E.k
    try:
        if not E.dry:
            arm.g.set_gripper(3.); t = time.time(); n = 0
            while arm.g.state == "MOVING" and n < 8 / arm.DT:
                arm.tick(); n += 1
                if not arm.sim: time.sleep(arm.DT)
            if arm.g.holding or arm.read()[5] > 15: return "the fingers do not close: they seem to hold something. Take it out, then start this again"
            E.mv.sync()
        r = E.joint_go(k.rest, "to the folded rest pose")
    except (A.Bad, A.Refused, A.Rejected, V.Lost) as e: r = str(e)
    if r or E.dry: return r
    e = float(np.degrees(np.abs(E.mv.now() - k.rest)).max()); say(f"  folded, {e:.1f} degrees from the rest pose")
    return None if e < NEAR else f"it is still {e:.0f} degrees away from the rest pose"


def finish(E, src):
    """Hands free: folds, and switches the motors off only if the arm really lies folded; anywhere else it would drop. A lock of the safety guard is not cleared here: that takes
    a person who has looked at the arm. -> None once all motors are off, or why they are still on"""
    g = E.arm.g; E.mv.stop.clear(); why = None
    if g.state == "LOCKED": LOCK.write_text(g.reason); why = f"the safety guard has locked the arm ({g.reason}). A person has to look at it, then run rest.py"
    elif E.held: why = "the hand holds something"
    else:
        E.mv.sync(); why = fold(E)
        if why and "cannot go there safely" in why and g.state != "LOCKED":        # a thing stands in the straight way down (24 Dec: it stayed up with its motors on): first up to the home pose, from there the way is short
            try: E.home(); why = fold(E)
            except (A.Bad, A.Refused, A.Rejected, V.Lost) as e: why = f"{why}; going home first did not work either: {e}"
        if g.state == "LOCKED": LOCK.write_text(g.reason)
    g.close()
    if why: return why
    g.torque_off(); on = [j for j, v in src.torque().items() if v]
    if not on: src.driver.restore()
    return f"{', '.join(on)} did not switch off. Pull the power plug" if on else None


def key_test():
    """as in window.py: a click must not pause the program, and the stop key has to be heard before anything moves"""
    if sys.platform != "win32": import this_computer; return this_computer.wait_for_space()
    import ctypes
    import msvcrt
    k = ctypes.windll.kernel32; k.GetStdHandle.restype = ctypes.c_void_p; h = ctypes.c_void_p(k.GetStdHandle(-10)); m = ctypes.c_uint()
    if k.GetConsoleMode(h, ctypes.byref(m)): k.SetConsoleMode(h, (m.value & ~0x40) | 0x80)
    print("  Press SPACE now, to test the stop key.", flush=True)
    while msvcrt.getwch() != " ": print("  heard a key, but not SPACE. Press SPACE.", flush=True)
    print("  SPACE is heard.", flush=True)


def main():
    S = V.settings(); ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--dry", action="store_true"); ap.add_argument("--go", action="store_true"); ap.add_argument("--order", choices=("stop", "clear", "end")); ap.add_argument("--port", default=S.get("port", "auto")); ap.add_argument("--robot-id", default=S.get("robot_id", "my_follower")); a = ap.parse_args()
    if a.order: A.Orders.FILE.write_text(a.order); print("sent:", a.order); return
    if a.go and LOCK.exists(): sys.exit(f"Not started: the safety guard had locked the arm ({LOCK.read_text()}). A person has to look at it first, then run rest.py without --go.")
    if not a.dry and not a.go and not sys.stdin.isatty(): sys.exit("Live motion needs a person at this window: no keyboard is attached.")
    camera = V.load_camera(A.phone.camera_file(V.camera_file())); tz = A.table.height(camera, S); off = camera.get("joint_offset_deg", A.OFFSET_V3)[:5]; lim = V.GuardLimits.load(armfile.DIR / "limits.toml"); keys = A.StopKey(); out = A.HERE / "logs" / time.strftime("%m%d_%H%M%S_rest")
    try: src = V.RealArm(a.port, a.robot_id, None, None); A.table.jaw_from(src.driver.robot.calibration)
    except Exception as e: sys.exit(f"Not started, the arm does not answer on {a.port}: {type(e).__name__}: {str(e).strip()[:200]}\nIf another arm program is still open, close it first.")
    try:
        x = src.sensors(); print(f"the arm answers | readings {x.pos.round(1)} | {x.volt.min():.1f} V | warmest motor {x.temp.max():.0f} C"); out.mkdir(parents=True, exist_ok=True)
        if a.dry: print("way down:", fold(A.Real(src, camera, tz, None, NS(url="", token=""), None, "rest", dry=True, speed=lim.speed_dps, stop=keys, out=out)) or "clear, nothing was sent"); return
        if a.go:
            if not any(src.torque().values()) and np.abs(x.pos[:5] - REST_READING).max() < NEAR: print("The arm already rests, folded, with all motors off. Nothing was moved."); return
            keys.start(); A.Orders(keys).start(); g = V.GuardedArm(src, lim, min(tz, A.table.assumed(camera, S)), off, camera["t"], out / "guard.jsonl"); g.arm_on(); why = finish(A.Real(g, camera, tz, None, NS(url="", token=""), None, "rest", dry=False, speed=lim.speed_dps, stop=keys, out=out), src)
            print("The arm is folded and all motors are off." if not why else f"THE MOTORS ARE STILL ON: {why}"); return
        key_test(); print(f"\nThe arm folds down to its rest pose now, {lim.speed_dps:.0f} degrees per second at most.\n  - It cannot see: the space in front of its base and around it must be EMPTY, the phone and its stand too.\n  - Keep a hand near the power plug. SPACE stops it at once.\nType MOVE to go ahead, anything else to leave:", end=" ", flush=True)
        if input().strip().upper() != "MOVE": print("Nothing was moved. The motors are as they were."); return
        keys.start(); g = V.GuardedArm(src, lim, min(tz, A.table.assumed(camera, S)), off, camera["t"], out / "guard.jsonl")
        LOCK.unlink(missing_ok=True)
        try: g.arm_on()
        except Exception as e: print(f"Not moved: {e}"); return
        E = A.Real(g, camera, tz, None, NS(url="", token=""), None, "rest", dry=False, speed=lim.speed_dps, stop=keys, out=out); why = fold(E); keys.clear()
        print("\n  The arm is in its rest pose." if not why else f"\n  Not folded: {why}.\n  It holds where it is. If the motors go off here, it DROPS unless you carry it.")
        if keys.ask("  Hold the arm with one hand. Switch the motors off now? y/n:"):
            g.g.close(); g.g.torque_off(); on = [j for j, v in src.torque().items() if v]
            if on: print(f"  NOT OFF: {', '.join(on)} still on. Pull the power plug while you hold the arm.")
            else: src.driver.restore(); print("  All motors are off. The arm rests." if not why else "  All motors are off.")
        else: g.g.close(); print("  The motors stay ON and hold.")
    except V.Lost as e: print(f"\n  {e}\n  If the motors were on, they are still ON and holding.")
    finally: src.close()


if __name__ == "__main__": main()
