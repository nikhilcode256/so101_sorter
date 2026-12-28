"""What the .sh scripts call. Only  calibrate.sh, sort.sh  and  fold.sh  move the arm, and none of them without a person at the keyboard (but fold.sh go).

  new NAME | use NAME | port [NAME] | camera [NAME] | check | ready | accept | limits | fold [go|person] | sam"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = ROOT / "arms"
sys.path[:0] = [str(ROOT), str(ROOT / "programs/haiku_molmo_real"), str(ROOT / "programs/real_tower")]
import this_computer as TC  # noqa: E402

GRIP = 131.3                   # deg the gripper turns from closed to wide open on the original arm


def ask(q): return input(q + " y/n: ").strip().lower().startswith("y")


def bus(port):
    """the six motors, only for reading: nothing is written and the torque stays as it is"""
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    import armfile
    b = FeetechMotorsBus(port=TC.port(port), motors={j: Motor(i + 1, "sts3215", MotorNormMode.RANGE_0_100 if j == "gripper" else MotorNormMode.DEGREES) for i, j in enumerate(armfile.JOINTS)}); b.connect(); return b


def carried(b):
    """the calibration the motors carry -> as LeRobot writes it into its file"""
    return {j: dict(id=int(c.id), drive_mode=int(c.drive_mode), homing_offset=int(c.homing_offset), range_min=int(c.range_min), range_max=int(c.range_max)) for j, c in b.read_calibration().items()}


def whole(m):
    """was every joint swept from end to end? -> what is wrong"""
    import armfile
    return [f"{j}: turns {2 * h:.0f} deg in all, should be about {2 * w:.0f}" for j, h, w in zip(armfile.JOINTS[:4], armfile.halves(m), armfile.HALF0) if not .85 * w < h < 1.12 * w] + ([f"wrist_roll: turns {2 * armfile.halves(m)[4]:.0f} deg in all, should be 360"] if armfile.halves(m)[4] < 175 else [])


def angles(b, m, r):
    """readings (deg) of the raw positions r under the calibration m"""
    return np.array([(r[j] - (m[j]["range_min"] + m[j]["range_max"]) / 2) * 360 / 4095 for j in list(m)[:5]])


def begin(rest, off0, fold0):
    """angle offsets to begin with. rest: readings of the folded arm. Joints 2 to 4 count from the middle between their ends when they were swept from end to end, and that is the same on every arm: so the
    original's offsets hold to a few degrees, better than folding by hand, unless the folded arm says something else altogether. The wrist can be turned round and round: there only the folded arm tells"""
    by_hand = fold0 + off0 - rest; by_hand = (by_hand + 180) % 360 - 180; o = off0.copy(); o[4] = by_hand[4]; far = np.abs(by_hand - off0); far[4] = 0.
    if o[4] > 0: o[4] -= 360.                                                # the hand works at -257 .. -11 deg
    for i in range(4):
        if far[i] > 12: o[i] = by_hand[i]
    return o, by_hand


def new(*a):
    """a folder for another arm: finds its port, reads what its motors carry, and how it stands when it is folded. Moves nothing, writes nothing into the motors"""
    if len(a) != 1 or not a[0].replace("_", "").replace("-", "").isalnum() or a[0] == "original": sys.exit("bash new_arm.sh NAME     a name of letters and digits, for example  bash new_arm.sh lab2")
    import armfile
    D = ARMS / a[0]
    if (D / "motors.json").exists() and not ask(f"arms/{a[0]} is there already. Begin it anew (the old one is kept beside it)?"): return False
    if D.exists(): D.rename(ARMS / f"{a[0]}_before_{time.strftime('%m%d_%H%M%S')}")
    print("\n1. The arm. Its power is on, its USB cable is in this Mac, no other arm is connected, and it is limp (motors off).")
    input("   Press Enter when that is so: "); b = bus("auto")
    try:
        volt = np.mean([v / 10 for v in b.sync_read("Present_Voltage", normalize=False).values()]); m = carried(b); bad = whole(m); print(f"   it answers, {volt:.1f} V. The motors carry " + ("a whole calibration, it is kept as it is" if not bad else "no whole calibration:\n   - " + "\n   - ".join(bad)))
        if bad: print(f"\nCalibrate the motors first (this writes into them):  bash calibrate_motors.sh\nThen again:  bash new_arm.sh {a[0]}"); return False
        g = (m["gripper"]["range_max"] - m["gripper"]["range_min"]) * 360 / 4095
        if abs(g - GRIP) > 12: print(f"   ATTENTION: the gripper turns {g:.0f} deg from closed to open, on the original arm {GRIP:.0f}. Sizes between the fingers will be off. Better calibrate the motors again, the gripper from quite closed to wide open")
        if any(b.sync_read("Torque_Enable", normalize=False).values()): print("   The motors are on. Fold the arm with the program that holds it, switch them off, then start this again."); return False
        print("\n2. Fold the arm by hand as in docs/folded.png: upper arm back, forearm on it, the hand pointing down in front, the two fingers side by side, the camera on top. Exact to a few degrees is enough.")
        subprocess.run(["open", str(ROOT / "docs/folded.png")]); input("   Press Enter when it rests like that: "); rest = angles(b, m, b.sync_read("Present_Position", normalize=False))
    finally: b.disconnect(disable_torque=False)
    off, by_hand = begin(rest, armfile.OFF0, armfile.REST0); print("   offsets to begin with (deg):", {j: round(float(o), 1) for j, o in zip(armfile.JOINTS, off)}, "\n   as the folded arm says:     ", {j: round(float(o), 1) for j, o in zip(armfile.JOINTS, by_hand)})
    lo, hi = armfile.shorter(off, armfile.halves(m))
    if max(lo[4], hi[4]) > 25: print(f"   ATTENTION: the wrist can only use {246 - lo[4] - hi[4]:.0f} of 246 deg, because its readings jump in the middle of where it works. Calibrate the motors again, with the hand as in docs/middle.png:  bash calibrate_motors.sh"); return False
    if (by_hand[:4] - off[:4] == 0).any(): print("   ATTENTION: some joints count from somewhere else than expected. If the arm was not folded exactly as in the picture, start again.")
    print("\n3. The camera on the hand. This Mac sees:"); L = TC.cameras(); [print(f"   {i} = {n}") for i, n in enumerate(L)]; k = input("   Its number: ").strip()
    if not k.isdigit() or int(k) >= len(L): print("no such camera. Nothing was kept."); return False
    s = input("\n4. How many mm does the arm's foot stand above the table on which the cubes are (a board or clamp plate under it)? Enter = 0: ").strip(); s = float(s or 0)
    D.mkdir(parents=True); (D / "motors.json").write_text(json.dumps(m, indent=4)); [shutil.copyfile(ARMS / "original" / f, D / f) for f in ("hand_camera.json", "phone.json")]
    twelve = volt > 9; (D / "limits.toml").write_text(f'# Limits of the safety guard for this arm (programs/real_tower/guard/so101_guard.py knows all of them and what nobody can exceed)\n# measured {volt:.1f} V\nmotor_voltage = "{"12" if twelve else "7.4"}"\n\n# fastest joint, degrees per second\nspeed_dps = 15.0\naccel_dps2 = 60.0\n')
    (D / "arm.json").write_text(json.dumps(dict(about=f"made {time.strftime('%Y-%m-%d %H:%M')}", port="auto", hand_camera=L[int(k)], angle_offset_deg=off.round(3).tolist(), table_mm=-s, checked=False, camera_found=False), indent=1)); (ARMS / "current").write_text(a[0] + "\n")
    print(f"\nDone: arms/{a[0]} is made and in use. Next, nothing moves:  bash check.sh"); return True


def use(*a):
    L = sorted(p.parent.name for p in ARMS.glob("*/arm.json"))
    if len(a) == 1 and a[0] in L: (ARMS / "current").write_text(a[0] + "\n")
    elif a: print(f"there is no arm {a[0]!r}")
    print("arms:", ", ".join(L), "| in use:", (ARMS / "current").read_text().strip() if (ARMS / "current").exists() else "none chosen"); return not a or a[0] in L


def port(*a):
    import armfile
    if a: armfile.keep(port=a[0])
    print("USB ports:", ", ".join(TC.ports()) or "none", "| used:", armfile.ARM["port"]); return True


def camera(*a):
    import armfile
    if a: armfile.keep(hand_camera=" ".join(a))
    [print(f"  {i} = {n}") for i, n in enumerate(TC.cameras())]; print("used on the hand:", armfile.ARM["hand_camera"]); return True


def check():
    """nothing moves: motors, limits, both cameras, compiled part, then the program itself in its looks-only mode"""
    import armfile
    import server as V
    ok = True; print(f"arm in use: {armfile.NAME} | offsets {armfile.OFFSET.round(1).tolist()} | angles checked: {armfile.ARM.get('checked')} | table {1e3 * armfile.TABLE:+.1f} mm")
    try:
        src = V.RealArm(armfile.ARM["port"], "motors", None, None)
        try: x = src.sensors(); on = [j for j, v in src.torque().items() if v]
        finally: src.close()
        lim = V.GuardLimits.load(armfile.DIR / "limits.toml"); lo, hi = lim.volts; good = lo < x.volt.min() and x.volt.max() < hi; ok &= good; far = float(np.abs(x.pos[:5] - armfile.REST_READING).max())
        print(f"motors: OK | readings {x.pos.round(1).tolist()} | {x.volt.min():.1f} V {'fits' if good else 'DOES NOT FIT'} motor_voltage {lim.motor_voltage} | warmest {x.temp.max():.0f} C | on: {on or 'none'} | {'folded' if far < 6 else f'{far:.0f} deg from the folded pose'}")
    except (Exception, SystemExit) as e: ok = False; print("motors: NOT OK:", e)  # noqa: BLE001
    L = TC.cameras(); there = armfile.ARM["hand_camera"] in L; ok &= there; print(f"camera on the hand: {'OK, ' + armfile.ARM['hand_camera'] if there else 'NOT FOUND: ' + armfile.ARM['hand_camera'] + '. This Mac sees ' + ', '.join(L) + '. Choose with  bash camera.sh NAME'}")
    from live.ahead import library
    fast = library() is not None; ok &= fast; print("compiled look ahead:", "OK" if fast else "NOT BUILT: xcode-select --install"); print("SAM (second opinion):", "there" if sam_there() else "not installed (bash setup.sh sam). Sorting works without it, stacked cubes are then seen less well")
    if not ok: return False
    print("\nNow the program looks once through both cameras. Nothing moves.\n", flush=True); os.chdir(ROOT); os.execv(sys.executable, [sys.executable, "-u", "-W", "ignore", str(ROOT / "live/robot.py")])          # in place of this one: that gives the lock on the arm's port back


def ready():
    """may this arm sort?"""
    import armfile
    if not (ARMS / "current").exists(): print("No arm is chosen.  A new one:  bash new_arm.sh NAME      The one this was made with:  bash use_arm.sh original"); return False
    if not armfile.ARM.get("checked"): print(f"The angles of the arm {armfile.NAME!r} have not been checked yet. First:  bash calibrate.sh"); return False
    if not armfile.ARM.get("camera_found", armfile.NAME == "original"): print(f"NOTE: the camera on the hand of {armfile.NAME!r} was not measured with the board. Fine for the same camera in the same holder as on the original arm, else:  bash calibrate.sh board\n"); time.sleep(3)
    return True


def chosen():
    if not (ARMS / "current").exists(): print("No arm is chosen.  A new one:  bash new_arm.sh NAME      The one this was made with:  bash use_arm.sh original"); return False
    return True


def fold(*a):
    if not chosen(): return False
    return subprocess.call([sys.executable, "-u", "-W", "ignore", "rest.py"] + (["--go"] if "go" in a else [] if "person" in a else ["--dry"]), cwd=ROOT / "programs/haiku_molmo_real") == 0


def sam_there():
    p = ROOT / ".venv_sam/bin/python"
    return p.exists() and subprocess.run([str(p), "-c", "from huggingface_hub import try_to_load_from_cache as t\nimport sys\nsys.exit(0 if isinstance(t('facebook/sam3', 'model.safetensors'), str) and isinstance(t('facebook/sam3', 'config.json'), str) else 1)"], capture_output=True).returncode == 0


def sam():
    return sam_there()


if __name__ == "__main__":
    F = dict(new=new, use=use, port=port, camera=camera, check=check, ready=ready, chosen=chosen, fold=fold, sam=sam); a = sys.argv[1:]
    if not a or a[0] not in F: sys.exit(__doc__)
    try: r = F[a[0]](*a[1:])
    except (RuntimeError, ConnectionError, EOFError) as e: sys.exit(f"{type(e).__name__}: {e}")
    except KeyboardInterrupt: sys.exit("\nstopped, nothing was moved")
    sys.exit(0 if r else 1)
