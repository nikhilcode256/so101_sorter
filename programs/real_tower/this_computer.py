"""What differs between Windows and macOS, in one place. On Windows every function does what the program did before; nothing here touches limits, speeds, checks or the guard.

  port()           the arm's USB port, and nobody else may be using it
  camera()         the number under which OpenCV knows a USB camera
  stay_awake()     the computer does not fall asleep while the arm program runs
  wait_for_space() the test of the stop key
"""
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

WINDOWS = sys.platform == "win32"
LOCK = "/tmp/so101_arm.lock"
_held = []                               # (port, open lock file): kept until the program ends


# -------------------------------------------------------------------- the arm's USB port
def ports():
    """the USB serial ports of this Mac"""
    return [p for g in ("/dev/tty.usbmodem*", "/dev/tty.wchusbserial*", "/dev/tty.usbserial*") for p in sorted(glob.glob(g))]


def users(p):
    """other programs that have this port open -> their process numbers"""
    both = [p, p.replace("/dev/tty.", "/dev/cu.")]
    try: r = subprocess.run(["/usr/sbin/lsof", "-t", *[x for x in both if os.path.exists(x)]], capture_output=True, text=True, timeout=20).stdout.split()
    except (OSError, subprocess.TimeoutExpired): return []
    return [int(x) for x in r if x.isdigit() and int(x) != os.getpid()]


def port(name):
    """'auto' -> the one USB serial port there is. Windows lets only one program open a port. macOS lets several, and then two programs could command the arm at once: so the port is locked here, and refused if
    another program has it open"""
    if WINDOWS:
        if name == "auto": raise RuntimeError("no port is set for Windows (arm_settings.json: port)")
        return name
    if not str(name).startswith("/dev/"):
        L = ports()
        if not L: raise RuntimeError("no arm found on USB. Is its USB cable in this Mac, and its power on?")
        if len(L) > 1: raise RuntimeError(f"several USB serial ports ({', '.join(L)}). Choose the arm's once with:  bash port.sh")
        name = L[0]
    if not os.path.exists(name): raise RuntimeError(f"{name} is not there. Is the arm's USB cable in this Mac? If the name has changed:  bash port.sh")
    if name in [p for p, _ in _held]: return name
    import fcntl
    f = open(LOCK, "a")
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: f.close(); raise RuntimeError("another arm program is running on this Mac. Only one may control the arm") from None
    who = users(name)
    if who: f.close(); raise RuntimeError(f"another program is using the arm's port (process {', '.join(map(str, who))}). Close it first")
    _held.append((name, f)); return name


# -------------------------------------------------------------------- USB cameras
def cameras():
    """names of the cameras in the order OpenCV numbers them on macOS: sorted by their unique ID (cap_avfoundation_mac.mm, OpenCV 4.13)"""
    r = subprocess.run(["/usr/sbin/system_profiler", "SPCameraDataType", "-json"], capture_output=True, text=True, timeout=60); L = json.loads(r.stdout or "{}").get("SPCameraDataType", [])
    return [str(c.get("_name", "")).strip() for c in sorted(L, key=lambda c: str(c.get("spcamera_unique-id", "")))]


def camera(name):
    """name of a camera -> its number, as text"""
    L = cameras(); same = lambda a, b: a.strip().lower() == b.strip().lower(); i = [i for i, x in enumerate(L) if same(x, name)] or [i for i, x in enumerate(L) if name.strip().lower() in x.lower()]
    if len(i) != 1: sys.exit(f"The wrist camera ({name}) was {'not found' if not i else 'found more than once'}. This Mac sees: {', '.join(f'{k} = {x}' for k, x in enumerate(L)) or 'no camera'}. Check its USB plug, or choose it once with:  bash camera.sh")
    return str(i[0])


# -------------------------------------------------------------------- the rest
def stay_awake():
    """until this program ends the computer does not go to sleep by itself (the screen may). A closed lid still puts a MacBook to sleep"""
    if WINDOWS: import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001); return
    try: subprocess.Popen(["/usr/bin/caffeinate", "-i", "-s", "-w", str(os.getpid())], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e: print(f"  this Mac may fall asleep during the run ({e}): keep it awake", flush=True)


def wait_for_space():
    """macOS: the stop key has to be heard before anything moves"""
    import termios
    import tty
    fd = sys.stdin.fileno(); old = termios.tcgetattr(fd); print("  Press SPACE now, to test the stop key.", flush=True)
    try:
        tty.setcbreak(fd)
        while sys.stdin.read(1) != " ": print("  heard a key, but not SPACE. Press SPACE.", flush=True)
    finally: termios.tcsetattr(fd, termios.TCSADRAIN, old)
    print("  SPACE is heard.", flush=True)


def alive(pid):
    """is this one of the arm programs, and still running?"""
    if WINDOWS: return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}", "/NH"], capture_output=True, text=True).stdout
    return "real_check.py" in subprocess.run(["/bin/ps", "-p", str(int(pid)), "-o", "command="], capture_output=True, text=True).stdout
