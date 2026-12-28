"""Keeps the camera on the hand running while one scene follows the other.

  handcam.py [name]        started by sort.sh and ended with it. robot.py takes the pictures from here

The camera hangs when its stream is started or stopped (27 Dec: 5 of 27 starts, never in the middle of a run): data still comes, but no picture in it. Starting it again did not help
in 7 of 7 cases, pulling its plug did in 4 of 4. So it is started once, and when it hangs this program waits until the plug was pulled and starts it anew.
The pictures lie in a file in memory that both programs see. A picture keeps the time at which it was read here: time.perf_counter is one clock for the whole Mac."""
import fcntl
import mmap
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import armfile  # noqa: E402
NAME = armfile.ARM["hand_camera"]
FILE = Path(tempfile.gettempdir()) / f"handcam_{os.getuid()}"
H, W, SLOTS, HEAD = 480, 640, 4, 512
SIZE = HEAD + SLOTS * (64 + H * W * 3)
STARTS, RUNS, HANGS, GONE, FAILS = range(5)
QUIET = 2.                    # s without a new picture: something is wrong with the camera
SAYS = {HANGS: "The camera on the hand hangs: it is connected but sends no pictures. Starting it again does not help.\n  -> Pull its USB plug, wait 3 seconds, plug it in again.",
        GONE: "The camera on the hand is not connected.\n  -> Plug in its USB plug.", FAILS: "The camera on the hand cannot be opened"}


class Board:
    """the shared file: who keeps the camera, how it is, and the last four pictures. The number of a picture is written after the picture, so nobody takes a half written one"""
    def __init__(self, new=False):
        if new and (not FILE.exists() or FILE.stat().st_size != SIZE): FILE.write_bytes(bytes(SIZE))
        f = open(FILE, "r+b"); self.m = mmap.mmap(f.fileno(), SIZE); f.close(); self.n = np.frombuffer(self.m, np.uint64, 3, 0)          # number of the newest picture, state, process

    def text(self, at, s=None):
        if s is None: return bytes(self.m[at:at + 200]).split(b"\0")[0].decode(errors="ignore")
        self.m[at:at + 200] = s.encode()[:199].ljust(200, b"\0")

    def put(self, im, t):
        n = int(self.n[0]) + 1; a = HEAD + n % SLOTS * (64 + H * W * 3); self.m[a:a + 8] = struct.pack("d", t); self.m[a + 64:a + 64 + H * W * 3] = np.ascontiguousarray(im, np.uint8).tobytes(); self.n[0] = n

    def get(self, n):
        a = HEAD + n % SLOTS * (64 + H * W * 3); t = struct.unpack("d", self.m[a:a + 8])[0]; im = np.frombuffer(self.m[a + 64:a + 64 + H * W * 3], np.uint8).reshape(H, W, 3)
        return (im, t) if int(self.n[0]) - n < SLOTS - 1 else None


# ------------------------------------------------------------------------------------------------ the keeper
def plug(name):
    """changes with every plugging in; None = not connected"""
    r = subprocess.run(["/usr/sbin/ioreg", "-p", "IOUSB", "-l", "-w0", "-r", "-n", name], capture_output=True, text=True, timeout=20).stdout; m = re.search(r'"sessionID" = (\d+)', r); return m and m.group(1)


def opened(name):
    """exactly as robot.py opened it before, so the pictures are the same"""
    sys.path[:0] = [str(ROOT / "programs/haiku_molmo_real"), str(ROOT / "programs")]
    import arm as R
    from lerobot.cameras.opencv import OpenCVCamera
    c = OpenCVCamera(sys.modules[R.V.RealArm.__module__].cam_config(R.usb_number(name), "wrist")); c.connect(); return c


def keep(name, plug=plug, opened=opened):
    lock = open(str(FILE) + ".lock", "w")
    for i in range(20):          # robot.py tries the lock for a moment when it asks whether anybody is here
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); break
        except OSError: time.sleep(.1)
    else: print("another program keeps the camera already"); return
    boss = os.environ.setdefault("HANDCAM_BOSS", str(os.getppid())); b = Board(True)

    def state(s, why=""): b.text(256, why); b.n[1] = s; print(time.strftime("%H:%M:%S"), ("starts", "runs", "hangs", "not connected", "cannot be opened")[s], why, flush=True)

    def orphan():
        if str(os.getppid()) != boss: print("the program that started this one has ended", flush=True); os._exit(0)

    def anew(): os.execv(sys.executable, [sys.executable, "-W", "ignore", *sys.argv])          # a fresh process: the camera library does not notice a camera that was plugged in later

    def wait(s, why="", old=None):
        """until the camera is plugged in anew"""
        state(s, why)
        while (p := plug(name)) is None or p == old: orphan(); time.sleep(.4)
        state(STARTS, "plugged in"); time.sleep(1.5); anew()
    b.text(32, name); state(STARTS); b.n[2] = os.getpid(); p = plug(name)
    if p is None: wait(GONE)
    try: c = opened(name)
    except TimeoutError: wait(HANGS, old=p)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        q = plug(name)
        if q is None: wait(GONE)
        state(FAILS, f"{type(e).__name__}: {str(e)[:150]}"); t = time.time()
        while time.time() - t < 5: orphan(); time.sleep(.2)
        anew()
    last, new = None, time.time(); state(RUNS)
    while True:
        with c.frame_lock: im, t = c.latest_frame, c.latest_timestamp
        if t is not None and t != last: b.put(im, t); last, new = t, time.time()
        elif time.time() - new > QUIET:
            q = plug(name)
            if q is None: wait(GONE)
            if q != p: state(STARTS, "plugged in"); time.sleep(1.5); anew()
            wait(HANGS, old=p)
        orphan(); time.sleep(.002)


# ------------------------------------------------------------------------------------------------ what robot.py takes
class Held:
    """stands in for the camera of lerobot: the newest picture and its time"""
    def __init__(self, board): self.b, self.frame_lock, self.latest_frame, self.latest_timestamp, self.over = board, threading.Lock(), None, None, False; self.seen = int(board.n[0]); self.thread = threading.Thread(target=self.run, daemon=True); self.thread.start()

    def run(self):
        while not self.over:
            n = int(self.b.n[0])
            if n != self.seen and (g := self.b.get(n)) is not None:
                self.seen = n
                with self.frame_lock: self.latest_frame, self.latest_timestamp = g
            time.sleep(.002)

    @property
    def is_connected(self): return not self.over

    def read_latest(self, max_age_ms=500):
        with self.frame_lock: im, t = self.latest_frame, self.latest_timestamp
        if im is None or 1e3 * (time.perf_counter() - t) > max_age_ms: raise TimeoutError("the camera on the hand has no fresh picture")
        return im

    def disconnect(self): self.over = True

    def wait(self, say=print):
        """until pictures come. Says what a person has to do"""
        told = None
        while not (self.latest_timestamp is not None and time.perf_counter() - self.latest_timestamp < .5 and int(self.b.n[1]) == RUNS):
            s = int(self.b.n[1])
            if not alive(self.b): raise TimeoutError("The program that keeps the camera on the hand has ended. Leave with q and start sort.sh again.")
            if s != told and s in SAYS: say("\n" + SAYS[s] + (f": {w}" if s == FAILS and (w := self.b.text(256)) else "") + "\n  It goes on by itself then. Ctrl-C ends it.", flush=True); told = s
            time.sleep(.05)
        if told is not None: say("The camera on the hand sends pictures again.\n", flush=True)
        return self


def alive(b):
    try: os.kill(int(b.n[2]), 0)
    except (OSError, OverflowError): return False
    if not int(b.n[2]): return False
    with open(str(FILE) + ".lock", "a") as f:          # the keeper holds the lock as long as it lives, but for the moment in which it starts itself anew
        for _ in range(60):
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(f, fcntl.LOCK_UN); time.sleep(.05)
            except OSError: return True
    return False


def held(name, most=15.):
    """the camera from the keeper, or None if nobody keeps it: then robot.py opens it itself"""
    t = time.time()
    while True:
        try: b = Board()
        except (OSError, ValueError): b = None
        if b is not None and alive(b) and b.text(32) == name: return Held(b)
        if "HANDCAM" not in os.environ or time.time() - t > most: return None
        time.sleep(.2)


if __name__ == "__main__": keep(sys.argv[1] if len(sys.argv) > 1 else NAME)
