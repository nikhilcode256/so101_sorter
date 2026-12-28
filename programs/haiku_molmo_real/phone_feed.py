"""The phone's pictures, straight from DroidCam over the USB cable. There is no relay in between.

DroidCam stamps every picture with the phone's own clock. The relay stamped them on arrival, so after a hold-up it passed on pictures that were seconds old as new
ones (25 Dec: the folded arm was compared with a picture from before it folded). Here the age of each picture is measured, and only one taken after it was asked for
counts. A hold-up is waited for. The arm stands still meanwhile, since pictures are only asked for between movements.

DroidCam serves one viewer at a time. So the program that has the stream also keeps the newest picture in LATEST, for others to look at.
"""
import os
import shutil
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

PORT = 4747
TAKE = 1024, 768     # the only size that leaves this phone (Moto G32) undamaged; 640x480, 1280x720 and 1920x1080 come out scrambled
GIVE = 640, 480      # what everything else works with, and what the phone was calibrated at
LATEST = Path(__file__).resolve().parent / "logs" / "phone_latest.jpg"


def forward():
    """DroidCam's port on the phone -> the same port here, through the USB cable"""
    adb = shutil.which("adb") or "/opt/homebrew/bin/adb"
    try: subprocess.run([adb, "forward", f"tcp:{PORT}", f"tcp:{PORT}"], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired): pass          # the connection then fails, and says so


def picture(jpg):
    """a JPEG of the phone -> rgb, 640x480"""
    im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    return None if im is None else cv2.cvtColor(cv2.resize(im, GIVE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


class Feed(threading.Thread):
    def __init__(self, host="127.0.0.1", most=120., keep=False):
        super().__init__(daemon=True); self.host, self.most, self.keep = host, most, keep; self.lock = threading.Lock(); self.over = False
        self.jpg, self.taken, self.late, self.n, self.why = None, 0., 0., 0, "no connection yet"          # the picture, when the phone took it, how late it came, how many there were
        self.start()

    def run(self):
        while not self.over:
            try: self.stream()
            except (OSError, ValueError) as e: self.why = str(e) or type(e).__name__
            if not self.over: time.sleep(.5)

    def stream(self):
        """one connection, until it breaks. Only bytes are moved here, nothing is decoded, so the stream never waits for this program"""
        forward(); first, wrote = None, 0.
        with socket.create_connection((self.host, PORT), 5) as s:
            s.settimeout(5); s.sendall(f"GET /v5/video/jpg/{TAKE[0]}x{TAKE[1]}/port/{PORT}/os/macos/obs/30.0.0/client/200/hdr/0/nonce/5912/ HTTP/1.1\r\n\r\n".encode())

            def get(n):
                b = bytearray()
                while len(b) < n:
                    x = s.recv(min(1 << 18, n - len(b)))
                    if not x: raise ValueError("the phone closed the stream. Is DroidCam open on its screen, with no other viewer?")
                    b += x
                return bytes(b)
            while not self.over:
                stamp, size = struct.unpack(">QI", get(12))
                if not 0 < size < 8_000_000: raise ValueError("the phone sent something that is no picture. Is another viewer connected?")
                jpg = get(size); now = time.time(); stamp /= 1e9          # nanoseconds
                if first is None: first = now - stamp
                first = min(first, now - stamp)                           # the quickest picture so far shows how the two clocks go together
                with self.lock: self.jpg, self.taken, self.late, self.n = jpg, stamp + first, now - stamp - first, self.n + 1
                if self.keep and now - wrote > 1. and self.late < 1.:
                    wrote = now; t = LATEST.with_suffix(".part")
                    try: LATEST.parent.mkdir(exist_ok=True); t.write_bytes(jpg); os.replace(t, LATEST)
                    except OSError: pass

    def frame(self, say=print):
        """a picture taken after this call -> rgb. Raises TimeoutError if none comes in `most` seconds."""
        t0, n0, told = time.time(), self.n, False
        while True:
            with self.lock: jpg, t, n = self.jpg, self.taken, self.n - n0
            if jpg and n >= 3 and t > t0 + .3:
                im = picture(jpg)
                if im is not None:
                    if told: say(f"  the phone's pictures are back after {time.time() - t0:.0f} s", flush=True)
                    return im
            if time.time() - t0 > self.most: raise TimeoutError(f"the phone has sent no fresh picture for {self.most:.0f} s ({self.why if not n else f'they come {self.late:.1f} s late'})")
            if not told and time.time() - t0 > 5: told = True; say("  waiting for a fresh picture from the phone ...", flush=True)
            time.sleep(.02)

    def close(self): self.over = True
