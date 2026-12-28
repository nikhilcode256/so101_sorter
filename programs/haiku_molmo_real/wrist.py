"""The wrist camera as a second camera for real_view. No motors, nothing about objects or tasks.

It sits on the hand, so its place follows from the joint angles and the kit's wrist calibration (wrist_camera.json). What counts for gripping is where
things are compared with the FINGERS, and the fixed finger is in every picture. So it is the ruler, twice (wrist_finger.json):
  once and for all: the camera is moved on the hand (5 mm) until the arm model's finger lies on the real one;
  in every picture: the camera's mount gives a little, up to 2 degrees when the hand is turned over; how far the finger has moved in the picture is taken off.
(Until 23 Dec 18:30 a constant shift in the arm's frame stood here, measured against an older phone calibration. It put the fingers up to 1 cm beside the real ones.)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
KIT = HERE.parent.parent
sys.path.insert(0, str(KIT)) if str(KIT) not in sys.path else None
import armfile  # noqa: E402
from robust.sim import Kin  # noqa: E402
from robust.wrist_cam import to_px  # noqa: E402
from robust.wrist_scene import FINGERS  # noqa: E402

CLEAR = 1.3              # the finger must stand out this much from what is behind it (red on red does not), else the picture says nothing about it


class Wrist:
    def __init__(self, file=armfile.DIR / "hand_camera.json", hw=(480, 640)):
        c = json.loads(Path(file).read_text()); self.lens = np.array(c["lens"], float); self.R, self.t = np.array(c["R"], float), np.array(c["t"], float); self.dq = np.radians(c.get("joint_fix_deg") or [0, 0, 0]); F = json.loads((HERE / "wrist_finger.json").read_text()); self.t = self.t + np.array(c.get("on_hand_mm", F["on_hand_mm"])) / 1e3; self.line, self.across = np.array(F["line"]), np.array(F["across"]); self.last = None; self.kin = Kin(); self.f = float(self.lens[0]); self.hw = hw
        h, w = hw; v, u = np.mgrid[0:h, 0:w]; ray = np.c_[(u.ravel() + .5 - w / 2) / self.f, (v.ravel() + .5 - h / 2) / self.f, np.ones(h * w)]; m = (to_px(ray, self.lens) - .5).astype(np.float32).reshape(h, w, 2); self.map = m[..., 0], m[..., 1]
        x0, y0, x1, y1 = FINGERS; hand = np.zeros(hw, np.uint8); hand[max(0, y0):y1, max(0, x0):x1] = 1; self.hand = cv2.remap(hand, *self.map, cv2.INTER_NEAREST, borderValue=1) > 0       # a box round both fingers, and what lies outside the real picture
        self.blank = cv2.remap(np.zeros(hw, np.uint8), *self.map, cv2.INTER_NEAREST, borderValue=1) > 0       # only what lies outside the real picture

    def straight(self, rgb):
        """the picture without lens bending, optical centre in the middle: what a View expects"""
        return cv2.remap(rgb, *self.map, cv2.INTER_LINEAR)

    def finger(self, rgb):
        """pixels (right, down) the fixed finger is away from its usual place in a straightened picture, or None if it does not stand out"""
        g = cv2.GaussianBlur(rgb[300:470, 40:360].astype(np.float32), (0, 0), 2.); x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8; a, b, c = ((v).sum(2) for v in (x * x, x * y, y * y)); d = np.sqrt(((a - c) / 2) ** 2 + b * b); m = np.sqrt(np.maximum((a + c) / 2 + d, 0)); th = .5 * np.arctan2(2 * b, a - c); m = np.minimum(m / max(np.median(m), 1e-6), 8); X, Y = m * np.cos(th), m * np.sin(th)
        s = np.array([(u, v) for v in range(-26, 27) for u in range(-8, 9)]); q = (self.line[None] + s[:, None] - [40, 300]).astype(int); q[..., 0] = np.clip(q[..., 0], 0, 319); q[..., 1] = np.clip(q[..., 1], 0, 169); f = np.abs(X[q[..., 1], q[..., 0]] * self.across[:, 0] + Y[q[..., 1], q[..., 0]] * self.across[:, 1]).mean(1); i = int(f.argmax()); near = s[f > .93 * f[i]]
        return s[i].astype(float) if f[i] > CLEAR and np.ptp(near[:, 0]) <= 8 and np.ptp(near[:, 1]) <= 10 and abs(s[i, 0]) < 7 and abs(s[i, 1]) < 25 else None

    def cam(self, q_deg, moved=(0., 0.)):
        """camera place for the model joint angles (deg), as real_view wants it: R camera to base with MuJoCo axes, t, f. moved: see finger()"""
        r = np.radians(np.asarray(q_deg, float)[:5]).copy(); r[[1, 2, 3]] += self.dq; x, H = self.kin.fk(r); tip = cv2.Rodrigues(np.array([-moved[1], -moved[0], 0.]) / self.f)[0]; return dict(R=H @ self.R @ np.diag([1., -1, -1]) @ tip.T, t=x + H @ self.t, f=self.f)

    def look(self, q_deg, raw):
        """a raw picture and the joint angles it was taken at -> (straightened picture, camera place, the finger's shift or None)"""
        rgb = self.straight(raw).copy(); up = self.kin.fk(np.radians(np.asarray(q_deg, float)[:5]))[1].T[:, 2]; d = self.finger(rgb)
        if d is not None: self.last = up, d
        return rgb, self.cam(q_deg, d if d is not None else self.last[1] if self.last is not None and up @ self.last[0] > .9 else (0., 0.)), d          # not seen: as at the last picture, if the hand was held about the same way
