"""Live presentation of a run, with the agent's thinking on screen.

  Status    a shared board: current stage, current activity, streamed LLM text, and a narrative log (also printed)
  Recorder  called every control tick by the world thread (Station.start_world: physics in wall-clock real time,
            never paused); snapshots the state at `fps` and hands it to its own render thread (oblique scene view
            with the overhead camera picture-in-picture and the status overlay, written to video.mp4 at real speed).
            Also syncs the live viewer.

None of this feeds the agent's decisions.
"""
from __future__ import annotations

import contextlib
import queue
import textwrap
import threading
import time

import mujoco
import numpy as np


class Status:
    def __init__(self, echo=True):
        self.lock = threading.Lock()
        self.stage = ""
        self.activity = ""
        self.who = ""
        self.text = ""
        self.log = []
        self.echo = echo
        self.t = lambda: 0.0

    def set_stage(self, s):
        with self.lock:
            self.stage = s
        self._note(f"== {s}")

    def say(self, s):
        with self.lock:
            self.activity = s
        self._note(s)

    def stream_start(self, who):
        with self.lock:
            self.who, self.text = who, ""

    def stream(self, delta):
        with self.lock:
            self.text += delta

    def stream_end(self):
        with self.lock:
            txt = self.text
        self._note(f"[{self.who} wrote {len(txt)} chars]")

    def _note(self, s):
        self.log.append((round(self.t(), 2), s))
        if self.echo:
            print(f"[{self.t():7.1f}s] {s}", flush=True)

    def snapshot(self):
        with self.lock:
            return dict(stage=self.stage, activity=self.activity, who=self.who, text=self.text)


def _font(size):
    from PIL import ImageFont
    for f in ("/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def thinking_lines(snap, width, n):
    """Last n wrapped lines of the streamed text: the reasoning summary and any prose; the JSON answer itself is
    replaced by a one-line marker to keep it readable."""
    txt = snap["text"].replace("**", "")
    cut = [i for i in (txt.find("```"), txt.find("\n{"), 0 if txt.lstrip().startswith("{") else -1) if i >= 0]
    if cut:
        head = txt[:min(cut)].rstrip()
        txt = (head + "\n\n" if head else "") + "[writing the answer ...]"
    lines = []
    for para in txt.splitlines():
        lines += textwrap.wrap(para, width) or [""]
    while lines and not lines[-1].strip():
        lines.pop()
    return lines[-n:]


class Recorder:
    def __init__(self, st, out, fps=25, viewer=None, realtime=True, hw=(540, 960)):
        self.st, self.fps, self.viewer, self.realtime = st, fps, viewer, realtime
        self.out, self.hw = out, hw
        self.q = queue.Queue(maxsize=2000)
        self.next_frame = 0.0
        self.anchor = None
        self.last = 0.0
        self.n = 0
        self.dropped = 0
        self.qpos_adr = slice(0, st.m.nq)
        self.th = threading.Thread(target=self._render_loop, daemon=True)
        self.th.start()
        self.last_texts = None

    # ---------------------------------------------------------------- producer side (stepping thread)
    def __call__(self, st):
        if st.t >= self.next_frame:
            self.next_frame += 1.0 / self.fps
            if self.next_frame < st.t:
                self.next_frame = st.t + 1.0 / self.fps
            try:
                self.q.put_nowait((st.t, st.d.qpos.copy(), st.status.snapshot()))
            except queue.Full:
                self.dropped += 1
        if self.viewer is not None and self.viewer.is_running():
            snap = st.status.snapshot()
            texts = (snap["stage"], snap["activity"], snap["text"][-200:])
            if texts != self.last_texts:
                self.last_texts = texts
                think = "\n".join(thinking_lines(snap, 70, 6))
                self.viewer.set_texts([
                    (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                     f"t {st.t:6.1f} s", f"{snap['stage']}\n{snap['activity'][:90]}"),
                    (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                     snap["who"] or " ", think or " ")])
            self.viewer.sync()

    # ---------------------------------------------------------------- render thread
    def _render_loop(self):
        import imageio
        from PIL import Image, ImageDraw
        m = self.st.m
        dd = mujoco.MjData(m)
        H, W = self.hw
        r_scene = mujoco.Renderer(m, H, W)
        r_top = mujoco.Renderer(m, 216, 384)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = (0.28, 0.0, 0.12)
        cam.distance, cam.azimuth, cam.elevation = 1.25, 160.0, -32.0
        writer = imageio.get_writer(self.out / "video.mp4", fps=self.fps, quality=7, macro_block_size=8)
        f_big, f_small = _font(20), _font(15)
        while True:
            item = self.q.get()
            if item is None:
                break
            t, qpos, snap = item
            dd.qpos[:] = qpos
            mujoco.mj_kinematics(m, dd)
            mujoco.mj_camlight(m, dd)
            r_scene.update_scene(dd, camera=cam)
            img = Image.fromarray(r_scene.render())
            r_top.update_scene(dd, camera="top_cam")
            img.paste(Image.fromarray(r_top.render()), (W - 384 - 10, 10))
            dr = ImageDraw.Draw(img, "RGBA")
            dr.rectangle([0, 0, W - 384 - 20, 64], fill=(0, 0, 0, 150))
            dr.text((10, 6), f"t {t:6.1f} s   {snap['stage']}"[:80], font=f_big, fill=(255, 255, 255))
            dr.text((10, 36), snap["activity"][:95], font=f_small, fill=(255, 220, 120))
            lines = thinking_lines(snap, 100, 7)
            if lines and snap["who"]:
                h = 26 + 19 * len(lines)
                dr.rectangle([0, H - h, W, H], fill=(0, 0, 0, 160))
                dr.text((10, H - h + 4), f"{snap['who']} thinking:", font=f_small, fill=(140, 200, 255))
                for i, ln in enumerate(lines):
                    dr.text((10, H - h + 24 + 19 * i), ln, font=f_small, fill=(235, 235, 235))
            writer.append_data(np.asarray(img))
            self.n += 1
        writer.close()
        r_scene.close()
        r_top.close()

    def save(self, *a, **k):
        self.q.put(None)
        self.th.join()
