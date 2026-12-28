"""The slow look: SAM 3 in a process of its own, beside the loop of a fifth of a second. The loop hands it a picture and goes on; the answer comes seconds later and is about the moment of that picture.

  slow = Slow(python)                         python: one that has SAM (transformers); starts the process
  slow.ask(cam, t, rgb, why="", room=None)    room: what live/solid.py has to know to measure the cubes in 3-D from the outlines (live/second.py); the answer then has solid=[per cube a dict or None]. -> True when it was taken. Never waits: while SAM is busy the answer is False, nothing is queued, so SAM always works on a fresh picture
  slow.answers()                              -> [dict(cam, t, why, ms, things=[dict(word, score, mask bool 480x640)])] since the last call. t is the picture's time, not that of the answer
  slow.close()
live/second.py uses its answers as a second opinion (live/robot.py --second)."""
import pickle
import queue
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / ".venv_sam/bin/python"                                       # made by setup.sh sam
WORDS = ("cube", "bowl")                                                    # plain words, no colours


def send(f, x): b = pickle.dumps(x, protocol=4); f.write(struct.pack("<I", len(b)) + b); f.flush()


def receive(f):
    n = f.read(4)
    return pickle.loads(f.read(struct.unpack("<I", n)[0])) if len(n) == 4 else None


class Slow:
    def __init__(self, python=PYTHON, words=WORDS, size=672, breath=True, thr=.15):
        """size: SAM's picture (pixels, a multiple of 14; 1008 is what it was trained with); breath: SAM lets others use the graphics chip after every layer"""
        import os
        self.p = subprocess.Popen(["nice", "-n", "10", str(python), "-u", "-W", "ignore", str(Path(__file__).resolve()), str(size), str(int(breath)), str(thr), *words], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=ROOT, env=dict(os.environ, HF_HUB_OFFLINE="1"))
        self.box, self.todo, self.idle, self.ready, self.dead = queue.Queue(), queue.Queue(1), threading.Event(), threading.Event(), False
        threading.Thread(target=self._read, daemon=True).start(); threading.Thread(target=self._write, daemon=True).start()

    def _read(self):
        while (x := receive(self.p.stdout)) is not None:
            if x != "ready": x["things"] = [dict(word=w, score=s, mask=np.unpackbits(m)[:480 * 640].reshape(480, 640).astype(bool)) for w, s, m in x["things"]]; self.box.put(x)
            self.ready.set(); self.idle.set()
        self.dead = True; self.ready.set(); self.idle.clear()

    def _write(self):                                                       # a picture is a megabyte, more than a pipe holds: never written from the loop itself
        while (x := self.todo.get()) is not None:
            try: send(self.p.stdin, x)
            except OSError: return

    def ask(self, cam, t, rgb, why="", room=None):
        if self.dead or not self.idle.is_set(): return False
        self.idle.clear(); self.todo.put(dict(cam=cam, t=t, why=why, rgb=np.ascontiguousarray(rgb), room=room)); return True

    def answers(self):
        out = []
        while True:
            try: out.append(self.box.get_nowait())
            except queue.Empty: return out

    def close(self): self.p.terminate(); self.p.wait(5)


def work(size, breath, thr, words):
    """the process itself"""
    pipe = sys.stdout.buffer; sys.stdout = sys.stderr                       # whatever a library prints must not get into the answers
    import torch
    sys.path.insert(0, str(ROOT)); from live import solid
    from transformers import Sam3Config, Sam3Model, Sam3Processor
    name = "facebook/sam3"; dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"; proc = Sam3Processor.from_pretrained(name); c = Sam3Config.from_pretrained(name)
    if size != 1008: c.image_size = size; proc.image_processor.size = dict(height=size, width=size)
    M = Sam3Model.from_pretrained(name, config=c, dtype=torch.float16 if dev != "cpu" else torch.float32).to(dev).eval(); kind = next(M.parameters()).dtype
    if breath and dev == "mps":
        for x in M.vision_encoder.backbone.layers: x.register_forward_hook(lambda *_: torch.mps.synchronize())
    with torch.no_grad():
        T = [proc(text=w, return_tensors="pt").to(dev) for w in words]; T = [dict(input_ids=q["input_ids"], attention_mask=q["attention_mask"]) for q in T]

        def look(rgb):
            q = proc(images=rgb, return_tensors="pt"); V = M.get_vision_features(pixel_values=q["pixel_values"].to(dev, kind)); out = []
            for w, k in zip(words, T):
                r = proc.post_process_instance_segmentation(M(vision_embeds=V, **k), threshold=thr, mask_threshold=.5, target_sizes=[rgb.shape[:2]])[0]
                out += [(w, float(s), np.packbits(m.cpu().numpy() > 0)) for s, m in zip(r["scores"].float().cpu(), r["masks"])]
            return out
        for _ in range(2): look(np.full((480, 640, 3), 90, np.uint8))
        send(pipe, "ready")
        while (x := receive(sys.stdin.buffer)) is not None:
            t = time.perf_counter(); rgb, room = x.pop("rgb"), x.pop("room", None); things = look(rgb); t1 = time.perf_counter(); cubes = None
            if room is not None:
                try: cubes = solid.cubes([(w, s, np.unpackbits(m)[:480 * 640].reshape(480, 640) > 0) for w, s, m in things], room, rgb)
                except Exception as e: x["fault"] = repr(e)                  # then there is no measurement this time, the outlines count all the same
            send(pipe, dict(x, things=things, solid=cubes, ms=1e3 * (t1 - t), solid_ms=1e3 * (time.perf_counter() - t1)))


if __name__ == "__main__": work(int(sys.argv[1]), sys.argv[2] == "1", float(sys.argv[3]), sys.argv[4:])
