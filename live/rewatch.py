"""Makes a recorded run visible on the page (live/show.py) when it was recorded before the page existed: the quick eye and SAM look at its pictures again, tasks and places come from its record.

  rewatch.py arms/black/runs/1228_170852 [--no-sam]
  rewatch.py arms/black/runs/1228_170852 --world          only what the world model said is taken from the record again (seconds)"""
import bisect
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

R = Path(sys.argv[1]).resolve(); os.environ["SO101_ARM"] = R.parent.parent.name          # before anything reads the arm's settings
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import armfile  # noqa: E402, F401
from live import notes as N  # noqa: E402
from live.armsight import ArmSight  # noqa: E402
from live.belief import LOST  # noqa: E402
from live.eye import Eye  # noqa: E402
from live.eyes import WIDE, Eyes  # noqa: E402
from live.run import Sorter  # noqa: E402
from live.slow import Slow  # noqa: E402
from live.view import CAM_F, CAM_R, CAM_T  # noqa: E402
from robust.calib_cam import ArmSil  # noqa: E402
from robust import hw, runtime  # noqa: E402, F401  (they make arm.py findable)
import arm as A  # noqa: E402

FLIP = np.diag([1., -1., -1.])


class Tape:
    """the pictures of the run, as Eyes asks for them"""
    class Shot:
        def __init__(self, f, name, wrist): self.t, self.f, self.name, self.w = float(f.name.split("_")[0]), f, name, wrist
        def rgb(self): im = cv2.imread(str(self.f))[..., ::-1]; return self.w.straight(im) if self.name == "wrist" else cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)

    def __init__(self): self.w = A.Wrist(); self.L = {k: sorted((R / "pictures").glob(f"*_{k}.jpg")) for k in ("phone", "wrist")}; self.T = {k: [float(f.name.split("_")[0]) for f in v] for k, v in self.L.items()}; self.now = 0.
    def frame(self, name): i = bisect.bisect_right(self.T[name], self.now) - 1; return self.Shot(self.L[name][i], name, self.w) if i >= 0 else None


def inside(S):
    """Belief.inside() from the row of numbers that was written down"""
    P = S[12:30].reshape(6, 3); d = P[:3] - P[3:]; v = S[30:36] < LOST; return (np.hypot(d[:, 0], d[:, 1]) < S[51:54] - .2 * S[48:51]) & (d[:, 2] < S[54:57] + .9 * S[48:51]) & (S[61:64] < .5) & v[:3] & v[3:]


def begun(steps):
    """when the clock of the decisions began: the moment at which their joints fit those that were written down with the time of day"""
    K = np.array([json.loads(x) for x in open(R / "ticks.jsonl")]); t = np.array([x["t"] for x in steps]); M = np.degrees([x["state"][:5] for x in steps]); D = np.arange(-3, 8, .02)
    off = [np.mean([(np.interp(K[0, 0] + d + t, K[:, 0], K[:, 1 + k]) - M[:, k]).std() for k in range(5)]) for d in D]; return K[0, 0] + D[int(np.argmin(off))]


def world():
    """a show.jsonl that is there already gets all that the record says about the world model"""
    steps = [json.loads(x) for x in open(R / "steps.jsonl")]; C = json.loads((R / "known.json").read_text())["phone"]; C = dict(R=np.asarray(C["R"]) @ FLIP, t=np.asarray(C["t"]), f=C["f"]); mm = [np.round(1e3 * np.array(x["state"][12:30])) for x in steps]; T = np.array([x["t"] for x in steps]); out, n, lost = [], 0, 0
    for d in map(json.loads, open(R / "show.jsonl")):
        if d["k"] == "now":
            P = np.array([q["mm"] for q in d["things"]]).ravel(); near = [i for i in np.argsort(abs(T - d["s"]))[:7] if abs(mm[i] - P).max() <= 1]; n += 1          # the decision this note was made from: same places, same time
            if near: d["wm"] = N.ahead(steps[near[0]], C); d["n"] = steps[near[0]]["n"]
            else: lost += 1
        out.append(json.dumps(d) + "\n")
    f = R / "show.part"; f.write_text("".join(out)); f.replace(R / "show.jsonl"); print(R.name, n, "decisions,", lost, "not found in the record")


def main():
    steps = [json.loads(x) for x in open(R / "steps.jsonl")]; T0 = begun(steps); end = json.loads((R / "result.json").read_text()); C = json.loads((R / "known.json").read_text())["phone"]; C = dict(R=np.asarray(C["R"]) @ FLIP, t=np.asarray(C["t"]), f=C["f"])
    M = np.array([x["state"][:6] for x in steps]); T = np.array([T0 + x["t"] for x in steps]); at = lambda t: np.array([np.interp(t, T, c) for c in M.T]); hand = Sorter(None, None, None, None, None).hand; tape = Tape(); eyes = Eyes(tape, Eye(str(Path(__file__).parent / "out/eye_real.pt"), wide=WIDE), C, ArmSight(ArmSil()))  # noqa: E731
    slow = None if "--no-sam" in sys.argv else Slow(breath=False)
    said = [(q["t"] + q["late"], q["says"]) for q in (end.get("second") or {}).get("log", [])]; out = []; was = {}; mem = {}; asked = 0.; t1 = time.time()
    if slow: slow.ready.wait(90)
    for x in steps:
        t = tape.now = T0 + x["t"]; S = np.array(x["state"]); eyes.new(at, hand, S[60]); L = eyes.last; seg = dict(phone=getattr(eyes, "eye_phone", None), wrist=getattr(eyes, "eye_wrist", None))
        for cam, (f, _, seen) in L.items():
            if was.get(cam) != f.t: was[cam] = f.t; out.append((t, N.eye_note(cam, f.t, f.f.name, seg[cam], seen)))
        if slow and "phone" in L and t - asked >= 1. and not slow.dead:
            f = L["phone"][0]; asked = t; t2 = time.time(); slow.ask("phone", f.t, f.rgb()); a = []
            while not a and not slow.dead and time.time() - t2 < 20: time.sleep(.004); a = slow.answers()
            for q in a: out.append((t + .8, N.sam_note(f.t, f.f.name, q["things"], seg["phone"], q["ms"])))
        xx, RR, _ = hand(S[:6]); says = next((s for u, s in reversed(said) if u <= t), None); ins = inside(S)
        out.append((t, N.now_note(t, x["t"], S, x, C, dict(R=RR @ CAM_R, t=xx + RR @ CAM_T, f=CAM_F), ins, ins.astype(float), says, {k: v[0].f.name for k, v in L.items()}, mem, x["n"])))
    if slow: slow.close()
    out = [(T0, dict(k="state", t=T0, what="moving", again=True))] + sorted(out, key=lambda q: q[0]) + [(t, dict(k="state", t=t, what="over", end=end["end"], seconds=end["seconds"], inside=end["inside"]))]
    for _, d in out:
        if d["k"] == "now": [q.pop("sure", None) for q in d["things"]]          # how sure it was is not in the record
    f = R / "show.part"; f.write_text("".join(json.dumps(d, default=float) + "\n" for _, d in out)); f.replace(R / "show.jsonl"); print(R.name, len(out), "notes,", round(time.time() - t1), "s;", sum(d["k"] == "sam" for _, d in out), "answers of SAM")


world() if "--world" in sys.argv else main()
