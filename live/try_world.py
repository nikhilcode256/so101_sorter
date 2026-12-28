"""The new program in the agents' independent world (live/world.py): real guard, soft motors, loose bowls, late cameras, people who interfere.

  python live/try_world.py HAND.pt [MODEL.pt] --n 8 --seed 62000 [--procs 4] [--disturb push,throw,move,cover] [--eye truth|eye]
--eye truth: places come from the simulator with camera-like errors and only where a thing is really visible; this tests everything except the pictures."""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class TruthEyes:
    """what the trained eye would say, without drawing pictures: lines of sight to the true places at the moment of each picture, with the faults measured on real pictures (live/mistakes.py)"""
    def __init__(self, w, r): from live.mistakes import Mistakes; self.w, self.r, self.t, self.wrong, self.x = w, r, dict(phone=-1., wrist=-1.), Mistakes(r), None

    def free(self, d, n, i, p, M, eye, C, cam, r):
        """can the camera at eye see at least two of five points of the thing? Asked with rays, no picture is drawn"""
        import mujoco
        from live.view import CAM_F, CAM_R
        w = self.w; h = w.half[i] if i < 3 else 0.; b = None if i < 3 else w.bins[i - 3]; P = p + (np.array([[0, 0, 0], [.7, .7, .7], [-.7, .7, .7], [.7, -.7, .7], [-.7, -.7, .7]]) * h if i < 3 else np.array([[0, 0, .3 * b["h"]], [.95 * b["r"], 0, b["h"]], [-.95 * b["r"], 0, b["h"]], [0, .95 * b["r"], b["h"]], [0, -.95 * b["r"], b["h"]]])) @ M.T; hit = np.zeros(1, np.int32); no = 0
        for q in P:
            v = q - eye; L = np.linalg.norm(v)
            if cam:
                c = v @ C @ CAM_R; u, t = CAM_F * c[0] / max(c[2], 1e-3), CAM_F * c[1] / max(c[2], 1e-3)
                if c[2] < .02 or abs(u) > 310 or abs(t) > 230 or (abs(u + 10) < 200 and t > 105 + 25 * r.random()): continue
            f = mujoco.mj_ray(w.m, d, eye + v / L * .02, v / L, None, 1, -1, hit) + .02; no += f < .02 or f > L - .012 or w.m.geom_bodyid[hit[0]] == w.body[n]
        return no >= 2

    def shows(self, P, cam, eye, C):
        """what the picture shows at these places (see Belief.picture)"""
        import mujoco
        from live.view import CAM_F, CAM_R
        from live.world import THINGS
        w = self.w; code = np.full(len(P), 9); hit = np.zeros(1, np.int32); own = {w.body[n]: 1 + i for i, n in enumerate(THINGS)}
        for i, p in enumerate(P):
            v = p - eye; L = np.linalg.norm(v)
            if cam:
                c = v @ C @ CAM_R; u, t = CAM_F * c[0] / max(c[2], 1e-3), CAM_F * c[1] / max(c[2], 1e-3)
                if c[2] < .02 or abs(u) > 300 or abs(t) > 220 or (abs(u + 10) < 200 and t > 105): continue
            f = mujoco.mj_ray(w.m, self.d, eye + v / L * .02, v / L, None, 1, -1, hit); b = -1 if f < 0 else w.m.geom_bodyid[hit[0]]; code[i] = own.get(b, 0 if f < 0 or f + .02 > L - .02 else 7)
        return code

    def new(self, at, hand, tz, b=None):
        import mujoco
        from scipy.spatial.transform import Rotation
        from live.belief import PHONE, WRIST
        from live.view import CAM_R, CAM_T
        from live.world import THINGS
        w, r, out = self.w, self.r, []
        for cam, name in ((PHONE, "phone"), (WRIST, "wrist")):
            f = w.frame(name)
            if f is None or f.t <= self.t[name]: continue
            self.t[name] = f.t
            if f._s.get("cover") and f._s["cover"]["name"] == name: continue
            x, R, _ = hand(at(f.t)); d = self.d = getattr(self, "d", None) or mujoco.MjData(w.m); d.qpos[:] = f._s["qpos"]; mujoco.mj_kinematics(w.m, d); g = w.m.body("arm_gripper").id; xt, Rt = d.xpos[g].copy(), d.xmat[g].reshape(3, 3).copy(); T, C = w.phone, w.told["phone"]; G = Rotation.from_rotvec(w.give[0]).as_matrix()
            if cam == PHONE: true, eye, turn, same = np.asarray(T["t"], float), np.asarray(C["t"], float), np.asarray(C["R"], float) @ np.asarray(T["R"], float).T, .985
            else: true, eye, turn, same = xt + Rt @ (CAM_T + w.give[1]), x + R @ CAM_T, R @ CAM_R @ G.T @ CAM_R.T @ Rt.T, 0. if self.x is None else float(np.exp(-np.linalg.norm(xt - self.x) / .03)); self.x = xt
            P = np.array([d.xpos[w.body[n]] for n in THINGS]); M = np.array([d.xmat[w.body[n]].reshape(3, 3) for n in THINGS]); V = np.array([self.free(d, n, i, P[i], M[i], true, Rt, cam, r) for i, n in enumerate(THINGS)]); up = np.abs(M[:, 2]).argmax(1); side = M[np.arange(6), :, (up + 1) % 3]; half = np.asarray(w.half)
            I = self.wrong.names(cam, V, P, half, w.tz); way, more = self.wrong.look(cam, I, P, true, np.r_[half, [b["r"] for b in w.bins]], np.array([b["h"] for b in w.bins]), np.arctan2(side[:, 1], side[:, 0]), np.array([b["square"] for b in w.bins]), M[3:, 2, 2] < .95, same)
            out.append(dict(cam=cam, t=f.t, hand=(x, R), eye=eye, way=way @ turn.T, things=I, shows=(lambda Q, cam=cam, s0=(true, Rt): self.shows(Q, cam, *s0)), **more))
        return out


def home(seed):
    """things like the real ones (steel bowls 37 mm high, cubes of 36 to 39 mm), the phone about where it really stood, everything set down with some room -> sizes, layout, camera for World. No test on the real arm
    is replaced by this, but it tells what to expect there"""
    from scipy.spatial.transform import Rotation
    from robust.scene_real import TABLE
    from live.world import COL
    r = np.random.default_rng([seed, 11]); half = .0188 + r.normal(0, .0005, 3); bins = [dict(r=.053 + r.normal(0, .001), h=.037 + r.normal(0, .0015), base=.62, square=False) for _ in COL]; tz = r.uniform(-.025, .012); P = []
    while len(P) < 6:
        size = .055 if len(P) < 3 else .027; a, d = r.uniform(-1.05, 1.05), np.sqrt(r.uniform((.17 if len(P) < 3 else .14)**2, .35**2)); p = np.array([.0388 + d * np.cos(a), d * np.sin(a)])
        if all(np.linalg.norm(p - q) > size + s + .012 for q, s in P) and all(lo + size + .03 < v < hi - size - .03 for v, (lo, hi) in zip(p, (TABLE["x"], TABLE["y"]))): P.append((p, size))
        elif r.random() < .01: P = []
    R = np.array([[.884, -.1, .457], [.465, .292, -.836], [-.05, .951, .304]]); U, _, V = np.linalg.svd(Rotation.from_rotvec(r.normal(0, .06, 3)).as_matrix() @ R); return dict(sizes=dict(half=half, bins=bins), layout=dict(tz=tz, bins={c: p for c, (p, _) in zip(COL, P)}, cubes={c: p for c, (p, _) in zip(COL, P[3:])})), dict(R=U @ V, t=np.array([.457, -.476, .289]) + r.normal(0, .03, 3), f=512.)


def real(w):
    """what is really there, one line; for looking at a run afterwards"""
    q = w.truth(); return json.dumps(dict(t=round(q["t"], 2), pos=[np.round(q["pos"][n], 4).tolist() for n in q["pos"]], up=[round(float(np.abs(R[2]).max() if n[0] == "c" else R[2, 2]), 2) for n, R in q["R"].items()], held=q["held"], inside=q["inside"], hand=np.round(q["hand"], 4).tolist(), jaw=round(q["jaw"], 3), tz=round(q["tz"], 4)))


def taped(loop, E, w, s, f, head):
    """writes down everything the belief is given, and the truth beside it, so that a run can be thought through again (scratch: beliefs.py)"""
    import pickle
    pickle.dump(head, f); look, new, box = loop.look, E.new, []
    def new_(at, hand, tz, b=None):
        P = new(at, hand, tz, b); box.extend(dict(p, m=at(p["t"]), raw=[{k: o[k] for k in ("i", "p", "here", "vis", "sd", "size", "size_sd", "lift", "lift_sd", "px", "uv", "place")} for o in E.last["phone" if p["cam"] == 0 else "wrist"][2]] if hasattr(E, "last") else None) for p in P); return P
    def look_():
        box.clear(); now = s.now(); S = look(); q = w.truth(); pickle.dump(dict(now=now, m=s.joints(), told=s.told.copy(), pictures=list(box), pos=np.array([q["pos"][n] for n in q["pos"]]), held=q["held"], inside=q["inside"], hand=q["hand"], R=[q["R"][n] for n in q["pos"]], grip=(w.d.xpos[w.m.body("arm_gripper").id].copy(), w.d.xmat[w.m.body("arm_gripper").id].reshape(3, 3).copy()), y=loop.b.y.copy(), v=loop.b.P.diagonal().copy()), f); return S
    E.new, loop.look = new_, look_


def nearly(w, E, r):
    """the phone stands a few centimetres and degrees beside where it stood at the last calibration: found from one picture of the arm, as live/robot.py does"""
    from robust import hw
    hw.attach()
    import phone as PH
    from scipy.spatial.transform import Rotation
    from live.armsight import FLIP, LENS, refine
    from live.robot import arm_in
    [w.step() for _ in range(12)]; t = w.told["phone"]; st = dict(R=(Rotation.from_rotvec(np.radians(3) * r.normal(size=3)).as_matrix() @ np.asarray(t["R"])).tolist(), t=(np.asarray(t["t"]) + r.normal(0, .025, 3)).tolist(), f=float(t["f"]), joint_offset_deg=[*w.told["offset"], 0.]); im = w.frame("phone").rgb(); q = w.motors.where()
    c = PH.rough(E.sight.sil, arm_in(E.eye, im), PH.joints(st, q), st, say=lambda *_: None)[0]; m = np.append(np.radians(q[:5] + w.told["offset"][:5]), q[5] / 100); return refine(E.sight, [(E.eye.seg[0], m)], dict(R=np.asarray(c["R"]) @ FLIP, t=np.asarray(c["t"]), f=float(c["f"])), (.03, .05, LENS[abs(c["f"] / st["f"] - 1) > .001]))


def one(a):
    hand, model, seed, disturb, limit, eye, out, kw, plain, rough, mine = a; import torch; torch.set_num_threads(1)
    from live.plan import Planner, load
    from live.run import Sorter, first_look
    from live.servo import Servo
    from live.world import World
    r = np.random.default_rng([seed, 9]); start = {}; Z, cam = home(seed) if mine else ({}, None); w = World(seed, disturb=disturb, look=dict(plain=plain, camera=cam), **Z); t = w.told; H, M = load(hand, model); s = Servo(w.arm, t["offset"], say=lambda *_: None)
    if eye == "truth": E = TruthEyes(w, r)
    else:
        from live.armsight import FLIP, ArmSight
        from live.eye import Eye
        from live.eyes import WIDE, Eyes
        E = Eyes(w, Eye(eye, wide=WIDE), dict(t["phone"], R=np.asarray(t["phone"]["R"]) @ FLIP), ArmSight())          # the world gives MuJoCo's camera axes
        if rough: E.phone, sd = nearly(w, E, r); start = dict(phone_sd=sd, tz_sd=.004)
    log = open(Path(out) / f"{seed}.jsonl", "w") if out else None; loop = Sorter(s, E, Planner(H, M, seed=seed, **kw), None, t["phone"]["t"], log); t0 = time.time()
    if out: true = open(Path(out) / f"{seed}_true.jsonl", "w"); loop.beside = lambda s: true.write(real(w) + "\n")
    if out and eye != "truth": taped(loop, E, w, s, open(Path(out) / f"{seed}.tape", "wb"), dict(told=t, phone=dict(R=np.asarray(w.phone["R"]) @ FLIP, t=np.asarray(w.phone["t"]), f=float(w.phone["f"])), half=w.half, bins=w.bins, tz=w.tz, start=start, C=E.phone))
    try: loop.b = first_look(E, s, loop.hand, t["tz"], **start); res = loop.run(limit)
    except Exception as e: import traceback; res = dict(end="ERROR " + repr(e), trace=traceback.format_exc()[-900:])  # noqa: BLE001
    q = w.truth(); sc = w.score(); return dict(seed=seed, sorted=int(sum(sc.values())), done=all(sc.values()), shoved=q["shoved"], wall=round(time.time() - t0), **res)


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("hand"); ap.add_argument("model", nargs="?"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--seed", type=int, default=62000); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--disturb", default=""); ap.add_argument("--limit", type=float, default=180.); ap.add_argument("--eye", default="truth"); ap.add_argument("--out"); ap.add_argument("--plain", action="store_true", help="simpler pictures, ten times as fast"); ap.add_argument("--plan", default="{}"); ap.add_argument("--rough", action="store_true", help="the phone was moved a little since the last calibration"); ap.add_argument("--home", action="store_true", help="cubes, bowls and phone like the real ones"); a = ap.parse_args(); assert a.seed + a.n <= 90000, "hidden scenes"
    if a.out: Path(a.out).mkdir(parents=True, exist_ok=True)
    R = []
    with ProcessPoolExecutor(a.procs) as ex:
        for x in ex.map(one, [(a.hand, a.model, s, tuple(d for d in a.disturb.split(",") if d), a.limit, a.eye, a.out, json.loads(a.plan), a.plain, a.rough, a.home) for s in range(a.seed, a.seed + a.n)]): R.append(x); print(json.dumps(x), flush=True)
    ok = [x for x in R if x["done"]]; print(json.dumps(dict(scenes=len(R), all_three=len(ok), cubes=round(sum(x["sorted"] for x in R) / 3 / len(R), 3), median_s=float(np.median([x["seconds"] for x in ok])) if ok else None, disturb=a.disturb)))


if __name__ == "__main__": main()
