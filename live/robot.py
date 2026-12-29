"""The real SO-101. The loop is the one of the practice world (live/run.py); this file only connects it with the guarded arm, the phone and the camera on the hand.

  robot.py                 LOOKS ONLY: joints and both cameras, what is where, what the first motion would be. Nothing is sent, the motors stay as they are
  robot.py --live          REAL MOTION. First SPACE (the stop key is tested) and the word MOVE, then it sorts and comes back up
  --method hand            the trained hand without looking ahead, for the paired comparison (full: with the world model)
  --speed 30               fastest joint, degrees per second (else limits.toml). The guard holds every step to it

SPACE or ESC stops the arm at once; it holds where it is. If the phone stands as at an earlier run, that run's measurements are used again: one picture, about a second.
Everything is kept in arms/<name>/runs/<time>: all pictures that were looked at, 25 times a second the joints, commands and loads, every decision with its rivals and predictions, and the
fingerprints of weights and code. Nothing is learned while the arm works. Start it with sort.sh, in the Mac's own Terminal."""
import argparse
import hashlib
import json
import queue
import sys
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
HERE = Path(__file__).resolve().parent
import armfile  # noqa: E402
RUNS = armfile.RUNS
WRIST_LATE = .079             # s: a picture of the hand's camera shows what was this long before the time it is stamped with (measured on 1332 pairs)
PHONE_LATE = .06              # s: the same for the phone, beyond its quickest picture. Its fixed part is not known exactly
EVEN, ROW = .25, 4            # a picture of the hand's camera counts after this many in a row with less than so many seconds between them (a bad cable delivers old leftovers)
SILENT = 1.5                  # s without any new picture: the arm waits
ANEW = .82                    # share of the outline on edges that a place found by searching must reach. Runs 1227_172559 and 172905 worked with a false one of 77 %
CLEAR = 15.                   # s it waits for a clear view of the arm before it believes that the phone was moved
SAME = .7, .85                # share of the arm's outline that lies on edges of the picture: below the first the phone has been moved, above the second it has not. At the right place it was .80 to .98 in 25 real pictures, 4 cm or 3 degrees off seldom above .6
FLIP = np.diag([1., -1., -1.])
COL = ("red", "green", "blue")


class Shot:
    """one picture and when it was taken; it is only decoded if somebody looks at it"""
    def __init__(self, t, make, name, raw): self.t, self.make, self.name, self.raw, self.im = t, make, name, raw, None

    def rgb(self):
        if self.im is None: self.im = self.make()
        return self.im


class Cameras(threading.Thread):
    """the newest picture of the phone and of the camera on the hand, each with the time at which it was taken. Every picture that is looked at is written down beside"""
    def __init__(self, src, wrist, out=None):
        super().__init__(daemon=True); self.src, self.w, self.out = src, wrist, out; self.row, self.stamp, self.over = 0, None, False; self.todo = queue.Queue(200); self.news = time.time(); self.last = {}
        if out is not None: (out / "pictures").mkdir(parents=True, exist_ok=True); threading.Thread(target=self.write, daemon=True).start()
        self.start()

    def run(self):
        """watches whether the hand's camera streams evenly"""
        while not self.over:
            c = self.src.cams.get("wrist"); t = None if c is None else c.latest_timestamp
            if t is not None and t != self.stamp: self.row = self.row + 1 if self.stamp is not None and t - self.stamp < EVEN else 0; self.stamp = t
            time.sleep(.005)

    def write(self):
        while not self.over or not self.todo.empty():
            try: s = self.todo.get(timeout=.5)
            except queue.Empty: continue
            f = self.out / "pictures" / f"{s.t:.3f}_{s.name}.jpg"
            if isinstance(s.raw, bytes): f.write_bytes(s.raw)
            else: cv2.imwrite(str(f), s.raw[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])

    def frame(self, name):
        from phone_feed import picture
        if name == "phone":
            f = self.src.feed
            with f.lock: jpg, t = f.jpg, f.taken
            if not jpg: return None
            s = Shot(t - PHONE_LATE, lambda: picture(jpg), name, bytes(jpg))
        else:
            c = self.src.cams["wrist"]
            if self.row < ROW or time.perf_counter() - (self.stamp or 0) > .7: return None
            with c.frame_lock: im, t = c.latest_frame, c.latest_timestamp
            if im is None: return None
            im = np.asarray(im).copy(); s = Shot(t - time.perf_counter() + time.time() - WRIST_LATE, lambda: self.w.straight(im), name, im)
        if self.last.get(name) != s.t:
            self.last[name] = s.t; self.news = time.time()
            if self.out is not None and not self.todo.full(): self.todo.put(s)
        return s

    def wait(self, name, most=8.):
        """a picture taken from now on"""
        t0 = time.time()
        while time.time() - t0 < most:
            s = self.frame(name)
            if s is not None and s.t > t0 - .1 and s.rgb() is not None: return s
            time.sleep(.02)
        why = f" ({self.src.feed.why})" if name == "phone" else ""; raise TimeoutError(f"no picture of the {'phone' if name == 'phone' else 'camera on the hand'} for {most:.0f} s{why}")

    def silent(self): return time.time() - self.news


# ------------------------------------------------------------------------------------------------ where the phone stands
def corrected(cam, belief):
    """the phone's place after a run: what the belief has found out about its shift, turn and lens goes into it"""
    from live.armsight import moved
    from live.belief import PHONES
    C = moved(dict(cam, R=np.asarray(cam["R"], float) @ FLIP), belief.y[PHONES]); return dict(C, R=(C["R"] @ FLIP).tolist(), t=C["t"].tolist())


def place(sight, rgb, seg, m, before, say=print, search=True):
    """where the phone stands, from one picture of the arm. before: [(place, what it is called)], known from earlier, the newest first. The arm drawn from the right place lies on the edges in the picture, so an
    old place is checked in a few hundredths of a second, and only if none fits any more the phone is searched for -> (place, how well it is known, name of the old place or None, share of the outline on edges)"""
    for old, _, C, name in sorted([(sight.fits(rgb, seg, m, C), -i, C, name) for i, (C, name) in enumerate(before)], key=lambda q: q[:2], reverse=True):          # the best of them, not the first that will do: a wrong place can lie on three quarters of the edges, the right one on nearly all
        if old < SAME[0]: break
        _, _, new = sight.pull(rgb, seg, m, C, (.02, .03, .005), aim=False)
        if old >= SAME[1] or new - old < .05: say(f"the phone stands where it stood ({name}): {100 * old:.0f} % of the arm's outline lie on edges of the picture"); return C, (.006, .009, .006), name, old
    if not search: return before[0][0], (.05, .12, .1), None, 0.
    o = sight.find(rgb, seg, m, [C for C, _ in before]); say(f"the phone has been moved: found again from the arm in the picture, {100 * o[2]:.0f} % of its outline lie on edges" if o and o[2] >= ANEW else "the phone has been moved, and its place is not clear from this picture"); return (*o[:2], None, o[2]) if o else (before[0][0], (.05, .12, .1), None, 0.)


def earlier(cv, most=10):
    """where the phone stood at the end of the last runs, and what else they knew -> [(place, name, what the run knew)]"""
    L = []
    for f in sorted(RUNS.glob("*/known.json"), reverse=True)[:most]:
        try: K = json.loads(f.read_text()); L.append((cv(K["phone"]), f"run {f.parent.name}", K))
        except (OSError, ValueError, KeyError): continue
    return L


class Rising(threading.Thread):
    """while the arm rises to where it starts: pictures of it by the phone and the joints at those moments. Every new pose tells more exactly where the phone stands, and costs no time"""
    def __init__(self, cams, read, off, every=.3, now=time.time): super().__init__(daemon=True); self.cams, self.read, self.off, self.every, self.now, self.over = cams, read, np.r_[np.asarray(off, float)[:5], 0.], every, now, False; self.hist, self.shots = [], []

    def note(self):
        r = self.read() + self.off; self.hist.append((self.now(), np.append(np.radians(r[:5]), r[5] / 100))); f = self.cams.frame("phone")
        if f is not None and f.t > self.hist[0][0] and (not self.shots or f.t - self.shots[-1].t > self.every): self.shots.append(f)

    def run(self):
        while not self.over: self.note(); time.sleep(.04)

    def done(self):
        """-> [(picture, joints)]"""
        self.over = True
        if self.is_alive(): self.join()
        T = np.array([h[0] for h in self.hist]); M = np.array([h[1] for h in self.hist]); return [(f, np.array([np.interp(f.t, T, c) for c in M.T])) for f in self.shots]


def arm_in(eye, rgb, seg=None):
    """where the arm is in a picture: what the eye takes for arm, or SAM if it is given (sharper, but seconds instead of a tenth)"""
    if seg is not None:
        try:
            from robust import runtime as RT
            m = RT.arm_mask(seg, rgb)
            if m is not None: return m
        except Exception: pass  # noqa: BLE001
    eye.look(rgb); m = np.kron(np.asarray(eye.seg[0]) == 7, np.ones((4, 4), np.uint8)).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m); return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else None


# ------------------------------------------------------------------------------------------------
class Still:
    """stands in for the servo when nothing may move: the joints as they are read"""
    def __init__(self, src, off): self.src, self.off = src, np.r_[np.asarray(off, float)[:5], 0.]; self.note()
    def note(self): r = self.src.read() + self.off; self.m = self.told = np.append(np.radians(r[:5]), r[5] / 100)
    def joints(self): return self.m
    def at(self, t): return self.m
    def wait_a_moment(self, n=3): time.sleep(.2); self.note()


def drawn(rgb, C, b):
    """the belief on the phone's picture"""
    im = rgb[..., ::-1].copy(); P = b.est.copy(); P[3:, 2] += b.bh; v = (P - C["t"]) @ C["R"]; uv = C["f"] * v[:, :2] / v[:, 2:] + [320, 240]; r = C["f"] * np.r_[b.half, b.br] / v[:, 2]
    for i in range(6):
        if v[i, 2] > .05 and b.var[i] < .08**2: cv2.circle(im, tuple(int(x) for x in uv[i]), int(max(r[i], 3)), ((60, 60, 255), (80, 220, 80), (255, 140, 60))[i % 3], 2 if i < 3 else 1)
    return im


def told(b):
    L = []
    for i in range(6): L.append(f"  {COL[i % 3]:5s} {'cube' if i < 3 else 'bin ':4s} " + (f"at {1e3 * b.est[i, 0]:4.0f} {1e3 * b.est[i, 1]:4.0f} mm, {2e3 * (b.half[i] if i < 3 else b.br[i - 3]):.0f} mm wide" + (f", {1e3 * b.bh[i - 3]:.0f} high" if i > 2 else "") + f", sure to {1e3 * np.sqrt(b.var[i]):.0f} mm" if b.var[i] < .08**2 else "not seen yet"))
    return "\n".join(L)


def identity(a, lim, files):
    """what ran: weights, code, limits"""
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731
    return dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), method=a.method, weights={k: dict(file=str(f), sha256=sha(f)) for k, f in files.items()}, code={f.name: sha(f)[:16] for f in sorted(HERE.glob("*.py"))}, limits=asdict(lim), seconds=a.seconds, live=a.live)


def let_go(servo, shake=False):
    """opens the fingers all the way, whatever they hold; shake: turns the open hand to and fro as well, for a thing that hangs on a finger"""
    a = np.zeros(6); a[5] = 1.
    for _ in range(60):
        servo.tick(a)
        if servo.joints()[5] > .88: break
    for turn in (1, -1, -1, 1) if shake else ():
        for _ in range(12): servo.tick(np.array([0, 0, 0, 0, turn, .3]))
    servo.wait_a_moment(12); servo.rest()


def shut(servo):
    """closes the fingers gently -> False if something is still between them"""
    a = np.zeros(6); a[5] = -.35; g = servo.g; still = 0; was = 2.
    for _ in range(150):
        servo.tick(a); q = servo.joints()[5]; still = still + 1 if abs(q - was) < .004 else 0; was = q
        if q < .05 or still > 20: break
    servo.rest(); g.holding = bool(was > .12); return not g.holding


def put_away(E, src, servo, keys, bad, say=print):
    """The time is up: lets go of everything, rises, folds, switches the motors off, without a question. SPACE and the guard's lock still stop it. bad: the errors that mean "no way there".
    -> None, or why the motors are still on"""
    from live.servo import Halt
    import rest
    def alive():
        if keys.hit.is_set(): raise Halt("STOPPED by the person at the arm")
        if E.arm.frozen(): raise Halt(f"the safety guard has locked the arm: {E.arm.g.reason}")
    empty = False
    for i in range(3):
        alive(); let_go(servo, shake=i > 0); E.mv.sync()
        try: say(E.home())
        except bad as e: alive(); say(f"  the way up: {e}")
        alive(); empty = shut(servo); E.mv.sync(); alive()
        if empty: break
        say("  something is still between the fingers: opening them again")
    if not empty: let_go(servo); E.arm.g.close(); return "something is stuck between the fingers even after opening them three times. Take it out, then fold the arm"
    E.stage = "tower"; E.mv.sync(); alive(); return rest.finish(E, src)


def page_says_go(d):
    """Start was pressed on the page (live/desk.py). Before a motor goes on, a sign has to come from the page the way a stop would come: so its stop button works, and somebody looks at it. -> None, or why not"""
    import time          # the real clock, also in the practice world
    (d / "ready").touch(); t = time.time(); print("\nWaiting for the page's sign, to test its stop button.", flush=True)
    while not (d / "here").exists():
        if (d / "stop").exists(): return "Stopped on the page."
        if time.time() - t > 15: return "The page did not answer, so its stop button would not work. Keep the page open and in front."
        time.sleep(.05)
    print("The page's stop button is heard. The arm moves in 3 seconds.", flush=True); t = time.time()
    while time.time() - t < 3:
        if (d / "stop").exists(): return "Stopped on the page."
        time.sleep(.02)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument; A("--live", action="store_true"); A("--measure", action="store_true"); A("--method", default="full", choices=("full", "hand")); A("--speed", type=float); A("--seconds", type=float, default=300.)
    A("--hand", default=str(HERE / "out/hand_real.pt")); A("--model", default=str(HERE / "out/free_wm.pt")); A("--eye", default=str(HERE / "out/eye_real.pt")); A("--order", action=argparse.BooleanOptionalAction, default=True, help="the order planner (live/order.py) says which cube goes where next, also aside onto the table. --no-order: the rules in mind.py do"); A("--second", action="store_true", help="SAM 3 looks at the phone's picture once a second, as a second opinion"); A("--desk", help="started from the page: the folder for its signs (live/desk.py)"); A("--port"); A("--wrist", default=armfile.ARM["hand_camera"]); a = ap.parse_args()
    import logging; logging.getLogger("lerobot").setLevel(logging.ERROR)          # the camera's first pictures have another shape: it says so twice, and it does not matter
    if a.desk: import signal; signal.signal(signal.SIGINT, signal.default_int_handler)          # a stop from the page during the preparations comes as Ctrl-C
    from robust import hw as H, runtime as RT
    import arm as R, phone as PH, table as TB, this_computer
    from arm_model import OFFSET_V3
    from guarded import GuardedArm, GuardLimits
    from motion import StopKey
    from robust.calib_cam import ArmSil
    from live.eye import Eye
    from live.armsight import LENS, ArmSight, refine
    from live.eyes import WIDE, Eyes
    from live.handcam import HANGS, SAYS, held
    from live.plan import Planner, load
    from live.run import Sorter, first_look
    from live.second import Second, unseen
    from live.slow import Slow
    from live.servo import Halt, Servo
    from live.notes import Notes
    V = R.V; cfg = V.settings(); lim = GuardLimits.load(armfile.DIR / "limits.toml"); lim = lim if a.speed is None else replace(lim, speed_dps=a.speed, accel_dps2=max(lim.accel_dps2, 4 * a.speed)); files = dict(hand=a.hand, eye=a.eye, **({"model": a.model} if a.method == "full" else {}))
    if a.measure: sys.exit("--measure needs a server that is not part of this folder. Use  bash calibrate.sh")
    if a.live and not sys.stdin.isatty(): sys.exit("Live motion needs a person at this window: no keyboard is attached.")
    if a.live and (R.HERE / "logs" / "locked.txt").exists(): sys.exit("Not started: the safety guard had locked the arm in an earlier run. A person has to look at the arm first and then fold it with  bash fold.sh person")
    hand = held(a.wrist)          # the camera on the hand as run_scenes.command keeps it running, or None
    try: hand is not None and hand.wait()
    except TimeoutError as e: sys.exit(str(e))
    except KeyboardInterrupt: sys.exit("Nothing was switched on.")
    out = RUNS / time.strftime("%m%d_%H%M%S"); out.mkdir(parents=True, exist_ok=True); (out / "run.json").write_text(json.dumps(identity(a, lim, files), indent=1, default=str)); eye = Eye(a.eye, wide=WIDE); net, model = load(a.hand, a.model if a.method == "full" else None); plan = Planner(net, model, predict=a.method == "full")
    if a.order: from live.order import Choice; plan.order = Choice(); print("The order planner is on: it may put a cube aside on the table first (without it: --no-order)")
    stored = V.load_camera(PH.camera_file(V.camera_file())); off = np.asarray(stored.get("joint_offset_deg", OFFSET_V3), float)[:5]; tz = TB.height(stored, cfg); wrist = R.Wrist(); seg = V.detector(cfg.get("detector"), cfg.get("token", "")) if a.measure and cfg.get("detector") else None          # SAM only helps when everything is measured anew: it is slow, and the eye finds the arm nearly as well
    try: src = R.Steady(a.port or cfg.get("port", "auto"), cfg.get("robot_id", "my_follower"), "zmq", R.usb_number(a.wrist) if hand is None else None)
    except TimeoutError: sys.exit(SAYS[HANGS])
    if hand is not None: src.cams["wrist"] = hand
    arm = cams = notes = None; slow = Slow() if a.second and a.live else None
    try:
        x = src.sensors(); print(f"arm: {x.pos.round(1)} | {x.volt.min():.1f} V | warmest motor {x.temp.max():.0f} C"); cams = Cameras(src, wrist, out); shot = cams.wait("phone"); cams.wait("wrist"); rgb = shot.rgb(); t0 = time.time(); sil = ArmSil(); sight = ArmSight(sil)
        cv = lambda c: dict(R=np.asarray(c["R"], float) @ FLIP, t=np.asarray(c["t"], float), f=float(c["f"])); back = lambda C: dict(stored, R=(C["R"] @ FLIP).tolist(), t=C["t"].tolist(), f=C["f"]); m = np.r_[np.radians(x.pos[:5] + off), x.pos[5] / 100]; eye.look(rgb); seen = eye.seg[0].copy(); old = [] if a.measure else earlier(cv)  # noqa: E731
        if (seen == 7).sum() < 60: sys.exit("The arm was not recognised in the phone's picture. The whole arm must be visible.")
        known = [(c, n) for c, n, _ in old] + [(cv(stored), "last calibration")]; t1 = time.time()
        while old and place(sight, rgb, seen, m, known, lambda *_: None, False)[2] is None and time.time() - t1 < CLEAR:          # somebody may stand in front of it: that is no reason to look for the phone elsewhere
            if time.time() - t1 < .5: print("the arm is not seen clearly by the phone: please step out of its view", flush=True)
            time.sleep(.4); rgb = cams.wait("phone").rgb(); eye.look(rgb); seen = eye.seg[0].copy()
        C, sd, name, fit = place(sight, rgb, seen, m, known); sd = dict(phone_sd=sd, tz_sd=.004); shape = None

        def covers():
            """a place that was searched for can lie on the edges of other things: does the drawn arm also cover the arm as SAM cuts it out? Without SAM nobody can say"""
            nonlocal shape
            from live.anywhere import COVER, cover, cut_out
            shape = cut_out(rgb) if shape is None else shape; return shape is None or cover(sight, m, C, shape) >= COVER
        if name is None and fit >= ANEW and not covers(): print("but the drawn arm does not cover the arm in the picture: this is not the place"); fit = 0.
        if fit < ANEW and name is None:
            print("looking for the phone from all sides, about a minute ..."); c, I, _ = PH.rough(sil, arm_in(eye, rgb, seg), PH.joints(stored, x.pos), stored); o = sight.find(rgb, seen, m, [cv(c)]); C, sd["phone_sd"], fit = o if o else (C, sd["phone_sd"], 0.)
            if fit < ANEW or not covers():
                from live.anywhere import anywhere, cut_out
                print("it stands somewhere quite different: beginning from all round the arm, up to a minute ...", flush=True); w = anywhere(sight, rgb, seen, m, cv(stored)["f"], cut_out(rgb) if shape is None else shape)
                if w is None: sys.exit("The phone's place is not known. It must see the whole arm, not straight from the front, with nothing in front of it.")
                C, sd["phone_sd"], fit = w[:3]; print(f"found: the drawn arm covers {100 * w[3]:.0f} % of the arm in the picture, {100 * fit:.0f} % of its outline lie on edges")
        for _, n, K in old:
            if n == name: tz, sd["tz_sd"] = K["tz"], .002          # nothing was moved since that run: its table counts too
        print(f"phone's place known after {time.time() - t0:.1f} s"); phone = back(C); eyes = Eyes(cams, eye, C, sight)

        def better(shots):
            """pictures of the arm in known poses, together with the first one -> where the phone stands, more exactly"""
            nonlocal C, phone
            def look(f): eye.look(f.rgb()); return eye.seg[0].copy()
            shots = [shots[i] for i in np.unique(np.linspace(0, len(shots) - 1, 8).round().astype(int))] if len(shots) > 8 else shots; C, sd["phone_sd"] = refine(sight, [(seen, m, rgb)] + [(look(f), q, f.rgb()) for f, q in shots], C, (.006, .009, .006) if name else (.04, .08, LENS[0])); eyes.phone = C; phone = back(C)
        if not a.live:
            s = Still(src, off); hand = Sorter(None, None, None, None, None).hand; b = first_look(eyes, s, hand, tz, **sd); q = s.joints(); cv2.imwrite(str(out / "seen.png"), drawn(rgb, C, b)); print(told(b)); left = [i for i in range(3) if not b.inside()[i]]
            if left: act, rec = plan.choose(b.state(q, q, np.zeros(6)), left); print(f"first it would go for the {COL[rec['T']]} cube: motion {act.round(2)}, chosen in {rec['ms']:.0f} ms from {rec['candidates']}")
            print(f"Nothing was sent. Picture: {out / 'seen.png'}"); return
        if slow is not None: slow.ready.wait(90); print("SAM looks along, as a second opinion" if slow.ready.is_set() and not slow.dead else "SAM did not start: it goes on without a second opinion")
        keys = StopKey(); desk = Path(a.desk) if a.desk else None
        if desk is None: this_computer.wait_for_space()
        print(f"\nREAL MOTION, {lim.speed_dps:.0f} degrees per second at most.\n  - Hands clear of the arm? Somebody at the power plug? Nothing taller than 10 cm within its reach?\n  - The motors switch ON now. The arm rises, then sorts.\n  - SPACE stops it at any time.\n  - When {a.seconds:.0f} seconds are over it lets go of what it holds, folds and switches off BY ITSELF. Keep the space in front of its base empty." + ("" if desk else "\nType MOVE to start:"), flush=True)
        if desk is not None and (why := page_says_go(desk)): sys.exit(f"{why}\nNothing was switched on.")
        if desk is None and input().strip() != "MOVE": sys.exit("Nothing was switched on.")
        this_computer.stay_awake(); keys.start(); notes = Notes(out, src.kind == "SIMULATED ARM"); notes.listen(keys.hit, desk and desk / "stop"); arm = GuardedArm(src, lim, tz, off, phone["t"], out / "guard.jsonl"); arm.arm_on(); E = V.Episode(arm, phone, tz, None, dry=False, speed=lim.speed_dps, stage="air", stop=keys, out=out); rise = Rising(cams, arm.read, off); rise.start(); print(E.home()); t0 = time.time(); shots = rise.done(); better(shots); print(f"phone's place from {len(sight.poses)} poses on the way, sure to {1e3 * np.sqrt(np.trace(sd['phone_sd'][:3, :3]) / 3):.0f} mm and {np.degrees(np.sqrt(np.trace(sd['phone_sd'][3:6, 3:6]) / 3)):.1f} degrees ({time.time() - t0:.1f} s)")
        if a.measure:
            from arm_model import ArmModel
            from concurrent.futures import ProcessPoolExecutor
            rb = H.GuardRobot(arm, off, lim.speed_dps, keys.hit); phone, o = H.tour(rb, H.Pictures(src), seg, phone, wrist, ArmModel(tz, off, phone["t"]), sil, pool=ProcessPoolExecutor(6), keep=out / "tour.npz"); rb.goto(np.array([0, -60, 60, 40, -90.]), .5, "home"); C = cv(phone); eyes.phone = C
            if o["sure"] < .006: tz = o["tz"]
            sd = dict(phone_sd=(.004, .006, .005), tz_sd=max(o["sure"], .002)); print(f"measured: table {1e3 * tz:+.1f} mm, sure to {1e3 * o['sure']:.1f}")
        servo = Servo(arm, off, stop=keys.hit); servo.tape = []; servo.wait_a_moment(12); ref = cams.wait("phone"); cv2.imwrite(str(out / "ref.png"), ref.rgb()[..., ::-1]); reading = arm.read().tolist(); log, tape = open(out / "steps.jsonl", "w", buffering=1), open(out / "ticks.jsonl", "w"); loop = Sorter(servo, eyes, plan, None, phone["t"], log)

        def beside(sorter):
            """after every decision: writes down what the motors did, and waits while no camera says anything"""
            notes.take(sorter)
            for r in servo.tape: tape.write(json.dumps(r) + "\n")
            servo.tape.clear(); n = 0
            while cams.silent() > SILENT:
                if not n: print("  no picture from either camera: waiting", flush=True)
                n += 1; servo.wait_a_moment(5); cams.frame("phone"); cams.frame("wrist")
                if n > 100: raise Halt("no picture from either camera for 20 s")
        loop.beside = beside; loop.second = None if slow is None else Second(slow, eyes, sim=bool(arm.sim)); b = loop.b = first_look(eyes, servo, loop.hand, tz, **sd); print(told(b), flush=True); r = loop.run(a.seconds); log.close(); tape.close(); notes.say("done", end=r["end"], seconds=r["seconds"], inside=r.get("inside")); r.update(second=None if slow is None else dict(answers=loop.second.n, says=b.trust[:, 3].round(2).tolist(), log=loop.second.log)); slow is not None and unseen(b) and print(f"SAM could not check the {' and '.join(COL[i] for i in unseen(b))} cube: hidden from the phone, or at the edge of its picture"); r.update(method=a.method, speed=lim.speed_dps, table_mm=round(1e3 * float(b.tz), 1), phone_moved_mm=(1e3 * b.y[18:21]).round(1).tolist(), phone_turned_deg=np.degrees(b.y[21:24]).round(2).tolist()); (out / "result.json").write_text(json.dumps(r, indent=1, default=float))
        (out / "known.json").write_text(json.dumps(dict(phone=corrected(phone, b), tz=float(b.tz), reading=reading, half=b.half.tolist(), br=b.br.tolist(), bh=b.bh.tolist()), indent=1, default=lambda v: v.tolist())); print("\n" + ("SORTED. " if r["end"] == "sorted" else f"NOT FINISHED: {r['end']}. ") + json.dumps({k: v for k, v in r.items() if k not in ("end", "second")}, default=float))
        if arm.frozen(): (R.HERE / "logs" / "locked.txt").write_text(str(arm.g.reason)); raise Halt(f"the safety guard has locked the arm: {arm.g.reason}")
        if r["end"] == "time is up" or (r["seconds"] >= a.seconds and r["end"] != "sorted" and not keys.hit.is_set()):
            print("  The time is up: the arm lets go, rises and folds now. SPACE stops it.", flush=True); im = cams.frame("phone"); im is not None and cv2.imwrite(str(out / "end.png"), im.rgb()[..., ::-1])
            why = put_away(E, src, servo, keys, (V.Bad, R.Refused, H.Rejected)); print("  The arm is folded and all motors are off." if not why else f"  THE MOTORS ARE STILL ON: {why}"); return
        E.mv.sync(); print(E.home()); cv2.imwrite(str(out / "end.png"), cams.wait("phone").rgb()[..., ::-1])
        if desk is not None:          # nobody sits at the Terminal: it folds by itself, as when the time is up
            if keys.hit.is_set(): raise Halt("STOPPED by the person at the arm")
            print("  The arm folds now. SPACE stops it.", flush=True); import rest; E.stage = "tower"; E.mv.sync(); why = rest.finish(E, src); print("  The arm is folded and all motors are off." if not why else f"  THE MOTORS ARE STILL ON: {why}"); return
        keys.clear()
        if keys.ask("  Fold the arm to its rest pose? The space in front of its base must be empty. y/n:"): import rest; E.stage = "tower"; E.mv.sync(); why = rest.finish(E, src); print("  The arm is folded and all motors are off." if not why else f"  THE MOTORS ARE STILL ON: {why}")
        else: arm.g.close(); print("  The motors stay ON and hold.")
    except (Halt, H.Halt, V.Bad, R.Refused, H.Rejected, V.Lost, TimeoutError, KeyboardInterrupt) as e: print(f"\n{e or 'interrupted'}\n" + ("The motors are ON and hold where the arm is. To fold it:  bash fold.sh go" if arm is not None else "Nothing was switched on."))
    except Exception:  # noqa: BLE001
        import traceback; traceback.print_exc(); print("\nThe program failed. " + ("The motors are ON and hold where the arm is. To fold it:  bash fold.sh go" if arm is not None else "Nothing was switched on."))
    finally:
        if notes is not None: notes.close()
        if slow is not None: slow.close()
        if cams is not None: cams.over = True; time.sleep(.6)
        src.close()


if __name__ == "__main__": main()
