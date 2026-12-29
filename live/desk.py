"""Start and stop from the page. bash ui.sh runs this inside the page's program (live/show.py --desk).

  Start            after a break of 10 minutes or more everything is started anew; before that only what does not work. Then the arm is folded if it is not, and it sorts
  Stop             ends the preparations, or stops the arm where it is
  Restart all      everything anew, by hand

Nothing moves without a press of Start or Restart all on the page. Before the motors go on, robot.py waits for a sign from the page that came the way a stop would come. SPACE in the Terminal stops the arm too.

  desk.py arm      what the arm says, as JSON. Nothing moves"""
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HAIKU = ROOT / "programs/haiku_molmo_real"
sys.path[:0] = [str(ROOT), str(HAIKU)]
import armfile  # noqa: E402
BREAK = 600.          # s without a run after which everything is started anew
NEAR = 6.             # degrees from the folded pose that count as folded, as in rest.py
SIGNS = ROOT / "arms/desk"          # stop, ready, here: how page and robot.py talk
PY = [sys.executable, "-u", "-W", "ignore"]
LOCKED = "The safety guard has locked the arm. Look at it first, then fold it in a Terminal with: bash fold.sh person"


class Off(Exception): "somebody pressed Stop"
class Bad(Exception): "a person has to do something; the text says what"


def adb(*a, most=15):
    exe = shutil.which("adb") or "/opt/homebrew/bin/adb"
    try: return subprocess.run([exe, *a], capture_output=True, text=True, timeout=most).stdout
    except (OSError, subprocess.TimeoutExpired): return ""


class Desk:
    def __init__(self):
        self.lock, self.off = threading.Lock(), threading.Event(); self.busy, self.moving, self.job, self.text, self.bad, self.steps, self.child, self.keeper, self.last, self.folded = False, False, "", "", False, [], None, None, None, True
        self.runs = armfile.RUNS; self.memory = self.runs / "desk.json"; self.second = subprocess.run([*PY, "tool.py", "sam"], cwd=ROOT, stdin=subprocess.DEVNULL).returncode == 0; self.runs.mkdir(parents=True, exist_ok=True); SIGNS.mkdir(parents=True, exist_ok=True)
        try: self.at = float(json.loads(self.memory.read_text())["at"])
        except (OSError, ValueError, KeyError): self.at = 0.

    # ---- what the page asks for
    def now(self):
        return dict(busy=self.busy, moving=self.moving, job=self.job, text="Stopping" if self.busy and self.off.is_set() else self.text, bad=self.bad, steps=self.steps, ask=(SIGNS / "ready").exists() and not (SIGNS / "here").exists(), last=self.last, folded=self.folded, full=time.time() - self.at >= BREAK)

    def do(self, job):
        """job: open (nothing moves), start, restart -> False if something is going on"""
        with self.lock:
            if self.busy: return False
            self.busy, self.job, self.text, self.bad, self.steps = True, job, "", False, []; self.off.clear()
        threading.Thread(target=self.work, args=(job,), daemon=True).start(); return True

    def stop(self): (SIGNS / "stop").touch(); self.off.set()
    def here(self): (SIGNS / "here").touch()

    def really(self, yes, remark="started from the page"):
        """a person says whether all three cubes are in their bowls: the honest record of all real runs. Nobody said it: ?, which does not count as sorted"""
        L, self.last = self.last, None
        if L is None: return
        T = self.runs / "trials.csv"
        if not T.exists(): T.write_text("time,run,program_says,seconds,all_three_really_in,remark\n")
        with open(T, "a") as f: f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{L['run']},{L['says']},{L['seconds']},{'?' if yes is None else 'y' if yes else 'n'},{remark}\n")

    # ---- the work
    def work(self, job):
        try:
            full = job == "restart" or time.time() - self.at >= BREAK; [(SIGNS / n).unlink(missing_ok=True) for n in ("stop", "ready", "here")]
            if job != "open" and self.locked(): raise Bad(LOCKED)
            self.step("Hand camera", self.camera); self.step("Phone", lambda: self.phone(full)); self.step("Arm", lambda: self.arm(job != "open"))
            if full: self.remember()
            if job == "start": self.really(None); self.sort()
            else: self.text = LOCKED if self.locked() else "Ready" if self.folded else "Ready. The arm is not folded: Start folds it first"; self.bad = self.locked()
        except Off: self.bad = False; self.text = "Stopped" if self.folded else "Stopped. The arm holds where it is; Start folds it first"
        except Bad as e: self.text, self.bad = str(e), True
        except Exception as e: self.text, self.bad = f"{type(e).__name__}: {e}", True  # noqa: BLE001
        finally:
            [(SIGNS / n).unlink(missing_ok=True) for n in ("ready", "here")]; self.moving = False; self.busy = False; print(f"[page] {self.text}", flush=True)

    def locked(self): return (HAIKU / "logs/locked.txt").exists()
    def remember(self, at=None): self.at = time.time() if at is None else at; self.memory.write_text(json.dumps(dict(at=self.at)))

    def pause(self, s):
        if self.off.wait(s): raise Off

    def step(self, name, f):
        s = dict(name=name, ok=None); self.steps.append(s); self.text = f"{name}: checking"; print(f"[page] {name}", flush=True)
        try: f(); s["ok"] = True
        except BaseException: s["ok"] = False; raise

    def camera(self):
        """It is started once and then left alone: starting it is what makes it hang now and then, and only pulling its plug helps then (live/handcam.py). So one that sends pictures is not started anew"""
        from live import handcam as H
        t = time.time(); told = None
        while True:
            try: b = H.Board()
            except (OSError, ValueError): b = None
            if b is not None and H.alive(b):
                n = int(b.n[0]); self.pause(.4); s = int(b.n[1])
                if s == H.RUNS and int(b.n[0]) > n: self.bad = False; return
                if s in H.SAYS and s != told: self.text, self.bad, told = " ".join(H.SAYS[s].replace("->", "").split()) + " It goes on by itself then.", True, s
            elif self.keeper is None or self.keeper.poll() is not None:
                if time.time() - t > 40: raise Bad("The program for the hand camera does not start. See arms/handcam.txt")
                self.keeper = subprocess.Popen([*PY, "live/handcam.py"], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=open(ROOT / "arms/handcam.txt", "w"), stderr=subprocess.STDOUT, env={k: v for k, v in os.environ.items() if k != "HANDCAM_BOSS"})
            self.pause(.2)

    def sends(self, most, says=None):
        """do pictures come from the phone? Three in a row, then the stream is free again for robot.py"""
        from phone_feed import Feed
        f = Feed(); t = time.time()
        try:
            while time.time() - t < most:
                if f.n >= 3: return True
                if says: self.text = f"{says}, {time.time() - t:.0f} s"
                self.pause(.05)
            return False
        finally: f.over = True; f.join(6)

    def until(self, there, please, again=None):
        """waits for something only a person can do, and goes on by itself then"""
        while not there(): self.text, self.bad = please + ". It goes on by itself then.", True; again and again(); self.pause(1)
        self.bad = False

    def phone(self, full):
        if not full and self.sends(4): return
        self.text = "Phone: starting DroidCam anew"
        self.until(lambda: "\tdevice" in adb("devices"), "The phone is not connected. Plug in its USB cable and allow USB debugging on its screen", lambda: adb("reconnect", "offline"))
        app = next((x.split(":")[1].strip() for x in adb("shell", "pm", "list", "packages", "dev47apps").splitlines() if ":" in x), None)
        if app is None: raise Bad("DroidCam is not installed on the phone")
        for _ in range(2):          # without internet DroidCam first tries for about 28 s to reach its servers and sends nothing until then (29 Dec: first picture after 29.1 s). Starting it anew too early begins that again
            adb("shell", "input", "keyevent", "KEYCODE_WAKEUP"); self.until(lambda: "isKeyguardShowing=false" in adb("shell", "dumpsys", "window"), "The phone is locked. Unlock it"); self.text = "Phone: starting DroidCam anew"
            adb("shell", "am", "force-stop", app); self.pause(1); adb("shell", "monkey", "-p", app, "-c", "android.intent.category.LAUNCHER", "1"); self.pause(3)
            if self.sends(75, "Phone: DroidCam starts, this takes about 30 s"): self.pause(1); return
        raise Bad("The phone sends no pictures, also after DroidCam was started anew twice. Look at its screen, then press Restart all")

    def ask_arm(self):
        r = subprocess.run([*PY, "live/desk.py", "arm"], cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        try: return json.loads(r.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError): return dict(why=(r.stderr or r.stdout).strip()[-200:])

    def arm(self, may_move):
        a = self.ask_arm()
        if a.get("why"): raise Bad(f"The arm does not answer. Check its USB cable and its 12 V plug, then press Restart all ({a['why']})")
        if not a["volts_fit"]: raise Bad(f"The arm gets {a['volts']} V, which does not fit its motors. Check its power plug")
        self.folded = a["folded"] and not a["on"]
        if self.folded or not may_move: return
        self.folded = False; self.text = "Folding the arm: hands off"; out = self.follow([*PY, "rest.py", "--go"], HAIKU, self.runs / "fold.txt", self.stop_fold); self.folded = "all motors off" in out or "all motors are off" in out
        if self.off.is_set(): raise Off
        if not self.folded: raise Bad(LOCKED if self.locked() else "The arm did not fold: " + self.end_of(out))

    def stop_fold(self, p):          # again and again until it has ended: rest.py forgets orders that came before it listened
        try: (HAIKU / "logs/order.txt").write_text("stop")
        except OSError: pass

    def stop_sort(self, p):
        if (SIGNS / "ready").exists(): (SIGNS / "stop").touch()          # robot.py listens
        elif not getattr(p, "told", 0): p.told = time.time(); p.send_signal(signal.SIGINT)          # still preparing: no motor is on
        elif time.time() - p.told > 6: p.terminate()

    def follow(self, cmd, cwd, file, stop, say=None):
        """runs a program whose words go into a file, so that it does not depend on this one, and shows them here -> its words. Its keyboard is the Terminal's: SPACE there stops the arm too"""
        self.moving = say is None
        with open(file, "w") as f: self.child = p = subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, HANDCAM="1"))
        with open(file, errors="ignore") as f:
            while True:
                over = p.poll() is not None; t = f.read()
                if t: sys.stdout.write(t); sys.stdout.flush(); [say(x) for x in t.splitlines()] if say else None
                if over: break
                if self.off.is_set(): stop(p)
                time.sleep(.05)
        self.child = None; self.moving = False; return Path(file).read_text(errors="ignore")

    @staticmethod
    def end_of(out):
        """the last words of a program that say why it ended"""
        L = [x.strip() for x in out.splitlines() if x.strip()]; L = [x for x in L if not x.startswith(("Nothing was switched on", "WARNING"))]; return L[-1][:300] if L else "no reason given"

    def command(self): return [*PY, "live/robot.py", "--live", "--method", "full", "--seconds", "150", *(["--second"] if self.second else []), "--desk", str(SIGNS)]

    def sort(self):
        self.text = "Looking for the arm in the phone's picture"
        def say(x):
            for a, b in (("the arm is not seen clearly", "The phone does not see the arm clearly: please step out of its view"), ("looking for the phone from all sides", "The phone was moved: looking for its place, up to 2 minutes"), ("phone's place known", "Loading SAM"), ("The arm moves in", "The arm moves now: hands off"), ("raised and pulled back", "Sorting"), ("The arm folds now", "Folding: hands off"), ("The time is up: the arm lets go", "The time is up. Folding: hands off")):
                if a in x: self.text = b
            if "The arm moves in" in x: self.moving = True
        was = {p.name for p in self.runs.iterdir()}; out = self.follow(self.command(), ROOT, self.runs / "last.txt", self.stop_sort, say); new = sorted({p.name for p in self.runs.iterdir() if p.is_dir() and p.name[:4].isdigit()} - was); self.folded = "The arm is folded and all motors are off" in out; moved = "The arm moves in" in out
        if new: shutil.copy(self.runs / "last.txt", self.runs / new[-1] / "window.txt")
        if moved: self.remember()
        said = next((x for x in out.splitlines() if x.startswith(("SORTED", "NOT FINISHED"))), None)
        if new and said:
            try: s = json.loads(said[said.index("{"):])["seconds"]
            except (ValueError, KeyError): s = ""
            self.last = dict(run=new[-1], says=said.split("{")[0].strip(" .").replace(",", ";"), seconds=s)
        if self.locked(): raise Bad(LOCKED)
        if self.off.is_set() or "STOP KEY" in out: self.really(False, "stopped by a person"); self.text = "Stopped. The arm holds where it is; Start folds it first" if moved and not self.folded else "Stopped. The arm is folded" if moved else "Stopped. Nothing had moved"; return
        if said and self.folded: self.text = "Sorted" if said.startswith("SORTED") else "Not finished in time"; return
        if "no picture of the" in out: self.remember(0.)          # the next start does everything anew
        raise Bad(("Sorted, but the arm is not folded: " if said else "It did not start: " if not moved else "It ended early, the arm holds where it is: ") + self.end_of(out))

    def close(self):
        """the page's program ends: with Ctrl-C the arm's program got it as well and holds the arm; wait for its last words"""
        p = self.child
        if p is not None:
            try: p.wait(15)
            except subprocess.TimeoutExpired: pass
        self.really(None)
        if self.keeper is not None and self.keeper.poll() is None: self.keeper.terminate()


def arm():
    """motors only: nothing is sent to them"""
    import numpy as np
    import server as V
    try:
        src = V.RealArm(armfile.ARM["port"], "motors", None, None)
        try: x = src.sensors(); on = [j for j, v in src.torque().items() if v]
        finally: src.close()
        lo, hi = V.GuardLimits.load(armfile.DIR / "limits.toml").volts; return dict(volts=round(float(x.volt.min()), 1), volts_fit=bool(lo < x.volt.min() and x.volt.max() < hi), on=on, folded=bool(np.abs(x.pos[:5] - armfile.REST_READING).max() < NEAR), warm=float(x.temp.max()))
    except (Exception, SystemExit) as e: return dict(why=f"{type(e).__name__}: {str(e).strip()[:160]}")  # noqa: BLE001


if __name__ == "__main__" and sys.argv[1:] == ["arm"]:
    sys.path[0] = str(ROOT / "programs/real_tower"); print(json.dumps(arm()))
