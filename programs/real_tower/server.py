"""Tower test on the real SO-101. Runs on the laptop the arm is plugged into and offers the same ./robot commands as the simulated episodes.

  python server.py --source arm                       DRY RUN: reads arm and camera, plans, prints, sends nothing, torque switch untouched
  python server.py --source recording --folder DIR    DRY RUN on a saved picture and joint reading
  python server.py --source sim --live --yes          rehearsal on the simulated arm
  python server.py --source arm --live --stage air    REAL MOTION. Asks for the typed go-ahead first.

Stages: air = free-air moves above 100 mm, no gripping | pick = one block, up and back down | tower = everything.
Keys in this window: SPACE or ESC = stop and hold | r = clear a stop | y/n = allow a move | q = finish (park, then limp).
"""
import argparse
import base64
import json
import os
import secrets
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import blocks as BK
from arm_model import HERE, OFFSET_V3, REF, ArmModel, gap_of, jaw_rad, reading_of
from drivers import KIT, Lost, RealArm, Recording, SimArm, save_recording
from guarded import GuardedArm, GuardLimits, Rejected
from motion import Mover, Refused, StopKey

OPEN = .070
ROOM = (.010, .006, .003) # m: wanted gap between the open hand and the other blocks while gripping, best first. Places are only known to about 5 mm
NEAR = .012             # m: above this height the held block cannot be touching what is under it
HIGH = .015             # m: from higher than this the fingers do not let go
SNAP = 12                # pixels: a pointing-model pixel this close to a block's outline still means that block
LANDED = 8.             # mm: farther than this from the grip position means something is in the way
HOME = np.radians([0, -60, 60, 40, -90.])               # raised and pulled back: does not hide the table from the phone
STAGES = dict(air=dict(z=.10, acts=("move", "home", "grip")), pick=dict(z=None, acts=("move", "home", "grip", "grasp")), tower=dict(z=None, acts=("move", "home", "grip", "grasp")))
TASK = "Build one tower from the three blocks: green at the bottom, red in the middle, blue on top."
mm = lambda v: 1e3 * float(v)


class Bad(Exception): """told to the model as an error; nothing moved"""


def font():
    for f in ("/System/Library/Fonts/Helvetica.ttc", "C:/Windows/Fonts/arial.ttf"):
        if Path(f).exists(): return ImageFont.truetype(f, 15)
    return ImageFont.load_default()


class Episode:
    def __init__(self, arm, camera, table_z, seg=None, molmo=None, dry=True, speed=15., stage="tower", approve=None, stop=None, out=None, say=print, judge=None, molmo_token=""):
        self.molmo_token = molmo_token
        self.arm, self.seg, self.molmo, self.stage, self.dry, self.say, self.judge = arm, seg, molmo, stage, dry, say, judge
        self.cam = BK.Cam(camera); self.k = ArmModel(table_z, camera.get("joint_offset_deg", OFFSET_V3)[:5], phone=self.cam.t); self.tz = self.k.tz; self.mv = Mover(arm, self.k, speed, dry, approve, stop, say); self.F = font()
        self.out = Path(out or HERE / "logs" / time.strftime("%m%d_%H%M%S")); self.out.mkdir(parents=True, exist_ok=True); self.world, self.mem, self.held, self.count = {}, [], None, 0; self.n = self.acts = 0; self.checks = 0; self.over = False; self.files = {}; self.log = open(self.out / "log.jsonl", "a"); self.t0 = time.time(); self.picked = 0
        from robust.calib_cam import ArmSil
        self.sil = ArmSil(); self.camera = camera

    # ---------------------------------------------------------------- seeing
    def arm_mask(self, grow=7):
        """where the arm covers the picture, from its joint readings"""
        r = self.arm.read(); q = np.r_[self.k.model(r), jaw_rad(r[5])]; c = self.camera; return cv2.dilate(self.sil.render(q, np.asarray(c["R"]), np.asarray(c["t"]), c["f"]).astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0

    def see(self):
        """Looks at the table and updates the list of blocks. Blocks hidden by the arm keep their last place."""
        rgb = self.arm.frame("top"); am = self.arm_mask(); M = BK.detector_masks(self.seg, rgb, am) if self.seg else BK.colour_masks(rgb, am); B = BK.look_at(self.cam, rgb, M, self.tz, am, self.mem); self.rgb, self.am, self.masks = rgb, am, M
        for o in self.world.values(): o["now"] = False
        known = dict(self.world, **({"held": dict(self.held["block"], xy=self.held_pose()[0][:2, 3])} if self.held else {})); who = self.pair(B, known)
        for b in B:
            old = who.get(id(b))
            if old == "held": continue                                                                   # what the hand holds is followed by the joints
            if old and self.world[old].get("imagined"): continue                                         # dry run: this block was "moved" already
            if not old: self.count += 1; old = f"block{self.count}"
            was = self.world.get(old)
            if was and was["clean"] and not b["clean"] and np.linalg.norm(was["xy"] - b["xy"]) < .05 and BK.still_fits(self.cam, was, b): b = dict(b, **{k: was[k] for k in ("xy", "yaw", "size", "z0", "on", "clean", "doubt")})   # now half hidden, but nothing says it moved
            b["name"], b["now"] = old, True; self.world[old] = b
            if b["clean"] and b["seen"] > .8 and b["on"] is None and not any(np.linalg.norm(o["colour"] - b["colour"]) < 14 for o in self.mem): self.mem.append(dict(colour=b["colour"], size=b["size"]))
        return B

    @staticmethod
    def pair(B, known):
        """which seen block is which known one: by colour, and by place between equal colours; each used once"""
        from scipy.optimize import linear_sum_assignment
        N = list(known)
        if not B or not N: return {}
        D = np.array([[np.linalg.norm(b["colour"] - known[n]["colour"]) for n in N] for b in B]); M = np.array([[min(8, 60 * np.linalg.norm(b["xy"] - known[n]["xy"])) for n in N] for b in B]); i, j = linear_sum_assignment(np.where(D < 14, D + M, 1e3))
        return {id(B[a]): N[c] for a, c in zip(i, j) if D[a, c] < 14}

    def obstacles(self): return {k: dict(pos=np.r_[b["xy"], b["z0"] + b["size"][2] / 2], yaw=b["yaw"], size=b["size"]) for k, b in self.world.items()}

    def under(self, u, v):
        for b in self.world.values():
            if b.get("now") and not b.get("imagined") and 0 <= int(v) < 480 and 0 <= int(u) < 640 and b["mask"][int(v), int(u)]: return b
        return None

    def look(self, cam, box=None):
        rgb = self.arm.frame(cam); H, W = rgb.shape[:2]; I = Image.fromarray(rgb); x0, y0, x1, y1 = box or (0, 0, W, H); x0, x1 = sorted((max(0, x0), min(W, x1))); y0, y1 = sorted((max(0, y0), min(H, y1)))
        if x1 - x0 < 20 or y1 - y0 < 20: raise Bad("crop too small")
        k = min(1200 / (x1 - x0), 860 / (y1 - y0)); I = I.crop((x0, y0, x1, y1)).resize((int((x1 - x0) * k), int((y1 - y0) * k)), 3); C = Image.new("RGB", (I.width + 50, I.height + 24), "white"); C.paste(I, (50, 24)); D = ImageDraw.Draw(C); st = [t for t in (5, 10, 20, 50, 100, 200) if t * k >= 70][0]
        for u in range(int(np.ceil(x0 / st) * st), int(x1) + 1, st): x = 50 + (u - x0) * k; D.line([x, 16, x, 24], fill="black"); D.text((x - 12, 0), str(u), fill="black", font=self.F); [D.point((x, y), fill="white") for y in range(24, C.height, 6)]
        for w in range(int(np.ceil(y0 / st) * st), int(y1) + 1, st): y = 24 + (w - y0) * k; D.line([42, y, 50, y], fill="black"); D.text((4, y - 8), str(w), fill="black", font=self.F); [D.point((x, y), fill="white") for x in range(50, C.width, 6)]
        f = self.save(C); return f"saved {f} (Read it). The numbers on its edges are the pixel coordinates (u across, v down) to use in commands." + ("" if cam == "top" else " These are wrist pixels: they cannot be used in commands.")

    def save(self, I):
        self.n += 1; f = f"view{self.n:03d}.png"; I.save(self.out / f); self.files[f] = (self.out / f).read_bytes(); return f

    def point(self, u, v):
        if not (0 <= u < 640 and 0 <= v < 480): raise Bad("pixel outside the 640x480 picture")
        if self.am[int(v), int(u)]: return f"({u:.0f},{v:.0f}): this pixel is on the robot itself"
        b = self.under(u, v)
        if b is None:
            P = self.cam.on_plane(u, v, self.tz); return f"({u:.0f},{v:.0f}): " + ("above the table edge, nothing measured there" if P is None or np.linalg.norm(P[:2]) > .7 else f"x={mm(P[0]):.0f} y={mm(P[1]):.0f} z=0 mm if this is the bare table (no block was recognised at this pixel)")
        w, d, h = b["size"]; top = b["z0"] + h - self.tz; s = f"({u:.0f},{v:.0f}): a block, middle x={mm(b['xy'][0]):.0f} y={mm(b['xy'][1]):.0f}, about {mm(max(w, d)):.0f} x {mm(min(w, d)):.0f} mm and {mm(h):.0f} mm high, bottom at z={mm(b['z0'] - self.tz):.0f}, top at z={mm(top):.0f} mm, sides along heading {np.degrees(b['yaw']) % 90:.0f} deg; it stands on " + ("the table" if b["on"] is None else "another block")
        if b["on"] is not None: e = 1e3 * (b["xy"] - b["on"]["xy"]); s += f", its middle is {np.hypot(*e):.0f} mm beside the middle of the lower one ({abs(e[0]):.0f} {'farther' if e[0] > 0 else 'nearer'}, {abs(e[1]):.0f} {'left' if e[1] > 0 else 'right'})"
        return s + ("" if b["clean"] else ". WARNING: its outline does not fit an upright block well (half hidden, tilted, or a wrong outline), so these numbers may be wrong")

    def find(self, a):
        box = None
        if len(a) >= 5 and all(x.lstrip("-").replace(".", "").isdigit() for x in a[-4:]): box = [int(float(x)) for x in a[-4:]]; a = a[:-4]
        d = " ".join(a).strip()
        if not d: raise Bad("say what to find")
        self.see(); im, x0, y0, k = self.rgb, 0, 0, 1.
        if box: x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(640, box[2]), min(480, box[3]); k = min(640 / (x1 - x0), 480 / (y1 - y0)) * 1.5; im = np.asarray(Image.fromarray(im[y0:y1, x0:x1]).resize((int((x1 - x0) * k), int((y1 - y0) * k)), 3))
        if self.molmo:                                            # agent/molmo_server.py
            who = "Molmo"; pts = self.ask_molmo(im, d)
        elif self.seg: who = "the detector"; pts = [np.argwhere(m).mean(0)[::-1] for _, m in sorted(self.seg(im, (d,))[d], key=lambda o: -o[0])[:4]]
        else: raise Bad("find needs the detector or the pointing model, and neither is connected. Look yourself")
        if not len(pts): return f'{who} found nothing for "{d}". Describe it by colour and shape, or look yourself.'
        I = Image.fromarray(self.rgb); D = ImageDraw.Draw(I); out = []
        for i, p in enumerate(pts[:8]): u, v = self.snap(x0 + p[0] / k, y0 + p[1] / k); D.line([u - 10, v, u + 10, v], fill="magenta", width=2); D.line([u, v - 10, u, v + 10], fill="magenta", width=2); D.text((u + 8, v - 18), str(i + 1), fill="magenta", font=self.F); out.append(self.point(u, v))
        return f'"{d}": {who} gave {len(pts)} point(s), marked with a cross in {self.save(I)}\n' + "\n".join(out)

    def ask_molmo(self, im, d):
        """words -> pixels in im, from the pointing model on the Mac"""
        ok, png = cv2.imencode(".png", im[..., ::-1]); q = urllib.request.Request(self.molmo.rstrip("/") + "/point", data=json.dumps(dict(image=base64.b64encode(png.tobytes()).decode(), prompt=f"Point to {d.rstrip('.?')}.")).encode(), headers={"Content-Type": "application/json", **({"X-Token": self.molmo_token} if self.molmo_token else {})})
        try:
            with urllib.request.urlopen(q, timeout=60) as r: return json.loads(r.read()).get("points") or []
        except urllib.error.HTTPError as e: raise Bad("the pointing model refused the token. The person must start it with the same token as the detector. Look yourself: look top, then point" if e.code == 403 else f"the pointing model failed (code {e.code}). Look yourself: look top, then point") from None
        except (OSError, ValueError): raise Bad("the pointing model does not answer. Look yourself: look top, then point") from None

    def snap(self, u, v):
        """a pixel just beside a block's outline is moved onto that block; any other pixel stays as it is"""
        u, v = float(np.clip(u, 0, 639)), float(np.clip(v, 0, 479))
        if self.am[int(v), int(u)] or self.under(u, v) is not None: return u, v
        best = None
        for b in self.world.values():
            if not b.get("now") or b.get("imagined"): continue
            y, x = np.nonzero(b["mask"]); i = int(np.argmin((x - u) ** 2 + (y - v) ** 2)); e = float(np.hypot(x[i] - u, y[i] - v))
            if best is None or e < best[0]: best = (e, float(x[i]), float(y[i]))
        return best[1:] if best and best[0] <= SNAP else (u, v)

    # ---------------------------------------------------------------- the hand
    def T(self, q=None): P, R = self.k.fk(self.mv.now() if q is None else q); T = np.eye(4); T[:3, :3] = R; T[:3, 3] = P; return T

    def pose_txt(self):
        P, p, t = self.k.pose(self.mv.now()); return f"hand at x={mm(P[0]):.0f} y={mm(P[1]):.0f} z={mm(P[2] - self.tz):.0f} mm, pitch {p:.0f} turn {t:.0f}, fingers about {mm(gap_of(self.mv.grip_reading())):.0f} mm apart"

    def held_pose(self):
        B = self.T() @ self.held["H"]; w, d, h = self.held["block"]["size"]; bottom = B[:3, 3] - B[:3, 2] * h / 2; low = (B[:3, 3] + (B[:3, :3] @ (BK.SGN * [w, d, h] - [0, 0, h / 2]).T).T)[:, 2].min(); return B, bottom, low

    def held_txt(self):
        if not self.held: return ""
        if not self.mv.grasping(): self.lose(); return " The fingers are now closed on nothing: what they held is gone."
        B, b, low = self.held_pose(); g = self.k.pose(self.mv.now())[0]; e = 1e3 * (b - g); f = lambda v, p, n: f"{abs(v):.0f} mm {p if v > 0 else n}"
        air = mm(self.air()); on = "the block" if self.under_held() > self.tz + .005 else "the table"
        return f"\nHeld thing (worked out from the grip and the joints, NOT seen): the middle of its underside is at x={mm(b[0]):.0f} y={mm(b[1]):.0f} z={mm(b[2] - self.tz):.0f} mm, that is {f(e[0], 'farther', 'nearer')} (x) and {f(e[1], 'left', 'right')} (y) of the hand; tilted {np.degrees(np.arccos(np.clip(B[2, 2], -1, 1))):.0f} deg; its lowest part is at z={mm(low - self.tz):.0f} mm, " + (f"{air:.0f} mm of air above {on} below it: do not let go here." if air > 1e3 * HIGH else f"about {max(air, 0):.0f} mm above {on} below it.")

    def lose(self):
        """it fell: remembered at its old place until the camera sees it again"""
        b = dict(self.held["block"], now=False); self.world[self.held["name"]] = b; self.held = None; self.k.set_held()

    def release(self):
        """The held block becomes part of the world again, where the joints say it is, until the camera sees it."""
        B, b, _ = self.held_pose(); k = self.held["name"]; old = self.held["block"]; z = max(b[2], self.tz); sup = [o for o in self.world.values() if np.linalg.norm(o["xy"] - B[:2, 3]) < .03]; z = max([o["z0"] + o["size"][2] for o in sup] + [self.tz])
        new = dict(old, xy=B[:2, 3].copy(), yaw=float(np.arctan2(B[1, 0], B[0, 0])), z0=z, on=sup[-1] if sup else None, imagined=self.dry, now=False); self.lose(); self.world[k] = new

    def set_down(self):
        """Before the fingers open: bring the held block down the last few mm until it stands. Let go in the air, the opening finger drags it sideways as it drops."""
        gap = self.air(); goal = self.under_held()
        if gap > HIGH: raise Bad(f"not let go: the held thing hangs {mm(gap):.0f} mm above what is below it and would fall. Lower it first (its lowest part to within 5 mm). To drop it on purpose: grip open drop")
        P, p, t = self.k.pose(self.mv.q); allow = tuple(self.near(P)); trim = self.mv.trim.copy()
        for past in (.0035, .002, .0):                               # a little past the worked-out height, which is only good to a few mm
            if gap + past < .001: break
            L, ok = self.k.line(self.mv.q, (P - [0, 0, gap + past], p, t))
            if not ok: continue
            try: r = self.mv.play(L, "set it down", allow, slow=.4) or self.mv.feel(lambda: self.held_pose()[2], goal - past)
            except Refused as e:
                if "person" in str(e) or "LOST" in str(e): raise
                continue
            return self.mv.relax(trim) if r in (None, "touch") else r
        return None

    def step_clear(self):
        """After letting go: the fixed finger still leans on the block and would drag it along on the way up. Move it off, so the block stands in the middle of the open fingers."""
        P, p, t = self.k.pose(self.mv.q); y = self.k.fk(self.mv.q)[1][:, 1] * [1, 1, 0]; allow = tuple(self.near(P))
        for d in (.010, .006):
            L, ok = self.k.line(self.mv.q, (P - d * y / np.linalg.norm(y), p, t))
            if not ok: continue
            try: return self.mv.play(L, "off the block", allow, slow=.5)
            except Refused as e:
                if "person" in str(e) or "LOST" in str(e): raise
        return None

    def health_txt(self):
        if self.dry: return ""
        h = self.arm.health(); hot = max(h["temperature_c"].items(), key=lambda o: o[1]); return f"\nmotors: {h['state']}" + (f" ({h['reason']})" if h["reason"] else "") + f", warmest {hot[0]} {hot[1]} C, {h['voltage']} V"

    def zmin(self): return STAGES[self.stage]["z"]

    # ---------------------------------------------------------------- moving
    def route(self, T1, allow=()):
        """straight line, else over the top. -> list of paths, or None"""
        P, p, t = T1; q0 = self.mv.q; L, ok = self.k.line(q0, T1); why = "it is out of reach"
        if ok:
            try: self.mv.check(L, None, allow, self.zmin()); return L, None
            except Refused as e: why = str(e)
        q, _, _, ok = self.k.solve(P, p, t, q0, seeds=8)
        if not ok: return None, "out of reach at this hand angle"
        for up in (None, .05, .09, .13):
            W = [q0, q]
            if up:
                A, pa, ta = self.k.pose(q0); a, _, _, oa = self.k.solve(A + [0, 0, up], pa, ta, q0, seeds=2)
                if not oa: a, _, _, oa = self.k.solve(A + [0, 0, up], 60, ta, q0, seeds=3)
                b, _, _, ob = self.k.solve(np.asarray(P) + [0, 0, up], p, t, q, seeds=2)
                if not ob: b, _, _, ob = self.k.solve(np.asarray(P) + [0, 0, up], 60, t, q, seeds=3)
                if not (oa and ob): continue
                W = [q0, a, b, q]
            L = [x + (y - x) * i / 10 for x, y in zip(W[:-1], W[1:]) for i in range(1, 11)]
            try: self.mv.check(L, None, allow, self.zmin()); return L, None
            except Refused as e: why = str(e)
        return None, why

    def go(self, T1, what, allow=(), slow=1.):
        L, why = self.route(T1, allow)
        if L is None: raise Bad(why)
        r = self.mv.play(L, what, allow, slow=slow, z_min=self.zmin()) or self.mv.settle()
        if r: raise Bad(r + ". " + self.pose_txt())

    def under_held(self):
        """height (base frame) of what stands below the held block: another block or the table"""
        c = self.held_pose()[0][:2, 3]; return max([o["z0"] + o["size"][2] for o in self.world.values() if np.linalg.norm(o["xy"] - c) < .03] + [self.tz])

    def air(self): return self.held_pose()[2] - self.under_held()

    def lower(self, T1, what, allow):
        """Lowers a held block. High up like any other move, with the servos' lag corrected; the last bit by feel. -> "touch" or None"""
        P, p, t = T1; H = self.held; q = self.mv.q.copy(); self.mv.q = self.k.solve(P, p, t, q, seeds=2)[0]; T = np.eye(4); T[:3, 3], T[:3, :3] = self.k.fk(self.mv.q); self.mv.q = q
        B = T @ H["H"]; w, d, h = H["block"]["size"]; low = (B[:3, 3] + (B[:3, :3] @ (BK.SGN * [w, d, h] - [0, 0, h / 2]).T).T)[:, 2].min(); top = max([o["z0"] + o["size"][2] for o in self.world.values() if np.linalg.norm(o["xy"] - B[:2, 3]) < .03] + [self.tz]); up = NEAR - (low - top)
        if up <= 0: self.go(T1, what, allow, slow=.5); return None
        if self.held_pose()[2] - low > up + .003: self.go((P + [0, 0, up], p, t), what + ", first part", allow, slow=.5)
        trim = self.mv.trim.copy(); L, ok = self.k.line(self.mv.q, (P, p, t))
        if not ok: raise Bad("cannot lower it straight down from here. " + self.pose_txt())
        r = self.mv.play(L, what + ", last part", allow, slow=.4, z_min=self.zmin()) or self.mv.feel(lambda: self.held_pose()[2], low)
        if r == "touch": r = self.mv.relax(trim) or r                         # stop pressing, else the hand jumps when it lets go
        if r and r != "touch": raise Bad(r + ". " + self.pose_txt())
        return r

    def move(self, x, y, z, ang=None):
        P = np.array([x, y, z]) / 1e3 + [0, 0, self.tz]; cur = self.k.pose(self.mv.q); note = ""; best = None
        if z < 12: raise Bad("z too low: the fingertips would hit the table (minimum 12)")
        opts = [ang] if ang else [(cur[1] + a, cur[2] + b) for a, b in sorted(((a, b) for a in range(-60, 61, 10) for b in (0, -15, 15, -30, 30, -60, 60)), key=lambda c: abs(c[0]) + .4 * abs(c[1])) if 20 <= cur[1] + a <= 92]
        allow = tuple(self.near(P)); why = "out of reach"
        for p, t in opts[:40]:
            if not self.k.solve(P, p, t, self.mv.q, seeds=1)[3]: continue
            L, w = self.route((P, p, t), allow)
            if L is not None: best = (p, t); break
            why = w if "reach" not in w else why
        if best is None:
            ok = [f"pitch {p} turn {t}" for p in (90, 75, 60, 45, 30) for t in (180, -90, 135) if self.k.solve(P, p, t, self.mv.q, seeds=2)[3]]; raise Bad(f"cannot go there: {why}. The arm did not move. " + ("Hand angles that reach it: " + "; ".join(ok[:8]) if ok else "No hand angle reaches this position."))
        if not ang and abs(best[0] - cur[1]) > 3: note = f" (to reach it the hand had to tilt from pitch {cur[1]:.0f} to {best[0]:.0f}, so a held object tilts too)"
        what = f"move to {x:.0f} {y:.0f} {z:.0f}"; r = self.lower((P, *best), what, allow) if self.held is not None and P[2] < cur[0][2] - .004 else self.go((P, *best), what, allow); e = mm(np.linalg.norm(self.k.pose(self.mv.now())[0] - P))
        down = r == "touch" and mm(self.air()) < 1e3 * NEAR
        s = "moved. " if r is None and e < 7 else f"moved, but it ended {e:.0f} mm from there. " if r is None else f"moved, and the held thing has touched down ({e:.0f} mm before the target). If its middle (below) is within about 6 mm of where it should be: let go. If not, lift it, correct, and lower again. " if down else f"stopped {e:.0f} mm short: the held thing touches something it should not. Lift it straight up and look. "; return s + self.pose_txt() + note + self.held_txt()

    def near(self, P): return [k for k, b in self.world.items() if np.linalg.norm(b["xy"] - P[:2]) < .032]

    def stackable(self, b, P, pitch, turn):
        """can this grip also set the block, upright, on the highest other block?"""
        O = [o for k, o in self.world.items() if k != b["name"]]
        if not O: return True
        o = max(O, key=lambda o: o["z0"] + o["size"][2]); return self.k.solve(np.r_[o["xy"], o["z0"] + o["size"][2] + P[2] - b["z0"] + .032], pitch, turn, HOME, seeds=3)[3]

    def grasp(self, u, v, want=75, lift=60):
        if self.held: raise Bad("the hand already holds something. Put it down first")
        self.see(); b = self.under(u, v)
        if b is None: raise Bad("that pixel is not on a block this program recognises. Look again and aim at the middle of a side or top face")
        if not b["clean"]: raise Bad("too little of that block's outline is visible to measure it safely (hidden by the arm or another block, or tilted). Move the arm away from in front of it (home, or for example move 200 -150 130 or move 200 150 130), then try again")
        name = b["name"]; w, d, h = b["size"]; c = np.r_[b["xy"], b["z0"]]; az = np.arctan2(c[1] - self.k.pan[1], c[0] - self.k.pan[0]); top = b["z0"] + h; C, rej = [], {}; self.k.set_obstacles(self.obstacles()); no = lambda t: rej.__setitem__(t, rej.get(t, 0) + 1)
        if any(o.get("on") is not None and np.linalg.norm(o["xy"] - b["xy"]) < .03 and o["z0"] > b["z0"] + .01 for o in self.world.values()): raise Bad("another block stands on that one")
        for pitch in (90, 80, 75, 70, 60, 50, 40):
            for turn in range(-180, 180, 6):
                R = self.k.R(pitch, turn, az); y, a = R[:, 1], R[:, 2]; yh = np.arctan2(y[1], y[0]); m = (yh - b["yaw"] + np.pi / 4) % (np.pi / 2) - np.pi / 4; wide = w if abs(np.cos(yh - b["yaw"])) > .7 else d
                if abs(m) > np.radians(24) or abs(y[2]) > .35: continue
                if wide > .052: no("too wide for the fingers"); continue
                C.append((abs(np.degrees(m)) / 10 + abs(y[2]) * 5 + abs(pitch - want) / 25, pitch, turn, wide, y, a, m))
        C.sort(key=lambda o: o[0]); opening, t0, good = OPEN, time.time(), []
        def place(wide, y, a, side): P = np.r_[c[:2], max(top - .022, self.tz + .014)]; return P + y * [1, 1, 0] / np.hypot(*y[:2]) * (-(wide / 2 + side) + REF)
        for sc, pitch, turn, wide, y, a, m in C:                  # grips that can also be set down upright on the other blocks come first
            if time.time() - t0 > 6: good.append((sc + 6, pitch, turn, wide, y, a, m)); continue
            P = place(wide, y, a, .010)
            if not self.k.solve(P, pitch, turn, HOME, seeds=2)[3]: no("out of reach"); continue
            good.append((sc + (0 if self.stackable(b, P, pitch, turn) else 5), pitch, turn, wide, y, a, m))
        good.sort(key=lambda o: o[0]); jaw = jaw_rad(100 * (np.interp(opening, *self._jaw()) + .17453) / 1.91986); L0 = None
        usual = self.mv.L
        try:
            for room, (sc, pitch, turn, wide, y, a, m), side in ((n, g, s) for n in ROOM for g in good[:30] for s in (.010, .006, .014)):
                if room != ROOM[-1] and time.time() - t0 > 14: continue     # do not search for the roomy grips for ever
                self.mv.L = type("Room", (usual,), dict(block=room))
                P = place(wide, y, a, side); pre = P - a * .055; q1, _, _, ok = self.k.solve(pre, pitch, turn, HOME, seeds=4)
                if not ok: no("out of reach"); continue
                if not self.k.solve(P + [0, 0, .07], pitch, turn, q1, seeds=2)[3] and not self.k.solve(P + [0, 0, .05], pitch - 10, turn, q1, seeds=2)[3]: no("could not lift it at this hand angle"); continue
                L, ok = self.k.line(q1, (P, pitch, turn))
                if not ok: no("out of reach"); continue
                try: self.mv.check([q1] + L, jaw, (), start=False, target=name)
                except Refused as e: no(str(e)); continue
                r = None if abs(self.mv.g - reading_of(opening)) < 2 else self.mv.grip(opening)      # already open: do not ask for it again
                if r: raise Bad(r)
                L0, why = self.route((pre, pitch, turn))
                if L0 is None: no(why); continue
                break
            else: raise Bad("no safe way to grip that block. Reasons over the tried approaches: " + ", ".join(f"{k} x{n}" for k, n in sorted(rej.items(), key=lambda o: -o[1])[:3]) + ". Nothing was gripped.")
        finally: self.mv.L = usual
        r = self.mv.play(L0, "above the block") or self.mv.settle()
        if r: raise Bad(r)
        above, trim = self.mv.q.copy(), self.mv.trim.copy(); L, ok = self.k.line(self.mv.q, (P, pitch, turn)); r = self.mv.play(L, "down to the block", slow=.6, target=name)
        if r: raise Bad(r + " on the way down. Send the arm home and look again")
        r = self.mv.settle(); short = 0. if self.dry else mm(np.linalg.norm(self.k.pose(self.mv.now())[0] - P))
        if r or short > LANDED: self.back_off(L, above, trim, name, f"the hand stopped {short:.0f} mm away from the grip position: a finger probably came down on the block, so its measured place is a little off" if short > LANDED else r)
        r = self.mv.grip(close=True)
        if r: raise Bad(r)
        if not self.dry: self.mv.hold(.3)
        if not self.mv.grasping(): return "the fingers closed completely: probably holding NOTHING. " + self.pose_txt()
        T = self.T(); B = np.eye(4); yaw = b["yaw"] + m; B[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]; B[:3, 3] = [*b["xy"], b["z0"] + h / 2]; H = np.linalg.inv(T) @ B; H[1, 3] = wide / 2 if self.dry is False else H[1, 3] - side   # the closing finger pushes the block against the fixed one
        self.held = dict(H=H, block=b, name=name); self.world.pop(name); self.k.set_held(H, b["size"]); self.k.set_obstacles(self.obstacles()); z = self.k.pose(self.mv.now())[0][2] - self.tz; self.picked += 1
        if lift > 0:
            P1, p1, t1 = self.k.pose(self.mv.q); sup = tuple(k for k, o in self.world.items() if np.linalg.norm(o["xy"] - b["xy"]) < .03); done = False
            for dp in (0, -10, 10, -20):
                L, ok = self.k.line(self.mv.q, (P1 + [0, 0, lift / 1e3], p1 + dp, t1))
                if not ok: continue
                try: r = self.mv.play(L, "lift", sup, slow=.7) or self.mv.settle(); done = True; break
                except Refused as e:
                    if "person" in str(e) or "LOST" in str(e): raise
            if r: raise Bad(r)
            if not done: return "gripped, but could not lift straight up from here. " + self.pose_txt() + self.held_txt()
        if not self.mv.grasping(): self.lose(); return "it slipped out of the fingers while lifting. " + self.pose_txt()
        return ("(dry run, assumed) " if self.dry else "") + f"gripped{f' and lifted {lift:.0f} mm' if lift else ''}: the fingers are held open by something. Hand height when it gripped: z={mm(z):.0f} mm. Now " + self.pose_txt() + self.held_txt()

    def back_off(self, L, above, trim, name, why):
        """the hand did not arrive at the grip position: stop pressing, go back up the same way, and say so. Always raises."""
        if self.stop_hit(): raise Bad(why)
        r = self.mv.relax(trim)
        if not r:
            try: r = self.mv.play(list(L[:-1][::-1]) + [above], "back up", (name,), slow=.6) or self.mv.settle()
            except Refused as e: r = str(e)
        raise Bad(f"{why}. Nothing was gripped. " + (f"Moving back up did not work either: {r}. " if r else "The hand has moved back up. ") + "The block may have been pushed: send the arm home, look again, then try another PITCH. " + self.pose_txt())

    def stop_hit(self): return self.mv.stop.hit.is_set() or (not self.dry and self.arm.frozen())

    def _jaw(self):
        from arm_model import JAW
        return JAW[:, 1], JAW[:, 0]

    def home(self):
        P, p, t = self.k.pose(self.mv.q); near = tuple(self.near(P))
        for up in (.08, .05, .03):
            if P[2] - self.tz + up > .2: continue
            L, ok = self.k.line(self.mv.q, (P + [0, 0, up], p, t))
            if ok:
                try: self.mv.play(L, "straight up", near, slow=.7, z_min=self.zmin()); break
                except Refused as e:
                    if "person" in str(e) or "LOST" in str(e): raise
        r = self.joint_go(HOME, "to the raised home pose")
        if r: raise Bad(r)
        return "raised and pulled back, out of the camera's way. " + self.pose_txt() + self.held_txt()

    def joint_go(self, q1, what):
        q0 = self.mv.q; mids = [None] + [np.r_[q0[0], HOME[1:4], q0[4]], np.r_[q1[0], HOME[1:4], q1[4]]]; why = ""
        for W in ([q0, q1], [q0, mids[1], q1], [q0, mids[1], mids[2], q1]):
            L = [a + (b - a) * i / 10 for a, b in zip(W[:-1], W[1:]) for i in range(1, 11)]
            try: return self.mv.play(L, what, z_min=self.zmin()) or self.mv.settle()
            except Refused as e:
                why = str(e)
                if "person" in why or "LOST" in why: raise
        raise Bad("cannot go there safely: " + why)

    # ---------------------------------------------------------------- commands
    def cmd(self, a):
        if self.over: return "The episode is over. Stop now and reply."
        c, z = a[0], a[1:]; self.k.set_obstacles(self.obstacles())
        if c in ("move", "grip", "home", "grasp"):
            if c not in STAGES[self.stage]["acts"]: raise Bad(f"'{c}' is switched off in the test stage '{self.stage}'")
            if c == "grasp" and self.stage == "pick" and self.picked: raise Bad("this test stage allows one pick only")
            if self.acts >= 80: self.over = True; return "Action budget of 80 used up. The episode is over. Stop now and reply."
            if not self.dry and self.arm.frozen(): raise Bad(f"the safety guard has locked the arm: {self.arm.state()[1]}. Only the person at the arm can clear this. Stop now and reply.")
            self.acts += 1
        n = [float(x) for x in z] if c in ("point", "move", "grasp") else []
        if c == "look":
            if not z or z[0] not in ("top", "wrist"): raise Bad("camera must be top or wrist")
            return self.look(z[0], [int(float(x)) for x in z[1:5]] if len(z) >= 5 else None)
        if c == "point": self.see(); return "\n".join(self.point(n[i], n[i + 1]) for i in range(0, len(n) - 1, 2))
        if c == "find": return self.find(z)
        if c == "state": return self.pose_txt() + self.held_txt() + self.health_txt() + f"\nactions used {self.acts} of 80" + ("\nDRY RUN: nothing is sent to the arm" if self.dry else "")
        if c == "move": return self.move(*n[:3], ang=(n[3], n[4]) if len(n) >= 5 else (n[3], self.k.pose(self.mv.q)[2]) if len(n) == 4 else None)
        if c == "grasp": return self.grasp(*n[:4])
        if c == "home": return self.home()
        if c == "grip":
            if z[0] == "close": r = self.mv.grip(close=True)
            else:
                g = OPEN if z[0] == "open" else float(np.clip(float(z[0]) / 1e3, 0, OPEN)); had = self.held is not None; r = self.set_down() if had and z[-1] != "drop" else None
                if r: raise Bad(r)
                r = self.mv.grip(g)
                if self.held and r is None: self.release(); self.k.set_obstacles(self.obstacles())
                if had and r is None and g >= OPEN: r = self.step_clear()
            if r: raise Bad(r)
            return ("let go. " if z[0] == "open" else "") + self.pose_txt() + self.held_txt()
        if c == "give_up": self.over = True; return "Episode over. Stop now and reply."
        if c == "done":
            if self.dry: return "DRY RUN: nothing was moved, so there is nothing to check."
            self.checks += 1; ok = bool(self.judge()) if self.judge else False
            if ok: self.over = True; return "Checked: the task is complete. Episode over. Stop now and reply."
            if self.checks >= 4: self.over = True; return "Checked: still not complete. No tries left. Episode over. Stop now and reply."
            return f"Checked: the task is NOT complete yet. Look again, find what is wrong and fix it. Tries left: {4 - self.checks}."
        raise Bad("unknown command " + c)

    def handle(self, a):
        t = time.time(); self.files = {}; self.mv.paths = []
        try: r = self.cmd([str(x) for x in a]) if a else "no command"
        except (Bad, Refused, Rejected) as e: r = "ERROR: " + str(e)
        except Lost as e: r = "ERROR: " + str(e)
        except (ValueError, IndexError, TypeError) as e: r = "ERROR: wrong arguments"; self.log.write(json.dumps(dict(trace=repr(e))) + "\n")
        self.log.write(json.dumps(dict(t=round(t - self.t0, 1), s=round(time.time() - t, 1), cmd=" ".join(map(str, a)), reply=r, paths=self.mv.paths, dry=self.dry)) + "\n"); self.log.flush(); return r


# -------------------------------------------------------------------- start-up
def load_camera(p):
    import armfile; c = dict(json.loads(Path(p).read_text()), joint_offset_deg=[*armfile.OFFSET.tolist(), 0.])
    if "episodes" in c: e = c["episodes"]["22"]; return dict(R=e["R"], t=e["t"], f=e["f"], joint_offset_deg=c["joint_offset_deg"], made="13 Dec recordings")
    return c


def camera_file():
    """the calibration corrected by touch (check_setup.py), else the kit's"""
    import armfile; return armfile.DIR / "phone.json"


def table_of(a, cam, S): return a.table_z if a.table_z is not None else cam.get("table_z", S.get("table_z", -.008))


def settings():
    import armfile; return armfile.settings()


def detector(url, token):
    if url in (None, "", "none"): return None
    if url == "local":
        from robust.perception import Segmenter
        return Segmenter()
    from robust.detector_server import RemoteSegmenter
    return RemoteSegmenter(url, token)


def fold_first(src, camera, seg, tz, lim, speed, keys, out, goal, say=print):
    """The phone's position can only be checked with the arm folded as in the reference picture. If it stands elsewhere: fold it, along a checked path.
    -> None (nothing to do) or the guarded arm, motors on. Raises Bad / Refused / Rejected; the arm then holds where it is."""
    if np.abs(src.read()[:5] - goal[:5]).max() <= 2.: return None
    say("the arm is not folded: it folds itself first, then the phone's position is checked"); arm = GuardedArm(src, lim, tz, camera.get("joint_offset_deg", OFFSET_V3)[:5], camera["t"], out / "guard.jsonl"); arm.arm_on()
    E = Episode(arm, camera, tz, seg, dry=False, speed=speed, stage="tower", stop=keys, out=out, say=say); E.see(); E.k.set_obstacles(E.obstacles()); arm.g.set_gripper(max(goal[5], 3.)); t = 0
    while arm.g.state == "MOVING" or t < 10:
        arm.tick(); t += 1
        if not arm.sim: time.sleep(arm.DT)
        if t > 8 / arm.DT: break
    if arm.g.holding or arm.read()[5] > goal[5] + 9: raise Bad("the fingers seem to hold something. Take it out, then start again")
    E.mv.sync(); r = E.joint_go(np.clip(E.k.model(goal), E.k.lo, E.k.hi), "to the folded pose"); off = lambda: float(np.abs(arm.read()[:5] - goal[:5]).max()); most = np.radians(1.5)
    goto = E.k.model(np.r_[goal[:5], 0]); start = np.clip(E.mv.trim, -most, most)          # near the arm's own rest stop: never press hard against it
    for _ in range(4):                                             # the phone check compares with a picture of exactly this pose
        if r or off() < .5: break
        E.mv.trim = np.clip(start + .7 * (goto - E.mv.now()), -most, most); r = E.mv.hold(.4)
    e = off(); say(f"folded, {e:.1f} deg from the reference pose")
    if r or e > 2.4: raise Bad(f"it did not fold completely ({r or 'no obstacle felt'}; {e:.1f} deg away)")
    return arm


CLIENT = '''import base64, json, os, socket, sys
d = os.path.dirname(os.path.abspath(__file__)); c = json.load(open(os.path.join(d, "robot.json")))
s = socket.create_connection((c["host"], c["port"])); s.sendall((json.dumps(dict(token=c["token"], args=sys.argv[1:])) + "\\n").encode()); b = b""
while True:
    x = s.recv(65536)
    if not x: break
    b += x
r = json.loads(b)
for n, v in r["files"].items(): open(os.path.join(d, os.path.basename(n)), "wb").write(base64.b64decode(v))
print(r["text"])
'''


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try: s.connect(("192.168.0.1", 9)); return s.getsockname()[0]          # sends nothing, only asks which address would be used
    except OSError: return "127.0.0.1"
    finally: s.close()


def play_folder(d, host, port, token):
    """The only folder the model sees: the command, the task and the help."""
    d = Path(d); d.mkdir(parents=True, exist_ok=True); (d / "robot_client.py").write_text(CLIENT); (d / "robot.json").write_text(json.dumps(dict(host=host, port=port, token=token)))
    (d / "robot").write_bytes(b'#!/bin/sh\nPY=python3; command -v python3 >/dev/null 2>&1 && python3 -c "" 2>/dev/null || PY=python\nexec "$PY" "$(dirname "$0")/robot_client.py" "$@"\n'); (d / "robot").chmod(0o755); (d / "robot.bat").write_text('@python "%~dp0robot_client.py" %*\n'); (d / "TASK.txt").write_text(TASK + "\n"); (d / "HELP.md").write_text((HERE / "help_real.md").read_text()); return d


def serve(E, sock, token, keys, on_quit, on_reset=lambda: None):
    sock.settimeout(.2)
    while True:
        while keys.keys:
            k = keys.keys.pop(0)
            if k == "r": keys.clear(); on_reset()
            if k == "q": on_quit(); return
        try: c, _ = sock.accept()
        except socket.timeout: continue
        try:
            c.settimeout(5); b = b""
            while not b.endswith(b"\n"):
                x = c.recv(4096)
                if not x: break
                b += x
            q = json.loads(b); ok = secrets.compare_digest(str(q.get("token", "")), token)
            if ok: print(f"\n> {' '.join(q['args'])}", flush=True)
            c.settimeout(None); r = E.handle(q["args"]) if ok else "ERROR: wrong token"
            if ok: print("  " + r.replace("\n", "\n  "), flush=True)
            c.sendall(json.dumps(dict(text=r, files={k: base64.b64encode(v).decode() for k, v in E.files.items()} if ok else {})).encode())
        except (OSError, ValueError) as e: print("  client dropped:", e)          # the arm is not mid-move here: a move always finishes or stops on its own
        finally: c.close()


def main():
    S = settings(); ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument
    A("--source", choices=("arm", "recording", "sim"), required=True); A("--folder"); A("--live", action="store_true"); A("--stage", choices=tuple(STAGES), default="air"); A("--speed", type=float, help="degrees per second of the fastest joint; default from limits.toml, and never above it"); A("--yes", action="store_true", help="do not ask before each path (the stop key still works)")
    A("--port", default=S.get("port", "auto")); A("--robot-id", default=S.get("robot_id", "my_follower")); A("--top", default=S.get("front_cam", "zmq")); A("--wrist", default="none", help="USB camera number of the wrist camera")
    A("--detector", default=S.get("detector", "none")); A("--token", default=S.get("token", "")); A("--molmo", default=S.get("molmo", ""), help="address of the pointing model on the Mac, for example http://192.168.1.3:8775; it uses the same --token"); A("--camera", default=str(camera_file())); A("--table-z", type=float); A("--seed", type=int, default=0); A("--error", type=float, nargs=3, default=(0, 0, 0), help="rehearsal: camera mm, camera deg, joint deg")
    A("--play", default=str(HERE / "play")); A("--listen", type=int, default=8790); A("--lan", action="store_true", help="let another computer on the network send commands (a token is needed)"); A("--save", help="also save the first picture and reading as a recording"); a = ap.parse_args()
    keys = StopKey(); lim = GuardLimits.load(HERE / "limits.toml"); speed = min(a.speed or lim.speed_dps, lim.speed_dps)
    if a.live and a.source == "arm" and lim.motor_voltage == "unset": sys.exit('Set motor_voltage in limits.toml first ("7.4" or "12", printed on the servos).')
    if a.source == "sim": arm = SimArm(a.seed, cam_error=a.error[:2], joint_error=a.error[2]); camera = arm.camera; tz = arm.belief_tz
    else:
        if not Path(a.camera).exists(): sys.exit(f"No camera calibration at {a.camera}. Run the kit's `calibrate` step first (it moves the arm), or pass --camera robust/v3_cameras.json for a dry run with the old pose.")
        camera = load_camera(a.camera); tz = table_of(a, camera, S); print("camera pose:", a.camera, "made", camera.get("made", "?"))
        if a.source == "recording": arm = Recording(a.folder)
        elif not a.live: arm = RealArm(a.port, a.robot_id, a.top, a.wrist)
        else:
            if not sys.stdin.isatty(): sys.exit("Live motion needs a person at this window: no keyboard is attached.")
            print(f"\nREAL MOTION, stage '{a.stage}', {speed:.0f} degrees per second at most.\n  - Blocks and hands clear of the arm? Someone at the power plug?\n  - The motors will switch ON now and hold the present pose.\n  - If the arm is not folded, it now folds itself first, without asking.\n  - SPACE stops. Every path is shown and needs a y" + (" (switched off by --yes)" if a.yes else "") + ".\nType MOVE to go ahead, anything else to leave:", end=" ")
            if input().strip() != "MOVE": sys.exit("Nothing was switched on.")
            arm = RealArm(a.port, a.robot_id, a.top, a.wrist)
    if a.live and not arm.can_move: sys.exit("This source cannot move.")
    keys.start(); r = arm.read(); print(f"source: {arm.kind} | {'LIVE' if a.live else 'DRY RUN, nothing is sent'} | readings {r.round(1)} | calibration file matches the motors: {arm.same_calibration}")
    if arm.kind == "REAL ARM": x = arm.sensors(); print(f"voltage {x.volt.min():.1f} V | warmest motor {x.temp.max():.0f} C | torque switches {arm.torque()}")
    if a.save: print("recording saved in", save_recording(a.save, arm.frame("top"), r))
    def judge():
        if a.source == "sim": n, off = src.truth(); print("  [scoring] stacked", n, "of 2, offsets mm", off); return n == 2
        return keys.ask("\n  Look at the tower: green, red, blue on top, standing free? y/n:")
    src = arm; seg = detector(a.detector, a.token)
    if seg is None: print("WARNING: no detector. Block outlines come from colour only, which is NOT good enough for real picks.")
    if seg is None and a.live and a.source == "arm" and a.stage != "air": arm.close(); sys.exit("Picking needs the detector: pass --detector and --token.")
    if a.source == "arm" and a.camera == str(camera_file()):                 # the phone slips a little now and then
        import phone_moved
        now = src
        if a.live and a.stage != "air" and (phone_moved.REF / "ref.json").exists():
            d = HERE / "logs" / (time.strftime("%m%d_%H%M%S") + "_fold"); d.mkdir(parents=True, exist_ok=True)
            try: now = fold_first(src, camera, seg, tz, lim, speed, keys, d, phone_moved.folded_reading()) or src
            except Exception as e: src.close(); sys.exit(f"Not started, the arm could not fold itself: {e}\nIf the motors were on, they are still ON and holding.")  # noqa: BLE001
        camera, note, ok = phone_moved.refresh(now, camera, seg, tz, load_camera(KIT / "camera.json")); print(note)
        if now is not src: now.g.close()                          # its watch ends here; the motors keep holding until the new one takes over
        if not ok and a.live and a.stage != "air": arm.close(); sys.exit("Not started: picking needs the phone's exact position.")
    probe = ArmModel(tz, camera.get("joint_offset_deg", OFFSET_V3)[:5], phone=camera["t"]); out = HERE / "logs" / (time.strftime("%m%d_%H%M%S") + f"_{a.listen}"); out.mkdir(parents=True, exist_ok=True); m = probe.model(r); jump = np.degrees(np.abs(m - np.clip(m, probe.lo, probe.hi)).max())
    if jump > 3 and a.live: arm.close(); sys.exit(f"The arm stands {jump:.0f} deg outside the allowed joint range. Bring it to a normal pose by hand first (torque off).")
    if a.live:
        arm = GuardedArm(src, lim, tz, camera.get("joint_offset_deg", OFFSET_V3)[:5], camera["t"], out / "guard.jsonl")
        try: arm.arm_on()
        except Exception as e:
            try: src.driver.restore()                              # the temporary strength limits
            except Exception: pass  # noqa: BLE001
            src.close(); sys.exit(f"Motors not switched on: {e}")  # noqa: BLE001
    E = Episode(arm, camera, tz, seg, a.molmo, dry=not a.live, speed=speed, stage=a.stage if a.live else "tower", approve=None if a.yes or not a.live else keys.ask, stop=keys, judge=judge, out=out, molmo_token=a.token); print("find uses:", f"Molmo at {a.molmo}" if a.molmo else "the detector")
    token = secrets.token_hex(8); s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("0.0.0.0" if a.lan else "127.0.0.1", a.listen)); s.listen(4); d = play_folder(a.play, lan_ip() if a.lan else "127.0.0.1", s.getsockname()[1], token); print("commands:", d / "robot", "| log:", E.out, "| ready", flush=True)
    def quit_():
        if a.live and a.source == "arm":
            keys.clear()                                           # an earlier SPACE must not answer the questions below
            if keys.ask("  Fold the arm to its rest pose first? The space in front of the base must be empty. y/n:"):
                try: E.mv.approve = None; E.stage = "tower"; keys.clear(); E.mv.sync(); E.joint_go(E.k.rest, "to the folded rest pose")
                except (Bad, Refused) as e: print("  not folded:", e)
            if keys.ask("  Support the arm with your hand. Switch the motors off now? It goes limp. y/n:"): arm.g.close(); arm.g.torque_off(); src.driver.restore()
            else: arm.g.close(); print("  The motors stay ON and hold.")
    def reset():
        if not a.live: return
        if arm.g.state == "LOCKED":
            try: arm.g.reset(); print("guard reset, the arm holds where it is")
            except Rejected as e: print("cannot reset:", e); return
        E.mv.sync(); print("stop cleared")
    try: serve(E, s, token, keys, quit_, reset)
    except KeyboardInterrupt: print("\nServer closed. If the motors were on, they are still ON and holding.")
    finally: s.close(); src.close()


if __name__ == "__main__": main()
