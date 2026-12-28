"""How high the table really is, felt once with the closed fingertips, and how far the gripper really opens.

The kit takes the table to be 8 mm below the arm's foot. On this desk it is not, and everything rests on that number: with it too low, a thing in the hand
hangs higher than worked out and is dropped instead of set down (24 Dec: two blocks fell off a tower), and the phone places things too far away.
Measured in the arm's own joint angles, so what the arm sags is in it. Kept in table.json; delete that file to have it measured again.
"""
import json
import time
from pathlib import Path

import numpy as np

import arm_model as M

FILE = Path(__file__).resolve().parent / "table.json"
SPOTS = 3                # so many places are touched
FREE = .045              # metres round a place in which nothing may stand
APART = .06              # and the places are at least this far from each other
AGREE = .005             # the places may differ by this much (the desk's slope and the arm's sag), else something else was touched


def assumed(camera, settings): return camera.get("table_z", settings.get("table_z", -.008))


def height(camera, settings, file=FILE):
    """the measured height if there is one, else what the kit assumes"""
    import armfile; return armfile.TABLE


class Touch:
    """Has something begun to carry the hand? Fed with the commanded and the real height after every step down. Found on the real arm (24 Dec, four descents on bare table): first the
    hand does not move at all until the command is 5 to 9 mm lower, then it follows evenly at that distance, and once it stands on something it follows only about half as far."""
    MORE, SURE, STUCK, LOAD = .002, .005, .016, .15                     # metres further behind than while it followed evenly: enough where contact is expected / where it is not (a joint that turns round on the way falls 2 or 3 mm further behind in mid-air); so far behind without ever having followed; a motor works so much harder than before

    def __init__(self, start=None): self.H, self.F, self.L = [] if start is None else [(start, start)], [], []

    def add(self, cmd, real, load=None, expected=False):
        self.H.append((cmd, real)); H = self.H; b = real - cmd
        if load is not None:
            self.L.append(np.asarray(load, float)[:5])
            if (self.L[-1] - np.min(self.L, 0)).max() > self.LOAD and b - (H[0][1] - H[0][0]) > .001: return True
        if len(H) > 4 and H[-5][0] - cmd > .004 and H[-5][1] - real > .85 * (H[-5][0] - cmd): self.F.append(b)      # it may break loose gradually: only following nearly in step counts
        return b - self.base() > (self.MORE if expected else self.SURE) if self.F else b - (H[0][1] - H[0][0]) > self.STUCK

    def base(self): return float(np.median(self.F[-8:]))

    def where(self):
        """the height at which it began: where the line through the last steps meets the even distance"""
        if not self.F: return self.H[-1][1]
        X = []
        for c, r in reversed(self.H):
            if r - c < self.base() + .0006: break
            X.append((r, r - c))
        if len(X) < 2: return X[0][0] + .001 if X else self.H[-1][1]
        X = np.array(X); s = np.polyfit(X[:, 1], X[:, 0], 1) if np.ptp(X[:, 1]) > 5e-4 else (0, X[:, 0].max()); return float(np.clip(np.polyval(s, self.base()), X[0, 0], X[:, 0].max() + .002))


def jaw_from(calibration):
    """LeRobot counts the gripper from 0 to 100 over the range found when this arm was calibrated, the model over 110 degrees. -> degrees that 0..100 really are"""
    c = calibration["gripper"]; span = (c.range_max - c.range_min) / 4096 * 2 * np.pi
    if not 1.2 < span < 2.8: raise ValueError(f"the gripper's calibration says it turns {np.degrees(span):.0f} degrees, which cannot be")
    M.JAW_HI = M.JAW_LO + span; return float(np.degrees(span))


def spots(E):
    """bare places the closed hand can touch, the nearest to where the things stand first: there the height matters -> [(x, y, pitch, turn)]"""
    k = E.k; S = [t["S"][:, :2] for t in E.world.values() if len(t["S"])]; q0 = E.mv.now(); C = []
    for r in (.16, .19, .22, .25, .28, .31):
        for a in np.radians((-35, -25, -15, -5, 5, 15, 25, 35)):
            P = np.r_[k.pan + r * np.array([np.cos(a), np.sin(a)]), k.tz + .045]
            if any(np.linalg.norm(s - P[:2], axis=1).min() < FREE for s in S): continue
            for pitch in (90, 75, 60):
                if k.solve(P, pitch, -90, q0, seeds=3)[3] and k.solve(P - [0, 0, .035], pitch, -90, q0, seeds=3)[3]: C.append((*P[:2], pitch, -90)); break
    m = np.mean([s.mean(0) for s in S], 0) if S else np.array([.26, 0.]); out = []
    for c in sorted(C, key=lambda c: np.hypot(c[0] - m[0], c[1] - m[1])):
        if len(out) < SPOTS + 2 and all(np.hypot(c[0] - o[0], c[1] - o[1]) >= APART for o in out): out.append(c)
    return out


def touch(E, spot, say):
    """-> height of the table there (metres, base frame) or None if nothing was felt, and how low the fingertips got"""
    from motion import Refused
    k, mv = E.k, E.mv; x, y, pitch, turn = spot; r = E.handle(["move", f"{1e3 * x:.0f}", f"{1e3 * y:.0f}", "65", str(pitch), str(turn)])
    if "ERROR" in r: say("  " + r[:160]); return None, 9.
    jaw = M.jaw_rad(mv.grip_reading()); tip = lambda q: k.tz + k.clearance(q, jaw)["finger"]; trim = mv.trim.copy(); P, p, t = k.pose(mv.q)
    try: r = E.until_it_meets(tip, (P - [0, 0, .075], p, t))
    except Refused as e:
        if "person" in str(e) or "LOST" in str(e): raise
        r = None
    low = tip(mv.now()); z = E.met if r == "touch" else None; say("  " + (f"the table at x={1e3 * x:.0f} y={1e3 * y:.0f} is at {1e3 * z:.1f} mm" if z is not None else r or f"nothing felt down to {1e3 * low:.0f} mm at x={1e3 * x:.0f} y={1e3 * y:.0f}")); mv.relax(trim)
    P, p, t = k.pose(mv.q); L, ok = k.line(mv.q, (P + [0, 0, .05], p, t)); mv.play(L, "off the table", (), slow=.6); return z, low


def judge(Z, low):
    """heights felt, and how low the fingertips got at each place -> the table's height, or None. What is felt wrongly is always felt too high, nothing passes through a table: so the
    lowest values count, if at least two agree and the fingertips were nowhere lower than that"""
    Z = [z for z in Z if z < min(Z) + AGREE]; z = float(np.median(Z)) if len(Z) > 1 else None; return None if z is None or abs(z) > .03 or min(low) < z - .009 else z


def measure(E, say=print, file=FILE):
    """feels the bare table at a few places -> its height, also written to table.json, or None if that failed (then the old number stays)"""
    E.home(); E.see(); E.mv.grip(close=True); got, low = [], []
    for s in spots(E):
        z, l = touch(E, s, say); low.append(l)
        if z is not None: got.append((s, z))
        if len(got) >= SPOTS and judge([z for _, z in got], low) is not None: break
    E.home(); Z = [z for _, z in got]; z = judge(Z, low)
    if z is None: say(f"  the table's height was not found: {np.round(1e3 * np.array(Z), 1).tolist()} mm, fingertips down to {np.round(1e3 * np.array(low)).tolist()} mm"); return None
    file.write_text(json.dumps(dict(table_z=round(z, 4), felt_at=[dict(x=round(float(s[0]), 3), y=round(float(s[1]), 3), z=round(v, 4)) for s, v in got], made=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1)); return z
