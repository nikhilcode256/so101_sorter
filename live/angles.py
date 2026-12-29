"""The angle offsets of an arm (model angle = reading + offset), from the phone's pictures of a run. Nothing moves.

  python live/angles.py [run] [--use]        the newest run if none is named. --use writes the result into arms/<name>/arm.json if it passes its own checks

Every SO-101 is built alike, but where its angles count from depends on how it was put together and calibrated. In each picture the arm is drawn from its readings, and the drawn outline is
compared with the edges in the picture. A phone that stands elsewhere shifts all pictures alike, an offset of a joint shifts them differently from pose to pose: so both come out together.
The offset of the first joint is not found: turning the whole arm on its foot looks the same as walking round it with the phone. It does not matter either, for the phone turns with it.
Honest check: half of the pictures finds the offsets, the other half says whether they fit better there."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import armfile  # noqa: E402

AROUND = np.radians([.5, 6., 6., 6., 12.])           # how far an offset may be from where it is believed (the first one stays)
PHONE = np.r_[[.05] * 3, [.12] * 3, .06]             # the same for the phone's place, turn and lens
WORSE = .005                                         # share of the outline on edges by which the pictures left out may fit worse with new offsets, not more
SMALL = np.array([9., 1.5, 1.5, 1.5, 2.5])           # deg: a change below this is within what these pictures can tell (tried on recordings of an arm whose offsets are known)
AGREE = np.array([9., 1.5, 1.5, 2., 4.])             # deg: the two halves may differ by this much
MOST = np.array([9., 12., 12., 12., 25.])            # deg: a larger change than this is not believed


def turning(sil, X):
    """how the points X (n, 3) of the arm as it was drawn last move when each of the 5 joints turns -> (n, 3, 5). A point belongs to the part of the arm it lies on"""
    from robust.calib_cam import JN, _below, _owner
    own = _owner(sil, X); out = []
    for j in JN[:5]: b, i = sil.m.joint(j).bodyid[0], sil.m.joint(j).id; out.append(np.cross(sil.d.xaxis[i], X - sil.d.xanchor[i]) * _below(sil, own, b)[:, None])
    return np.stack(out, 2)


def rows(sight, seg, rgb, q, C, how):
    """drawn outline against the picture -> J (n, 12): pixels a point goes outwards when the phone shifts, turns, its lens grows, a joint turns; r (n): how far outside it lies now. how: None: against what the
    eye takes for arm (coarse, from afar), a number: against the edges in the picture that close to it"""
    from arm_model import jaw_rad
    from live.armsight import ARM, FLIP
    R, t, f = np.asarray(C["R"], float), np.asarray(C["t"], float), float(C["f"])
    if how is None:
        D, Z = sight.sil.render(np.append(q[:5], jaw_rad(100 * q[5])), R @ FLIP, t, f, 480, True); D = D.astype(np.uint8); y, x = np.nonzero(D - cv2.erode(D, np.ones((3, 3), np.uint8))); S = (np.asarray(seg) == ARM).astype(np.uint8)
        other = cv2.dilate(((np.asarray(seg) > 0) & (S == 0)).astype(np.uint8), np.ones((5, 5), np.uint8)); ok = (x > 14) & (x < 626) & (y > 14) & (y < 466) & (other[y // 4, x // 4] == 0)
        if S.sum() < 60 or ok.sum() < 80: return None
        i = np.flatnonzero(ok); i = i[::max(1, len(i) // 400)]; p = np.c_[x[i], y[i]].astype(float); z = Z[y[i], x[i]].astype(float); big = cv2.resize(S, (640, 480), interpolation=cv2.INTER_NEAREST)
        far = cv2.GaussianBlur((cv2.distanceTransform(1 - big, cv2.DIST_L2, 5) - cv2.distanceTransform(big, cv2.DIST_L2, 5)).astype(np.float32), (0, 0), 3.); gx, gy = cv2.Sobel(far, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(far, cv2.CV_32F, 0, 1, scale=1 / 8)
        a, b = p[:, 0].astype(int), p[:, 1].astype(int); n = np.c_[gx[b, a], gy[b, a]].astype(float); r = far[b, a].astype(float)
    else:
        p, n, d, there, z = sight.edges(rgb, seg, q, C, how)
        if there.sum() < 80: return None
        p, n, r, z = p[there], n[there], -d[there], z[there]
    c = np.c_[(p - [320, 240]) / f, np.ones(len(p))]; s = (c * z[:, None]) @ R.T; w = f / z[:, None] * np.c_[n, -(n * c[:, :2]).sum(1)] @ R.T
    return np.c_[-w, np.cross(w, s), (n * (p - [320, 240])).sum(1), np.einsum("ni,nij->nj", w, turning(sight.sil, s + t))], r


def solve(sight, shots, C, x=None, rounds=(None,) * 5 + (10., 6., 5., 4., 3., 3., 3.)):
    """shots: [(what the eye sees, joints, picture)], C: the phone as believed, x (12): its shift, turn, lens and the five offsets (rad) to begin with -> x, how sure (12)"""
    from live.armsight import EDGE, FREE, SHARP, moved
    prior = np.diag(1 / np.r_[PHONE, AROUND]**2); x = np.zeros(12) if x is None else np.array(x, float); A = np.zeros((12, 12))
    for how in rounds:
        A, g = np.zeros((12, 12)), np.zeros(12)
        for seg, m, rgb in shots:
            q = np.array(m, float); q[:5] += x[7:]; L = rows(sight, seg, rgb, q, moved(C, x[:7]), how)
            if L is None: continue
            J, r = L; soft, px = (max(6., 2.2 * np.median(np.abs(r))), SHARP) if how is None else (2., EDGE); w = 1 / (1 + (r / soft)**2)**2; s2 = px**2 * max(len(r) / FREE, 1.); A += (J * w[:, None]).T @ J / s2; g += (J * w[:, None]).T @ (J @ x - r) / s2
        x = np.linalg.solve(A + prior, g)
    return x, np.sqrt(np.diag(np.linalg.inv(A + prior)))


def fits(sight, shots, C, x):
    """share of the arm's outline that lies on edges, mean over the pictures"""
    from live.armsight import moved
    out = []
    for seg, m, rgb in shots: q = np.array(m, float); q[:5] += x[7:]; out.append(sight.fits(rgb, seg, q, moved(C, x[:7])))
    return float(np.mean(out))


def best(sight, shots, C):
    """by way of what the eye sees, or straight onto the edges: whichever ends better"""
    W = [solve(sight, shots, C), solve(sight, shots, C, rounds=(10., 6., 5., 4., 3., 3., 3.))]; return max(W, key=lambda w: fits(sight, shots, C, w[0]))


def find(D, say=print, n=24, off=None):
    """D: folder of a run -> dict(offset, change, sure, before, after, why [what speaks against it]). off: offsets to begin with, else those the run was made with"""
    from robust import hw  # noqa: F401
    from live.armsight import FLIP, ArmSight
    from live.eye import Eye
    from live.two_cameras import Run
    from robust.calib_cam import ArmSil          # without the housing of the hand's camera: every holder looks different, the arm itself does not
    run = Run(D); run.off = np.array(run.off if off is None else off, float); eye, sight = Eye(str(ROOT / "live/out/eye_real.pt")), ArmSight(ArmSil(mount=False)); P = run.poses(n); shots = []
    for m, rgb in P:
        eye.look(rgb); seg = eye.seg[0].copy()
        if (seg == 7).sum() > 150: shots.append((seg, m, rgb))
    if len(shots) < 8: return dict(why=[f"only {len(shots)} pictures show the arm standing still in different poses"])
    c = run.phone0; C = dict(R=np.asarray(c["R"], float) @ FLIP, t=np.asarray(c["t"], float), f=float(c["f"])); same = lambda S: solve_phone(sight, S, C)  # noqa: E731
    a, b = shots[::2], shots[1::2]; half = [best(sight, s, C)[0] for s in (a, b)]; held = np.mean([fits(sight, o, C, h) for o, h in ((b, half[0]), (a, half[1]))]); before = np.mean([fits(sight, o, C, same(s)) for o, s in ((b, a), (a, b))])
    x, sd = best(sight, shots, C); d = np.degrees(x[7:]); apart = np.degrees(np.abs(half[0] - half[1])[7:]); why = []
    say(f"{len(shots)} poses. Outline on edges in pictures left out: {100 * before:.1f} % with the offsets as they are, {100 * held:.1f} % with new ones")
    for j, o, e, s, k in zip(armfile.JOINTS, run.off, d, np.degrees(sd[7:]), apart): say(f"  {j:14s} {o:8.2f} deg {e:+6.2f}   (sure to {s:.2f}, the two halves differ by {k:.2f})" + ("   not measurable, stays" if j == "shoulder_pan" else ""))
    if (apart > AGREE).any(): why.append("the two halves of the pictures do not agree")
    if (np.abs(d) > MOST).any(): why.append("the change is larger than can be believed: fold the arm as in docs/folded.png and make its offsets anew (bash new_arm.sh NAME)")
    if held < .8: why.append(f"the arm's outline does not fit well enough ({100 * held:.0f} %)")
    if held < before - WORSE: why.append("pictures left out fit worse with new offsets than with the old ones")
    d[0] = 0.; return dict(offset=(run.off + d).round(3).tolist(), change=d.round(2).tolist(), sure=np.degrees(sd[7:]).round(2).tolist(), before=float(before), after=float(held), better=bool((np.abs(d) > SMALL).any()), why=why)


def solve_phone(sight, shots, C):
    """only the phone's place, the offsets as they are: for the comparison"""
    global AROUND
    keep, AROUND = AROUND, np.full(5, 1e-7)
    try: return best(sight, shots, C)[0]
    finally: AROUND = keep


def newest(what=None):
    L = [f.parent for f in armfile.RUNS.glob("*/result.json") if what is None or f'"{what}"' in f.read_text()]; return max(L, default=None)


def main():
    A = [a for a in sys.argv[1:] if not a.startswith("-")]; D = armfile.RUNS / A[0] if A else newest("recalibrate") or newest()
    if D is None: sys.exit("no run was found. First:  bash calibrate.sh")
    print(f"arm {armfile.NAME}, run {D.name}"); o = find(D)
    if not o["why"] and o["better"]:                                         # once more, from there: the first time it may have begun too far away
        print("once more, beginning with these:"); p = find(D, off=o["offset"]); o = p if not p["why"] and p["after"] >= o["after"] - WORSE else o; o["better"] = True
    (D / "angles.json").write_text(json.dumps(o, indent=1))
    if o["why"]: sys.exit("DO NOT USE: " + "; ".join(o["why"]))
    if not o["better"]: print("The offsets are right as they are, to what these pictures can tell. Nothing to change."); "--use" in sys.argv and armfile.keep(checked=True); return
    print("USABLE by its own checks")
    if "--use" in sys.argv: armfile.keep(angle_offset_deg=o["offset"], checked=True); print(f"written into arms/{armfile.NAME}/arm.json")
    else: print("Nothing was changed. To use it:  the same command with --use")


if __name__ == "__main__": main()
