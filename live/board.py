"""The camera on the hand: its lens, how it sits there, and how high the table is, from the pictures of  calibrate.sh board  with the printed board (docs/board.pdf) on the table. Nothing moves.

  python live/board.py [run] [--mm 28.0] [--use]        --mm: side of one square of the board as printed, measured with a ruler. --use writes the result into arms/<name>

The corners of the board are found in every picture. One fit says what lens, what place on the hand and what place of the board explain them all (robust/wrist_cam.py).
Honest check: three pictures at a time are left out and the board is measured with them."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import armfile  # noqa: E402

FEW, MANY = 12, 45                    # pictures of the board in different poses: at least, at most
APART = 4.                            # deg: two pictures count as different poses when a joint is this far apart
FLAT = 4.                             # pixels: a corner further than this from where one flat sheet has it is a mistake (the lens itself bends straight lines by about 2)
GOOD = 5.                             # mm: median error on pictures left out above which the result is not used
TIP = np.array([-.0105, 0., -.08])    # the finger tips' frame in the gripper's frame
TURN = np.array([[0., 1, 0], [1, 0, 0], [0, 0, -1]])


def detect(rgb, square):
    """-> (corner ids, pixels [n,2]). More patient than wrist_cam.detect: half the board is often behind the finger or outside, and the picture is grainy. Corners that do not lie on one flat sheet are thrown out"""
    from robust import wrist_cam as B
    d = cv2.aruco.DetectorParameters(); d.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX; d.adaptiveThreshWinSizeMin, d.adaptiveThreshWinSizeMax, d.adaptiveThreshWinSizeStep = 5, 55, 10; d.perspectiveRemovePixelPerCell = 8
    p = cv2.aruco.CharucoParameters(); p.minMarkers = 1; p.tryRefineMarkers = True; c, i, _, _ = cv2.aruco.CharucoDetector(B.make_board(square), p, d).detectBoard(cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.)); no = np.zeros(0, int), np.zeros((0, 2))
    if i is None or len(i) < 8: return no
    i, c = i.ravel(), c.reshape(-1, 2).astype(float); X = B.corners(square)[i][:, :2]
    if np.linalg.matrix_rank(X - X.mean(0), tol=square / 2) < 2: return no
    H, on = cv2.findHomography(X * 1e3, c, cv2.RANSAC, FLAT)
    if H is None: return no
    on = on.ravel() > 0; return (i[on], c[on]) if on.sum() >= 8 and on.mean() > .7 else no


def views(run, square):
    """-> [(joints (deg, model), corners, pixels)]: pictures of the hand's camera that show enough of the board, slow moments first, each in another pose"""
    F = [(t, f) for t, f in run.files["wrist"] if run.T[0, 0] + .1 < t < run.T[-1, 0] - .1]; Q = np.array([np.degrees(run.at(t)[:5]) for t, _ in F]); v = np.array([np.degrees(np.abs(run.at(t + .1) - run.at(t - .1))[:5]).max() / .2 for t, _ in F]); V = []
    for i in np.argsort(v, kind="stable"):
        if len(V) >= MANY: break
        if V and min(np.abs((Q[i] - q) * [1, 1, 1, 1, .5]).max() for q, _, _ in V) < APART: continue
        n, c = detect(cv2.imread(F[i][1])[..., ::-1].copy(), square)
        if len(n) >= 8: V.append((Q[i], n, c))
    return V


def main():
    from robust import hw  # noqa: F401
    from robust import wrist_cam as B
    from robust.sim import Kin
    from live.angles import newest
    from live.two_cameras import Run
    a = sys.argv[1:]; mm = float(a.pop(a.index("--mm") + 1)) if "--mm" in a else 1e3 * B.SQUARE; A = [x for x in a if not x.startswith("-")]; D = armfile.RUNS / A[0] if A else newest("recalibrate")
    if not 15 < mm < 60: sys.exit(f"--mm {mm}: one square should be about 28 mm wide")
    if D is None: sys.exit("no run was found. First:  bash calibrate.sh board")
    run = Run(D); run.off = armfile.OFFSET.copy(); V = views(run, mm / 1e3); print(f"arm {armfile.NAME}, run {D.name}: the board is seen in {len(V)} different poses")
    if len(V) < FEW: sys.exit(f"DO NOT USE: at least {FEW} are needed. Is the whole board flat on the table, its middle 27 cm in front of the axis on which the arm turns, and nothing on it?")
    try: o = B.calibrate(V, Kin(), mm / 1e3)
    except RuntimeError as e: sys.exit(f"DO NOT USE: {e}")
    fix = np.array(o["joint_fix_deg"]); R, t = np.array(o["R"]), np.array(o["t"]); z = 1e3 * o["table_z"]; old = armfile.camera()["view"]; view = dict(R=(TURN @ R).tolist(), t=(TIP + TURN @ t).tolist(), f=float(o["lens"][0])); why = []
    turn = np.degrees(np.arccos(np.clip((np.trace(np.array(old["R"]).T @ TURN @ R) - 1) / 2, -1, 1)))
    print(f"lens: focal length {o['lens'][0]:.0f} pixels (was {old['f']:.0f})\ncamera on the hand: {np.round(1e3 * (np.array(view['t']) - old['t']), 1).tolist()} mm and {turn:.1f} deg from where it was believed\ntable: {z:+.1f} mm against the arm's foot (was {1e3 * armfile.TABLE:+.1f}), leaning {o['table_tilt_deg']:.1f} deg\nerror in pictures left out: {o['error_mm']['position'][0]} mm, 9 of 10 under {o['error_mm']['position'][1]} mm")
    if np.abs(fix).max() > 0: print(f"the board also corrects lift, elbow and wrist by {fix.round(2).tolist()} deg")
    if o["error_mm"]["position"][0] > GOOD: why.append(f"the board is measured {o['error_mm']['position'][0]} mm wrong")
    if o["table_tilt_deg"] > 4: why.append(f"the board would lean {o['table_tilt_deg']:.0f} deg: does it lie flat?")
    if abs(z - 1e3 * armfile.TABLE) > 15: why.append(f"the table would be {z - 1e3 * armfile.TABLE:+.0f} mm from where it was said to be: is table_mm in arm.json right, and the size of the squares?")
    if not 300 < o["lens"][0] < 1600: why.append("no lens is like that")
    (D / "board.json").write_text(json.dumps(dict(o, view=view, why=why, squares_mm=mm), indent=1))
    if why: sys.exit("DO NOT USE: " + "; ".join(why))
    print("USABLE by its own checks")
    if "--use" not in sys.argv: print("Nothing was changed. To use it:  the same command with --use"); return
    f = armfile.DIR / "hand_camera.json"; f.with_suffix(".before.json").write_text(f.read_text()); f.write_text(json.dumps(dict(what="camera on the hand, found with the board. view: its place in the gripper's frame, used by live/. R, t: in the frame of the finger tips", view=view, lens=o["lens"], R=o["R"], t=o["t"], joint_fix_deg=[0., 0., 0.], on_hand_mm=[0., 0., 0.], error_mm=o["error_mm"]["position"], run=D.name), indent=1))
    armfile.keep(table_mm=round(z, 1), angle_offset_deg=(armfile.OFFSET + np.r_[0, fix, 0]).round(3).tolist(), camera_found=True); print(f"written into arms/{armfile.NAME}")


if __name__ == "__main__": main()
