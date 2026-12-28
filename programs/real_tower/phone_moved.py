"""Where is the phone now? Finds a small shift or turn of the phone from its picture alone; the arm does not move.

  python phone_moved.py            says how far the phone has moved since the calibration. Changes nothing.
  python phone_moved.py fix        also writes the new position to camera_tower.json, which all programs here use
  python phone_moved.py remember   after a new `calibrate`: keep today's picture as the one to compare with (arm folded)

server.py and tower.py do the same by themselves at every start with --source arm.

How: phone_ref/ holds a picture from when the calibration was right. Points on the folded arm (their depth comes from the arm
model) and on the bare table (a known plane) are followed into today's picture; the phone pose that puts them there is the new
one. It always starts from the calibration, so small errors do not add up. Blocks may be moved freely, they are not used.
The arm's outline is not used either and serves as the check.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from arm_model import HERE, jaw_rad

REF = HERE / "phone_ref"
FOLDED = 2.5            # deg: the arm must stand as in the reference picture
LIMITS = dict(points=60, arm=20, px=.8, share=.70, outline=.86, turn=4., shift=.03)


def follow(old, new):
    """corners of the old picture that are found again, both ways, in the new one"""
    g = lambda i: cv2.cvtColor(i, cv2.COLOR_RGB2GRAY); k = dict(winSize=(21, 21), maxLevel=4, criteria=(3, 40, .005)); a, b = g(old), g(new)
    P = cv2.goodFeaturesToTrack(a, 1500, .002, 5); Q, s1, _ = cv2.calcOpticalFlowPyrLK(a, b, P, None, **k); B, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, Q, None, **k)
    ok = (s1.ravel() > 0) & (s2.ravel() > 0) & (np.linalg.norm((B - P)[:, 0], axis=1) < .3); return P[ok, 0].astype(float), Q[ok, 0].astype(float)


def pixels(X, R, t, f): c = (X - t) @ R; return np.c_[320 + f * c[:, 0] / -c[:, 2], 240 - f * c[:, 1] / -c[:, 2]]


def refit(rgb, reading, seg, table_z):
    """-> dict(ok, why, cam, moved_mm (on the table, 22 cm in front of the arm), turned_deg, outline, ...)"""
    from robust.calib_cam import ArmSil, iou
    from robust.runtime import arm_mask
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Rot
    import blocks as BK
    if not (REF / "ref.json").exists(): return dict(ok=False, why="there is no reference picture (phone_ref). Run: python phone_moved.py remember")
    j = json.loads((REF / "ref.json").read_text()); cam = j["camera"]; r0 = np.array(j["reading"], float); old = cv2.imread(str(REF / "ref.png"))[..., ::-1].copy(); reading = np.asarray(reading, float)
    if np.abs(reading[:5] - r0[:5]).max() > FOLDED: return dict(ok=False, why="the arm is not folded as in the reference picture, so the phone's position cannot be checked. Fold it first")
    R0, t0, f = np.array(cam["R"]), np.array(cam["t"]), cam["f"]; q = lambda r: np.r_[np.radians(r[:5] + np.array(cam["joint_offset_deg"][:5])), jaw_rad(r[5])]; sil = ArmSil(); m, z = sil.render(q(r0), R0, t0, f, depth=True); C = BK.Cam(cam)
    inner = cv2.erode(m.astype(np.uint8), np.ones((5, 5))) > 0; near = cv2.dilate(m.astype(np.uint8), np.ones((9, 9))) > 0; blocks = np.zeros((480, 640), bool)
    for p in ("cube", "box", "small object"):
        for im in (old, rgb):
            for _, k in seg(im, (p,))[p]:
                if k.sum() < 12000: blocks |= k
    blocks = cv2.dilate(blocks.astype(np.uint8), np.ones((25, 25))) > 0; X, U, arm = [], [], []
    for a, b in zip(*follow(old, rgb)):
        u, v = int(a[0]), int(a[1])
        if inner[v, u] and np.ptp(z[max(0, v - 2):v + 3, max(0, u - 2):u + 3]) < .01: d = z[v, u]; X.append(t0 + R0 @ np.array([(a[0] - 320) / f * d, -(a[1] - 240) / f * d, -d])); U.append(b); arm.append(True)
        elif not near[v, u] and not blocks[v, u] and v < 440:
            w = C.on_plane(*a, table_z)
            if w is not None and .05 < w[0] < .34 and -.3 < w[1] < .22: X.append(w); U.append(b); arm.append(False)
    if len(X) < LIMITS["points"] or sum(arm) < LIMITS["arm"]: return dict(ok=False, why=f"too few points were found again ({sum(arm)} on the arm, {len(X) - sum(arm)} on the table): too dark, or the phone moved a lot. Run the kit's calibrate")
    X, U = np.array(X), np.array(U); pose = lambda x: (Rot.from_rotvec(x[:3]).as_matrix() @ R0, t0 + x[3:])
    x = least_squares(lambda x: np.r_[(pixels(X, *pose(x), f) - U).ravel(), 150 * x[3:]], np.zeros(6), loss="soft_l1", f_scale=.5, x_scale=[.01] * 3 + [.005] * 3).x
    R, t = pose(x); e = np.linalg.norm(pixels(X, R, t, f) - U, axis=1); out = iou(arm_mask(seg, rgb), sil.render(q(reading), R, t, f)); new = dict(cam, R=R.tolist(), t=t.tolist(), made=f"{cam.get('made', '?')}, phone position re-found {time.strftime('%Y-%m-%d %H:%M')}")
    c = pixels(np.array([[.22, 0, table_z]]), R0, t0, f)[0]; g = pixels(np.array([[.22, 0, table_z]]), R, t, f)[0]; s = 1e3 * (C.on_plane(*g, table_z) - C.on_plane(*c, table_z))[:2]
    o = dict(cam=new, points=len(X), arm=int(sum(arm)), px=round(float(np.median(e)), 2), share=round(float((e < 1.5).mean()), 2), outline=round(float(out), 3), turned_deg=round(float(np.degrees(np.linalg.norm(x[:3]))), 2), shift_mm=(1e3 * x[3:]).round(1).tolist(), moved_mm=round(float(np.linalg.norm(s)), 1)); L = LIMITS
    bad = [w for w, b in ((f"the points do not fit together ({o['px']} px, {100 * o['share']:.0f} % good)", o["px"] > L["px"] or o["share"] < L["share"]), (f"the arm's outline does not fit ({o['outline']:.2f}, needs {L['outline']})", out < L["outline"]), (f"it moved too much ({o['turned_deg']} deg)", o["turned_deg"] > L["turn"] or np.abs(x[3:]).max() > L["shift"])) if b]
    return dict(o, ok=not bad, why="; ".join(bad) + ". Run the kit's calibrate" if bad else "")


def folded_reading():
    """the joint readings of the reference picture"""
    return np.array(json.loads((REF / "ref.json").read_text())["reading"], float)


def text(o): return f"phone position checked: it stands {o['moved_mm']:.0f} mm (seen on the table) and {o['turned_deg']} deg from its calibrated place; arm outline {o['outline']:.2f}, {o['points']} points, {o['px']} px"


def refresh(src, camera, seg, table_z, kit_camera):
    """For the start of a program: -> (camera to use, message, ok)"""
    if "self check" in str(camera.get("made", "")): return camera, "phone position NOT checked: camera_tower.json was shifted by the self check", False
    if not (REF / "ref.json").exists(): return camera, "phone position NOT checked: no reference picture (python phone_moved.py remember)", False
    if json.loads((REF / "ref.json").read_text())["camera"].get("made") != kit_camera.get("made"): return camera, "phone position NOT checked: there is a newer calibration. Delete camera_tower.json, then run: python phone_moved.py remember", False
    if seg is None: return camera, "phone position NOT checked: no detector", False
    o = refit(src.frame("top"), src.read(), seg, table_z)
    return (o["cam"], text(o) + ". Corrected", True) if o["ok"] else (camera, "phone position NOT corrected: " + o["why"], False)


def main():
    import server as V
    what = sys.argv[1] if len(sys.argv) > 1 else "show"
    if what not in ("show", "fix", "remember"): sys.exit(__doc__)
    S = V.settings(); kit = V.load_camera(V.KIT / "camera.json"); tz = kit.get("table_z", S.get("table_z", -.008)); seg = V.detector(S.get("detector"), S.get("token", "")); src = V.RealArm(S.get("port", "auto"), S.get("robot_id", "my_follower"), S.get("front_cam", "zmq"))
    try: rgb, r = src.frame("top").copy(), src.read()
    finally: src.close()
    if what == "remember":
        from robust.calib_cam import ArmSil, iou
        from robust.runtime import arm_mask
        q = np.r_[np.radians(r[:5] + np.array(kit["joint_offset_deg"][:5])), jaw_rad(r[5])]; a = iou(arm_mask(seg, rgb), ArmSil().render(q, np.array(kit["R"]), np.array(kit["t"]), kit["f"]))
        if a < LIMITS["outline"]: sys.exit(f"Not kept: the arm's outline does not fit the calibration ({a:.2f}). Run the kit's calibrate first.")
        REF.mkdir(exist_ok=True); cv2.imwrite(str(REF / "ref.png"), rgb[..., ::-1]); (REF / "ref.json").write_text(json.dumps(dict(reading=r.round(3).tolist(), camera=kit), indent=1)); print(f"kept: arm outline {a:.2f}"); return
    o = refit(rgb, r, seg, tz); print(text(o) if "px" in o else ""); print("OK" if o["ok"] else "NOT OK: " + o["why"])
    if what == "fix" and o["ok"]: (HERE / "camera_tower.json").write_text(json.dumps(o["cam"], indent=1)); print("written: camera_tower.json")
    sys.exit(0 if o["ok"] else 1)


if __name__ == "__main__": main()
