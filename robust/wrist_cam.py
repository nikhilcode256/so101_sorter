"""Calibrate the wrist camera from a printed ChArUco board lying still on the table.

The arm looks at the board from several poses. One fit finds the lens (focal length, distortion), where the camera sits on
the gripper, where the board lies, and - only if it clearly helps - small corrections to three joint zeros.
check() then measures the board with poses the fit never saw: that is the error to expect on real objects.

Frames: tool = the 'tcp' site of so101.xml, base = arm base. Camera is OpenCV style (x right, y down, z forward).
Joint angles are model angles (LeRobot reading + the kit's joint offset), as everywhere else in the kit.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

NX, NY, SQUARE, MARK = 9, 6, .028, .75  # squares across and down, square size (m), marker size / square size
FIX = (1, 2, 3)  # joints whose zero may be corrected: lift, elbow, wrist flex. Pan and roll cannot be told from board / camera pose
NP = 17  # numbers in the fit without joint corrections: lens 5, camera on tool 6, board in base 6
# Model angles (deg), gripper nearly shut. Picked near poses the arm reached in the v3 recordings; the lowest point of the arm stays
# 6 cm or more above the table, and the hand 2 cm or more from the rest of the arm, on every move in this order. The board's middle is 28 cm in front of the arm's axis.
POSES = [[17, -61, 60, 49, -98, 5], [8, -52, 70, 25, -57, 5], [-2, -102, 57, 75, -42, 5], [5, -65, 2, 98, -83, 5], [22, -60, 1, 97, -112, 5], [33, -82, 27, 97, -141, 5],
         [1, -34, 33, 67, -144, 5], [25, -4, -10, 89, -176, 5], [-8, 15, -24, 98, -209, 5], [-12, -4, -6, 93, -248, 5], [8, -22, 30, 63, -251, 5], [7, -45, 48, 59, -203, 5],
         [5, -96, 77, 58, -148, 5], [13, -23, -16, 94, -137, 5], [0, 13, -39, 96, -118, 5], [18, 15, -19, 88, -128, 5], [-1, 27, -34, 96, -91, 5], [-3, 27, -48, 94, -64, 5],
         [-12, -3, -25, 98, -46, 5], [7, -11, -26, 94, -69, 5]]


def make_board(square=SQUARE):
    return cv2.aruco.CharucoBoard((NX, NY), square, square * MARK, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))


def corners(square=SQUARE): return np.asarray(make_board(square).getChessboardCorners(), float)


def page(path, dpi=300):
    """A4 landscape PDF at true size, with a 100 mm line to check the printer's scaling."""
    from PIL import Image
    mm = dpi / 25.4; W, H = round(297 * mm), round(210 * mm); s = round(SQUARE * 1000 * mm); im = np.full((H, W), 255, np.uint8)
    b = make_board().generateImage((NX * s, NY * s), marginSize=0); x, y = (W - NX * s) // 2, round(12 * mm); im[y:y + NY * s, x:x + NX * s] = b
    y1 = y + NY * s + round(9 * mm); x1 = x + round(100 * mm); cv2.line(im, (x, y1), (x1, y1), 0, 3)
    for u in (x, x1): cv2.line(im, (u, y1 - 25), (u, y1 + 25), 0, 3)
    cv2.putText(im, "This line must be 100 mm. Print at 100 %, not 'fit to page'.", (x, y1 + 85), 0, 1.5, 0, 3, cv2.LINE_AA); cv2.putText(im, "THIS EDGE TOWARDS THE ARM", (x1 + 260, y1 + 12), 0, 1.7, 0, 4, cv2.LINE_AA)
    Image.fromarray(im).save(path, resolution=dpi); return path


def detect(rgb, square=SQUARE):
    """-> (corner ids, pixels [n,2]); empty if the board is not seen well enough."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); p = cv2.aruco.CharucoParameters(); p.minMarkers = 2
    d = cv2.aruco.DetectorParameters(); d.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.CharucoDetector(make_board(square), p, d)
    for im in (g, cv2.createCLAHE(3, (8, 8)).apply(cv2.GaussianBlur(g, (0, 0), 1.))):  # second try: dim or grainy pictures
        c, i, _, _ = det.detectBoard(im)
        if i is not None and len(i) >= 6:
            i, c = i.ravel(), c.reshape(-1, 2).astype(float); X = corners(square)[i]
            if np.linalg.matrix_rank(X[:, :2] - X[:, :2].mean(0), tol=square / 2) == 2: return i, c
    return np.zeros(0, int), np.zeros((0, 2))


# ------------------------------------------------------------------ model
def split(p): return p[:5], Rot.from_rotvec(p[5:8]).as_matrix(), p[8:11], Rot.from_rotvec(p[11:14]).as_matrix(), p[14:17], p[17:20]


def tool(kin, q, dq):
    r = np.radians(np.asarray(q, float)[:5]).copy(); r[list(FIX)] += np.radians(dq); return kin.fk(r)


def to_px(c, lens):
    f, cx, cy, k1, k2 = lens; u = c[:, :2] / np.maximum(c[:, 2:], 1e-3); r = (u**2).sum(1, keepdims=True); return u * (1 + k1 * r + k2 * r**2) * f + [cx, cy]


def ray(px, lens):
    f, cx, cy, k1, k2 = lens; d = (np.asarray(px, float) - [cx, cy]) / f; u = d.copy()
    for _ in range(12): r = (u**2).sum(1, keepdims=True); u = d / (1 + k1 * r + k2 * r**2)
    return np.c_[u, np.ones(len(u))]


def residual(p, V, kin, X, free):
    p = np.r_[p, np.zeros(3)] if not free else p; lens, RX, tX, RB, tB, dq = split(p); out = []
    for q, i, c in V:
        x, R = tool(kin, q, dq); W = X[i] @ RB.T + tB; out.append((to_px(((W - x) @ R - tX) @ RX, lens) - c).ravel())
    prior = [(p[1] - 320) / 15, (p[2] - 240) / 15, p[3] / .3, p[4] / .3]  # keeps the lens sane when the board fills only part of the picture
    return np.r_[np.concatenate(out), prior, *([dq / .7] if free else [])]


def solve(V, kin, square, p0, free):
    n = NP + 3 * free; p0 = np.r_[p0, np.zeros(3)][:n] if len(p0) < n else p0[:n]; s = np.r_[100, 10, 10, .1, .1, [.1] * 3, [.01] * 3, [.1] * 3, [.01] * 3, [1.] * 3][:n]
    return least_squares(residual, p0, x_scale=s, loss="soft_l1", f_scale=2., args=(V, kin, corners(square), free), max_nfev=200)


def first_guess(V, kin, square):
    X = corners(square); O, I = [X[i].astype(np.float32) for _, i, _ in V], [c.astype(np.float32) for _, _, c in V]
    K0 = np.array([[700., 0, 320], [0, 700, 240], [0, 0, 1]]); fl = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
    _, K, D, rv, tv = cv2.calibrateCamera(O, I, (640, 480), K0, np.zeros(5), flags=fl); D = D.ravel(); T = [tool(kin, q, np.zeros(3)) for q, _, _ in V]; Rc = [cv2.Rodrigues(r)[0] for r in rv]; best = None
    for m in (cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_TSAI, cv2.CALIB_HAND_EYE_DANIILIDIS):
        try: RX, tX = cv2.calibrateHandEye([R for _, R in T], [x for x, _ in T], Rc, tv, method=m); tX = tX.ravel()
        except cv2.error: continue
        if not np.isfinite(tX).all() or np.linalg.norm(tX) > .5: continue
        RB = [R @ RX @ r for (_, R), r in zip(T, Rc)]; tB = [x + R @ (RX @ t.ravel() + tX) for (x, R), t in zip(T, tv)]
        p = np.r_[K[0, 0], 320, 240, D[0], 0, Rot.from_matrix(RX).as_rotvec(), tX, Rot.from_matrix(RB).mean().as_rotvec(), np.median(tB, 0)]; r = solve(V, kin, square, p, False)
        if best is None or r.cost < best.cost: best = r
    if best is None: raise RuntimeError("the poses are too alike to locate the camera")
    return best.x


def triangulate(V, p, kin):
    """Views [(q, ids, pixels)] -> {corner id: point in base frame}, for corners seen from directions at least 15 deg apart."""
    lens, RX, tX, _, _, dq = split(np.r_[p, np.zeros(3)][:20]); L = {}
    for q, i, c in V:
        x, R = tool(kin, q, dq); o = x + R @ tX; d = ray(c, lens) @ (R @ RX).T; d /= np.linalg.norm(d, axis=1, keepdims=True)
        for k, v in zip(i, d): L.setdefault(int(k), []).append((o, v))
    out = {}
    for k, l in L.items():
        if len(l) < 2 or min(a[1] @ b[1] for a in l for b in l) > np.cos(np.radians(15)): continue  # too narrow to tell depth
        A = [np.eye(3) - np.outer(v, v) for _, v in l]; out[k] = np.linalg.solve(sum(A), sum(M @ o for M, (o, _) in zip(A, l)))
    return out


def check(V, p, kin, square, free, rounds=14, seed=0):
    """Fit without 3 views, measure the board with those 3, repeat. -> dict of errors in mm on corners the fit was not given."""
    X = corners(square); rng = np.random.default_rng(seed); E, Z, S = [], [], []
    for _ in range(rounds):
        out = set(rng.choice(len(V), 3, replace=False)); r = solve([v for k, v in enumerate(V) if k not in out], kin, square, p, free).x; T = triangulate([V[k] for k in out], r, kin); _, _, _, RB, tB, _ = split(np.r_[r, np.zeros(3)][:20])
        for k, x in T.items(): e = (x - (RB @ X[k] + tB)); E.append(np.linalg.norm(e)); Z.append(abs(e @ RB[:, 2]))
        K = list(T); S += [abs(np.linalg.norm(T[a] - T[b]) - np.linalg.norm(X[a] - X[b])) for n, a in enumerate(K) for b in K[n + 1:] if np.linalg.norm(X[a] - X[b]) < .06]
    if len(E) < 20: return None
    return {n: [round(1e3 * float(v), 1) for v in np.percentile(e, [50, 90])] for n, e in (("position", E), ("height", Z), ("size", S or [np.nan]))} | dict(n=len(E))


def calibrate(V, kin, square=SQUARE):
    """V: [(model joint angles deg, corner ids, pixels)] -> result dict. Joint zeros are corrected only if unseen views agree."""
    p = first_guess(V, kin, square); e = np.array([np.median(np.linalg.norm(residual(p, [v], kin, corners(square), False)[:-4].reshape(-1, 2), axis=1)) for v in V])
    keep = [v for v, x in zip(V, e) if x < max(12., 4 * np.median(e))]  # a view taken while something moved
    if len(keep) < 8: raise RuntimeError(f"only {len(keep)} pictures agree with each other: did the board move?")
    a = solve(keep, kin, square, p, False).x; ca = check(keep, a, kin, square, False); b = solve(keep, kin, square, a, True).x; cb = check(keep, b, kin, square, True)
    if ca is None or cb is None: raise RuntimeError("the pictures overlap too little to check the result")
    free = cb["position"][0] < .85 * ca["position"][0] and np.abs(b[17:]).max() < 3; p, c = (b, cb) if free else (a, ca); lens, RX, tX, RB, tB, dq = split(np.r_[p, np.zeros(3)][:20])
    px = np.linalg.norm(residual(p, keep, kin, corners(square), free)[:-4 - 3 * free].reshape(-1, 2), axis=1); n = RB[:, 2] * np.sign(RB[2, 2]); mid = RB @ corners(square).mean(0) + tB
    return dict(lens=lens.tolist(), R=RX.tolist(), t=tX.tolist(), joint_fix_deg=dq.tolist(), used=len(keep), dropped=len(V) - len(keep), px=[round(float(v), 2) for v in np.percentile(px, [50, 90])], error_mm=c, other_mm=ca if free else cb,
                table_z=float(mid[2]), table_tilt_deg=float(np.degrees(np.arccos(np.clip(n[2], -1, 1)))), board=dict(R=RB.tolist(), t=tB.tolist(), square=square))
