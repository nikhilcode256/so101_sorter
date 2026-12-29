"""The arm itself tells where the phone stands. Its joints are known, so its outline can be drawn for any place of the phone; where the drawn outline and the one in the picture
differ, the phone is somewhere else than believed. Every new pose of the arm adds to that, while it works. So nothing has to be measured beforehand, no pose is visited for it, and a phone
that was knocked is noticed at the next picture."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ARM = 7                                                                     # the eye's number for the arm
FLIP = np.diag([1., -1., -1.])
SHARP, FREE = 4.5, 12.                                                      # pixels by which an outline is off for reasons of its own (joints, bending, cables, the eye), and how many pieces of it err independently of each other
EDGE = 2.2                                                                  # the same where the outline is taken from the edges in the picture itself and not from what the eye takes for arm
FITS = .78                                                                  # share of the drawn outline that must lie on edges of the picture for a place of the phone to be believed: at the right place .9 and more, at places 5 cm or 5 degrees off .44, seldom .6 (real picture, scratch: edges.py)
DARK = 12.                                                                  # brightness (of 255) below which a picture is mostly noise. Above it an edge counts by the ratio of the two sides, not the difference: a black arm before something dark has edges too
LENS = .01, .10                                                             # how well the phone's focal length is known, as a share: for the phone it was measured with, for any other
NEW = np.array([.25, .25, .25, .35, .7, 9.])                                # rad: a pose tells something new when a joint is this far from where it was before


class ArmSight:
    def __init__(self, sil=None):
        if sil is None: from robust.calib_cam import ArmSil; sil = ArmSil()
        self.sil = sil; self.poses = []; self.last = None; self.G = None

    def slopes(self, rgb):
        """how fast the picture changes at every pixel, to the right and down, in the colour in which it changes most; and what counts as an edge in it"""
        if self.G is None or self.G[0] is not rgb:
            g = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), 1.); g = (np.log(g + DARK) * (255 / np.log(255 / DARK + 1))).astype(np.float32); a, b = (np.stack([cv2.Sobel(g[..., k], cv2.CV_32F, *d, scale=1 / 8) for k in range(3)], -1) for d in ((1, 0), (0, 1))); k = (a * a + b * b).argmax(-1)[..., None]; a, b = np.take_along_axis(a, k, -1)[..., 0], np.take_along_axis(b, k, -1)[..., 0]; self.G = rgb, a, b, max(float(np.quantile(np.hypot(a, b)[::4, ::4], .8)), 4.)
        return self.G[1:]

    def edges(self, rgb, seg, m, C, reach):
        """the drawn outline against the edges of the picture: at every point of it the strongest edge that runs the same way, up to `reach` pixels in or out -> point of the outline (n, 2), which way is out (n, 2),
        how far out the edge lies (n), whether there is one (n), the arm's depth there (n). Where something else covers the arm nobody looks"""
        from arm_model import jaw_rad
        a, b, least = self.slopes(rgb); R, t, f = np.asarray(C["R"], float), np.asarray(C["t"], float), float(C["f"]); D, Z = self.sil.render(np.append(m[:5], jaw_rad(100 * m[5])), R @ FLIP, t, f, 480, True); D = D.astype(np.uint8); y, x = np.nonzero(D - cv2.erode(D, np.ones((3, 3), np.uint8))); seg = np.asarray(seg); other = cv2.dilate(((seg > 0) & (seg != ARM)).astype(np.uint8), np.ones((3, 3), np.uint8)); ok = (x > 10) & (x < 629) & (y > 10) & (y < 469) & (other[y // 4, x // 4] == 0)
        i = np.flatnonzero(ok); i = i[::max(1, len(i) // 500)]; x, y = x[i], y[i]; s = cv2.GaussianBlur(D.astype(np.float32), (0, 0), 2.); n = -np.stack([cv2.Sobel(s, cv2.CV_32F, 1, 0)[y, x], cv2.Sobel(s, cv2.CV_32F, 0, 1)[y, x]], 1); n /= np.maximum(np.hypot(*n.T), 1e-6)[:, None]
        d = np.arange(-reach, reach + .1, .5); X, Y = (np.float32(p[:, None] + n[:, k:k + 1] * d) for k, p in enumerate((x, y))); at = lambda M: cv2.remap(M, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # noqa: E731
        g = np.abs(at(a) * n[:, :1] + at(b) * n[:, 1:]) if len(x) else np.zeros((0, len(d))); j = (g * np.exp(-.5 * (d / reach)**2)).argmax(1) if len(x) else np.zeros(0, int); return np.c_[x, y].astype(float), n, d[j], g[np.arange(len(x)), j] > least, Z[y, x].astype(float)

    def fits(self, rgb, seg, m, C):
        """share of the arm's outline, drawn for this place of the phone, that lies on edges of the picture"""
        p, _, _, there, _ = self.edges(rgb, seg, m, C, 3.); return float(there.mean()) if len(p) > 80 else 0.

    def news(self, m):
        """how much a picture of the arm in this pose says beyond the earlier ones, 0..1"""
        return 1. if not self.poses else float(min(1., min(np.abs((m - p) / NEW).max() for p in self.poses)))

    def lines(self, seg, m, C):
        """drawn outline against seen outline. seg: (120, 160), what the eye takes every cell for; m: joints (rad, share open); C: the phone, dict(R: x right, y down, z forward, t, f)
        -> J (n, 7): pixels by which a point of the outline leaves the seen arm when the phone shifts (3), turns (3), its lens grows (1); r (n): by how much it lies outside now"""
        from arm_model import jaw_rad
        R, t, f = np.asarray(C["R"], float), np.asarray(C["t"], float), float(C["f"]); D, Z = self.sil.render(np.append(m[:5], jaw_rad(100 * m[5])), R @ FLIP, t, f, 240, True); D = D.astype(np.uint8); y, x = np.nonzero(D - cv2.erode(D, np.ones((3, 3), np.uint8)))
        S = (np.asarray(seg) == ARM).astype(np.uint8); other = cv2.dilate(((np.asarray(seg) > 0) & (S == 0)).astype(np.uint8), np.ones((5, 5), np.uint8)); u, v = 2. * x + 1, 2. * y + 1; ok = (u > 14) & (u < 626) & (v > 14) & (v < 466) & (other[(v / 4).astype(int), (u / 4).astype(int)] == 0)
        if S.sum() < 60 or ok.sum() < 60: return None
        i = np.flatnonzero(ok); i = i[::max(1, len(i) // 400)]; x, y, u, v = x[i], y[i], u[i], v[i]; out = cv2.distanceTransform(1 - S, cv2.DIST_L2, 5); far = 4 * np.where(S > 0, .5 - cv2.distanceTransform(S, cv2.DIST_L2, 5), out - .5); far = cv2.GaussianBlur(far.astype(np.float32), (0, 0), .8); gx, gy = cv2.Sobel(far, cv2.CV_32F, 1, 0, scale=1 / 32), cv2.Sobel(far, cv2.CV_32F, 0, 1, scale=1 / 32)          # distance to the seen outline in pixels, and how it grows per pixel
        a, b = (u / 4 - .5).astype(np.float32)[None], (v / 4 - .5).astype(np.float32)[None]; at = lambda M: cv2.remap(M, a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0].astype(float); r, gx, gy = at(far) + 1., at(gx), at(gy)  # noqa: E731
        z = Z[y, x].astype(float); c = np.c_[(u - 320) / f, (v - 240) / f, np.ones(len(u))]; p = (c * z[:, None]) @ R.T; w = f / z[:, None] * np.c_[gx, gy, -(gx * c[:, 0] + gy * c[:, 1])] @ R.T          # p: from the phone to the point; w: pixels outwards per metre the point moves in the arm's frame
        return np.c_[-w, np.cross(w, p), gx * (u - 320) + gy * (v - 240)], r

    def close(self, rgb, seg, m, C, reach):
        """like lines(), but against the edges of the picture: exact to a pixel or two, right only when the place is nearly known"""
        p, n, d, there, z = self.edges(rgb, seg, m, C, reach)
        if there.sum() < 80: return None
        p, n, d, z = p[there], n[there], d[there], z[there]; R, f = np.asarray(C["R"], float), float(C["f"]); c = np.c_[(p - [320, 240]) / f, np.ones(len(p))]; q = (c * z[:, None]) @ R.T; w = f / z[:, None] * np.c_[n, -(n * c[:, :2]).sum(1)] @ R.T; return np.c_[-w, np.cross(w, q), (n * (p - [320, 240])).sum(1)], -d

    def aim(self, seg, m, C):
        """turns the phone C, where it stands, so that the drawn arm comes to lie on the seen one: tried is every shift of it over the picture"""
        from arm_model import jaw_rad
        seg = np.asarray(seg); S = cv2.copyMakeBorder(np.where(seg == ARM, 1., np.where(seg > 0, 0., -1.)).astype(np.float32), 120, 120, 160, 160, cv2.BORDER_CONSTANT, value=-1.)
        for _ in range(2):
            D = self.sil.render(np.append(m[:5], jaw_rad(100 * m[5])), C["R"] @ FLIP, C["t"], C["f"], 240).astype(np.float32); D = cv2.resize(D, (160, 120), interpolation=cv2.INTER_AREA)
            if D.sum() < 40: return C
            v, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(S, D, cv2.TM_CCORR)); w, h = 4. * (x - 160), 4. * (y - 120); b, a = np.nonzero(D > .5); u, v = 4 * a.mean() + 2, 4 * b.mean() + 2; ray = lambda u, v: np.array([(u - 320) / C["f"], (v - 240) / C["f"], 1.]) / np.linalg.norm([(u - 320) / C["f"], (v - 240) / C["f"], 1.])  # noqa: E731
            p, q = ray(u, v), ray(u + w, v + h); n = np.cross(q, p); C = dict(C, R=C["R"] @ Rotation.from_rotvec(n / max(np.linalg.norm(n), 1e-9) * np.arctan2(np.linalg.norm(n), p @ q)).as_matrix())
        return C

    def pull(self, rgb, seg, m, C, sd, aim=True):
        """from a guess to the place where the drawn arm lies on the arm in the picture: first onto what the eye takes for arm, then onto the edges -> (C, 7 x 7, share of the outline on edges)"""
        prior = np.diag(1 / np.repeat(np.square(np.asarray(sd, float)), [3, 3, 1])); C = self.aim(seg, m, C) if aim else C; x = np.zeros(7); A = np.zeros((7, 7))
        def step(L, soft, px):
            nonlocal x, A
            J, r = L; w = 1 / (1 + (r / soft)**2)**2; s2 = px**2 * max(len(r) / FREE, 1.); A = (J * w[:, None]).T @ J / s2; new = np.linalg.solve(A + prior, (J * w[:, None]).T @ (J @ x - r) / s2); far = np.abs(new - x).max(); x = new; return far
        for _ in range(8 if aim else 0):
            L = self.lines(seg, m, moved(C, x))
            if L is None: break
            if step(L, max(6., 2.2 * np.median(np.abs(L[1]))), SHARP) < .001: break
        for reach in (10., 6., 4., 3., 3.):
            L = self.close(rgb, seg, m, moved(C, x), reach)
            if L is None: break
            step(L, 2., EDGE)
        C = moved(C, x); return C, np.linalg.inv(A + prior), self.fits(rgb, seg, m, C)

    def find(self, rgb, seg, m, starts, sd=(.05, .12, LENS[0]), most=24, sure=.88, low=.05):
        """one picture of the arm -> where the phone stands. starts: places to begin with, the likeliest first; the phone may have been moved by about sd since. Tried is a start as it is, then turned onto the
        arm, then the same from places around it, until the drawn arm lies on the picture's own edges. -> (C, 7 x 7, share of the outline on edges); the caller compares the share with FITS"""
        r = np.random.default_rng(0); best = None; tries = [(C, False) for C in starts] + [(C, True) for C in starts] + [(moved(C, np.r_[r.normal(0, sd[0], 3), r.normal(0, [.3 * sd[1], .3 * sd[1], sd[1]]) @ np.asarray(C["R"]).T, r.normal(0, sd[2])]), True) for _ in range(most) for C in starts]
        for C, aim in tries[:most + 2 * len(starts)]:
            if C["t"][2] < low: continue
            o = self.pull(rgb, seg, m, C, sd, aim)
            if o[0]["t"][2] > low and (best is None or o[2] > best[2]): best = o
            if best is not None and best[2] >= sure: break
        return best

    def measure(self, seg, m, C, y, P, rounds=4, rgb=None):
        """y (7): shift, turn and lens (log of the focal length) of the phone against C as believed, P (7, 7): how sure -> (H, z, sd): what this picture says about them, as rows H @ y = z with errors sd;
        None if it says nothing. self.last: pixels by which the outlines differ before and after, share of the outline that fits"""
        n = self.news(m)
        if n < .3: return None
        prior = np.linalg.inv(P + 1e-12 * np.eye(7)); x = np.array(y, float); first = None
        for k in range(rounds):
            L = self.lines(seg, m, moved(C, x))
            if L is None: return None
            J, r = L; cut = max(6., 1.5 * 1.48 * np.median(np.abs(r))) if k < rounds - 1 else 6.; w = 1 / (1 + (r / cut)**2)**2; first = float(np.median(np.abs(r))) if first is None else first
            s2 = SHARP**2 * max(len(r) / FREE, 1.) / n; A = (J * w[:, None]).T @ J / s2; g = (J * w[:, None]).T @ (J @ x - r) / s2; new = np.linalg.solve(A + prior, g + prior @ y)
            if k < rounds - 1:
                step = new - x; x = new
                if np.abs(step[:3]).max() < .0005 and np.abs(step[3:6]).max() < .0007: break
        self.last = dict(before=first, after=float(np.median(np.abs(r))), fits=float((np.abs(r) < 6).mean())); sharp = False
        if rgb is not None:                                                  # near enough: now by the edges of the picture itself
            z = np.array(y, float) if self.fits(rgb, seg, m, moved(C, y)) >= self.fits(rgb, seg, m, moved(C, x)) else x
            for reach in (8., 5., 4., 3., 3.):
                L = self.close(rgb, seg, m, moved(C, z), reach)
                if L is None: break
                J, r = L; w = 1 / (1 + (r / 2.)**2)**2; s2 = EDGE**2 * max(len(r) / FREE, 1.) / n; A1 = (J * w[:, None]).T @ J / s2; g1 = (J * w[:, None]).T @ (J @ z - r) / s2; z = np.linalg.solve(A1 + prior, g1 + prior @ y)
            else:
                e = self.fits(rgb, seg, m, moved(C, z)); self.last["edges"] = e; sharp = e >= FITS
                if sharp: A, g = A1, g1
        l, V = np.linalg.eigh((A + A.T) / 2); ok = l > 1e-7 * l.max()
        if not sharp and (self.last["fits"] < .55 or self.last["after"] > 5): return None          # it does not fit like this from anywhere near
        self.poses.append(np.array(m, float)); return V[:, ok].T, (V[:, ok].T @ g) / l[ok], 1 / np.sqrt(l[ok])


def moved(C, y):
    """the camera C after a shift (3), a turn (3) and a change of its lens (log of the focal length)"""
    return dict(C, R=Rotation.from_rotvec(y[3:6]).as_matrix() @ np.asarray(C["R"], float), t=np.asarray(C["t"], float) + y[:3], f=float(C["f"]) * float(np.exp(y[6])))


def refine(sight, shots, C, sd):
    """pictures of the arm in several poses, all together -> the phone's place. shots: [(seg, m, rgb)], sd: (shift, turn, lens) or 7 x 7: how well C is known -> (C, 7 x 7)"""
    P = np.diag(np.repeat(np.square(sd), [3, 3, 1])) if np.ndim(sd) < 2 else np.array(sd, float); prior = np.linalg.inv(P + 1e-12 * np.eye(7)); shots = list(shots); keep = []

    def solve(x, how):
        """one round over all pictures. how: None by what the eye takes for arm, a number: by the edges of the picture that close to the drawn outline"""
        A, g = np.zeros((7, 7)), np.zeros(7)
        for seg, m, rgb in shots:
            L = sight.lines(seg, m, moved(C, x)) if how is None else sight.close(rgb, seg, m, moved(C, x), how)
            if L is None: continue
            J, r = L; soft, px = (max(6., 2.2 * np.median(np.abs(r))), SHARP) if how is None else (2., EDGE); w = 1 / (1 + (r / soft)**2)**2; s2 = px**2 * max(len(r) / FREE, 1.); A += (J * w[:, None]).T @ J / s2; g += (J * w[:, None]).T @ (J @ x - r) / s2
        return np.linalg.solve(A + prior, g), A
    good = lambda x: float(np.mean([sight.fits(rgb, seg, m, moved(C, x)) for seg, m, rgb in shots]))  # noqa: E731
    for m in [m for _, m, _ in shots]:
        if sight.news(m) >= .3: sight.poses.append(np.array(m, float)); keep.append(len(keep))
    if not shots: return C, P
    ways = []
    for far in (0, 4):                                                       # straight onto the edges, or first onto what the eye takes for arm: whichever ends better
        x = np.zeros(7)
        for how in (None,) * far + (10., 6., 4., 3., 3.): x, A = solve(x, how)
        ways.append((good(x), x, A))
        if ways[-1][0] > .88: break
    fit, x, A = max(ways, key=lambda w: w[0]); sight.last = dict(edges=fit)
    if fit < min(FITS, good(np.zeros(7))): return C, P
    return moved(C, x), np.linalg.inv(A + prior)
