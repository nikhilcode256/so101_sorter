"""The things around the arm as point clouds: for checking paths, for what the hand holds, and for haiku_molmo's grip planner.
Nothing here knows shapes, colours or tasks. Lengths in metres.
"""
from types import SimpleNamespace as NS

import mujoco
import numpy as np
from scipy import ndimage

from arm_model import REF, ArmModel, jaw_rad, reading_of

TIP = .008           # the fingertips reach this far past the grip point
SOFTPAD = .005       # the fingers give a little and shapes are measured to about 4 mm: finer differences mean nothing
CELL = .004          # grid of the filled things
FEW = 4              # this many points may lie inside a finger: single wrong depth pixels must not block a path
SOFT = .008          # a thing right at the goal of a move may be approached this much closer than the others
EYE = .045           # the wrist camera's lens stays this far from the rest of the arm: its housing touched the upper arm at about 20 mm (23 Dec), and it reaches farther back than to the sides


def solid(P, floor):
    """Seen points -> the thing filled down to what it stands on (cameras see only its surface). Points on a CELL grid."""
    P = P[P[:, 2] > floor + .003]
    if len(P) < 4: return np.zeros((0, 3))
    i = np.floor(P[:, :2] / CELL).astype(int); lo = i.min(0) - 1; i -= lo; H = np.full(i.max(0) + 2, -np.inf); np.maximum.at(H, tuple(i.T), P[:, 2])
    n = np.zeros(H.shape, int); np.add.at(n, tuple(i.T), 1); H[(n < 2) & (ndimage.uniform_filter((n > 0).astype(float), 3) < .3)] = -np.inf                          # lone cells are noise
    gap = ndimage.binary_closing(np.pad(np.isfinite(H), 2), np.ones((3, 3)))[2:-2, 2:-2] & ~np.isfinite(H); H = np.where(gap, ndimage.median_filter(np.where(np.isfinite(H), H, floor), 3), H); out = []
    for a, b in np.argwhere(np.isfinite(H)): z = np.arange(H[a, b], floor, -CELL); out.append(np.c_[np.full(len(z), (a + lo[0] + .5) * CELL), np.full(len(z), (b + lo[1] + .5) * CELL), z])
    return np.vstack(out) if out else np.zeros((0, 3))


def middle(S, X, reach=.025, band=.010):
    """X moved to the middle of the part it is on: the mean of what is about as high within `reach`, repeated. S: filled points, X: same frame.
    A small thing gives its centre, a long one stays where it was pointed at but in the middle of its width."""
    i = np.round(S[:, :2] / CELL).astype(int); _, n = np.unique(i, axis=0, return_inverse=True); n = n.ravel(); top = np.full(n.max() + 1, -np.inf); np.maximum.at(top, n, S[:, 2]); T = np.zeros((len(top), 3)); T[n, :2] = S[:, :2]; T[:, 2] = top; c = np.asarray(X, float)[:2].copy(); z = None
    for _ in range(12):
        N = T[np.linalg.norm(T[:, :2] - c, axis=1) < reach]
        if len(N) < 4: break
        z = np.percentile(N[:, 2], 80); m = N[N[:, 2] > z - band][:, :2].mean(0)
        if np.linalg.norm(m - c) < .0005: break
        c = m
    return None if z is None else np.r_[c, min(z, X[2])]


def touch(L, opening):
    """How well two flat fingers would hold what is between them: mm along the fingers where BOTH touch it, facing each other.
    L: points in the hand frame (x sideways, y from the fixed finger to the hinged one, z along the fingers, grip point at 0). One rule for every shape:
    a closing finger touches where the thing sticks out farthest towards it. On a rounded top, an edge or a sloping wall the two fingers touch only
    briefly or at different depths, and it is squeezed or turned out. -> (mm, mm of finger past the top)"""
    L = L[(np.abs(L[:, 0]) < .008) & (L[:, 2] < TIP) & (L[:, 1] > 0) & (L[:, 1] < opening)]
    if len(L) < 6: return 0., 0.
    z = np.arange(np.percentile(L[:, 2], 2), TIP + 1e-6, .001); E = np.full((len(z), 2), np.nan)
    for i, h in enumerate(z):
        y = L[np.abs(L[:, 2] - h) < .003, 1]
        if len(y) > 3: E[i] = np.percentile(y, [4, 96])
    if np.isnan(E).all(): return 0., 0.
    return float(((E[:, 0] < np.nanmin(E[:, 0]) + SOFTPAD) & (E[:, 1] > np.nanmax(E[:, 1]) - SOFTPAD)).sum()), 1e3 * (TIP - z[0])


def lean(L, opening):
    """Degrees between the direction in which the fingers close and the thing's surface where each of them meets it, the worse side; 0 = it stands square to them.
    A sloping wall, the side of something round, an edge: whatever the shape, the more it leans the easier it slides out (beyond the angle of friction nothing holds). L: as for touch"""
    M = L[(np.abs(L[:, 0]) < .008) & (L[:, 2] < TIP) & (L[:, 1] > -.001) & (L[:, 1] < opening + .001)]; worst = 0.
    if len(M) < 6: return 90.
    for s in (-1, 1):
        v = s * M[:, 1]; y = np.percentile(v, 97); z = np.median(M[v > y - .0015, 2]); N = L[(np.abs(L[:, 0]) < .010) & (np.abs(L[:, 2] - z) < .007) & (s * L[:, 1] > y - .004) & (s * L[:, 1] < y + .004)]
        if len(N) < 5: return 90.
        A = np.c_[np.ones(len(N)), N[:, [0, 2]]]; c = np.linalg.solve(A.T @ A + 1e-6 * len(N) * np.diag([1e-6, 1, 1]), A.T @ N[:, 1]); worst = max(worst, float(np.degrees(np.arctan(np.hypot(c[1], c[2])))))
    return worst


def few(v): n = min(FEW, len(v) - 1); return float(np.partition(v, n)[n])


class Heights:
    """how high the world is under any point: the table, or the top of what stands there"""

    def __init__(self, things, floor):
        self.floor = floor; self.lo = np.array([-.1, -.45]); self.H = np.full((160, 225), floor)
        for P in things:
            i = ((P[:, :2] - self.lo) / CELL).astype(int); ok = ((i >= 0) & (i < self.H.shape)).all(1); np.maximum.at(self.H, tuple(i[ok].T), P[ok, 2])

    def at(self, xy): i = ((np.asarray(xy) - self.lo) / CELL).astype(int); ok = ((i >= 0) & (i < self.H.shape)).all(-1); i = np.clip(i, 0, np.array(self.H.shape) - 1); return np.where(ok, self.H[i[..., 0], i[..., 1]], self.floor)


LENS = []


def lens(k):
    """where the wrist camera sits, in the hand frame (m)"""
    if not LENS: from wrist import Wrist; P, R = k.fk(k.rest); LENS.append(R.T @ (Wrist().cam(np.degrees(k.rest))["t"] - P))
    return LENS[0]


class Model(ArmModel):
    """real_tower's arm model, with the wrist camera on the hand; what stands around the arm and what it holds are clouds instead of boxes (base frame)"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.eye = lens(self); self.trunk = [i for i in range(self.m.ngeom) if self.m.geom_contype[i] and self.m.body(self.m.geom_bodyid[i]).name in ("base", "shoulder", "upper_arm", "lower_arm")]; self.things, self.free, self.soft, self.up, self.at_grip, self.slack = {}, set(), {}, None, None, (0., 0.)

    def set_obstacles(self, things):
        """things: {name: filled points}. free: names not checked at all (the hand is around them)."""
        if things.keys() == self.things.keys() and all(things[k] is self.things[k][0] for k in things): return
        self.things = {k: (P, P.mean(0), float(np.linalg.norm(P - P.mean(0), axis=1).max()), self.skin(P)) for k, P in things.items() if len(P)}; self.free &= set(self.things); self.heights = Heights([v[0] for v in self.things.values()], self.tz); self.field = None

    @staticmethod
    def skin(P):
        """outer points only: they decide every distance to something outside"""
        i = np.round(P / CELL).astype(int); i -= i.min(0) - 1; G = np.zeros(i.max(0) + 2, bool); G[tuple(i.T)] = True; return P[~ndimage.binary_erosion(G)[tuple(i.T)]]

    def solve(self, P, pitch, turn, q0, seeds=6, iters=80):
        """as ArmModel.solve, several times faster: the same steps with less arithmetic, and a try ends once it no longer moves (what cannot be reached used to take all 80 steps)"""
        m, d = self.m, self.d; P = np.asarray(P, float); best = None; pan = -np.arctan2(P[1] - self.pan[1], P[0] - self.pan[0]); (cp, ct), (sp, st) = np.cos(np.radians([pitch, turn])), np.sin(np.radians([pitch, turn])); E = 3e-5 * np.eye(6)
        def want(az): c, s = np.cos(az), np.sin(az); a = np.array([cp * c, cp * s, -sp]); y = np.array([-ct * s + st * sp * c, ct * c + st * sp * s, st * cp]); return np.array([[y[1] * a[2] - y[2] * a[1], y[0], a[0]], [y[2] * a[0] - y[0] * a[2], y[1], a[1]], [y[0] * a[1] - y[1] * a[0], y[2], a[2]]])
        for k in range(seeds + 1):
            q = np.array(q0, float) if k == 0 else np.r_[pan, self.rng.uniform(self.lo[1:], self.hi[1:])]; still = 0
            for _ in range(iters):
                p, R = self.fk(q); g = p + R[:, 1] * REF; ep = P - g; M = R @ want(-q[0]).T; er = .5 * np.array([M[1, 2] - M[2, 1], M[2, 0] - M[0, 2], M[0, 1] - M[1, 0]])
                if ep @ ep < 4e-8 and er @ er < 1.6e-5: break
                mujoco.mj_comPos(m, d); mujoco.mj_jac(m, d, self.jp, self.jr, g, self.body); J = np.vstack([self.jp[:, self.va], .3 * self.jr[:, self.va]]); J[3:, 0] = 0
                n = np.minimum(np.maximum(q + np.minimum(np.maximum(J.T @ np.linalg.solve(J @ J.T + E, np.r_[ep, .3 * er]), -.25), .25), self.lo), self.hi); still = still + 1 if np.abs(n - q).max() < 2e-4 else 0; q = n
                if still > 2: break
            p, R = self.fk(q); T = want(-q[0]); pe = 1e3 * np.linalg.norm(P - (p + R[:, 1] * REF)); re = np.degrees(np.arccos(np.clip(((R * T).sum() - 1) / 2, -1, 1))); sc = pe + re / 2 + .1 * np.abs(q - q0).sum()
            if best is None or sc < best[0]: best = (sc, q, pe, re)
            if best[2] < 1 and best[3] < 2 and k == 0: break
        return best[1], best[2], best[3], best[2] < 1.5 and best[3] < 3

    def set_held(self, P=None, up=None):
        """P: filled points of the held thing in the hand frame (pinch site), or None. up: the direction that was up when it was gripped, same frame"""
        self.held = None if P is None else np.asarray(P, float); self.up = up; self.slack = 0., 0.
        if P is not None:                                # measured edges may overlap a little where it stands now: that is not a collision, only more than that is
            O = [self.clearance(q) for q in np.atleast_2d(self.at_grip)]; self.slack = tuple(float(np.clip(-min(o[k] for o in O), 0, .012)) for k in ("held_table", "held"))

    def inside(self, W):
        """signed distance of points to the nearest thing, negative inside it"""
        if not self.things: return np.full(len(W), .06)
        if self.field is None:
            P = np.vstack([v[0] for v in self.things.values()]); lo = P.min(0) - .04; i = np.floor((P - lo) / CELL).astype(int); G = np.zeros(np.floor((P.max(0) + .04 - lo) / CELL).astype(int) + 1, bool); G[tuple(i.T)] = True
            G = ndimage.binary_closing(G); self.field = lo, CELL * (ndimage.distance_transform_edt(~G) - ndimage.distance_transform_edt(G))
        lo, D = self.field; i = np.floor((W - lo) / CELL).astype(int); ok = ((i >= 0) & (i < D.shape)).all(1); v = np.full(len(W), .04); v[ok] = D[tuple(i[ok].T)]; return v

    def held_at(self, q=None):
        """filled points of the held thing in the base frame"""
        P, R = self.fk(q); return P + self.held @ R.T

    def eye_gap(self):
        """distance from the wrist camera's lens to the nearest part of the arm that is not the hand, and to the table (m), in the pose the model was last put in"""
        m, d = self.m, self.d; X = d.site_xpos[self.site] + d.site_xmat[self.site].reshape(3, 3) @ self.eye
        return min(float(np.linalg.norm(np.maximum(np.abs((X - d.geom_xpos[i]) @ d.geom_xmat[i].reshape(3, 3) - m.geom_aabb[i, :3]) - m.geom_aabb[i, 3:], 0))) for i in self.trunk), float(X[2]) - self.tz

    def clearance(self, q, jaw=.6, skip=()):
        o = super().clearance(q, jaw, ()); m, d = self.m, self.d; o["self"] = min(o["self"], min(self.eye_gap()) - EYE); geo = [(d.geom_xpos[i] + d.geom_xmat[i].reshape(3, 3) @ m.geom_aabb[i, :3], d.geom_xmat[i].reshape(3, 3), m.geom_aabb[i, 3:]) for i in self.near]
        for k, (_, c, r, P) in self.things.items():
            if k in self.free: continue
            v = .06
            for x, R, h in geo:
                if np.linalg.norm(c - x) - r - np.linalg.norm(h) > .06: continue
                L = np.abs((P - x) @ R) - h; v = min(v, few(np.linalg.norm(np.maximum(L, 0), axis=1) + np.minimum(L.max(1), 0)))
            v += self.soft.get(k, 0.) + (SOFT if k in skip else 0.); o["blocks"][k] = v
            if v < o["block"]: o["block"], o["block_name"] = v, k
        if self.held is not None: W = d.site_xpos[self.site] + self.held @ d.site_xmat[self.site].reshape(3, 3).T; o["held_table"] = few(W[:, 2]) - self.tz + self.slack[0]; o["held"] = few(self.inside(W)) + self.slack[1]
        return o


class IK:
    """What haiku_molmo's planner asks of an arm, answered by Model. The planner's frame has z = 0 on the table."""
    TABLE = .005     # fingertips stay this far above the table: the servos hang a little lower than told
    SWING = .003     # the same while the finger closes; the guard refuses below 2 mm

    def __init__(self, k, q0): self.k, self.q0, self.st, self.up, self.shape = k, np.array(q0, float), NS(pan=k.pan), np.array([0, 0, k.tz]), {}
    def R(self, pitch, turn, az): return self.k.R(pitch, turn, az)
    def az(self, q): return -q[0]
    def solve(self, P, pitch, turn, q0=None, seeds=6): return self.k.solve(np.asarray(P) + self.up, pitch, turn, self.q0 if q0 is None else q0, seeds=seeds)
    def line(self, T1, q0=None): L, ok = self.k.line(self.q0 if q0 is None else q0, (np.asarray(T1[0]) + self.up, T1[1], T1[2])); return L, ok, 1.

    def corners(self, gap):
        """corners of the two fingers in the hand frame when they are `gap` apart: (fixed finger, hinged finger). They depend on the opening alone, so tip heights need no joint angles"""
        n = int(round(1e3 * min(max(gap, .002), .070)))
        if n not in self.shape:
            k, m, d = self.k, self.k.m, self.k.d; d.qpos[k.qa[:5]] = self.q0; d.qpos[k.qa[5]] = jaw_rad(reading_of(n / 1e3)); mujoco.mj_kinematics(m, d); p, R = d.site_xpos[k.site], d.site_xmat[k.site].reshape(3, 3); o = {}
            for i in k.finger: h = m.geom_aabb[i, 3:] * np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T; o.setdefault(m.body(m.geom_bodyid[i]).name != "gripper", []).append((d.geom_xpos[i] + (m.geom_aabb[i, :3] + h) @ d.geom_xmat[i].reshape(3, 3).T - p) @ R)
            self.shape[n] = np.vstack(o[False]), np.vstack(o[True])
        return self.shape[n]

    def tips(self, R, gap):
        """height of the lowest point of each finger above the grip point (metres, usually negative) for a hand turned like R"""
        return np.array([(C @ R[2]).min() for C in self.corners(gap)])

    def hits(self, q, jaw=.6):
        free, held = self.k.free, self.k.held; self.k.free, self.k.held = set(self.k.things), None
        try: c = self.k.clearance(q, jaw); low = min(self.k.clearance(q, j)["finger"] for j in (jaw / 2, 0.))        # the closing finger swings lower on its way
        finally: self.k.free, self.k.held = free, held
        return int(low < self.SWING or c["finger"] < self.TABLE or c["arm"] < .010 or c["phone"] < .06 or c["self"] < -.0015)

    def cloud_hits(self, q, g, cloud, margin=.0015):
        k, m, d = self.k, self.k.m, self.k.d; d.qpos[k.qa[:5]] = q; d.qpos[k.qa[5]] = jaw_rad(reading_of(g)); mujoco.mj_kinematics(m, d); P = cloud + self.up; P = P[np.linalg.norm(P - d.site_xpos[k.site], axis=1) < .2]; n = 0
        for i in k.near:
            if m.body(m.geom_bodyid[i]).name == "lower_arm": continue
            L = (P - d.geom_xpos[i]) @ d.geom_xmat[i].reshape(3, 3) - m.geom_aabb[i, :3]; n += int(np.all(np.abs(L) < m.geom_aabb[i, 3:] + margin, axis=1).sum())
        return n
