"""Geometry of the user's SO-101: joint limits, inverse kinematics and collision checks. No hardware access in this file.

Three angle conventions meet here:
  reading   what LeRobot reports (5 joints in degrees, gripper 0..100)
  model     angle in the MuJoCo model, radians; model = reading + joint_offset_deg (found by the kit's `calibrate`)
  hand pose x y z of the grip point (m, arm base frame), pitch (90 = straight down), turn (roll about the pointing direction)
The arm model is the one in the Code Red kit, because its wrist-roll range is the one measured on this arm
(-257..-11 deg), not the stock range in robots/so101.
"""
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT)) if str(ROOT) not in sys.path else None
import armfile  # noqa: E402

HERE = Path(__file__).resolve().parent
JN = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# Readings seen in the 13 Dec recordings, slightly widened (kit: robust/runtime.py). No command ever leaves this box.
READ_LO, READ_HI = armfile.READ_LO, armfile.READ_HI          # for the arm in use, see armfile.py
OFFSET_V3 = armfile.OFFSET                                   # deg, of the arm in use
REST_READING = armfile.REST_READING                   # folded pose the recordings start from
JAW = np.array([[-.1745, 1.5], [0, 16], [.6, 55], [1., 67], [1.5, 80], [1.7453, 85]]) / [1, 1e3]   # jaw angle -> gap at the tips
JAW_LO, JAW_HI = -0.17453, 1.74533
REF = .012            # the grip point lies this far from the fixed finger's face, towards the hinged finger
N_OBS = 8


def find_kit():
    """the folder that contains robust/"""
    return ROOT


def gap_of(reading): return float(np.interp(JAW_LO + np.clip(reading, 0, 100) / 100 * (JAW_HI - JAW_LO), JAW[:, 0], JAW[:, 1]))
def reading_of(gap): return float(np.clip(100 * (np.interp(gap, JAW[:, 1], JAW[:, 0]) - JAW_LO) / (JAW_HI - JAW_LO), 0, 95))
def jaw_rad(reading): return JAW_LO + np.clip(reading, 0, 100) / 100 * (JAW_HI - JAW_LO)


class ArmModel:
    def __init__(self, table_z=-.008, offset_deg=OFFSET_V3, phone=None, xml=None):
        self.tz = float(table_z); self.off = np.radians(np.asarray(offset_deg, float)[:5])
        s = mujoco.MjSpec.from_file(str(xml or find_kit() / "robust/so101/so101.xml")); B = mujoco.mjtGeom.mjGEOM_BOX
        g = s.body("gripper"); g.add_site(name="pinch", pos=[-.0079, 0, -.0965], quat=[0, .70710678, .70710678, 0])
        g.add_geom(name="held", type=B, size=[.001] * 3, contype=0, conaffinity=0, mass=0)
        s.worldbody.add_geom(name="table", type=B, size=[.6, .6, .02], pos=[.2, 0, self.tz - .02], contype=0, conaffinity=0)
        for i in range(N_OBS): s.worldbody.add_geom(name=f"obs{i}", type=B, size=[.001] * 3, pos=[5, i, 0], contype=0, conaffinity=0)
        s.worldbody.add_geom(name="phone", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.05, 0, 0], pos=[9, 9, 9] if phone is None else list(phone), contype=0, conaffinity=0)
        self.m = m = s.compile(); self.d = mujoco.MjData(m); J = [m.joint(j).id for j in JN]; self.qa, self.va = m.jnt_qposadr[J], m.jnt_dofadr[J][:5]
        self.site = m.site("pinch").id; self.body = m.site_bodyid[self.site]; self.jp = np.zeros((3, m.nv)); self.jr = self.jp.copy(); self.rng = np.random.default_rng(0)
        self.lo = np.radians(READ_LO[:5] + 1) + self.off; self.hi = np.radians(READ_HI[:5] - 1) + self.off
        self.lo[4], self.hi[4] = max(self.lo[4], m.jnt_range[J[4], 0] + .02), min(self.hi[4], m.jnt_range[J[4], 1] - .02)
        mujoco.mj_forward(m, self.d); self.pan = self.d.xanchor[J[0]][:2].copy()
        name = lambda i: m.body(m.geom_bodyid[i]).name
        self.solid = [i for i in range(m.ngeom) if m.geom_contype[i] and name(i) != "base"]            # moving arm parts
        self.finger = [i for i in self.solid if "pad" in m.geom(i).name]                               # may come close to the table
        self.near = [i for i in self.solid if name(i) in ("gripper", "moving_jaw", "wrist", "lower_arm")]
        self.rest = np.clip(np.radians(REST_READING) + self.off, self.lo, self.hi)
        self.obs, self.held = {}, None

    # ---- unit conversion
    def model(self, reading): return np.radians(np.asarray(reading, float)[:5]) + self.off
    def reading(self, q): return np.degrees(np.asarray(q, float) - self.off)

    # ---- kinematics
    def fk(self, q):
        self.d.qpos[self.qa[:5]] = q; mujoco.mj_kinematics(self.m, self.d); return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def R(self, pitch, turn, az):
        p, t = np.radians([pitch, turn]); h = np.array([np.cos(az), np.sin(az), 0]); a = np.cos(p) * h - np.sin(p) * np.array([0, 0, 1.]); l = np.array([-h[1], h[0], 0])
        y = np.cos(t) * l + np.sin(t) * np.cross(a, l); return np.c_[np.cross(y, a), y, a]

    def pose(self, q):
        """-> grip point (m, base frame), pitch, turn (deg)"""
        P, R = self.fk(q); az = -q[0]; h = np.array([np.cos(az), np.sin(az), 0]); a = R[:, 2]; l = np.array([-h[1], h[0], 0])
        return P + R[:, 1] * REF, float(np.degrees(np.arctan2(-a[2], a @ h))), float(np.degrees(np.arctan2(R[:, 1] @ np.cross(a, l), R[:, 1] @ l)))

    def solve(self, P, pitch, turn, q0, seeds=6, iters=80):
        """-> joint angles, mm error, deg error, ok"""
        m, d = self.m, self.d; P = np.asarray(P, float); best = None; pan = -np.arctan2(P[1] - self.pan[1], P[0] - self.pan[0])
        for k in range(seeds + 1):
            q = np.array(q0, float) if k == 0 else np.r_[pan, self.rng.uniform(self.lo[1:], self.hi[1:])]
            for _ in range(iters):
                p, R = self.fk(q); T = self.R(pitch, turn, -q[0]); g = p + R[:, 1] * REF; ep = P - g; er = .5 * sum(np.cross(R[:, i], T[:, i]) for i in range(3))
                if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < .004: break
                mujoco.mj_comPos(m, d); mujoco.mj_jac(m, d, self.jp, self.jr, g, self.body); Jr = self.jr[:, self.va].copy(); Jr[:, 0] = 0
                J = np.vstack([self.jp[:, self.va], .3 * Jr]); q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 3e-5 * np.eye(6), np.r_[ep, .3 * er]), -.25, .25), self.lo, self.hi)
            p, R = self.fk(q); T = self.R(pitch, turn, -q[0]); pe = 1e3 * np.linalg.norm(P - (p + R[:, 1] * REF)); re = np.degrees(np.arccos(np.clip((np.trace(R.T @ T) - 1) / 2, -1, 1)))
            sc = pe + re / 2 + .1 * np.abs(q - q0).sum()
            if best is None or sc < best[0]: best = (sc, q, pe, re)
            if best[2] < 1 and best[3] < 2 and k == 0: break
        return best[1], best[2], best[3], best[2] < 1.5 and best[3] < 3

    def line(self, q, T1):
        """Straight hand path (an arc round the base for big turns) -> list of joint angles, ok"""
        P0, p0, t0 = self.pose(q); P1, p1, t1 = T1; t1 = t0 + (t1 - t0 + 180) % 360 - 180; P1 = np.asarray(P1, float); c = np.r_[self.pan, 0]      # the short way round: -183 and 177 are the same turn
        a0, a1 = [np.arctan2(*(P - c)[1::-1]) for P in (P0, P1)]; r0, r1 = [np.linalg.norm((P - c)[:2]) for P in (P0, P1)]; arc = abs(a1 - a0) > .35
        n = int(np.clip(max(np.linalg.norm(P1 - P0) / .012, abs(p1 - p0) / 5, abs(t1 - t0) / 6, abs(a1 - a0) / .08), 3, 60)); out, bad, last = [], 0, q
        for k in range(1, n + 1):
            f = k / n; A = a0 + (a1 - a0) * f; r = r0 + (r1 - r0) * f
            Pk = np.array([c[0] + r * np.cos(A), c[1] + r * np.sin(A), P0[2] + (P1[2] - P0[2]) * f]) if arc else P0 + (P1 - P0) * f
            q, pe, re, _ = self.solve(Pk, p0 + (p1 - p0) * f, t0 + (t1 - t0) * f, last, seeds=0); bad = max(bad, pe + re / 3)
            if np.abs(q - last).max() > .45: return out, False
            last = q; out.append(q)
        return out, bad < 3

    # ---- what stands around the arm
    def set_box(self, name, pos, yaw, size):
        m, i = self.m, self.m.geom(name).id; h = np.asarray(size, float) / 2; m.geom_size[i] = h; m.geom_rbound[i] = np.linalg.norm(h); m.geom_aabb[i] = np.r_[0, 0, 0, h]
        m.geom_pos[i] = pos; m.geom_quat[i] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def set_obstacles(self, blocks):
        """blocks: {name: dict(pos=centre in base frame, yaw, size=(w, d, h))}"""
        self.obs = {}
        for i, (k, b) in enumerate(list(blocks.items())[:N_OBS]): self.set_box(f"obs{i}", b["pos"], b["yaw"], b["size"]); self.obs[k] = i
        for i in range(len(self.obs), N_OBS): self.set_box(f"obs{i}", [5, i, 0], 0, [.002] * 3)

    def set_held(self, H=None, size=None):
        """H: 4x4 pose of the held block in the hand frame (pinch site), or None"""
        m, i = self.m, self.m.geom("held").id; self.held = None if H is None else (np.array(H), np.array(size, float))
        if H is None: self.set_box("held", [0, 0, 0], 0, [.002] * 3); return
        S = np.eye(4); q = np.zeros(9); mujoco.mju_quat2Mat(q, m.site_quat[self.site]); S[:3, :3] = q.reshape(3, 3); S[:3, 3] = m.site_pos[self.site]; G = S @ H
        self.set_box("held", G[:3, 3], 0, size); u = np.zeros(4); mujoco.mju_mat2Quat(u, G[:3, :3].ravel()); m.geom_quat[i] = u

    def clearance(self, q, jaw=.6, skip=()):
        """Smallest distances in metres at this pose: moving arm to table (fingers and rest apart), to blocks, to the phone, and arm into itself."""
        m, d = self.m, self.d; d.qpos[self.qa[:5]] = q; d.qpos[self.qa[5]] = jaw; mujoco.mj_forward(m, d); D = lambda a, b, far=.06: mujoco.mj_geomDistance(m, d, a, b, far, None)
        t, p, h = m.geom("table").id, m.geom("phone").id, m.geom("held").id
        o = dict(finger=min(D(i, t) for i in self.finger), arm=min(D(i, t) for i in self.solid if i not in self.finger), phone=min(D(i, p, .15) for i in self.near), block=.06, block_name=None, blocks={}, held=.06)
        for k, i in self.obs.items():
            if k in skip: continue
            j = m.geom(f"obs{i}").id; v = min(D(a, j) for a in self.near)
            if self.held is not None: o["held"] = min(o["held"], D(h, j))
            o["blocks"][k] = v
            if v < o["block"]: o["block"], o["block_name"] = v, k
        if self.held is not None: o["held_table"] = D(h, t)
        o["self"] = min([c.dist for c in d.contact[:d.ncon]] + [0.]); return o


if __name__ == "__main__":     # reach map: which hand pitch reaches which distance and height
    A = ArmModel(); print("pan axis", A.pan, "limits deg", np.degrees(A.lo).round(), np.degrees(A.hi).round()); q0 = np.radians([0, -35, 25, 60, -90.])
    for turn in (0, -90, 180):
        print("turn", turn)
        for z in (.02, .06, .10, .14, .18):
            print(f"  z {1e3 * z:4.0f} mm above table: " + "  ".join(f"r{1e3 * r:.0f}:" + "/".join(str(p) for p in (90, 75, 60, 45, 30) if A.solve([A.pan[0] + r, 0, A.tz + z], p, turn, q0, seeds=5)[3]) for r in (.12, .16, .20, .24, .28, .32)))
    c = A.clearance(A.rest); print("folded pose", A.pose(A.rest), c)
