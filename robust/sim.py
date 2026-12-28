"""MuJoCo SO-101 sorting scene. World frame = arm base frame; the table height below the base is randomised.

One world-model step is one 0.5 s segment: action = [dx, dy, dz (m), dyaw (rad), grip (0 closed .. 1 open)].
Units at the arm boundary match LeRobot: 5 joints in degrees, gripper 0..100.
"""
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
COL = ("red", "green", "blue")
RGBA = dict(red=[.85, .1, .12, 1], green=[.1, .75, .15, 1], blue=[.12, .25, .8, 1])
SEG, HZ = 15, 30
MAXD, MAXYAW, MAXLAG = 0.08, 0.9, 0.06
JN = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
BIN_R, BIN_H = 0.052, 0.058
# Arm motors fitted by replaying v3 leader commands (3 episodes; 8 others held out): median hand error 18.3 -> 6.5 mm.
KP, KV, FMAX = 4.0, 2.0, 2.2  # multipliers on the so101.xml arm servos; the gripper is unfitted


def any_sizes(rng):
    """cube half sizes and bins of any reasonable size and shape. r: inner radius at the rim (for a square bin: half its inner width), base: the same at the floor"""
    half = rng.uniform(.010, .025, 3)
    if rng.random() < .3: half = np.clip(rng.uniform(.012, .025) + rng.normal(0, .0007, 3), .010, .025)  # often all cubes are alike
    one = lambda: dict(r=float(rng.uniform(.034, .075)), h=float(rng.uniform(.012, .10)), base=float(rng.uniform(.55, 1.)), square=bool(rng.random() < .4), yaw=float(rng.uniform(0, np.pi / 2)))  # noqa: E731
    B = [one()] * 3 if rng.random() < .5 else [one() for _ in range(3)]
    return half, [dict(b, r=max(b["r"], 1.3 * float(half.max()) + .008)) for b in B]


def build(rng=None, half=(0.0185, 0.0195, 0.018), bins=None):
    rng = rng or np.random.default_rng(0)
    s = mujoco.MjSpec()
    s.option.timestep = 1 / 240
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    s.visual.global_.offwidth, s.visual.global_.offheight = 640, 480
    w = s.worldbody; bh = float(rng.uniform(.033, BIN_H))  # bowl height is uncertain (35 mm from outlines, 60 by another estimate): cover both
    w.add_light(pos=[0.3, -0.3, 1.2], dir=[0, 0.2, -1])
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[.6, .6, .02], pos=[.2, 0, -.02], rgba=[.3, .22, .18, 1])
    for i, c in enumerate(COL):
        b = w.add_body(name=f"cube_{c}", pos=[.2, .1 * i, .02])
        b.add_freejoint()
        b.add_geom(name=f"cube_{c}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half[i]] * 3, mass=float(rng.uniform(.015, .045)),
                   friction=[float(rng.uniform(.6, 1.2)), .01, .001], condim=4, rgba=RGBA[c])
        b = w.add_body(name=f"bin_{c}", pos=[.3, .15 * (i - 1), 0], mocap=True)
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[.029, .002, 0], pos=[0, 0, .002], rgba=RGBA[c])
        n, r0, r1 = 14, .029, BIN_R; turn = 0.
        if bins is not None: n, r1, r0, bh, turn = 4 if bins[i]["square"] else 14, bins[i]["r"], bins[i]["r"] * bins[i]["base"], bins[i]["h"], bins[i]["yaw"]; s.geoms[-1].size[0] = r0
        slant = np.arctan2(r1 - r0, bh); L = np.hypot(r1 - r0, bh)
        for k in range(n):
            a = turn + 2 * np.pi * k / n; q1 = np.zeros(4); q2 = np.zeros(4); q = np.zeros(4)
            mujoco.mju_axisAngle2Quat(q1, np.array([0, 0, 1.]), a); mujoco.mju_axisAngle2Quat(q2, np.array([0, 1., 0]), slant)
            mujoco.mju_mulQuat(q, q1, q2)
            rm = (r0 + r1) / 2
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.0012, rm * np.tan(np.pi / n) * (1.12 if n > 4 else 1.), L / 2],
                       pos=[rm * np.cos(a), rm * np.sin(a), bh / 2], quat=q, rgba=RGBA[c])
    arm = mujoco.MjSpec.from_file(str(HERE / "so101/so101.xml"))
    s.attach(arm, frame=w.add_frame(), prefix="")
    return s.compile()


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Kin:
    """FK/IK for the arm alone. Also used on the real robot: joints in degrees in, base-frame pose out."""

    def __init__(self, m=None):
        self.m = m or mujoco.MjSpec.from_file(str(HERE / "so101/so101.xml")).compile()
        self.d = mujoco.MjData(self.m)
        self.pre = "" if mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_pan") >= 0 else "so101/"
        self.q = np.array([self.m.joint(self.pre + j).qposadr[0] for j in JN]); self.v = np.array([self.m.joint(self.pre + j).dofadr[0] for j in JN])[:5]
        self.lo, self.hi = np.array([self.m.joint(self.pre + j).range for j in JN]).T
        self.site = next(i for i in range(self.m.nsite) if self.m.site(i).name.endswith("tcp"))
        self.jp, self.jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))

    def fk(self, q5):
        self.d.qpos[self.q[:5]] = q5
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    @staticmethod
    def yaw_tilt(R):
        return float(np.arctan2(R[1, 1], R[0, 1])), float(np.arccos(np.clip(-R[2, 2], -1, 1)))

    def ik(self, p, yaw, q0, iters=60):
        """Position first, then point down, then yaw (soft). Returns (q5 rad, position error m)."""
        best = None
        for start in (np.asarray(q0, float), np.array([np.arctan2(-p[1], p[0]), 0., .3, 1.2, -2.3])):
            q = np.clip(start, self.lo[:5], self.hi[:5])
            for it in range(iters):
                w = 1.0 if it < iters // 3 else 0.04  # near full reach the tool must tilt: give position priority
                x, R = self.fk(q); ep = p - x
                mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
                y = np.array([np.cos(yaw), np.sin(yaw), 0])
                eo = .25 * np.cross(R[:, 2], [0, 0, -1.]) + .15 * np.array([0, 0, 1.]) * np.sin(wrap(yaw - self.yaw_tilt(R)[0]))
                e = np.r_[ep * 5, w * eo]; J = np.vstack([self.jp[:, self.v] * 5, w * self.jr[:, self.v] * np.array([.25, .25, .15])[:, None]])
                dq = J.T @ np.linalg.solve(J @ J.T + 2e-4 * np.eye(6), e)
                q = np.clip(q + np.clip(dq, -.25, .25), self.lo[:5], self.hi[:5])
                if it > iters // 3 and np.abs(dq).max() < 2e-4: break
            x, R = self.fk(q); err = np.linalg.norm(p - x)
            if best is None or err < best[1] - .002: best = (q, err)
            if err < .004: break
        return best


class Sim:
    def __init__(self, seed=0, wide=False):
        """wide: cubes of 20 to 50 mm and round or square bins of any size, instead of the ones on our table"""
        self.rng = np.random.default_rng(seed); self.wide = wide; self.new_model()

    def new_model(self):
        self.half = self.rng.uniform(.017, .0205, 3); self.bin_dims = None; self.br, self.bh = np.full(3, BIN_R), np.full(3, .045)
        if self.wide: self.half, self.bin_dims = any_sizes(self.rng); self.br, self.bh = np.array([b["r"] for b in self.bin_dims]), np.array([b["h"] for b in self.bin_dims])
        self.m = build(self.rng, self.half, self.bin_dims); self.d = mujoco.MjData(self.m); self.kin = Kin(self.m)
        pre = self.kin.pre
        self.act = np.array([self.m.actuator(pre + j).id for j in JN])
        self.cq = [self.m.joint(self.m.body(f"cube_{c}").jntadr[0]).qposadr[0] for c in COL]
        self.cg = [self.m.geom(f"cube_{c}").id for c in COL]; self.mb = [self.m.body(f"bin_{c}").mocapid[0] for c in COL]
        gb = [i for i in range(self.m.nbody) if self.m.body(i).name.endswith("gripper")]
        self.moving = {i for i in range(self.m.nbody) if "jaw" in self.m.body(i).name}; self.fixed = set(gb)
        A = self.act[:5]; m = self.m
        m.actuator_gainprm[A, 0] *= KP; m.actuator_biasprm[A, 1] *= KP; m.actuator_biasprm[A, 2] *= KV; m.actuator_forcerange[A] *= FMAX
        self.gain0 = self.m.actuator_gainprm.copy(), self.m.actuator_biasprm.copy()

    def reset(self, mode=None):
        r, d = self.rng, self.d
        mujoco.mj_resetData(self.m, d)
        self.delay = int(r.integers(1, 4)); k = r.uniform(.7, 1.3); self.m.actuator_gainprm[:, 0] = self.gain0[0][:, 0] * k; self.m.actuator_biasprm[:, 1] = self.gain0[1][:, 1] * k
        self.tz = r.uniform(-.03, .002); self.m.geom_pos[self.m.geom("table").id][2] = self.tz - .02
        q0 = np.array([r.uniform(-.6, .6), -.6, .5, 1.3, r.uniform(-3., -1.4)]); q0 = np.clip(q0 + r.normal(0, .08, 5), self.kin.lo[:5], self.kin.hi[:5])
        d.qpos[self.kin.q[:5]] = q0; d.qpos[self.kin.q[5]] = .6; d.ctrl[self.act[:5]] = q0; d.ctrl[self.act[5]] = .6
        def xy(rmin=.16, rmax=.34):
            a, R = r.uniform(-1.0, 1.0), np.sqrt(r.uniform(rmin**2, rmax**2)); return np.array([.03 + R * np.cos(a), R * np.sin(a)])
        for k in range(2000):
            B = np.array([xy(.2, .35) for _ in COL])
            if all(np.linalg.norm(B[i] - B[j]) > (.125 if not self.wide else (self.br[i] + self.br[j]) * 1.25 + .012) for i in range(3) for j in range(i)): break
        else: self.new_model(); return self.reset(mode)  # these bins do not fit within reach together
        for i in range(3): d.mocap_pos[self.mb[i]] = [*B[i], self.tz]
        mode = mode or r.choice(["free", "cluster", "stack", "binned"], p=[.55, .2, .1, .15]); self.mode = mode
        C = []
        for i in range(3):
            z = self.tz + self.half[i] + .001
            for _ in range(400):
                if mode == "cluster" and C: p = C[0][:2] + r.uniform(-.065, .065, 2); sep = .042 if not self.wide else 1.45 * (self.half.max() * 2)
                elif mode == "stack" and C and i < 2: p = C[0][:2] + r.normal(0, .002, 2); z = C[-1][2] + self.half[i - 1] + self.half[i] + .001; C.append([*p, z]); break
                elif mode == "binned" and i == 0: j = r.integers(1, 3); C.append([*B[j], self.tz + .035 if not self.wide else self.tz + self.half[0] + .012]); break
                else: p = xy(); sep = .055 if not self.wide else 1.45 * (self.half.max() * 2) + .008
                if (np.linalg.norm(B - p, axis=1) - self.br * (1.3 if self.wide else 1.) - (self.half[i] * 1.45 if self.wide else .03)).min() > 0 and all(np.linalg.norm(p - c[:2]) > sep for c in C) and np.linalg.norm(p) > .13:
                    C.append([*p, z]); break
            else: return self.reset("free")
        for i in range(3):
            a = r.uniform(-np.pi, np.pi) if mode != "stack" else r.normal(0, .1)
            d.qpos[self.cq[i]:self.cq[i] + 7] = [*C[i], np.cos(a / 2), 0, 0, np.sin(a / 2)]
        self.cmd = q0.copy(); self.grip = d.ctrl[self.act[5]]; self.buf = [d.ctrl[self.act].copy()] * self.delay  # command latency, frames
        for _ in range(60): mujoco.mj_step(self.m, d)
        return self.state()

    def state(self):
        d = self.d; mujoco.mj_forward(self.m, d); x = d.site_xpos[self.kin.site].copy(); R = d.site_xmat[self.kin.site].reshape(3, 3)
        yaw, tilt = Kin.yaw_tilt(R); jaw = (d.qpos[self.kin.q[5]] - self.kin.lo[5]) / (self.kin.hi[5] - self.kin.lo[5])
        cubes = np.array([d.qpos[a:a + 3] for a in self.cq]); q = np.array([d.qpos[a + 3:a + 7] for a in self.cq])
        cyaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2]**2 + q[:, 3]**2))
        touch = [[False, False] for _ in COL]
        for c in range(d.ncon):
            g = d.contact[c].geom
            for i, cg in enumerate(self.cg):
                if cg in g:
                    b = self.m.geom_bodyid[g[0] if g[1] == cg else g[1]]
                    touch[i][0] |= b in self.fixed; touch[i][1] |= b in self.moving
        return dict(tcp=x, yaw=yaw, tilt=tilt, jaw=float(jaw), cubes=cubes, cyaw=cyaw, half=self.half.copy(), held=np.array([a and b for a, b in touch]),
                    bins=d.mocap_pos[self.mb][:, :2].copy(), tz=self.tz, br=self.br.copy(), bh=self.bh.copy())

    def step(self, a, on_frame=None):
        """Run one segment open loop; a = [dx, dy, dz, dyaw, grip]. The commanded pose, not the sagged one, is advanced."""
        x, R = self.kin.fk(self.cmd)
        if np.linalg.norm(x - self.d.site_xpos[self.kin.site]) > MAXLAG:  # blocked arm: restart from where it really is
            self.cmd = np.clip(self.d.qpos[self.kin.q[:5]], self.kin.lo[:5], self.kin.hi[:5]); x, R = self.kin.fk(self.cmd)
        yaw = Kin.yaw_tilt(R)[0]; a = np.asarray(a, float)
        p = x + np.clip(a[:3], -MAXD, MAXD); p[2] = max(p[2], self.tz + .018)
        q, _ = self.kin.ik(p, yaw + np.clip(a[3], -MAXYAW, MAXYAW), self.cmd)
        g = self.kin.lo[5] + np.clip(a[4], 0, 1) * (self.kin.hi[5] - self.kin.lo[5]); q0, g0 = self.cmd.copy(), self.grip
        for k in range(SEG):
            t = min(1, (k + 1) / (SEG - 3)); self.buf.append(np.r_[q0 + t * (q - q0), g0 + min(1, 2 * t) * (g - g0)]); self.d.ctrl[self.act] = self.buf.pop(0)
            for _ in range(8): mujoco.mj_step(self.m, self.d)
            if on_frame: on_frame()
        self.cmd, self.grip = q, g
        return self.state()

    def cmd_pose(self):
        x, R = self.kin.fk(self.cmd); return x, Kin.yaw_tilt(R)[0]


BR, BH = BIN_R, .045  # bin size where none is given: the bowls on our table


def dims(s): return np.asarray(s.get("br", np.full(3, BR)), float), np.asarray(s.get("bh", np.full(3, BH)), float)


def in_bin(cube, b, tz, r=BR):
    """sideways inside a bin of inner radius r"""
    return np.linalg.norm(cube[..., :2] - b, axis=-1) < .77 * np.asarray(r)


def sorted_mask(s):
    r, h = dims(s); return in_bin(s["cubes"], s["bins"], s["tz"], r) & (s["cubes"][:, 2] - s["tz"] < .8 * h + s["half"] + .02) & ~s["held"].astype(bool)
