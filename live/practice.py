"""The practice world: arm, three cubes and three bins as physics sees them, without pictures, about 70 times faster than real time on one core.

Here the hand learns to deal with any situation instead of following a programmed grip. Every 0.2 s it gets what the cameras and motors would tell it (late, noisy, sometimes
nothing or something wrong) and answers with one small motion of its five joints and the fingers. Bins are loose things that can be pushed, tipped and stacked. Sizes, weights,
friction, motors, calibration errors and delays are drawn anew all the time; episodes start in any state, and things are knocked about on the way.

  Practice(seed).reset() -> obs          step(action) -> obs, reward, done, info          full() -> what only the critic may know
Units: metres, radians; actions -1..1 (share of the guard's speed limit; last one: fingers, + opens).
"""
from pathlib import Path

import mujoco
import numpy as np

from live import GAMMA
from live.belief import FIX, GAP, HI, LO, PAN, PHONE, WRIST, Belief
from live.mistakes import Mistakes
from live.view import CAM_F, CAM_R, CAM_T

HERE = Path(__file__).resolve().parent
ARM = HERE.parent / "robust/so101/so101.xml"
JN = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
COL = ("red", "green", "blue")
RING = np.array([[0., 0., .1], *([np.cos(a), np.sin(a), 1.] for a in np.arange(8) * np.pi / 4)])          # points of a bin by which it is recognised
TICK, TICKS, SUB = .04, 5, 10                 # the guard's clock; one decision every 5 ticks; physics steps per tick
VMAX = np.radians(15.)                        # rad/s, the guard's present limit; the hand also practises with up to twice that, and is told which
JAW_V = 2.                                    # share of the full opening per second
WALLS = 12                                    # wall pieces of a bin
SEEN = np.array([1, 0, 0, 1, 0, 0], np.uint8)       # what can stand in a camera's way
# how this arm's joints follow, fitted to recordings of the real arm (0.1 to 0.3 degrees off on parts not used for the fit): stiffness Nm/rad, damping, friction Nm, friction per Nm of load
KP, KV, FC, MU = np.array([30.4, 16.9, 15.7, 11.9, 35.3]), np.array([1.02, .93, .41, .19, 1.26]), np.array([.214, .227, .22, .12, .222]), np.array([.32, .21, .40, .54, .32])
DRIVE = .0455                                 # share of the motor's full force per degree behind the command, measured; the guard allows half of it to the arm and 30 % to the fingers
JAW_TURN = np.radians(131.)                   # the fingers' whole way, measured
WIN, SHAPE = 45., 20.                         # worth of a cube that lies in its bin; worth of the whole way there
TIPS = ("fixed", "gripper", [-.01095, 0, -.0998], [-.01145, 0, -.0974], [.00355, .0042, .0031]), ("moving", "moving_jaw", [-.00915, -.0774, .0189], [-.00815, -.0745, .0189], [.00415, .0035, .0042])
FLAT = ((-.01145, 0., -.09935), (.00355, .005, .00505)), ((-.00815, -.0765, .0189), (.00415, .0055, .0045))          # the box round each tip, as live/model.py takes it for the height of the fingers
REACH = np.load(HERE / "reach.npy")           # where this arm can hold a cube: layers of 2 cm from -3 cm up, then x from -10 cm and y from -45 cm in steps of 1 cm (from many random joint positions)


def in_reach(p, z):
    """can the fingers, pointing more down than sideways, hold a cube with its middle at height z over place p?"""
    i, j, k = int((z + .03) / .02), int((p[0] + .10) / .01), int((p[1] + .45) / .01); return 0 <= i < 16 and 0 <= j < 60 and 0 <= k < 90 and bool(REACH[i, j, k])


def lost_for_good(p, z):
    """no place within 2.5 cm at which the fingers could hold it"""
    return not any(in_reach((p[0] + x, p[1] + y), z) for x, y in ((0, 0), (.025, 0), (-.025, 0), (0, .025), (0, -.025)))


def quat(axis, a): q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), a); return q
def mul(a, b): q = np.zeros(4); mujoco.mju_mulQuat(q, a, b); return q
def small(w): return np.array([[1, -w[2], w[1]], [w[2], 1, -w[0]], [-w[1], w[0], 1]])          # a small turn


def build():
    s = mujoco.MjSpec(); o = s.option; o.timestep = TICK / SUB; o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST; o.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; o.impratio = 10; o.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
    B, C = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER; w = s.worldbody; w.add_geom(name="table", type=B, size=[.8, .8, .05], pos=[.2, 0, -.05], friction=[.05, .002, .0001])
    for i, c in enumerate(COL):
        b = w.add_body(name=f"cube_{c}", pos=[.2, .1 * i, .05]); b.add_freejoint(name=f"cube_{c}"); b.add_geom(name=f"cube_{c}", type=B, size=[.019] * 3, mass=.03, condim=4, friction=[.8, .01, .001])
    for i, c in enumerate(COL):
        b = w.add_body(name=f"bin_{c}", pos=[.35, .15 * (i - 1), .01]); b.add_freejoint(name=f"bin_{c}"); [b.add_geom(name=f"floor_{c}_{k}", type=B, size=[.03, .017, .001], quat=quat([0, 0, 1], k * np.pi / 3), mass=.007, friction=[.3, .005, .0001]) for k in range(3)]          # a round floor is three boxes across each other: a cube that lands on a thin disc with a corner is taken for centimetres deep and shot out of the bowl
        for k in range(WALLS): b.add_geom(name=f"wall_{c}_{k}", type=B, size=[.0012, .015, .02], pos=[.05, 0, .02], mass=.005, friction=[.3, .005, .0001])
    for g in s.geoms: g.solref = [.008, 1]                                                     # as hard as this time step allows: with the usual softness a light cube sinks into the table under the fingers
    arm = mujoco.MjSpec.from_file(str(ARM)); q = np.zeros(4); mujoco.mju_mat2Quat(q, CAM_R.ravel()); arm.body("gripper").add_geom(name="camera", type=B, size=[.030, .0125, .0135], pos=CAM_T - CAM_R[:, 2] * .016, quat=q, mass=.03, friction=[.4, .005, .0001])          # the camera's housing stands out and hits things too
    for finger, body, tip, box, half in TIPS:                                                   # the tips are round, as on the part itself: a flat tip stands on a cube where a round one slips off
        g = arm.geom(finger + "_pad_1"); g.pos, g.size = box, half; arm.body(body).add_geom(name=finger + "_pad_0", type=C, size=[.0046, .0031, 0], pos=tip, quat=quat([0, 1, 0], np.pi / 2), mass=0, friction=g.friction, condim=6, priority=1, solref=g.solref, solimp=g.solimp, group=3)
    s.attach(arm, frame=w.add_frame(), prefix="a_"); m = s.compile(); j = m.joint("a_gripper").id; m.jnt_range[j, 1] = m.jnt_range[j, 0] + JAW_TURN; m.actuator_ctrlrange[m.actuator("a_gripper").id, 1] = m.jnt_range[j, 1]; arm5 = [i for i in range(m.njnt) if m.joint(i).name.startswith("a_") and i != j]; m.jnt_range[arm5] = np.c_[LO - .02, HI + .02]; m.actuator_ctrlrange[[int(np.flatnonzero(m.actuator_trnid[:, 0] == i)[0]) for i in arm5]] = m.jnt_range[arm5]; return m          # the gripper's motor may go as far as its joint does, and the joints as far as those of the real arm: its wrist reaches 99 degrees, the drawing says 95


class Practice:
    def __init__(self, seed=0, easy=0., calm=False):
        """easy: 0 = the full range of conditions .. 1 = everything known and quiet; calm: nobody disturbs the scene"""
        self.r = np.random.default_rng(seed); self.easy, self.calm = easy, calm; self.m = m = build(); self.d = mujoco.MjData(m); J = [m.joint("a_" + j) for j in JN]
        self.q, self.v, self.act = np.array([j.qposadr[0] for j in J]), np.array([j.dofadr[0] for j in J]), np.array([m.actuator("a_" + j).id for j in JN]); self.jlo, self.jhi = m.jnt_range[J[5].id]
        self.cq = np.array([m.joint(f"cube_{c}").qposadr[0] for c in COL]); self.cv = np.array([m.joint(f"cube_{c}").dofadr[0] for c in COL]); self.bq = np.array([m.joint(f"bin_{c}").qposadr[0] for c in COL]); self.bv = np.array([m.joint(f"bin_{c}").dofadr[0] for c in COL])
        self.cg = np.array([m.geom(f"cube_{c}").id for c in COL]); self.cb = m.geom_bodyid[self.cg]; self.fg = np.array([[m.geom(f"floor_{c}_{k}").id for k in range(3)] for c in COL]); self.wg = np.array([[m.geom(f"wall_{c}_{k}").id for k in range(WALLS)] for c in COL]); self.bb = m.geom_bodyid[self.fg[:, 0]]
        self.hand, self.jaw = m.body("a_gripper").id, m.body("a_moving_jaw").id; name = [m.geom(i).name for i in range(m.ngeom)]; self.pads = [i for i, n in enumerate(name) if "pad" in n]; self.armg = np.array([m.body(m.geom_bodyid[i]).name.startswith("a_") for i in range(m.ngeom)]); self.table = m.geom("table").id
        self.owner = np.full(m.ngeom, -1); self.owner[self.cg] = range(3); self.owner[self.fg] = np.arange(3, 6)[:, None]; self.owner[self.wg] = np.arange(3, 6)[:, None]
        m.dof_damping[self.v] = .05; self.k = mujoco.MjData(m); self.tips = [(m.body("a_gripper").id, *map(np.array, FLAT[0])), (m.body("a_moving_jaw").id, *map(np.array, FLAT[1]))]; self.body = [i for i, n in enumerate(name) if n in ("a_palm", "a_moving_jaw_root", "a_fixed_jaw_root")]; self.pool = self.poses(); self.n = 0; self.draw()

    # ------------------------------------------------------------ geometry of the arm alone
    def corner(self, k, G): return min(k.geom_xpos[g][2] - np.abs(k.geom_xmat[g][6:9]) @ self.m.geom_size[g] for g in G)

    def fk(self, q, jaw=.3):
        """measured joints -> gripper place, rotation, height of the lowest finger corner (the body of the gripper counts with 6 mm more distance)"""
        k = self.k; k.qpos[self.q[:5]] = q; k.qpos[self.q[5]] = jaw; mujoco.mj_kinematics(self.m, k); return k.xpos[self.hand].copy(), k.xmat[self.hand].reshape(3, 3).copy(), min(*(k.xpos[b][2] + k.xmat[b][6:9] @ p - np.abs(k.xmat[b][6:9]) @ z for b, p, z in self.tips), self.corner(k, self.body) - .006)

    def wide(self, share): return self.jlo + share * (self.jhi - self.jlo)

    def poses(self, n=3000):
        """arm poses with the hand somewhere over the table, fingers pointing more down than up"""
        r = np.random.default_rng(5); out = []
        while len(out) < n:
            q = r.uniform(LO, HI); q[0] = r.uniform(-1.1, 1.1); x, R, low = self.fk(q, .6); p = x + R @ (FIX + [.018, 0, 0]); h = p[:2] - PAN          # R[:, 2] points back along the fingers
            if R[2, 2] < .2 or low < .012 or not .13 < np.linalg.norm(h) < .43 or p[2] > .26 or h @ [np.cos(q[0]), -np.sin(q[0])] < 0: continue
            if min(self.k.xpos[self.m.body("a_" + b).id][2] for b in ("lower_arm", "wrist")) < .05: continue
            out.append((q, p))
        self.pp = np.array([p for _, p in out]); return np.array([q for q, _ in out])

    # ------------------------------------------------------------ conditions
    def u(self, a, b, mid=None):
        """a random number from a to b; with easy > 0 nearer to mid"""
        x = self.r.uniform(a, b); return x if mid is None else x + self.easy * (mid - x)

    def draw(self):
        """new cubes, bins, motors, friction, camera errors"""
        r, m, e = self.r, self.m, self.easy; self.half = r.uniform(.010, .025, 3) if r.random() < .6 else np.clip(r.uniform(.015, .022) + r.normal(0, .0006, 3), .010, .025); self.half = self.half + e * (.0187 - self.half)
        for i in range(3):
            h = self.half[i]; g, b = self.cg[i], self.cb[i]; m.geom_size[g] = h; m.geom_rbound[g] = h * 1.7321; m.geom_aabb[g] = [0, 0, 0, h, h, h]; ms = float((2 * h)**3 * r.uniform(150, 900)); m.body_mass[b] = ms; m.body_inertia[b] = ms * (2 * h)**2 / 6; m.geom_friction[g] = [r.uniform(.3, 1.), .01, .001]
        def one(): return dict(r=self.u(.036, .076, .056), h=self.u(.012, .10, .042), base=self.u(.55, 1., .67), sq=bool(r.random() < .35 * (1 - e)), m=float(np.exp(self.u(np.log(.03), np.log(.35), np.log(.09)))), f=self.u(.12, .7, .3))
        B = [one()] * 3 if r.random() < .5 else [one() for _ in range(3)]; self.bin = [dict(b, r=max(b["r"], 1.45 * float(self.half.max()) + .008)) for b in B]; self.br, self.bh, self.sq = np.array([b["r"] for b in self.bin]), np.array([b["h"] for b in self.bin]), np.array([b["sq"] for b in self.bin])
        for i, b in enumerate(self.bin): self.shape(i, **b)
        A, s = self.act, 1 - .8 * e; k = KP * np.exp(s * r.normal(0, .15, 5)); m.actuator_gainprm[A[:5], 0] = k; m.actuator_biasprm[A[:5], 1] = -k; m.actuator_biasprm[A[:5], 2] = -KV * np.exp(s * r.normal(0, .25, 5)); f = k * np.radians(.5 / DRIVE); m.actuator_forcerange[A[:5]] = np.c_[-f, f]
        k = 16 * np.exp(s * r.normal(0, .2)); f = k * np.radians(.3 / DRIVE); m.actuator_gainprm[A[5], 0], m.actuator_biasprm[A[5], 1], m.actuator_biasprm[A[5], 2] = k, -k, -1.3; m.actuator_forcerange[A[5]] = [-f, f]; m.dof_frictionloss[self.v[5]] = .15 * np.exp(s * r.normal(0, .3))
        self.fc, self.mu = FC * np.exp(s * r.normal(0, .3, 5)), MU * np.exp(s * r.normal(0, .3, 5)); self.pad = r.uniform(.35, .9); m.geom_friction[self.pads, 0] = self.pad
        self.tz = self.u(-.03, .012, 0.); m.geom_pos[self.table, 2] = self.tz - .05; mujoco.mj_setConst(m, self.d); self.vmax = VMAX * (1. if r.random() < .5 else r.uniform(1., 2.))
        self.dq = s * np.radians(r.normal(0, .5, 5)); self.flex = np.r_[0, s * np.radians(r.uniform(0, 1., 3)), 0]          # readings that are wrong, and printed parts that bend behind the sensor (rad per Nm)
        self.think = int(r.integers(1, 4)); self.delay = int(r.integers(1, 3)); self.late = int(r.integers(1, 3)); self.phone_off = s * r.normal(0, .004, 3); self.phone_turn = small(s * r.normal(0, .006, 3)); self.cam_off = s * r.normal(0, .0015, 3); self.cam_turn = small(s * r.normal(0, .012, 3)); self.fog = s * r.uniform(0, .5); self.eye = np.array([r.uniform(.3, 1.), r.choice([-1, 1]) * r.uniform(.3, .8), r.uniform(.25, .7)])
        self.tz_seen = self.tz + s * r.normal(.001, .003)

    def shape(self, i, r, h, base, sq, m, f):
        M = self.m; r0, rm, sl = r * base, r * (1 + base) / 2, np.arctan2(r * (1 - base), h); L = np.hypot(r * (1 - base), h); t = .0012; z = [r0, r0, .001] if sq else [.91 * r0, .525 * r0, .001]
        for k, g in enumerate(self.fg[i]): M.geom_contype[g] = M.geom_conaffinity[g] = k == 0 or not sq; M.geom_size[g] = z; M.geom_pos[g] = [0, 0, .001]; M.geom_rbound[g] = np.linalg.norm(z); M.geom_aabb[g] = [0, 0, 0, *z]; M.geom_friction[g, 0] = f
        for k in range(WALLS):
            g = self.wg[i, k]; M.geom_friction[g, 0] = f
            if sq: a = (k // 3) * np.pi / 2; along, w = (k % 3 - 1) * 2 * rm / 3, rm / 3 * 1.03
            else: a = 2 * np.pi * k / WALLS; along, w = 0., rm * np.tan(np.pi / WALLS) * 1.1
            n, s = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]); M.geom_pos[g] = (rm + t) * n + along * s + [0, 0, h / 2 + .0022]; M.geom_quat[g] = mul(quat([0, 0, 1], a), quat([0, 1, 0], sl)); z = [t, w, L / 2]; M.geom_size[g] = z; M.geom_rbound[g] = np.linalg.norm(z); M.geom_aabb[g] = [0, 0, 0, *z]          # only the floor touches the table
        b = self.bb[i]; M.body_mass[b] = m; M.body_ipos[b] = [0, 0, .38 * h]; M.body_iquat[b] = [1, 0, 0, 0]; M.body_inertia[b] = m * np.array([.4 * rm**2 + h**2 / 12, .4 * rm**2 + h**2 / 12, .75 * rm**2])

    # ------------------------------------------------------------ start of an episode
    def spot(self, lo, hi, z=None):
        """a place at this distance from the arm's turning point; z: where the hand must be able to hold a cube at this height above the table"""
        for _ in range(60):
            a, R = self.r.uniform(-1.3, 1.3), np.sqrt(self.r.uniform(lo**2, hi**2)); p = PAN + R * np.array([np.cos(a), np.sin(a)])
            if z is None or in_reach(p, self.tz + z): break
        return p

    def lay(self):
        """places for bins and cubes that do not overlap; as close together as may be"""
        r = self.r; gap = .004 if r.random() < .5 else .03; out = self.br * (1.42 * self.sq + 1. * ~self.sq) + .004
        for _ in range(400):
            B = np.array([self.spot(.16, .38, self.bh[i] + self.half[i] + .015) for i in range(3)])
            if all(in_reach(B[i], self.tz + self.bh[i] + self.half[i] + .015) for i in range(3)) and all(np.linalg.norm(B[i] - B[j]) > out[i] + out[j] + gap for i in range(3) for j in range(i)): break
        else: self.draw(); return self.lay()                                  # three bins of this size do not fit within reach
        C = np.zeros((3, 2))
        for i in range(3):
            near = r.random() < .25
            for _ in range(200):
                p = self.spot(.12, .41, self.half[i]) if not near else (B[r.integers(3)] if r.random() < .5 or i == 0 else C[r.integers(i)]) + r.normal(0, .07, 2)
                if all(np.linalg.norm(p - b) > o + 1.42 * self.half[i] + (.002 if near else gap) for b, o in zip(B, out)) and all(np.linalg.norm(p - C[j]) > 1.42 * (self.half[i] + self.half[j]) + .002 for j in range(i)) and in_reach(p, self.tz + self.half[i]): break
            else: return self.lay()
            C[i] = p
        return B, C

    def put(self, adr, vadr, p, q): self.d.qpos[adr:adr + 7] = [*p, *q]; self.d.qvel[vadr:vadr + 6] = 0

    def any_turn(self): q = self.r.normal(size=4); return q / np.linalg.norm(q)

    def reset(self, kind=None, sorted_too=True):
        """kind: fresh | near | held | odd, else by chance; sorted_too: some cubes may lie in their bins already"""
        for _ in range(20):
            o = self.new_table(kind, sorted_too)
            if not self.out[[self.T, 3 + self.T]].any(): break
        return o

    def again(self):
        """the same start once more, with other luck: what went wrong is practised more often than what works"""
        return self.new_table(None, True, self.begin)

    def go_on(self):
        """the same table goes on with one of the cubes that are not sorted yet, as when the arm really works. -> None if there is none that could be"""
        C = [i for i in range(3) if not self.ins[i] and not self.out[[i, 3 + i]].any()]
        if not C: return None
        r = self.r; self.T = int(r.choice(C)); self.t = self.stall = self.stalls = self.ok = self.rest = 0; self.kind = "next"; self.plan_events(); self.phi = self.near(); return self.obs()

    def plan_events(self): r = self.r; self.events = [] if self.calm else [int(r.integers(2, 70)) for _ in range(r.choice(3, p=[.5, .3, .2]))]

    def new_table(self, kind, sorted_too, begin=None):
        r, d = self.r, self.d; self.n += begin is None; luck = int(r.integers(2**62))
        if self.n % 6 == 0 and begin is None: self.draw()
        mujoco.mj_resetData(self.m, d)
        if begin is None: B, C = self.lay(); self.begin = (B, C, kind or r.choice(["fresh", "near", "held", "odd"], p=[.35, .25, .22, .18]), sorted_too, r.bit_generator.state)
        B, C, kind, sorted_too, r.bit_generator.state = self.begin; self.kind = kind; T = self.T = int(r.integers(3)); tz = self.tz
        for i in range(3): self.put(self.bq[i], self.bv[i], [*B[i], tz + .0005], quat([0, 0, 1], r.uniform(-np.pi, np.pi))); self.put(self.cq[i], self.cv[i], [*C[i], tz + self.half[i] + .0005], quat([0, 0, 1], r.uniform(-np.pi, np.pi)))
        for i in range(3):                                                 # some of the others are sorted already
            if i != T and sorted_too and r.random() < .35: self.put(self.cq[i], self.cv[i], [*B[i], tz + .003 + self.half[i]], quat([0, 0, 1], r.uniform(-3, 3)))
        if kind == "odd":
            for i in range(3):
                if r.random() < (.9 if i == T else .3): b = B[r.integers(3)]; p = b + r.normal(0, .045, 2) if r.random() < .6 else self.spot(.14, .37, .02); self.put(self.cq[i], self.cv[i], [*p, tz + r.uniform(.03, .13)], self.any_turn())
            if r.random() < .35: i, j = r.choice(3, 2, replace=False); self.put(self.bq[i], self.bv[i], [*(B[j] + r.normal(0, .03, 2)), tz + self.bh[j] + .02], mul(quat([0, 0, 1], r.uniform(-3, 3)), quat([1, 0, 0], r.normal(0, .25))))
        want = np.array([*C[T], tz + .02]) + (r.uniform([-.05, -.05, 0], [.05, .05, .10]) if kind == "near" else 0); q = self.pool[int(r.integers(len(self.pool))) if kind != "near" else int(np.argmin(((self.pp - want)**2).sum(1)))].copy(); jaw = r.uniform(0, 1); x, R, low = self.fk(q, self.wide(.6))
        for _ in range(12):                                                  # the pool was made for a table at height 0
            if low > tz + .006: break
            q[1] = max(LO[1], q[1] - .05); x, R, low = self.fk(q, self.wide(.6))
        self.cmd = np.r_[q, jaw]
        if kind == "held":                                                   # the cube stands between the fingers, which then close
            h = self.half[T]; c = FIX + [h + .001, r.normal(0, .003), r.uniform(-.004, .012)]; w = 2 * h + .003; jaw = float(np.interp(w, GAP[:, 1], GAP[:, 0])); Q = np.zeros(4); mujoco.mju_mat2Quat(Q, R.ravel()); self.put(self.cq[T], self.cv[T], x + R @ c, mul(Q, quat([1, 0, 0], r.normal(0, .15)))); self.cmd = np.r_[q, 0.]
        d.qpos[self.q[:5]] = q; d.qpos[self.q[5]] = self.wide(jaw); mujoco.mj_forward(self.m, d); self.rub(); goal = np.r_[self.cmd[:5] - self.dq - self.bent, self.wide(self.cmd[5])]; d.ctrl[self.act] = goal; self.buf = [goal] * self.delay; mujoco.mj_step(self.m, d, 40 if kind != "odd" else 130)
        if begin is not None: r = self.r = np.random.default_rng(luck)
        self.t = self.stall = self.stalls = self.ok = 0; self.rest = 4 if kind == "odd" else 0; self.last = np.zeros(6); self.no = 0.; self.plan_events(); self.dark = [0, 0]; self.truth(); m = self.meas(); self.cmd[:5] = np.clip(self.cmd[:5], m[:5] - .1, m[:5] + .1)
        self.past = [self.snap()] * 4; self.wrong = Mistakes(r, self.fog); self.seen_from = self.x; wrist, phone = self.visible(self.past[-1]); lost = ~(wrist | phone); est = np.where(lost[:, None] & (r.random((6, 1)) < .7), [.25, 0., self.tz_seen], self.p + r.normal(0, 1., (6, 3)) * [1, 1, .1] * np.where(lost, .08, .03)[:, None])          # what no camera sees at the start could be anywhere
        self.b = Belief(self.half * np.exp(.2 * r.normal(size=3)), self.br * np.exp(.2 * r.normal(size=3)), self.bh * np.exp(.3 * r.normal(size=3)), self.sq, self.tz_seen, est, np.where(lost, .12, .03), self.yaw.copy()); self.look(); e = 1 - .8 * self.easy
        for _ in range(4): self.see(PHONE, self.past[-1], np.flatnonzero(phone), e)          # the first look at the table
        self.b.age[:] = np.where(phone, 0, 10); self.b.stand(); self.out = self.gone(); self.phi = self.near(); return self.obs()

    def rub(self): load = self.d.qfrc_bias[self.v[:5]]; self.m.dof_frictionloss[self.v[:5]] = self.fc + self.mu * np.abs(load); self.bent = self.flex * load          # under load the gears rub more and the arm bends

    # ------------------------------------------------------------ what is true
    def truth(self):
        d = self.d; self.x, self.R = d.xpos[self.hand].copy(), d.xmat[self.hand].reshape(3, 3).copy(); self.p = np.concatenate([d.xpos[self.cb], d.xpos[self.bb]]); M, N = d.xmat[self.cb].reshape(3, 3, 3), d.xmat[self.bb].reshape(3, 3, 3); self.up = np.concatenate([M[:, 2], N[:, 2]])
        up = np.abs(M[:, 2]).argmax(1); side = M[np.arange(3), :, (up + 1) % 3]; self.yaw = np.arctan2(np.concatenate([side[:, 1], N[:, 1, 0]]), np.concatenate([side[:, 0], N[:, 0, 0]]))          # direction of a side face, whichever face is up
        t = np.zeros((6, 3), bool); self.press = 0
        for a, b in d.contact.geom[:d.ncon]:
            if self.armg[b]: a, b = b, a
            if not self.armg[a] or self.armg[b]: continue
            o = self.owner[b]; k = self.m.geom_bodyid[a]
            if o >= 0: t[o, 0 if k == self.hand else 1 if k == self.jaw else 2] = True          # fixed finger side, moving finger, rest of the arm
            elif b == self.table: self.press = 1
        self.touch = t; self.held = t[:3, :2].all(1) & (self.p[:3, 2] > self.tz + self.half * .9)
        rel = np.einsum("nji,nj->ni", N, self.p[:3] - self.p[3:]); w = np.where(self.sq, np.abs(rel[:, :2]).max(1), np.hypot(rel[:, 0], rel[:, 1])); self.ins = (w < self.br - .35 * self.half) & (rel[:, 2] < self.bh + .9 * self.half) & (rel[:, 2] > 0) & (self.up[3:, 2] > .8)          # cube i lies in bin i: within its walls, below its rim, and the bin stands on its floor

    def inside(self): return self.ins
    def snap(self): return self.x, self.R, self.p, self.yaw
    def meas(self): q = self.d.qpos[self.q]; return np.append(q[:5] + self.dq + self.bent, (q[5] - self.jlo) / (self.jhi - self.jlo))

    # ------------------------------------------------------------ what is seen
    def visible(self, s):
        """which objects the wrist camera and the phone would see in snapshot s"""
        x, R, p, _ = s; P = np.concatenate([p[:3], (p[3:, None] + RING * np.c_[self.br, self.br, self.bh][:, None]).reshape(-1, 3)]); v = ((P - x) @ R - CAM_T) @ CAM_R; z = np.maximum(v[:, 2], 1e-3); u, w = CAM_F * v[:, 0] / z, CAM_F * v[:, 1] / z; wrist = (v[:, 2] > .02) & (np.abs(u) < 300) & (np.abs(w) < 220) & ~((np.abs(u + 10) < 200) & (w > 105 + 25 * self.r.random())); wrist = np.r_[wrist[:3], wrist[3:].reshape(3, -1).sum(1) >= 3]          # the fingers fill the lower part of the picture; of a bin a good part of the rim must show
        phone = np.ones(6, bool); hit = np.zeros(1, np.int32)
        for i in range(6):
            top = p[i].copy(); top[2] += .6 * self.half[i] if i < 3 else .9 * self.bh[i - 3]; v = top - self.eye; L = np.linalg.norm(v); f = mujoco.mj_ray(self.m, self.d, self.eye, v / L, SEEN, 1, int(self.cb[i] if i < 3 else self.bb[i - 3]), hit); phone[i] = f < 0 or f > L - .01 or (i >= 3 and self.owner[hit[0]] >= 0)
        return wrist, phone

    def look(self):
        """joints and late, noisy pictures -> the belief. A picture gives a line of sight and, by the apparent size, roughly how far away the thing is"""
        r, b = self.r, self.b; m = self.meas(); x, R, self.low = self.fk(m[:5], self.wide(m[5])); b.hand(x, R, m[5], self.cmd[5], self.low)
        if not self.t: return
        s = self.past[-1 - self.late]; V = np.array(self.visible(s))[::-1]; e = 1 - .8 * self.easy          # phone, hand's camera
        for k in (0, 1): self.dark[k] = self.dark[k] - 1 if self.dark[k] > 0 else int(r.integers(5, 25)) if r.random() < .01 * e else 0          # now and then a camera says nothing for a while
        for cam in (PHONE, WRIST):
            if self.dark[cam] <= 0: self.see(cam, s, self.wrong.names(cam, V[cam], s[2], self.half, self.tz, e), e)

    def see(self, cam, s, I, e=1.):
        """what the eyes make of a picture of snapshot s, with cameras that are not quite where they are thought to be"""
        x0, R0 = self.b.path[min(self.late, len(self.b.path) - 1)]
        if cam == PHONE: at, eye, told, same = self.eye, self.eye + self.phone_off, self.phone_turn, .985
        else: at, eye, told, same = s[0] + s[1] @ (CAM_T + self.cam_off), x0 + R0 @ CAM_T, R0 @ self.cam_turn @ s[1].T, np.exp(-np.linalg.norm(s[0] - self.seen_from) / .03); self.seen_from = s[0]
        way, more = self.wrong.look(cam, I, s[2], at, np.concatenate([self.half, self.br]), self.bh, s[3], self.sq, self.up[3:, 2] < .95, same, e); self.b.picture(cam, eye, way @ told.T, I, hand=(x0, R0), shows=lambda P: self.shows(cam, s, P), old=self.late, **more)

    def shows(self, cam, s, P):
        """what a picture shows at these places: 0 bare table, 1..6 one of the things, 7 the arm, 9 outside the picture"""
        x, R, _, _ = s; P = P + [0, 0, self.tz - self.tz_seen]; code = np.full(len(P), 9); e = self.eye; ok = np.ones(len(P), bool)
        if cam == WRIST: e = x + R @ CAM_T; v = ((P - x) @ R - CAM_T) @ CAM_R; z = np.maximum(v[:, 2], 1e-3); u, w = CAM_F * v[:, 0] / z, CAM_F * v[:, 1] / z; ok = (v[:, 2] > .02) & (np.abs(u) < 300) & (np.abs(w) < 220) & ~((np.abs(u + 10) < 200) & (w > 105))
        i = np.flatnonzero(ok); n = len(i)
        if not n: return code
        lure = [(j, self.wrong.lure[cam, j]) for j in np.flatnonzero(self.wrong.fool[cam])]
        v = P[i] - e; v /= np.sqrt((v * v).sum(1))[:, None]; hit, far = np.zeros(n, np.int32), np.zeros(n); mujoco.mj_multiRay(self.m, self.d, e, v.ravel(), SEEN, 1, int(self.hand) if cam == WRIST else -1, hit, far, None, n, 3.); own = self.owner[hit]; miss, seem = self.wrong.blend(cam, 1 - .8 * self.easy); k = own % 3; own = np.where((own >= 0) & (own < 3) & self.ins[k] & miss[k], own + 3, np.where((own > 2) & seem[k] & ~self.ins[k], k, own)); code[i] = np.where((hit < 0) | (hit == self.table), 0, np.where(own >= 0, own + 1, 7))
        for j, q in lure: s = P[i] + v * ((q[2] - P[i, 2]) / np.minimum(v[:, 2], -.05))[:, None]; m = np.hypot(s[:, 0] - q[0], s[:, 1] - q[1]) < (self.half[j] if j < 3 else .6 * self.br[j - 3]); code[i[m]] = j + 1          # where it takes something else for a thing it also sees that thing's colour
        return code

    # ------------------------------------------------------------ one decision
    def step(self, a):
        a = np.clip(np.asarray(a, float), -1, 1); d, m, r = self.d, self.m, self.r; self.t += 1; no = 0; p0, was_in, was_up = self.p, self.ins, self.up[3:, 2] > .8; stall = False
        if self.t in self.events: self.upset(); p0 = self.p; self.rest = self.t + 4
        low = self.fk(self.cmd[:5], self.wide(self.cmd[5]))[2]; safe = self.tz_seen + .002
        for j in range(TICKS):
            now = self.last if j < self.think else a          # deciding takes time too: until then the motion before goes on
            q = self.meas(); new = self.cmd.copy(); new[:5] = np.clip(new[:5] + now[:5] * self.vmax * TICK, LO, HI); new[5] = np.clip(new[5] + now[5] * JAW_V * TICK, 0, .95); lag = np.abs(new[:5] - q[:5]).max(); lo = low - .029 if low > safe + .029 else self.fk(new[:5], self.wide(max(new[5], q[5])))[2]          # far above the table it is enough to know how far down one tick can lead
            if lo < safe and lo < low - 1e-5:                                    # the guard does not let it press into the table: the part of the motion that leads down is taken away, the hand glides on
                no += 1; w = self.wide(max(new[5], q[5])); g = np.array([self.fk(new[:5] + e, w)[2] - lo for e in .004 * np.eye(5)[1:]]) / .004; st = new[:5] - self.cmd[:5]; st[1:] += g * (min(safe, low) - lo) / max(g @ g, 1e-6); new[:5] = self.cmd[:5] + st * min(1., self.vmax * TICK * 1.5 / max(np.abs(st).max(), 1e-9)); lo = self.fk(new[:5], w)[2]
                if lo < min(safe, low) - 5e-4: new[:5] = self.cmd[:5]
                else: low = lo
            elif lag > .1396 and lag > np.abs(self.cmd[:5] - q[:5]).max(): new[:5] = self.cmd[:5]; no += 1          # the guard waits: the arm is more than 8 degrees behind
            else: low = lo
            self.stall = self.stall + 1 if lag > .1484 else 0          # 8.5 degrees behind is 40 % of the motor's force
            if self.stall > 12: self.stall = 0; self.stalls += 1; stall = True; new[:5] = q[:5]; low = self.fk(new[:5], self.wide(q[5]))[2]          # the guard stops pushing after half a second; the second time it would lock the arm
            self.cmd = new; g = np.clip(new[5], q[5] - .07, q[5] + .07); self.buf.append(np.append(new[:5] - self.dq - self.bent, self.wide(g))); d.ctrl[self.act] = self.buf.pop(0); mujoco.mj_step(m, d, SUB)
        self.rub(); self.no = no / TICKS; self.truth(); self.past = self.past[1:] + [self.snap()]; self.look(); self.last, last = a, self.last; return self.obs(), *self.judge(a, last, p0, was_in, was_up, stall)

    def gone(self):
        """which things nobody can sort any more: out of reach, or a bin that lies on its side"""
        return np.array([lost_for_good(self.p[i], self.tz + self.half[i]) for i in range(3)] + [self.up[3 + i, 2] < .5 or lost_for_good(self.p[3 + i], self.tz + self.bh[i] + self.half[i] + .015) for i in range(3)])

    def near(self):
        """how far the wanted cube has come on its way, 0..1: hand at the cube, held, lifted, over its bin, in it, let go"""
        T = self.T; c, b = self.p[T], self.p[3 + T]; mine = self.touch[T]
        if self.ins[T]: return .75 if mine.any() else 1.
        if not mine[:2].all(): return .20 * (1 - np.tanh(6 * np.linalg.norm(c - self.x - self.R @ (FIX + [self.half[T], 0, 0]))))
        if c[2] <= self.tz + self.half[T] + .002: return .24
        D = c - b - [0, 0, self.bh[T] + self.half[T] + .012]; w = np.hypot(D[0], D[1]); way = w + max(0., -D[2]) * (w > .6 * self.br[T]); return .30 + .12 * min(1., (c[2] - self.tz - self.half[T]) / .03) + .28 * (1 - np.tanh(5 * way))          # up over the rim first, then across

    def judge(self, a, last, p0, was_in, was_up, stall):
        """only what is reached counts: a cube in its bin, less what was spoiled for the others. The way there earns exactly as much as one gets nearer and loses as much as one falls back
        (a potential), so that waiting in a good position is worth nothing"""
        T = self.T; ins = self.ins; mine = self.touch[T]; moved = np.linalg.norm(self.p - p0, axis=1); other = moved.sum() - moved[T] - sum(moved[i] for i in range(3) if i != T and was_in[i]); self.ok = self.ok + 1 if ins[T] and not mine.any() else 0; not_mine = np.array([i % 3 != T for i in range(6)])
        lost = sum(bool(was_in[i] and not ins[i]) for i in range(3) if i != T); out = self.gone(); new = int((out & ~self.out & not_mine).sum()); self.out = out; quiet = self.t > self.rest; win = self.ok >= 2; far = bool(out[T] or out[3 + T]) and not win; done = win or far or self.stalls >= 2
        self.plain = WIN * win - quiet * (15 * min(other, .1) + 10 * lost + 25 * new) - .05 * self.no - .02 * self.press - 4 * stall - .004 * float(((a - last)**2).sum()); phi = 0. if done else self.near(); rew = self.plain + SHAPE * (GAMMA * phi - self.phi); self.phi = phi
        return rew, bool(done), dict(win=win, far=far, held=bool(mine[:2].all()), kind=self.kind, t=self.t, stalls=self.stalls)

    def upset(self):
        """somebody or something interferes"""
        r = self.r; T = self.T; k = r.choice(["push", "throw", "bin", "pull"]); i = T if r.random() < .75 else int(r.integers(3)); Q = self.d.qpos
        if k == "bin":
            v = r.normal(0, .03, 2); j = int(r.integers(3)); Q[self.bq[j]:self.bq[j] + 2] += v
            for n in range(3): Q[self.cq[n]:self.cq[n] + 2] += v * (np.linalg.norm(self.p[n, :2] - self.p[3 + j, :2]) < self.br[j])
        elif k == "push" and not self.held[i]: Q[self.cq[i]:self.cq[i] + 2] += r.normal(0, .025, 2); Q[self.cq[i] + 2] += .002
        elif k in ("throw", "pull"): self.put(self.cq[i], self.cv[i], [*self.spot(.14, .37, .02), self.tz + r.uniform(.04, .1)], self.any_turn())
        mujoco.mj_forward(self.m, self.d); self.truth()

    # ------------------------------------------------------------ what the hand is told
    def obs(self, target=None): return self.b.obs(self.T if target is None else target, self.meas(), self.cmd, self.low, self.last, self.no, self.vmax / VMAX - 1)

    def state(self): return self.b.state(self.meas(), self.cmd, self.last, self.no, self.vmax / VMAX - 1)

    def full(self):
        """for the critic: the truth beside what the hand is told"""
        T = self.T; R, x = self.R, self.x; g = x + R @ (FIX + [self.half[T], 0, 0]); V = np.clip((self.p - g) @ R / .1, -4, 4); o = [*(self.d.qvel[self.v]), *(self.d.qpos[self.q[:5]] - self.cmd[:5] + self.dq)]
        for i in [T, *[i for i in range(3) if i != T]]: o += [*V[i], *self.up[i], self.half[i] / .02, *self.touch[i], *V[3 + i], self.up[3 + i, 2], self.br[i] / .05, self.bh[i] / .05, *self.touch[3 + i], float(self.ins[i])]
        return np.asarray([*o, self.pad, self.late, self.t / 100, self.stalls], np.float32)
