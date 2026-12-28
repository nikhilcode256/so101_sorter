"""The world to test in: the arm with the weaknesses of the real one, loose cubes and bowls, cameras that deliver late, and people who interfere.

    w = World(7)                          all drawn at random from the seed: sizes, weights, places, table, light, errors of arm and cameras
    w.arm                                 the real guard (real_tower) around the simulated motors, used as robust/hw.py uses the real arm
    w.step()                              one tick (0.04 s) of the guard's clock: physics, guard, cameras and people move together
    w.frame("phone"), w.frame("wrist")    the newest picture that has arrived, or None: .t when it was taken, .rgb(), .outlines(), .joints
    w.told                                what a program knows when it starts, with the errors that a start on the real arm leaves
    w.do("push", "cube_red")              somebody interferes; disturb=("push", "cover") does it at random times
    w.truth(), w.score()                  what is really there. For scoring and tests, never for the program

Nothing here is made to fail on purpose. Bowls slide, tip and stack because they are loose and light; the hand hangs low because the motors are soft.
Numbers marked "real" were measured on the arm; live/test_world.py compares the world with the two real runs. Units: m, rad, s, kg; frame: the arm's base, z up.
The guard must be told the table that the program has measured, as robust/hw.py GuardRobot.table does: World gives it the told places of the cameras, but a table at 0.
"""
import json
import os
from collections import deque
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from robust import hw, scene_real as SR, sim as S

hw.attach()
from guarded import GuardedArm, GuardLimits, Sensors  # noqa: E402

COL = S.COL
THINGS = [f"{k}_{c}" for k in ("cube", "bin") for c in COL]
DT, SUB = .002, 20                                    # s per physics step; steps per tick of the guard
FLIP = np.diag([1., -1, -1])                          # MuJoCo's camera axes <-> OpenCV's
WALL = .0012                                          # half the thickness of a bowl's wall
import armfile  # noqa: E402
TELL = armfile.OFFSET.copy()      # joint angle = reading + this (deg), as the program is told
JAW_TURN = 131.                                       # deg between gripper readings 0 and 100, real (the model's own 110 are wrong for this arm)
# real, fitted to 111 recorded motions: Nm per rad behind the command, damping, friction (Nm), friction per Nm of load, s until a command acts. Gripper: from 32 recorded openings and closings
MOTOR = np.array([[30, 1.0, .21, .30, .039], [17, .93, .23, .21, .029], [16, .41, .22, .40, .044], [12, .19, .12, .54, .056], [35, 1.26, .22, .30, .051], [16, 1.0, .26, .30, .040]])
STRONG = 3.3, 6.5                                     # Nm at full drive. Not measured: at half drive the real arm still lifts itself where that takes 1.55 Nm, and by the straight law above it would give 3 to 6
GIVE = 4.5                                            # deg that the printed fingers give way under the full squeeze, real: a 37 mm cube fills 20.6 % of the gripper's way in the model and reads 16.3 to 17.6
DRIVE = .0455                                         # share of full drive per degree behind the command, real: .38 at 8.1 and .39 at 8.3 deg
EVERY = 25.                                           # s between two disturbances of one kind, on average
WRIST = armfile.camera()["view"]      # real: the camera on the hand


def turn(axis, a): return Rot.from_rotvec(np.asarray(axis, float) * a).as_matrix()
def quat(R): return np.roll(Rot.from_matrix(R).as_quat(), 1)


# ------------------------------------------------------------------------------------------------ what lies on the table
def any_sizes(r):
    """cubes of 20 to 50 mm; bowls, trays, cups and boxes from 7 to 15 cm wide. r, h: inner radius (half width) at the rim and height, base: share of the radius at the floor"""
    half = r.uniform(.010, .025, 3) if r.random() < .6 else np.clip(r.uniform(.012, .025) + r.normal(0, .0007, 3), .010, .025)
    one = lambda: dict(r=r.uniform(.035, .075), h=r.uniform(.012, .10), base=r.uniform(.55, 1.), square=bool(r.random() < .35))  # noqa: E731
    B = [one()] * 3 if r.random() < .5 else [one() for _ in COL]
    return dict(half=half, bins=[dict(b, r=max(b["r"], 1.3 * half.max() + .008)) for b in B])


def profile(b):
    """points (radius, height) up the wall of a bowl; the same curve as the drawn one"""
    p = SR.bowl_profile(b=dict(R=b["r"] + WALL, h=b["h"], base=b["r"] * b["base"] + WALL, foot=.85 * b["r"] * b["base"], p=1.31 if b["h"] < .05 else 1.))[2:]
    return p[[0, 3, -1]] if b["h"] < .05 and not b["square"] else p[[0, -1]]


def shell(b):
    """the thin plates a bowl is made of: [(half sizes, middle, rotation)], floor first"""
    P, n = profile(b), 4 if b["square"] else 16; r0 = P[0, 0] - WALL; out = [([r0, r0, WALL], [0, 0, WALL], np.eye(3))]
    for (ra, za), (rb, zb) in zip(P[:-1], P[1:]):
        rm, L, lean = (ra + rb) / 2, np.hypot(rb - ra, zb - za), np.arctan2(rb - ra, zb - za); wide = rm if n == 4 else rm * np.tan(np.pi / n) * 1.08
        for a in 2 * np.pi * np.arange(n) / n: out.append(([WALL, wide, L / 2], [rm * np.cos(a), rm * np.sin(a), (za + zb) / 2], turn([0, 0, 1], a) @ turn([0, 1, 0], lean)))
    return out


def weigh(b, r):
    """weight and friction where none is given: thin plastic (1 kg per square metre of wall) to thick china (10); steel bowls like the real ones have 3 to 6"""
    A = sum(4 * s[1] * (s[0] if i == 0 else s[2]) for i, (s, *_) in enumerate(shell(b)))
    return dict(b, mass=b.get("mass", A * np.exp(r.uniform(0, np.log(10)))), friction=b.get("friction", r.uniform(.12, .6)))


# ------------------------------------------------------------------------------------------------ physics
def build(half, bins, cubes, table):
    """arm, table, cubes and bowls, and for every loose thing a hand that can take hold of it. cubes: [(mass, friction)], table: (middle, half size, turn)"""
    T = mujoco.mjtGeom; s = mujoco.MjSpec(); o = s.option; o.timestep, o.integrator, o.cone, o.impratio = DT, mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtCone.mjCONE_ELLIPTIC, 10; o.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP          # what lies still costs nothing
    w = s.worldbody; near = dict(solref=[.005, 1]); (x, y, z), size, yaw = table
    w.add_geom(name="table", type=T.mjGEOM_BOX, size=[*size, .02], pos=[x, y, z - .02], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], friction=[.05, .005, .0001], **near)
    w.add_geom(name="ground", type=T.mjGEOM_PLANE, size=[5, 5, .1], pos=[0, 0, -.75], friction=[.5, .005, .0001])
    for i, name in enumerate(THINGS):
        b = w.add_body(name=name, pos=[.3, .2 * i, 1]); b.add_freejoint(name=name)
        if i < 3: b.add_geom(name=name, type=T.mjGEOM_BOX, size=[half[i]] * 3, mass=cubes[i][0], friction=[cubes[i][1], .01, .0002], condim=4, **near)
        else:
            q = bins[i - 3]; P = shell(q); A = np.array([a[1] * (a[0] if k == 0 else a[2]) for k, (a, *_) in enumerate(P)]); A *= q["mass"] / A.sum()
            for k, (a, p, R) in enumerate(P):
                flat = k == 0 and not q["square"]          # a round floor is made of four boxes across each other: MuJoCo takes the corner of a cube that lands on a thin disc for centimetres deep and shoots the cube out of the bowl
                for j in range(4 if flat else 1): b.add_geom(type=T.mjGEOM_BOX, size=[1.04 * a[0] * np.cos(np.pi / 8), 1.04 * a[0] * np.sin(np.pi / 8), a[2]] if flat else a, pos=p, quat=quat(turn([0, 0, 1], j * np.pi / 4) @ R), mass=A[k] / (4 if flat else 1), friction=[q["friction"], .005, .0002], condim=4, **near)
        w.add_body(name="person_" + name, mocap=True); e = s.add_equality(name=name, type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="person_" + name, name2=name, active=False, solref=[.03, 1]); e.data[:11] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    arm = mujoco.MjSpec.from_file(str(SR.HERE / "so101/so101.xml")); R, t = np.array(WRIST["R"]), np.array(WRIST["t"])
    arm.body("gripper").add_geom(name="camera", type=T.mjGEOM_BOX, size=[.030, .0125, .0135], pos=t - R[:, 2] * .016, quat=quat(R), mass=.03, friction=[.4, .005, .0001])      # the housing of the wrist camera stands out and hits things too
    for finger, tip, box, half_ in (("fixed", [-.01095, 0, -.0998], [-.01145, 0, -.0974], [.00355, .0042, .0031]), ("moving", [-.00915, -.0774, .0189], [-.00815, -.0745, .0189], [.00415, .0035, .0042])):
        g = arm.geom(finger + "_pad_1"); g.pos, g.size = box, half_; b = arm.body("gripper" if finger == "fixed" else "moving_jaw")          # the tips are round, as on the part itself (4.6 mm): a flat tip stands on a cube where a round one slips off
        b.add_geom(name=finger + "_pad_0", type=T.mjGEOM_CYLINDER, size=[.0046, .0031, 0], pos=tip, quat=quat(turn([0, 1, 0], np.pi / 2)), mass=0, friction=g.friction, condim=6, priority=1, solref=g.solref, solimp=g.solimp, group=3)
    s.attach(arm, frame=w.add_frame(), prefix="arm_"); m = s.compile(); J = [m.joint("arm_" + j).id for j in S.JN]; v = m.jnt_dofadr[J]; m.dof_damping[v] = 0; m.jnt_range[J[5], 1] = m.jnt_range[J[5], 0] + np.radians(JAW_TURN); return m


# ------------------------------------------------------------------------------------------------ the arm
class Motors:
    """The six servos as the guard sees them (source and driver in one). They pull with a force that grows with the distance to the command, hold on by friction, and report where they are and how hard they work"""
    kind, can_move, same_calibration, real = "SIMULATED ARM", True, True, False

    def __init__(self, w, a):
        m, r = w.m, w.r; self.w, self.driver = w, self; J = [m.joint("arm_" + j).id for j in S.JN]; self.q, self.v, self.a = m.jnt_qposadr[J], m.jnt_dofadr[J], np.array([m.actuator("arm_" + j).id for j in S.JN])
        k, damp, self.c, self.gear, late = (MOTOR * np.exp(a.get("spread", 1.) * r.normal(0, [.12, .2, .2, .2, .15], (6, 5)))).T; self.k, self.late = k, np.maximum(1, np.round(late / DT)).astype(int)
        q = np.random.default_rng([w.seed, 7]); self.strong = q.uniform(*STRONG)
        k[2] *= a["elbow"] if "elbow" in a else q.uniform(.45, .8) if a.get("spread", 1.) and q.random() < .2 else 1.       # a tired elbow: real, in two of eleven sessions it hung 1.5 to 2.2 times as far behind as in the others
        self.bend = np.radians(GIVE) * r.uniform(.7, 1.4) / min(.3 * self.strong, k[5] * np.radians(.3 / DRIVE)); soft = np.r_[[1.] * 5, 1 + k[5] * self.bend]; self.c = self.c / soft
        m.actuator_gainprm[self.a, 0], m.actuator_biasprm[self.a, 1], m.actuator_biasprm[self.a, 2] = k / soft, -k / soft, -damp / soft; self.lo, self.turn = m.jnt_range[J[5], 0], np.radians(JAW_TURN)
        self.off = np.r_[TELL + r.normal(0, a.get("offset", .5), 5) + np.array(json.loads(os.environ.get("SIM_OFFSET", "[0,0,0,0,0]"))), 0.]                                                     # deg, what really has to be added to a reading
        self.flex = np.r_[0, np.radians(r.uniform(0, a.get("flex", 1.), 3)), 0, 0]                                           # rad per Nm: how far the printed parts bend behind the sensor
        self.goal, self.queue, self.on = np.zeros(6), [], False; self.limit(np.ones(6))

    t = property(lambda s: s.w.t)

    def step(self, n=1):
        for _ in range(n): self.w._tick()

    def frame(self, name="top"): return self.w.frame("phone" if name == "top" else "wrist").rgb()

    def angles(self, reading):
        """reading -> joint angles (rad)"""
        x = np.asarray(reading, float) + self.off; return np.r_[np.radians(x[:5]), self.lo + self.turn * x[5] / 100]

    def sensed(self):
        """where the motors are: before the arm's parts bend under their weight and the fingers under their squeeze"""
        d = self.w.d; x = d.qpos[self.q] + self.flex * d.qfrc_bias[self.v]; T = d.actuator_force[self.a[5]]; x[5] += self.bend * (T - np.clip(T, -self.c[5], self.c[5])); return x

    def where(self):
        """the reading, in the steps of the encoder"""
        q = self.sensed(); x = np.r_[np.degrees(q[:5]), (q[5] - self.lo) / self.turn * 100] - self.off; g = np.r_[[360 / 4096] * 5, 36000 / 4096 / JAW_TURN]; return np.round(x / g) * g

    def pull(self):
        """commands that have come through by now; friction in the gears, which grows with the load they carry"""
        for e in [e for e in self.queue if e[0] <= self.w.k]: self.goal[e[1]] = e[2]; self.queue.remove(e)
        load = self.w.d.qfrc_bias[self.v]; self.w.d.ctrl[self.a] = self.goal - self.flex * load; self.w.m.dof_frictionloss[self.v] = self.c + self.gear * np.abs(load)

    # ---- what the guard calls
    def joint_range(self): return [-110, -110, -110, -110, -180, 0], [110, 110, 110, 110, 180, 100]
    def limit(self, share): self.share = np.asarray(share, float); f = np.minimum(self.k * np.radians(self.share / DRIVE), self.strong * self.share); self.w.m.actuator_forcerange[self.a] = np.c_[-f, f]
    def prepare(self, lim): self.limit(np.r_[[lim.arm_torque_pct / 100] * 5, lim.gripper_torque_pct / 100])
    def torque_on(self): self.on, self.goal, self.queue = True, self.sensed(), []
    def torque_off(self): self.on = False; self.limit(np.zeros(6))
    def restore(self): pass

    def write(self, reading):
        g = self.angles(reading); self.queue += [(self.w.k + self.late[j], j, g[j]) for j in range(6)]

    def read(self):
        behind = np.degrees(np.abs(self.goal - self.sensed())); return Sensors(self.where(), np.minimum(.012 + DRIVE * behind, self.share) * self.on, np.full(6, 34.), np.full(6, 12.2))


# ------------------------------------------------------------------------------------------------ cameras
class Camera:
    """takes a picture every now and then and hands it over late. Only the state is kept; it is drawn when somebody asks for it"""

    def __init__(self, rate, late): self.rate, self.late, self.next, self.got = rate, late, 0, deque(maxlen=90)

    def take(self, w, name):
        r = w.r; late = r.uniform(*self.late) + (r.uniform(.3, 1.5) if name == "phone" and r.random() < .002 else 0)      # now and then the phone's stream stumbles
        self.got.append((w.k, w.k + int(late / DT), w._snap())); self.next = w.k + max(1, int(round(r.uniform(.95, 1.05) / self.rate / DT)))


class Frame:
    """one picture, drawn when asked for (always from the same thread, as MuJoCo wants it). t: when it was taken (s); joints: what the program would have read then: model angles by the told offsets (deg), gripper 0..100"""

    def __init__(self, w, name, k, snap): self._w, self._name, self._s, self.t, self.joints = w, name, snap, k * DT, snap["reading"] + np.r_[TELL, 0]; self._rgb = self._out = None

    def rgb(self):
        """480 x 640 colour picture"""
        if self._rgb is None: self._rgb = self._w.look.picture(self._name, self._s)
        return self._rgb

    def outlines(self):
        """{'cube_red': 480 x 640 bool, .., 'bin_blue', 'arm'}: the pixels where each thing is really seen; what hides it is left out"""
        if self._out is None: self._out = self._w.look.outlines(self._name, self._s)
        return self._out


# ------------------------------------------------------------------------------------------------ the world
class World:
    def __init__(self, seed, layout=None, sizes=None, disturb=(), arm=None, look=None):
        """layout: dict(cubes={colour: (x, y[, z[, turn]])}, bins={colour: (x, y[, z])}, tz=, q=reading at the start); sizes: dict(half=[3], bins=[3 x dict(r, h, base, square[, mass, friction])]).
        arm, look: dict of single conditions that are to be fixed instead of drawn: arm speed (deg/s), spread (0: motors exactly as measured), elbow (share of its stiffness), offset (deg), flex (deg per Nm); look table, light, room, camera, plain. What is not given is drawn"""
        r = self.r = np.random.default_rng([seed, 5]); self.seed, self.k, self.L, self.hands, self.cover, self.log = seed, 0, layout or {}, {}, None, []; a, self.view = arm or {}, look or {}
        for _ in range(60):
            Z = sizes or any_sizes(r); self.half = np.array(Z["half"], float); self.bins = [weigh(b, r) for b in Z["bins"]]
            if self._settle(a): break
        else: raise RuntimeError("no start was found in which everything stays on the table")
        self.phone = self._phone(self.view.get("camera")); self.shine = dict(gain=1., cast=np.ones(3), at=np.zeros(3)); self._look = None; self.side = r.uniform(-.6, 2.2)
        self.give = r.normal(0, np.radians(.5), 3), r.normal(0, .0012, 3), np.radians(r.uniform(0, 1.2))          # the camera on the hand: turned and shifted against what is told, and how far its mount gives way
        self.told = self._told(); self.cams = dict(phone=Camera(r.uniform(18, 30), (.06, .15)), wrist=Camera(r.uniform(25, 30), (.08, .11)))
        lim = GuardLimits.load(hw.PROG / "real_tower/limits.toml"); self.arm = GuardedArm(self.motors, replace(lim, speed_dps=float(a.get("speed", lim.speed_dps))), 0., TELL, self.told["phone"]["t"]); self.arm.arm_on()
        self.when = {d: r.exponential(EVERY) for d in disturb}

    t = property(lambda s: s.k * DT)

    def step(self, n=1):
        """n ticks of the guard's clock; everything moves together"""
        for _ in range(n): self.arm.tick()

    def frame(self, name):
        """the newest picture that has arrived"""
        G = [g for g in self.cams[name].got if g[1] <= self.k]
        if not G: return None
        k, _, s = max(G, key=lambda g: g[0]); s.setdefault("frame", None)
        if s["frame"] is None: s["frame"] = Frame(self, name, k, s)
        return s["frame"]

    # ---- one tick
    def _tick(self):
        end = self.k + SUB; self._people()
        while self.k < end:
            self.motors.pull()
            for name, c in self.cams.items():
                if c.next <= self.k: c.take(self, name)
            n = min([end, *(e[0] for e in self.motors.queue), *(c.next for c in self.cams.values())]) - self.k; mujoco.mj_step(self.m, self.d, n); self.k += n
        self._book()

    def _snap(self):
        """all that a picture taken now depends on"""
        return dict(qpos=self.d.qpos.copy(), qvel=self.d.qvel.copy(), reading=self.motors.where(), phone=self.phone, shine=self.shine, hands=[(self.d.xpos[self.body[n]].copy(), .03) for n in self.hands], cover=self.cover)

    def _touch(self, d):
        """10 x 10: who touches whom (0 table, 1 arm, 2 finger, 3 jaw, then THINGS)"""
        c, n = d.contact, d.ncon; g = self.owner[c.geom[:n][c.dist[:n] < 2e-4]]; T = np.zeros((10, 10), bool); T[g[:, 0], g[:, 1]] = T[g[:, 1], g[:, 0]] = True; return T

    def _held(self, d, touch):
        """cubes that finger and jaw press on from opposite sides"""
        c, n = d.contact, d.ncon; g, near = self.owner[c.geom[:n]], c.dist[:n] < 2e-4; push = lambda i, k: c.frame[:n, :3][near & (g[:, 0] == k) & (g[:, 1] == i)].sum(0) - c.frame[:n, :3][near & (g[:, 1] == k) & (g[:, 0] == i)].sum(0); out = []  # noqa: E731
        for i, name in enumerate(COL, 4):
            if touch[i, 2] and touch[i, 3]: a, b = push(i, 2), push(i, 3); out += [name] * bool(a @ b < -.5 * np.linalg.norm(a) * np.linalg.norm(b))
        return out

    def _book(self):
        """how far the arm has moved each bowl: directly, through a cube in the hand or through another bowl"""
        T = self._touch(self.d); on = np.zeros(10, bool); on[1:4] = True
        for _ in range(4): on[4:] |= T[4:, on].any(1)
        P = self.d.xpos[self.body_id[3:]].copy(); self.last = np.where(on[7:], self.k, self.last); d = (P - self.was) * ((self.k - self.last < .3 / DT) & [n not in self.hands for n in THINGS[3:]])[:, None]; self.shoved += d; self.was = P

    # ---- the start
    def _settle(self, a):
        """lays everything out, lets it come to rest, and checks that it is still on the table and within reach"""
        r, L = self.r, self.L; tz = L.get("tz", r.uniform(-.03, .012)); (x0, x1), (y0, y1) = SR.TABLE["x"], SR.TABLE["y"]; real = "cubes" in L or "bins" in L; yaw = 0. if real else r.uniform(-.3, .3); at = np.array([(x0 + x1) / 2, (y0 + y1) / 2] if real else [(x0 + x1) / 2 + r.uniform(-.03, .06), r.uniform(-.22, .22)])
        self.table, self.tz = ((*at, tz), ((x1 - x0) / 2, (y1 - y0) / 2), yaw), tz
        self.m = m = build(self.half, self.bins, [(8 * h**3 * r.uniform(250, 900), r.uniform(.3, .8)) for h in self.half], self.table); self.d = d = mujoco.MjData(m); self.calm = mujoco.MjData(m); self.motors = Motors(self, a); M = self.motors
        self.body = {n: m.body(n).id for n in THINGS}; self.body_id = np.array(list(self.body.values())); self.adr = {n: m.joint(n).qposadr[0] for n in THINGS}; self.dof = {n: m.joint(n).dofadr[0] for n in THINGS}
        own = {n: 4 + i for i, n in enumerate(THINGS)}; name = lambda g: m.body(m.geom_bodyid[g]).name; self.owner = np.array([own.get(name(g), {"world": 0, "arm_gripper": 2, "arm_moving_jaw": 3}.get(name(g), 1)) for g in range(m.ngeom)])        # 0 table, 1 arm, 2 and 3 fingers, 4.. things  # noqa: E731
        m.geom_friction[[g for g in range(m.ngeom) if "pad" in m.geom(g).name], 0] *= r.uniform(.6, 1.6)                       # plastic finger tips on tape or paint
        d.qpos[M.q] = M.angles(L.get("q", np.r_[np.array([r.uniform(-30, 30), -60, 60, 40, r.uniform(-130, -30)]) - TELL, 50.])); M.goal = d.qpos[M.q].copy(); pose = self._places()
        if pose is None: return False
        for n, (p, R) in pose.items(): self._put(n, p, R)
        mujoco.mj_forward(m, d); M.pull()
        for i in range(350 if real else 1200):                           # things come to rest while the arm stands still; places given a little into each other are eased apart first
            mujoco.mj_step(m, d); d.qpos[M.q], d.qvel[M.v] = M.goal, 0
            if real and i < 150: d.qvel[:] = 0
        mujoco.mj_forward(m, d); P = d.xpos[self.body_id]; reach = np.hypot(P[:, 0] - .0388, P[:, 1]); self.was, self.shoved, self.last = P[3:].copy(), np.zeros((3, 3)), np.full(3, -10**6); self._book()
        return real or bool((P[:, 2] > tz - .003).all() and (reach > .11).all() and (reach < .40).all() and np.abs(d.qvel).max() < .3)

    def _on_table(self, p, size):
        (x, y, _), half, yaw = self.table; u = turn([0, 0, 1], -yaw)[:2, :2] @ (np.asarray(p)[:2] - [x, y]); return (np.abs(u) < np.array(half) - size - .01).all()

    def _put(self, name, p, R=np.eye(3), v=None):
        q, k = self.adr[name], self.dof[name]; self.d.qpos[q:q + 3], self.d.qpos[q + 3:q + 7], self.d.qvel[k:k + 6] = p, quat(R), 0. if v is None else v

    def _places(self):
        """{thing: (place, rotation)}. What the layout leaves open is drawn: usually apart on the table, often close together, now and then anywhere: on a rim, in a wrong bowl, under a tipped bowl, on another cube"""
        r, L, tz = self.r, self.L, self.tz; C, B = L.get("cubes", {}), L.get("bins", {}); out = {}; flat = lambda: turn([0, 0, 1], r.uniform(0, 2 * np.pi)); wide = np.array([(b["r"] + WALL) * (1.42 if b["square"] else 1) for b in self.bins]); gap = r.choice([.002, .03])  # noqa: E731
        for i in range(3):
            if COL[i] in B: p = np.array(B[COL[i]], float); out["bin_" + COL[i]] = np.r_[p[:2], p[2] if len(p) > 2 else tz + .0005], flat()
            if COL[i] in C: p = np.array(C[COL[i]], float); out["cube_" + COL[i]] = np.r_[p[:2], p[2] if len(p) > 2 else tz + self.half[i] + .001], turn([0, 0, 1], p[3]) if len(p) > 3 else flat()
        used = [(p[:2], wide[COL.index(n[4:])] if n[0] == "b" else 1.42 * self.half[COL.index(n[5:])]) for n, (p, _) in out.items()]; odd = self.odd = r.random() < .35
        for n, size, z in [("bin_" + c, wide[i], .0005) for i, c in enumerate(COL)] + [("cube_" + c, 1.42 * self.half[i], self.half[i] + .001) for i, c in enumerate(COL)]:
            if n in out: continue
            for _ in range(500):
                a, d = r.uniform(-1.3, 1.3), np.sqrt(r.uniform(.14**2, .36**2)); p = np.array([.0388 + d * np.cos(a), d * np.sin(a)])
                if self._on_table(p, size) and all(np.linalg.norm(p - q) > size + s + gap for q, s in used): break
            else: return None
            used.append((p, size)); out[n] = np.r_[p, tz + z], flat()
        if odd:
            for n in [n for n in THINGS if n[0] == "c" and n[5:] not in C and r.random() < .6] + [n for n in THINGS if n[0] == "b" and n[4:] not in B and r.random() < .2]:
                o = r.choice([x for x in THINGS if x != n and not (n[0] == "b" and x[0] == "c")]); q, h = out[o][0], (self.bins[COL.index(o[4:])]["h"] if o[0] == "b" else 2 * self.half[COL.index(o[5:])]); a = r.uniform(0, 2 * np.pi); s = r.uniform(0, 1.3) * (wide[COL.index(o[4:])] if o[0] == "b" else 1.2 * self.half.max())
                out[n] = np.r_[q[:2] + s * np.array([np.cos(a), np.sin(a)]), max(q[2], tz) + h + .03 + .03 * THINGS.index(n) / 2], Rot.random(random_state=int(r.integers(1 << 31))).as_matrix() if r.random() < .6 else flat()
        return out

    def _phone(self, c):
        """where the phone really stands: beside the table, looking at it from any side, near or far"""
        if c is not None: return dict(R=np.array(c["R"], float), t=np.array(c["t"], float), f=float(c["f"]))
        r = self.r; a = r.uniform(-1.35, 1.35); t = np.array([.2, 0, self.tz]) + r.uniform(.5, .85) * np.array([np.cos(a), np.sin(a), 0]) + [0, 0, r.uniform(.22, .55)]; to = np.array([.2, 0, self.tz + .05]) + r.normal(0, .03, 3); return dict(R=SR.look(t, to), t=t, f=float(r.uniform(470, 620) * max(1., np.linalg.norm(t - to) / .75)))

    def _told(self):
        """what a start leaves the program with. Errors as on the real arm: places seen by the phone 4 to 10 mm off, table 3 to 5 mm too high, cubes up to 2 mm and bowls up to 5 mm wrong in size"""
        r, p = self.r, self.phone; f = p["f"] * (1 + r.normal(0, .008)); t = p["t"] + r.normal(0, .004, 3); R = p["R"] @ Rot.from_rotvec(np.radians(r.normal(0, .35, 3))).as_matrix()
        return dict(offset=TELL.copy(), phone=dict(R=R, t=t, f=f), wrist=dict(R=np.array(WRIST["R"]) @ FLIP, t=np.array(WRIST["t"]), f=WRIST["f"]), tz=self.tz + r.normal(.002, .003), half=self.half + r.normal(0, .0006, 3),
                    bins=[dict(r=b["r"] + r.normal(0, .0015), h=b["h"] + r.normal(0, .004), base=float(np.clip(b["base"] + r.normal(0, .07), .5, 1)), square=b["square"]) for b in self.bins])

    # ---- people
    def do(self, kind, what=None, to=None, **kw):
        """push   slides a thing (default: some cube) 10 to 60 mm along the table           throw  drops it somewhere from above, tumbling
        move   lifts it and sets it down elsewhere; a bowl goes with what is in it      take   carries it away and brings it back after `back` s
        cover  a hand in front of a camera (what="phone") for `sec` s                   light  brighter or darker, other tint, lamp elsewhere         bump   the phone is knocked"""
        r = self.r; free = [n for n in THINGS[:3] if n not in self.hands]
        if kind in ("push", "throw", "move", "take"):
            if not (what or free) or what in self.hands: return                # somebody has it in the hand already
            what = what or free[r.integers(len(free))]
        self.log.append((round(float(self.t), 2), kind, what))
        if kind == "cover": self.cover = dict(name=what or "phone", until=self.t + kw.get("sec", r.uniform(1, 5)), at=r.uniform(.15, .7), side=r.normal(0, .15, 3)); return
        if kind == "light": self.shine = dict(gain=kw.get("gain", r.uniform(.45, 1.5)), cast=np.array(kw.get("cast", r.uniform(.8, 1.2, 3))), at=np.array(kw.get("at", r.normal(0, .35, 3)))); return
        if kind == "bump": p = self.phone; self.phone = dict(p, R=turn([0, 0, 1], r.normal(0, .03)) @ p["R"] @ turn([1, 0, 0], r.normal(0, .02)), t=p["t"] + r.normal(0, .008, 3) if to is None else np.array(to, float)); return
        n = what; p, R = self.d.xpos[self.body[n]].copy(), self.d.xmat[self.body[n]].reshape(3, 3).copy(); up = np.array([0, 0, kw.get("up", .12)])
        if kind == "push": a = r.uniform(0, 2 * np.pi); q = p + r.uniform(.01, .06) * np.array([np.cos(a), np.sin(a), 0]) if to is None else np.r_[to[:2], p[2]]; path = [(p, R), (q, R), (q, R)]
        else:
            q = np.r_[self._free(n) if to is None else to[:2], self.tz + (self.half[COL.index(n[5:])] if n[0] == "c" else 0) + .002]; S_ = turn([0, 0, 1], np.arctan2(R[1, 0], R[0, 0])) if n[0] == "c" else R
            path = {"move": [(p, R), (p + up, R), (q + up, S_), (q, S_)], "throw": [(p, R), (p + up, R), (q + up * .8, Rot.random(random_state=int(r.integers(1 << 31))).as_matrix())], "take": [(p, R), (p + up, R), (np.array([.3, 1.2, .5]), R), (np.array([.3, 1.2, .5]), R), (q + up, S_), (q, S_)]}[kind]
        T = [0.]
        for i, (x, y) in enumerate(zip(path[:-1], path[1:])): T.append(T[-1] + (kw.get("back", r.uniform(3, 10)) if kind == "take" and i == 2 else max(.12, np.linalg.norm(x[0] - y[0]) / kw.get("speed", .35))))
        self.hands[n] = dict(t=self.t + np.array(T), path=path, fling=r.normal(0, [.15, .15, .1, 4, 4, 4]) if kind == "throw" else np.zeros(6)); self.d.eq_active[self.m.equality(n).id] = 1

    def _free(self, name):
        """a place on the table with room around it, within reach"""
        r = self.r; P = self.d.xpos[self.body_id]; size = np.r_[1.42 * self.half, [b["r"] * 1.2 for b in self.bins]]; me = THINGS.index(name); hand = self.d.site_xpos[self.m.site("arm_tcp").id, :2]
        for _ in range(2000):
            a, d = r.uniform(-1.2, 1.2), np.sqrt(r.uniform(.15**2, .35**2)); p = np.array([.0388 + d * np.cos(a), d * np.sin(a)])
            if self._on_table(p, size[me]) and np.linalg.norm(p - hand) > size[me] + .09 and all(np.linalg.norm(p - P[i, :2]) > size[i] + size[me] + .005 for i in range(6) if i != me): return p
        return P[me, :2].copy()

    def _people(self):
        for k, t in self.when.items():
            if self.t >= t: self.when[k] = self.t + self.r.exponential(EVERY); self.do(k)
        if self.cover and self.t > self.cover["until"]: self.cover = None
        for n, h in list(self.hands.items()):
            i = int(np.searchsorted(h["t"], self.t, side="right")) - 1; b = self.m.body("person_" + n).mocapid[0]
            if i >= len(h["path"]) - 1: self.d.eq_active[self.m.equality(n).id] = 0; self.d.qvel[self.dof[n]:self.dof[n] + 6] = h["fling"]; del self.hands[n]; continue
            u = (self.t - h["t"][i]) / (h["t"][i + 1] - h["t"][i]); (p, R), (q, Q) = h["path"][i:i + 2]; self.d.mocap_pos[b] = p + u * (q - p); self.d.mocap_quat[b] = quat(R @ Rot.from_rotvec(u * Rot.from_matrix(R.T @ Q).as_rotvec()).as_matrix())

    # ---- what is really there
    def truth(self):
        """places of everything (m, base frame; bowls: middle of the foot), what touches what, which cube lies in which bowl, how far (mm) the arm has moved each bowl"""
        d = self.calm; d.qpos[:] = self.d.qpos; o = self.m.opt; o.enableflags ^= mujoco.mjtEnableBit.mjENBL_SLEEP; mujoco.mj_fwdPosition(self.m, d); o.enableflags ^= mujoco.mjtEnableBit.mjENBL_SLEEP; touch = self._touch(d); N = ["table", "arm", "finger", "jaw", *THINGS]; pos = {n: d.xpos[i].copy() for n, i in self.body.items()}; R = {n: d.xmat[i].reshape(3, 3).copy() for n, i in self.body.items()}; s = self.m.site("arm_tcp").id; H = d.site_xmat[s].reshape(3, 3); yaw, tilt = S.Kin.yaw_tilt(H); inside = {}
        for i, c in enumerate(COL):
            best = None
            for b, B in zip(COL, self.bins):
                x = R["bin_" + b].T @ (pos["cube_" + c] - pos["bin_" + b]); z = np.clip(x[2] / B["h"], 0, 1); wide = B["r"] * (B["base"] + (1 - B["base"]) * z); off = np.abs(x[:2]).max() if B["square"] else np.linalg.norm(x[:2])
                if R["bin_" + b][2, 2] > .7 and -.005 < x[2] < max(B["h"] + .5 * self.half[i], 1.5 * self.half[i]) and off < wide and (best is None or x[2] < best[0]): best = x[2], b
            inside[c] = best and best[1]
        return dict(t=self.t, tz=self.tz, hand=d.site_xpos[s].copy(), yaw=yaw, tilt=tilt, jaw=float(self.motors.where()[5] / 100), pos=pos, R=R, half=self.half.copy(), bins=self.bins, touch=sorted({tuple(sorted((N[a], N[b]))) for a, b in zip(*np.nonzero(touch))}),
                    held=self._held(d, touch), inside=inside, shoved={c: round(1e3 * float(np.linalg.norm(self.shoved[i, :2]))) for i, c in enumerate(COL)})

    def score(self):
        """{colour: lies in the bowl of its colour and nobody holds it}"""
        s = self.truth(); return {c: s["inside"][c] == c and c not in s["held"] and "cube_" + c not in self.hands for c in COL}

    @property
    def look(self):
        """draws the pictures. Made when the first one is asked for"""
        if self._look is None: self._look = Look(self)
        return self._look


# ------------------------------------------------------------------------------------------------ pictures
def black_wood(r, h=600, w=910):
    """a table top like the real one: nearly black, with fine reddish fibres"""
    n = lambda a, b: SR.cv2.GaussianBlur(r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), a, sigmaY=b); f = lambda x: x / x.std()  # noqa: E731
    return (np.array([42, 35, 37]) * (1 + .12 * f(n(40, 40)) + .04 * f(n(14, .7)) + .02 * f(n(.7, 10)))[..., None] + np.array([7, 4, 2]) * np.clip(f(n(7, .5)) - 1.6, 0, 1.2)[..., None]).clip(0, 255).astype(np.uint8)


def wall(r, h, w):
    """some background: soft colours with a few edges, like a room out of focus"""
    im = np.ones((h, w, 3), np.float32) * r.uniform(40, 220, 3) + 25 * SR.cv2.resize(r.normal(0, 1, (4, 6, 3)).astype(np.float32), (w, h), interpolation=SR.cv2.INTER_CUBIC)
    for _ in range(r.integers(3, 14)): x, y = int(r.integers(w)), int(r.integers(h)); SR.cv2.rectangle(im, (x, y), (x + int(r.integers(w // 20, w // 2)), y + int(r.integers(h // 20, h // 2))), r.uniform(10, 245, 3).tolist(), -1)
    return SR.cv2.GaussianBlur(im, (0, 0), 3).clip(0, 255).astype(np.uint8)


class Look(SR.RealSim):
    """The desk of robust/scene_real.py with our loose things on it, any table top, light and background. Draws one stored moment at a time"""
    OPEN = dict(front=.012, wrist=.030)      # s the shutter is open: what moves is blurred

    def __init__(self, w):
        r, v = np.random.default_rng([w.seed, 6]), w.view; self.w, self.half, self.tz, self._ren, self.post_rng, self.glare_gain = w, w.half, w.tz, {}, r, np.ones(3)
        self.surface, self.light = v.get("table") or str(r.choice((*"marble", "green_mat", "terrazzo", "black", "black", "black"))), v.get("light") or str(r.choice(list(SR.LIGHTS))); self.tint = r.normal(1, .1, 3); self.grain = r.normal(0, 1, (4, 544, 704, 3)).astype(np.float32); y, x = np.mgrid[-1:1:480j, -1:1:640j]; self.corners = (1 - .38 * np.clip((x**2 + y**2) / 2, 0, 1)**1.3)[..., None].astype(np.float32); self.shine, self.plain = SR.LIGHTS.get(self.light, {}).get("shine", 1.), v.get("plain", False)
        turned, moved, _ = w.give; e = np.array(json.loads(os.environ.get('SIM_HAND', '[0,0,0,0,0,0]')), float); turned, moved = np.asarray(turned) + np.radians(e[3:]), np.asarray(moved) + e[:3] / 1e3; self.Rw, self.tw = np.array(WRIST["R"]) @ Rot.from_rotvec(turned).as_matrix() @ FLIP, np.array(WRIST["t"]) + moved
        B = [dict(r=b["r"] + WALL, h=b["h"], base=(b["r"] * b["base"] + WALL) / (b["r"] + WALL), square=b["square"], yaw=0.) for b in w.bins]; old = dict(SR.WRIST); SR.WRIST.update(pos=self.tw, R=self.Rw, hfov=float(np.degrees(2 * np.arctan(320 / float(os.environ.get("SIM_F", WRIST["f"]))))))
        try: self.m = m = SR.build_real(r, w.half, self.surface, self.light, int(r.integers(1 << 31)), B)
        finally: SR.WRIST.update(old)
        self.d = mujoco.MjData(m); self.br, self.arm = np.array([b["r"] for b in w.bins]), [m.joint(j).qposadr[0] for j in S.JN]; self.cq = [m.joint(m.body(f"cube_{c}").jntadr[0]).qposadr[0] for c in COL]; self.mb = [m.body(f"bin_{c}").mocapid[0] for c in COL]
        self._l0 = m.light_diffuse.copy(), m.light_pos.copy(), m.vis.headlight.ambient.copy(), m.light_dir.copy(); m.jnt_range[m.joint("gripper").id, 1] = 3.; self.hand = m.body("gripper").id
        root = [m.body(m.body_rootid[m.geom_bodyid[g]]).name for g in range(m.ngeom)]; self.what = np.array([THINGS.index(n) if n in THINGS else 6 if n == "base" else -1 for n in root])      # which thing each drawn part belongs to
        (x, y, z), _, yaw = w.table; mid = np.array([np.mean(SR.TABLE["x"]), np.mean(SR.TABLE["y"]), 0]); Q = turn([0, 0, 1], yaw)
        for g in range(m.ngeom):                                             # the table stands anywhere under the arm
            if m.geom(g).name == "table" or m.geom(g).name.startswith("top_"): m.geom_pos[g] = Q @ (m.geom_pos[g] - mid) + [x, y, z]; q = np.zeros(4); mujoco.mju_mulQuat(q, quat(Q), m.geom_quat[g]); m.geom_quat[g] = q
        if self.surface == "black": self.paint("top_black", black_wood(r))
        if (v.get("room") or r.choice(["photo", "other"])) == "other" and (SR.TEX / "room.json").exists(): [self.paint(n, None, r) for n in ("bg_w1", "bg_w2", "bg_bed")]
        for i in range(m.nmat):                                             # no two reds are alike
            if m.mat(i).name.startswith(("tape_", "liner_", "tray_")): m.mat_rgba[i, :3] = np.clip(m.mat_rgba[i, :3] * r.uniform(.8, 1.1) * r.uniform(.92, 1.08, 3), 0, 1.2)

    def paint(self, name, rgb, r=None):
        m = self.m; i = m.tex(name).id; h, w, a = int(m.tex_height[i]), int(m.tex_width[i]), int(m.tex_adr[i]); rgb = wall(r, h, w) if rgb is None else SR.cv2.resize(rgb, (w, h), interpolation=SR.cv2.INTER_CUBIC); m.tex_data[a:a + h * w * 3] = rgb.ravel()

    def pose(self, s, ago=0.):
        """puts everything where it was at that moment (or a little before it)"""
        w, m, d = self.w, self.m, self.d; q = s["qpos"].copy(); mujoco.mj_integratePos(w.m, q, s["qvel"], -ago); d.qpos[self.arm] = q[w.motors.q]; self.set_camera(s["phone"])
        for i, c in enumerate(COL): a, b = w.adr["cube_" + c], w.adr["bin_" + c]; d.qpos[self.cq[i]:self.cq[i] + 7] = q[a:a + 7]; d.mocap_pos[self.mb[i]], d.mocap_quat[self.mb[i]] = q[b:b + 3], q[b + 3:b + 7]
        L = s["shine"]; self.set_light(L["gain"], L["cast"], self._l0[1][0] + L["at"]); mujoco.mj_kinematics(m, d); down = -d.xmat[self.hand].reshape(3, 3)[2]; i = m.camera("wrist").id
        m.cam_quat[i] = quat(Rot.from_rotvec(w.give[2] * np.cross([0, 1, 0], down)).as_matrix() @ self.Rw)               # the camera's mount bends under its weight
        mujoco.mj_forward(m, d); self.people = self.arms(s)

    def arms(self, s):
        """a person's hand and forearm, as capsules (from, to, radius), at whatever is being moved and in front of a camera that is covered"""
        out = []; a = self.w.side; away = np.array([np.cos(a), np.sin(a), .75]); away /= np.linalg.norm(away); P = [p for p, _ in s["hands"]]; c = s["cover"]
        if c: e = s["phone"]["t"] if c["name"] == "phone" else self.d.cam_xpos[self.m.camera("wrist").id]; near = .6 * c["at"] if c["name"] == "phone" else .5; P.append(e + near * (np.array([.2, 0, self.tz]) + c["side"] - e))
        for p in P:
            side = np.cross(away, [0, 0, 1]); side /= np.linalg.norm(side); w = p + .10 * away; out += [(w + .03 * away, w + .45 * away, .036), (p + .05 * away - .02 * side, p + .05 * away + .02 * side, .026)] + [(p + .05 * away + k * side, p + .3 * k * side + .012 * away, .009) for k in (-.028, -.01, .01, .028)]
        return out

    def _raw(self, cam, seg=False, depth=False):
        if not self._ren: self._ren[0] = mujoco.Renderer(self.m, 480, 640)
        g = self._ren[0]; o = mujoco.MjvOption(); o.sitegroup[:] = 0; o.geomgroup[:] = 0; o.geomgroup[[0, 2]] = 1; g.enable_segmentation_rendering() if seg else g.enable_depth_rendering() if depth else None; g.update_scene(self.d, cam, o); n = g.scene; n.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = not (seg or depth or not self.m.light_diffuse.any())
        for a, b, rad in self.people:
            k = n.geoms[n.ngeom]; mujoco.mjv_initGeom(k, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.array([.78, .56, .44, 1], np.float32)); mujoco.mjv_connector(k, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, a, b); k.segid, k.objid = n.ngeom, -1; n.ngeom += 1
        im = g.render().copy(); g.disable_segmentation_rendering() if seg else g.disable_depth_rendering() if depth else None; return im

    def _post(self, im, cam):
        """the sensor. The hand's camera is cheap: exposes for the darker part, bright things bleed, dark corners, coloured noise, a white balance of its own.
        Real pictures of the desk: noise 6 to 7 of 255, mean colour (1.13, .95, .92) in one run and (1.20, .80, 1.00) in the next"""
        blur = SR.cv2.GaussianBlur; h, w = im.shape[:2]; r = self.post_rng; i, j = r.integers(0, 64, 2); grain = self.grain[r.integers(4), i:i + h, j:j + w] * r.choice([-1, 1])
        if cam == "front": return (blur(im, (0, 0), .7) + 1.6 * grain).clip(0, 255).astype(np.uint8)
        k = float(np.clip(150 / (np.percentile(im[::4, ::4].mean(2), 60) + 12), .8, 2.6)); x = blur(im.astype(np.float32), (0, 0), 1.6) * k; small = SR.cv2.resize(np.maximum(x - 235, 0), (w // 8, h // 8), interpolation=SR.cv2.INTER_AREA)
        return (((x + 1.2 * SR.cv2.resize(blur(small, (0, 0), 2.7), (w, h))) * self.corners + 10.5 * min(k, 2) * blur(grain, (0, 0), .6)) * self.tint).clip(0, 255).astype(np.uint8)

    def picture(self, name, s):
        cam = dict(phone="front", wrist="wrist")[name]; v = np.abs(s["qvel"][self.w.motors.v[:5]]).max(); n = 3 if v > .06 and not self.plain else 1; im = 0
        for i in range(n): self.pose(s, self.OPEN[cam] * i / max(n - 1, 1)); im = im + (self._raw(cam) if self.plain else self.render(cam, post=False)).astype(np.float32) / n
        return self._post(im, cam)

    def outlines(self, name, s):
        self.pose(s); g = self._raw(dict(phone="front", wrist="wrist")[name], seg=True); k = np.where(g[..., 0] >= 0, self.what[g[..., 0]], -1); return {n: k == i for i, n in enumerate((*THINGS, "arm"))}
