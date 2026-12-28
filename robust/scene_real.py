"""Visual replica of the user's real SO-101 sorting desk, on top of the physics in sim.Sim (same reset/step/state API).

    s = make(3, surface="floral", light="day", camera="v3_19")
    rgb = s.render("front"); rgb = s.render("wrist")

Everything is in the arm base frame (metres). Geometry was measured from the v3 recordings with calib_cam.py:
bowls 11 cm across but only 3.5 cm tall, table edge 24 cm to the arm's left, table top ~8 mm below the base origin.
Textures come from the user's private recordings (they show the bedroom): keep robust/textures local. The one-off scripts
that made them are kept in textures/build for reference; they expect extracted v3 frames and SAM masks and do not run as is.
"""
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from . import shiny, sim as S
from .calib_cam import JN, look, to_rad

HERE = Path(__file__).parent
TEX = HERE / "textures"
HALF = np.array([.019, .0195, .018])                      # red, green, blue: ruler, confirmed by mask fits
BOWL = dict(R=.055, h=.035, foot=.0315, base=.0387, p=1.31)  # profile fitted to 9 unoccluded bowls (mean mask IoU 0.97)
TABLE = dict(x=(-.035, .565), y=(-.67, .24))              # 60 x 91 cm; edges read off rectified frames
REAL_TZ = -.008                                           # where cubes of known size fit best
LIGHTS = json.loads((TEX / "lights.json").read_text()) if (TEX / "lights.json").exists() else {}
SURFACES = ("wood", "floral", "white", "checker", "marble", "green_mat", "stripes", "newsprint", "terrazzo", "lightwood")
CAMS = json.loads((HERE / "v3_cameras.json").read_text()) if (HERE / "v3_cameras.json").exists() else {}
# Constant encoder-zero error of the real arm: model angle = reading + offset (deg; wrist roll is ~a quarter turn off).
JOINT_OFFSET = np.radians(CAMS["joint_offset_deg"]) if CAMS else np.zeros(6)
# Wrist camera in the gripper body frame: position, viewing direction tilt and horizontal FOV (jaw outlines in 7 wrist frames)
WRIST = dict(pos=(-.0095, .0587, -.0306), R=((.9941, -.0718, -.0815), (.1018, .8778, .4680), (.0380, -.4736, .8799)), hfov=50.)


def real_to_model(q6):
    """LeRobot reading (deg x5, gripper 0..100) -> model joint angles (rad), including the encoder-zero offsets."""
    q = to_rad(q6) + JOINT_OFFSET; q[..., 4] = (q[..., 4] + np.pi) % (2 * np.pi) - np.pi
    return q


def to_opencv(c, wh=(640, 480)):
    """MuJoCo-convention camera (R cam->base, t position) -> dict(R, t world->cam, f, cx, cy) as localize.py uses."""
    R = (np.asarray(c["R"]) @ np.diag([1., -1, -1])).T
    return dict(R=R, t=-R @ np.asarray(c["t"]), f=c["f"], cx=wh[0] / 2, cy=wh[1] / 2)


# ---------------------------------------------------------------- textures
def _noise(r, h, w, s):
    n = cv2.GaussianBlur(r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), s); return n / (n.std() + 1e-6)


def surface_texture(name, rng, wh=(1820, 1200)):
    """Table-top image, rows: x far -> near the base, columns: +y -> -y; 2 px/mm. wood/floral/white are real, the rest never seen."""
    w, h = wh; f = TEX / f"top_{name}.png"
    if f.exists():
        return cv2.resize(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_CUBIC)
    y, x = np.mgrid[:h, :w].astype(np.float32); one = np.ones((h, w, 3), np.float32)
    if name == "checker":
        k = ((x // 80 + y // 80) % 2)[..., None]; a, b = rng.uniform(150, 235, 3), rng.uniform(40, 130, 3); im = k * a + (1 - k) * b
    elif name == "marble":
        v = np.abs(np.sin(x / 130 + y / 210 + 2.2 * _noise(rng, h, w, 60) + .5 * _noise(rng, h, w, 14))); im = one * [225, 222, 215] - (75 * np.exp(-v * 9))[..., None]
    elif name == "green_mat":
        g = ((x % 40 < 2) | (y % 40 < 2)); im = one * [30, 95, 72] + 60 * g[..., None]
    elif name == "stripes":
        k = (np.sin(x / 22) > 0)[..., None]; im = np.where(k, rng.uniform(60, 220, 3), rng.uniform(170, 240, 3)) * one
    elif name == "newsprint":
        im = one * [214, 208, 194]
        for r0 in range(20, h - 20, 22):
            for c0 in range(30, w - 200, 300):
                x1 = c0
                while x1 < c0 + 250:
                    l = int(rng.integers(10, 45)); cv2.rectangle(im, (x1, r0), (x1 + l, r0 + 8), (70, 68, 66), -1); x1 += l + 8
        for _ in range(7): c0, r0 = rng.integers(0, w - 260), rng.integers(0, h - 200); cv2.rectangle(im, (int(c0), int(r0)), (int(c0) + 230, int(r0) + 160), rng.uniform(60, 190, 3).tolist(), -1)
    elif name == "terrazzo":
        im = one * [200, 196, 190]
        for _ in range(2600): cv2.ellipse(im, (int(rng.integers(w)), int(rng.integers(h))), (int(rng.integers(3, 16)), int(rng.integers(3, 10))), float(rng.uniform(0, 180)), 0, 360, rng.uniform(50, 210, 3).tolist(), -1)
    else:  # lightwood
        im = one * [196, 158, 112] * (1 + 2.7 * cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 60, sigmaY=1.2))[..., None].clip(.7, 1.3)
    return (im * (1 + .015 * _noise(rng, h, w, 2))[..., None]).clip(0, 255).astype(np.uint8)


CUBE_RGB = dict(red=(205, 26, 40), green=(38, 185, 42), blue=(38, 72, 165))
LINER_RGB = dict(red=(222, 22, 34), green=(30, 205, 40), blue=(34, 72, 170))


def tape_texture(col, rng, n=192):
    """3x2 atlas, one cell per cube face: coloured paper under wrinkled clear tape (whitish haze, seams, bright worn edges)."""
    im = np.empty((2 * n, 3 * n, 3), np.float32); base = np.array(CUBE_RGB[col], np.float32)
    for f in range(6):
        c = base * (1 + .05 * _noise(rng, n, n, 18) + .03 * _noise(rng, n, n, 2))[..., None]
        haze = np.clip(_noise(rng, n, n, 11) * .6 + _noise(rng, n, n, 3) * .35 - .75, 0, 1)
        for _ in range(rng.integers(3, 8)):  # wrinkles and tape seams
            a, L = rng.uniform(0, np.pi), rng.uniform(.2, .9) * n; p = rng.uniform(0, n, 2); q = p + L * np.array([np.cos(a), np.sin(a)])
            cv2.line(haze, tuple(int(v) for v in p), tuple(int(v) for v in q), float(rng.uniform(.25, .7)), 1, cv2.LINE_AA)
        d = np.minimum.reduce(np.meshgrid(np.r_[np.arange(n // 2), np.arange(n // 2)[::-1]], np.r_[np.arange(n // 2), np.arange(n // 2)[::-1]]))
        haze = np.maximum(haze, np.exp(-d / 2.) * .55 * (_noise(rng, n, n, 9) > -.6))
        im[f // 3 * n:f // 3 * n + n, f % 3 * n:f % 3 * n + n] = c + (np.array([205, 205, 205]) - c) * (.42 * haze)[..., None]
    return im.clip(0, 255).astype(np.uint8)


def liner_texture(col, rng, w=1024, h=256):
    """Bowl lining, u = azimuth, v = rim (row 0) -> centre: glued paper panels with slightly different shades and slits."""
    im = np.ones((h, w, 3), np.float32) * LINER_RGB[col]; k = int(rng.integers(8, 12)); e = np.sort(rng.uniform(0, w, k)).astype(int)
    for a, b in zip(e, np.r_[e[1:], e[0] + w]): im[:, np.arange(a, b) % w] *= rng.uniform(.90, 1.06)
    for a in e:
        r1 = int(rng.uniform(.3, .75) * h); im[:r1, a % w] *= .55; im[:r1, (a + 1) % w] *= 1.15
    return (im * (1 + .03 * _noise(rng, h, w, 12))[..., None] * np.linspace(1.03, .88, h)[:, None, None]).clip(0, 255).astype(np.uint8)


def steel_texture(rng, w=512, h=128):
    """Fake reflections (this renderer has none): the room above in the upper wall, the dark table below, brushed streaks."""
    v = np.linspace(0, 1, h)[:, None]; g = 112 + 62 * np.exp(-((v - .14) / .12)**2) - 62 * v**1.3; u = np.linspace(0, 2 * np.pi, w)[None]
    g = g * (1 + .14 * np.cos(u - 1) + .08 * np.cos(3 * u + 2)) * (1 + .03 * cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (0, 0), 14, sigmaY=.6) * 9)
    return (g[..., None] * [1, .985, .95]).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------- geometry
def _grid(nu, nv, P, N=None, flip=False):
    """Grid mesh arrays from P[(nv+1), (nu+1), 3]; texture u left->right, v row 0 = image top."""
    i = np.arange((nu + 1) * (nv + 1)).reshape(nv + 1, nu + 1); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    F = np.r_[np.c_[a, d, c], np.c_[a, c, b]]; F = F[:, ::-1] if flip else F
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)); return P.reshape(-1, 3), F, np.c_[u.ravel(), v.ravel()], None if N is None else N.reshape(-1, 3)


def _mesh(s, name, V, F, UV, N=None):
    m = s.add_mesh(name=name); m.uservert = V.astype(np.float32).ravel(); m.userface = F.astype(np.int32).ravel(); m.usertexcoord = UV.astype(np.float32).ravel()
    if N is not None: m.usernormal = N.astype(np.float32).ravel()
    m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL; return m


def _tex(s, name, rgb, **mat):
    t = s.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=rgb.shape[1], height=rgb.shape[0], nchannel=3); t.data = rgb.astype(np.uint8).tobytes()
    m = s.add_material(name=name, **mat); m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name; return m


VIS = dict(type=mujoco.mjtGeom.mjGEOM_MESH, contype=0, conaffinity=0, group=2, mass=0)


def bowl_profile(n=9, b=None):
    b = b or BOWL
    u = np.linspace(0, 1, n); r = b["base"] + (b["R"] - b["base"]) * (1 - (1 - u)**b["p"])**(1 / b["p"])
    return np.r_[[[0, .0002]], [[b["foot"], .0002]], np.c_[r, .0022 + u * (b["h"] - .0022)]]


def _revolve(prof, nu=64, inward=False, wob=None):
    a = np.linspace(0, 2 * np.pi, nu + 1); P = np.stack([np.outer(prof[::-1, 0], np.cos(a)), np.outer(prof[::-1, 0], np.sin(a)), np.repeat(prof[::-1, 1:2], nu + 1, 1)], -1)
    if wob is not None: P[0] += wob
    return _grid(nu, len(prof) - 1, P, flip=inward)


def _cube_mesh(h, rng, n=10):
    """Box with per-face UV cells; normals wobble a little so the tape catches the light unevenly."""
    V, F, UV, N = [], [], [], []; g = np.linspace(-1, 1, n + 1); a, b = np.meshgrid(g, g); k = 0
    for f, (nn, u, v) in enumerate([((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (1, 0, 0), (0, -1, 0)), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)), ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1))]):
        nn, u, v = np.array(nn, float), np.array(u, float), np.array(v, float); bul = .0004 * (1 - a**2) * (1 - b**2)
        P = (h * nn + h * a[..., None] * u + h * b[..., None] * v) + bul[..., None] * nn; V.append(P.reshape(-1, 3))
        w = cv2.GaussianBlur(rng.normal(0, 1, (n + 1, n + 1, 2)), (0, 0), 1.1) * .22; q = nn + w[..., :1] * u + w[..., 1:] * v; N.append((q / np.linalg.norm(q, axis=-1, keepdims=True)).reshape(-1, 3))
        UV.append(np.c_[(f % 3 + .01 + .98 * (a.ravel() + 1) / 2) / 3, (f // 3 + .01 + .98 * (1 - (b.ravel() + 1) / 2)) / 2])
        i = np.arange((n + 1)**2).reshape(n + 1, n + 1); p, q_, r, s_ = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        F += [np.c_[p, q_, r] + k, np.c_[p, r, s_] + k]; k += (n + 1)**2
    return np.vstack(V), np.vstack(F), np.vstack(UV), np.vstack(N)


def build_real(rng, half, surface="wood", light="day", look_seed=0, bins=None):
    r = np.random.default_rng(look_seed); L = LIGHTS.get(light, {}); s = mujoco.MjSpec(); s.option.timestep = 1 / 240
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST; s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; s.option.impratio = 10
    v = s.visual; v.global_.offwidth, v.global_.offheight = 1280, 960; v.quality.shadowsize = 4096; v.quality.offsamples = 8; v.map.znear = .01; v.map.zfar = 12; s.stat.extent = 1; s.stat.center = [.2, 0, .1]
    v.headlight.active = 1; v.headlight.diffuse = [0, 0, 0]; v.headlight.specular = [0, 0, 0]; v.headlight.ambient = L.get("ambient", [.45] * 3)
    w = s.worldbody; lp = np.array(L.get("pos", [.1, .8, 1.0])); ld = np.array(L.get("target", [.2, 0, 0])) - lp
    n = np.linalg.norm(ld); u = np.cross(ld / n, [0, 0, 1.]); u = u / (np.linalg.norm(u) + 1e-9); q = np.cross(ld / n, u); K = 5; sz = L.get("size", .12)
    for i in range(K):  # a small cluster gives soft shadow edges
        o = 0 * u if i == 0 else sz * (np.cos(i * np.pi / 2) * u + np.sin(i * np.pi / 2) * q); half_angle = np.degrees(np.arctan2(.62, n))
        w.add_light(name=f"key{i}", type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=lp + o, dir=(ld - o) / np.linalg.norm(ld - o), diffuse=np.array(L.get("diffuse", [.6] * 3)) / K, specular=np.array(L.get("specular", [.5] * 3)) / K, ambient=[0, 0, 0], cutoff=float(np.clip(half_angle, 20, 75)), exponent=0, castshadow=True, bulbradius=.02)
    # table
    (x0, x1), (y0, y1) = TABLE["x"], TABLE["y"]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, (y1 - y0) / 2, .02], pos=[cx, cy, -.02], rgba=[.10, .075, .065, 1])
    gx, gy = np.meshgrid(np.linspace(y1, y0, 91), np.linspace(x1, x0, 61))
    def top(name, tex, z, ya, yb, xa, xb, **mat):
        g, q = np.meshgrid(np.linspace(yb, ya, 91), np.linspace(xb, xa, 61)); wob = z + (0 if name == "wood" else .0003) * np.abs(_noise(r, 61, 91, 5)).clip(0, 2); V, F, UV, _ = _grid(90, 60, np.stack([q, g, wob], -1))
        UV = np.c_[(y1 - V[:, 1]) / (y1 - y0), (x1 - V[:, 0]) / (x1 - x0)]; _tex(s, "top_" + name, tex, **mat); _mesh(s, "top_" + name, V, F, UV); w.add_geom(name="top_" + name, meshname="top_" + name, material="top_" + name, **VIS)
    gl = L.get("gloss", .35); top("wood" if surface in ("floral", "white") else surface, surface_texture("wood" if surface in ("floral", "white") else surface, r), .0003, y0, y1, x0, x1, specular=gl if surface not in ("newsprint", "stripes") else .05, shininess=.12)
    if surface in ("floral", "white"): top(surface, surface_texture(surface, r), .0010, *dict(floral=(-.188, .238), white=(-.200, .238))[surface], x0, x1, specular=0., shininess=0.)
    # room: photo textures on real 3-D planes, unlit (their light is already in the photo)
    if (TEX / "room.json").exists():
        rm = json.loads((TEX / "room.json").read_text()); C, d2 = np.array(rm["corner"]), np.array(rm["d2"]); n2 = np.array([d2[1], -d2[0]]); pl = L.get("plate", light if (TEX / f"bg_{light}_w2.png").exists() else "day")
        P3 = lambda o, u, a, v: np.stack([o[0] + u[0] * a + v[0], o[1] + u[1] * a + v[1]], -1)  # noqa: E731
        for nm in ("w2", "w1", "bed"):
            a, b = np.meshgrid(np.linspace(0, 3.6, 13), np.linspace(1, 0, 11))
            if nm == "bed": q = np.stack([C[0] + d2[0] * a + n2[0] * (1 - b) * 2.6, C[1] + d2[1] * a + n2[1] * (1 - b) * 2.6, np.full(a.shape, rm["zb"])], -1)
            else: u = d2 if nm == "w2" else n2; q = np.stack([C[0] + u[0] * a, C[1] + u[1] * a, -.45 + 2.55 * b], -1)
            V, F, UV, _ = _grid(12, 10, q); F = np.r_[F, F[:, ::-1] + len(V)]; V = np.r_[V, V + 1e-4]; UV = np.r_[UV, UV]
            im = cv2.cvtColor(cv2.imread(str(TEX / f"bg_{pl}_{nm}.png")), cv2.COLOR_BGR2RGB); _tex(s, "bg_" + nm, im, emission=1000., specular=0., shininess=0., rgba=[.001, .001, .001, 1]); _mesh(s, "bg_" + nm, V, F, UV); w.add_geom(name="bg_" + nm, meshname="bg_" + nm, material="bg_" + nm, **VIS)
        w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, .1], pos=[0, 0, -.75], rgba=[.16, .15, .14, 1], contype=0, conaffinity=0, group=2)
        w.add_geom(name="room_front", type=mujoco.mjtGeom.mjGEOM_BOX, size=[4, .02, 2], pos=[1.2, -3.0, .4], rgba=[.42, .42, .42, 1], contype=0, conaffinity=0, group=2); w.add_geom(name="room_side", type=mujoco.mjtGeom.mjGEOM_BOX, size=[.02, 4, 2], pos=[3.4, 0, .4], rgba=[.40, .40, .42, 1], contype=0, conaffinity=0, group=2)
    # cubes and bowls
    st = steel_texture(r); _tex(s, "steel", st, specular=.6, shininess=.5); B = BOWL; prof = bowl_profile()
    V, F, UV, _ = _revolve(prof); _mesh(s, "bowl_out", V, F, UV); lip = np.array([[B["R"] - .0016, B["h"] - .0012], [B["R"] - .0002, B["h"] - .0010], [B["R"] + .0006, B["h"]], [B["R"] - .0002, B["h"] + .0008], [B["R"] - .0016, B["h"] + .0006]]); V, F, UV, _ = _revolve(lip); _mesh(s, "bowl_lip", V, F, UV)
    s.add_material(name="lip", rgba=[.56, .55, .52, 1], specular=.8, shininess=.6)
    for i, c in enumerate(S.COL):
        b = w.add_body(name=f"cube_{c}", pos=[.2, .1 * i, .02]); b.add_freejoint()
        b.add_geom(name=f"cube_{c}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half[i]] * 3, mass=float(rng.uniform(.015, .045)), friction=[float(rng.uniform(.6, 1.2)), .01, .001], condim=4, rgba=[0, 0, 0, 0], group=3)
        _tex(s, f"tape_{c}", tape_texture(c, r), specular=.55, shininess=.55); _mesh(s, f"cube_{c}", *_cube_mesh(half[i], r)); b.add_geom(name=f"cubevis_{c}", meshname=f"cube_{c}", material=f"tape_{c}", **VIS)
        b = w.add_body(name=f"bin_{c}", pos=[.3, .15 * (i - 1), 0], mocap=True)
        if bins is not None:  # any size and shape: a square tray of coloured plastic, or a round bowl / cup with our bowls' materials
            D = bins[i]
            if D["square"]:
                r1, r0, H = D["r"], D["r"] * D["base"], D["h"]; tint = np.clip(np.array(LINER_RGB[c]) / 255 * r.uniform(.75, 1.05), 0, 1); s.add_material(name=f"tray_{c}", rgba=[*tint, 1], specular=.3, shininess=.4); b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[r0, r0, .001], pos=[0, 0, .001], quat=[np.cos(D["yaw"] / 2), 0, 0, np.sin(D["yaw"] / 2)], material=f"tray_{c}"); sl, Ln, rm = np.arctan2(r1 - r0, H), np.hypot(r1 - r0, H), (r0 + r1) / 2; q1, q2, q = np.zeros(4), np.zeros(4), np.zeros(4)
                for k in range(4):
                    a = D["yaw"] + np.pi / 2 * k; mujoco.mju_axisAngle2Quat(q1, np.array([0, 0, 1.]), a); mujoco.mju_axisAngle2Quat(q2, np.array([0, 1., 0]), sl); mujoco.mju_mulQuat(q, q1, q2); b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.0012, rm, Ln / 2], pos=[rm * np.cos(a), rm * np.sin(a), H / 2], quat=q, material=f"tray_{c}")
                continue
            B = dict(R=D["r"], h=D["h"], base=D["r"] * D["base"], foot=.85 * D["r"] * D["base"], p=1.31 if D["h"] < .05 else 1.); prof = bowl_profile(b=B); V, F, UV, _ = _revolve(prof); _mesh(s, f"bowl_out_{c}", V, F, UV)
            V, F, UV, _ = _revolve(np.array([[B["R"] - .0016, B["h"] - .0012], [B["R"] - .0002, B["h"] - .0010], [B["R"] + .0006, B["h"]], [B["R"] - .0002, B["h"] + .0008], [B["R"] - .0016, B["h"] + .0006]])); _mesh(s, f"bowl_lip_{c}", V, F, UV)
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[B["base"] - .002, .0008, 0], pos=[0, 0, .0008], rgba=[0, 0, 0, 0], group=3)
        n = 14; q1, q2, q = np.zeros(4), np.zeros(4), np.zeros(4)
        for (ra, za), (rb, zb_) in ((prof[2], prof[5]), (prof[5], prof[-1])):  # two rings of thin panels follow the curved wall
            sl, Ln, rmid = np.arctan2(rb - ra, zb_ - za), np.hypot(rb - ra, zb_ - za), (ra + rb) / 2
            for k in range(n):
                a = 2 * np.pi * k / n; mujoco.mju_axisAngle2Quat(q1, np.array([0, 0, 1.]), a); mujoco.mju_axisAngle2Quat(q2, np.array([0, 1., 0]), sl); mujoco.mju_mulQuat(q, q1, q2)
                b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.0012, rmid * np.tan(np.pi / n) * 1.12, Ln / 2], pos=[rmid * np.cos(a), rmid * np.sin(a), (za + zb_) / 2], quat=q, rgba=[0, 0, 0, 0], group=3)
        a = np.linspace(0, 2 * np.pi, 65); cut = np.sort(r.uniform(0, 2 * np.pi, 9)); hgt = r.uniform(-.0015, .0035, 10)[np.searchsorted(cut, a[:-1])]; hgt = np.r_[hgt, hgt[0]]
        inn = prof[1:].copy(); inn[:, 0] -= .0014; inn[:, 1] += .0024; inn = np.r_[[[0, inn[0, 1]]], inn]; wob = np.stack([hgt * .45 * np.cos(a), hgt * .45 * np.sin(a), hgt], -1)
        V, F, UV, _ = _revolve(inn, inward=True, wob=wob); _tex(s, f"liner_{c}", liner_texture(c, r), specular=.25, shininess=.4); _mesh(s, f"liner_{c}", V, F, UV); _mesh(s, f"linerb_{c}", V, F[:, ::-1], UV)
        for g, mt in (("bowl_out" if bins is None else f"bowl_out_{c}", "steel"), ("bowl_lip" if bins is None else f"bowl_lip_{c}", "lip"), (f"liner_{c}", f"liner_{c}")): b.add_geom(meshname=g, material=mt, **VIS)
    # arm: red print, black servos, blue shoulder bracket
    arm = mujoco.MjSpec.from_file(str(HERE / "so101/so101.xml")); red = L.get("arm", [.80, .055, .06])
    pla, blue = arm.add_material(name="red_pla", rgba=[*red, 1], specular=.35, shininess=.35), arm.add_material(name="blue_pla", rgba=[.03, .17, .55, 1], specular=.3, shininess=.3)  # noqa: F841
    for bd in arm.bodies:
        for g in bd.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.material == "so101/pla": g.material = "blue_pla" if "motor_holder_base" in g.meshname else "red_pla"
    gb = next(b for b in arm.bodies if b.name == "gripper"); Rw = np.array(WRIST["R"]); quat = lambda M: np.roll(Rot.from_matrix(M).as_quat(), 1)  # noqa: E731
    blk = dict(rgba=[.035, .035, .04, 1], contype=0, conaffinity=0, group=2, mass=0); T = mujoco.mjtGeom; c0 = np.array(WRIST["pos"]) + Rw @ [0, 0, .016]
    gb.add_geom(name="cam_body", type=T.mjGEOM_BOX, size=[.021, .0125, .0135], pos=c0, quat=quat(Rw), **blk)
    for sx in (-1, 1):
        gb.add_geom(type=T.mjGEOM_CYLINDER, size=[.0125, .0135, 0], pos=c0 + Rw @ [sx * .021, 0, 0], quat=quat(Rw), **blk)
        gb.add_geom(type=T.mjGEOM_BOX, size=[.0055, .003, .017], pos=c0 + Rw @ [sx * .013, .0155, .002], quat=quat(Rw), **blk)
        gb.add_geom(type=T.mjGEOM_CYLINDER, size=[.0015, .021, 0], pos=c0 + Rw @ [sx * .013, .010, .021], quat=quat(Rw @ Rot.from_euler("x", 90, degrees=True).as_matrix()), rgba=[.62, .56, .38, 1], contype=0, conaffinity=0, group=2, mass=0)
    gb.add_geom(type=T.mjGEOM_BOX, size=[.007, .022, .004], pos=[0, .034, -.012], **blk)
    gb.add_camera(name="wrist", pos=WRIST["pos"], quat=quat(Rw), fovy=float(np.degrees(2 * np.arctan(240 / (320 / np.tan(np.radians(WRIST["hfov"]) / 2))))))
    w.add_camera(name="front", pos=[.44, -.38, .214], quat=[1, 0, 0, 0]); s.attach(arm, frame=w.add_frame(), prefix="")
    import warnings
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); return s.compile()


class RealSim(S.Sim):
    """sim.Sim with the real desk's look, real bowl/cube/table sizes and two named cameras. reset/step/state are inherited."""

    def __init__(self, seed=0, surface="wood", light="day", camera="standard", randomize=False, tz=None, half=None, wide=False):
        self.surface, self.light, self.randomize, self.fix_tz, self._ren, self._half = surface, light, randomize, tz, {}, half
        self.look_rng = np.random.default_rng([seed, 77]); self.seed = seed; self.post_rng = np.random.default_rng([seed, 78]); self.glare_gain = np.ones(3); self.shine = LIGHTS.get(light, {}).get("shine", 1.); super().__init__(seed, wide=wide); self.set_camera(camera)

    def new_model(self):
        orig, b = S.build, lambda rng=None, half=None, bins=None: build_real(rng, half, self.surface, self.light, int(self.look_rng.integers(1 << 31)), bins)
        real = np.array(HALF if self._half is None else self._half)
        S.build = b if self.randomize or self.wide else lambda rng=None, half=None, bins=None: b(rng, real)
        try: super().new_model()
        finally: S.build = orig
        if not (self.randomize or self.wide): self.half = real
        if not self.wide: self.br, self.bh = np.full(3, BOWL["R"] - .0014), np.full(3, BOWL["h"])
        for r in self._ren.values(): r.close()
        self._ren = {}; m = self.m; self._z0 = {i: m.geom_pos[i][2] for i in range(m.ngeom) if (m.geom(i).name or "").startswith("top_")}; self._mat = m.mat_rgba.copy(); self._l0 = m.light_diffuse.copy(), m.light_pos.copy(), m.vis.headlight.ambient.copy(), m.light_dir.copy()

    def _shift_table(self, tz):
        self.tz = float(tz); self.m.geom_pos[self.m.geom("table").id][2] = tz - .02
        for i, z in self._z0.items(): self.m.geom_pos[i][2] = z + tz

    def reset(self, mode=None):
        for _ in range(200):                                             # everything has to stand on this desk: the arm sits near its left edge
            st = super().reset(mode); P = np.r_[st["cubes"][:, :2], st["bins"]]; e = np.r_[st["half"] * 1.5, st["br"] * 1.05]
            if (st["cubes"][:, 2] > st["tz"]).all() and (P[:, 0] + e < TABLE["x"][1]).all() and (P[:, 1] + e < TABLE["y"][1]).all() and (P[:, 1] - e > TABLE["y"][0]).all(): break
        d = self.d
        if self.fix_tz is not None:
            dz = self.fix_tz - self.tz; d.mocap_pos[self.mb, 2] += dz
            for a in self.cq: d.qpos[a + 2] += dz
            self._shift_table(self.fix_tz)
            for _ in range(40): mujoco.mj_step(self.m, d)
            st = self.state()
        else: self._shift_table(self.tz)
        if self.randomize: self.randomize_look()
        return st

    def set_layout(self, q=None, cubes=None, bins=None, tz=REAL_TZ, kinematic=True):
        """Place everything explicitly. q: 6 model joint angles (rad), cubes: {colour: (x, y, z, yaw)}, bins: {colour: (x, y)}; missing objects are parked out of view."""
        d = self.d; mujoco.mj_resetData(self.m, d); self._shift_table(tz)
        q = np.array([0, -.6, .5, 1.3, 0, .6]) if q is None else np.asarray(q, float)
        d.qpos[self.kin.q] = q; d.ctrl[self.act] = q; self.cmd, self.grip = q[:5].copy(), float(q[5])
        self.delay = getattr(self, "delay", 2); self.buf = [d.ctrl[self.act].copy()] * self.delay  # no stale commands in the latency queue
        for i, c in enumerate(S.COL):
            x, y, z, a = (cubes or {}).get(c, (5 + i, 5, 0, 0)); d.qpos[self.cq[i]:self.cq[i] + 7] = [x, y, z, np.cos(a / 2), 0, 0, np.sin(a / 2)]
            p = (bins or {}).get(c, (5 + i, 6)); d.mocap_pos[self.mb[i]] = [*p[:2], tz]
        mujoco.mj_forward(self.m, d); return self.state()

    # ---- cameras
    def set_camera(self, camera="standard", jitter=0.):
        """'standard', 'v3_<ep>' (calibrated), dict(R, t, f) as calib_cam returns, or dict(pos=, target=, hfov=)."""
        if isinstance(camera, str):
            e = {k: v for k, v in CAMS.get("episodes", {}).items()}; k = camera.split("_")[-1].lstrip("0") or "0"
            camera = e.get(k) or (e.get("22") if camera == "standard" else None) or dict(pos=[.44, -.38, .214], target=[.13, .09, -.0], hfov=65.4)
        if "R" not in camera:
            t = np.array(camera["pos"], float); camera = dict(R=look(t, np.array(camera.get("target", [.17, .03, .02]), float)), t=t, f=320 / np.tan(np.radians(camera.get("hfov", 65.4)) / 2))
        R, t = np.array(camera["R"]), np.array(camera["t"], float)
        if jitter: t = t + self.look_rng.normal(0, jitter, 3); R = R @ Rot.from_rotvec(self.look_rng.normal(0, jitter * 2, 3)).as_matrix()
        i = self.m.camera("front").id; self.m.cam_pos[i] = t; self.m.cam_quat[i] = np.roll(Rot.from_matrix(R).as_quat(), 1); self.m.cam_fovy[i] = np.degrees(2 * np.arctan(240 / camera["f"]))
        self.camera = dict(R=R, t=t, f=float(camera["f"])); return self.camera

    def cam_pose(self, cam="front"):
        """Current true pose of a camera: dict(R cam->base, t, f), MuJoCo axes. Use to_opencv() for localize.py."""
        mujoco.mj_forward(self.m, self.d); i = self.m.camera(cam).id
        return dict(R=self.d.cam_xmat[i].reshape(3, 3).copy(), t=self.d.cam_xpos[i].copy(), f=float(240 / np.tan(np.radians(self.m.cam_fovy[i]) / 2)))

    # ---- look
    def set_light(self, gain=1., cast=(1, 1, 1), pos=None, ambient=1.):
        """Scale / tint / move the key light on top of the preset; the room photo is scaled along with it."""
        m, (d0, p0, a0, r0) = self.m, self._l0; c = np.array(cast, float); m.light_diffuse[:] = d0 * gain * c; m.vis.headlight.ambient[:] = a0 * gain * ambient * c; self.glare_gain = gain * c
        off = np.zeros(3) if pos is None else np.array(pos, float) - p0[0]; m.light_pos[:] = p0 + off; v = np.array(LIGHTS.get(self.light, {}).get("target", [.2, 0, 0])) - m.light_pos; m.light_dir[:] = v / np.linalg.norm(v, axis=1, keepdims=True)
        m.light_cutoff[:] = np.clip(np.degrees(np.arctan2(.62, np.linalg.norm(v, axis=1))), 20, 75)
        for i in range(m.nmat):
            if m.mat(i).name.startswith("bg_"): m.mat_emission[i] = 1000 * float(gain); m.mat_rgba[i, :3] = .001 * c

    def randomize_look(self):
        r = self.look_rng; self.set_light(r.uniform(.55, 1.25), r.uniform(.85, 1.15, 3), self._l0[1][0] + r.normal(0, .25, 3) * [1, 1, .5] * min(1, np.linalg.norm(self._l0[1][0])), r.uniform(.7, 1.2)); self.set_camera("standard", jitter=.03)

    def _raw(self, cam, seg=False, depth=False):
        if (480, 640) not in self._ren: self._ren[480, 640] = mujoco.Renderer(self.m, 480, 640)
        r = self._ren[480, 640]; o = mujoco.MjvOption(); o.sitegroup[:] = 0; o.geomgroup[:] = 0; o.geomgroup[[0, 2]] = 1
        if seg: r.enable_segmentation_rendering()
        if depth: r.enable_depth_rendering()
        r.update_scene(self.d, cam, o); im = r.render().copy()
        if seg: r.disable_segmentation_rendering()
        if depth: r.disable_depth_rendering()
        return im

    def render(self, cam="front", post=True, shiny_=True):
        """-> uint8 RGB 640x480 from 'front' or 'wrist'. post adds the lens and sensor effects of the real camera; shiny_=False is faster but flat."""
        mujoco.mj_forward(self.m, self.d); im = (shiny.shade(shiny.buffers(self, cam)).clip(0, 1) * 255).astype(np.uint8) if shiny_ else self._raw(cam); im = self._glare(im, cam)
        return self._post(im, cam) if post else im

    def _glare(self, im, cam):
        """Mirror highlight of the key light on the bare table (the renderer's own highlight ignores where the camera is)."""
        L = LIGHTS.get(self.light, {}); k = L.get("glare", 60.) * dict(wood=1., floral=1., white=1., marble=.7, terrazzo=.5, green_mat=.25, lightwood=.4).get(self.surface, .1)
        g = self._raw(cam, seg=True)[..., 0]; nm = "top_wood" if self.surface in ("floral", "white") else "top_" + self.surface; on = g == self.m.geom(nm).id
        if k <= 0 or not on.any(): return im
        c = self.cam_pose(cam); h, w = im.shape[:2]; y, x = np.nonzero(on); d = np.stack([(x + .5 - w / 2) / c["f"], -(y + .5 - h / 2) / c["f"], -np.ones(len(x))], 1) @ c["R"].T
        p = c["t"] + d * ((self.tz - c["t"][2]) / d[:, 2])[:, None]; r = d / np.linalg.norm(d, axis=1, keepdims=True) * [1, 1, -1]; l = self.m.light_pos[0] - p; dist = np.linalg.norm(l, axis=1); cs = np.clip((r * l).sum(1) / dist, 0, 1)
        lob = np.exp(-(1 - cs) / L.get("glare_width", .035)) + .35 * np.exp(-(1 - cs) / (4 * L.get("glare_width", .035)))
        gray = cv2.GaussianBlur(im.mean(2).astype(np.float32), (0, 0), 3)[y, x]; ref = np.percentile(gray, 80); amb = float(np.mean(self.m.vis.headlight.ambient)); lit = amb + float(self.m.light_diffuse.sum(0).mean()) * max(l[:, 2].mean() / dist.mean(), .1)
        s0 = amb / lit; vis = np.clip((gray / max(ref, 1) - s0) / max(1 - s0, .05) * 1.3 - .1, 0, 1)  # no highlight inside a shadow
        out = im.astype(np.float32); out[y, x] += (k * lob * vis)[:, None] * self.glare_gain * L.get("glare_rgb", [1, .97, .92]); return out.clip(0, 255).astype(np.uint8)

    def _post(self, im, cam):
        L = LIGHTS.get(self.light, {}); r = self.post_rng; x = im.astype(np.float32); h, w = x.shape[:2]
        if cam == "wrist":  # cheap USB camera: auto-exposed, clipped highlights, vignette, chroma noise, soft
            k = float(np.clip(150 / (np.percentile(x.mean(2), 60) + 12), .8, 2.6)); x = cv2.GaussianBlur(x, (0, 0), 1.6) * k; b = cv2.GaussianBlur(np.maximum(x - 235, 0), (0, 0), 22); x = x * [1.02, 1., 1.03] + 1.2 * b
            yy, xx = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]; x *= (1 - .38 * np.clip((xx**2 + yy**2) / 2, 0, 1)**1.3)[..., None]; g = r.normal(0, 6, (h, w, 1)) + cv2.GaussianBlur(r.normal(0, 11, x.shape).astype(np.float32), (0, 0), .8); x += g * min(k, 2)
        else:
            if L.get("veil"):  # lens haze: the room photo already contains it, so add it to the rendered things only
                g = self._raw(cam, seg=True)[..., 0]; bg = [i for i in range(self.m.ngeom) if (self.m.geom(i).name or "").startswith("bg_")]; fg = (~np.isin(g, bg) & (g >= 0)).astype(np.float32)
                x = x + cv2.GaussianBlur(fg, (0, 0), 1)[..., None] * np.array(L["veil"]) * self.glare_gain * np.interp(np.arange(h), [200, 320], [1, .08])[:, None, None]
            x = cv2.GaussianBlur(x, (0, 0), .7) + r.normal(0, 1.6, x.shape)
        return x.clip(0, 255).astype(np.uint8)

    def masks(self, cam="front"):
        """Ground-truth visible masks: {'cube_red': HxW bool, ..., 'bin_red': ..., 'arm': ...}."""
        s = self._raw(cam, seg=True); m = self.m; g = np.where((s[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & (s[..., 0] >= 0), s[..., 0], -1); b = np.where(g >= 0, m.geom_bodyid[np.maximum(g, 0)], -1)
        out = {f"{k}_{c}": b == m.body(f"{k}_{c}").id for k in ("cube", "bin") for c in S.COL}; first = m.body("base").id; out["arm"] = np.isin(b, [i for i in range(m.nbody) if self._root(i) == first]); return out

    def _root(self, i):
        return int(self.m.body_rootid[i])


def make(sim_or_seed=0, surface="wood", light="day", camera="standard", randomize=False, tz=None):
    """New replica from a seed, or one that copies the state (joints, objects, table height) of an existing sim.Sim."""
    if not isinstance(sim_or_seed, S.Sim): return RealSim(int(sim_or_seed), surface, light, camera, randomize, tz)
    o = sim_or_seed; n = RealSim(0, surface, light, camera, half=o.half); st = o.state()
    n.set_layout(o.d.qpos[o.kin.q], {c: (*st["cubes"][i], st["cyaw"][i]) for i, c in enumerate(S.COL)}, dict(zip(S.COL, st["bins"])), o.tz); n.d.ctrl[n.act] = o.d.ctrl[o.act]
    n.d.qvel[n.kin.v] = o.d.qvel[o.kin.v]
    for a in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange"): getattr(n.m, a)[n.act] = getattr(o.m, a)[o.act]
    n.cmd, n.grip, n.delay, n.buf = o.cmd.copy(), o.grip, o.delay, [b.copy() for b in o.buf]; return n
