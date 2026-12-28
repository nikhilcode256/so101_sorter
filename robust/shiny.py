"""View-dependent shading for scene_real: glossy tape, semi-gloss print, reflective steel, dark crevices.

MuJoCo's own renderer has no reflections of the surroundings and no occlusion, so everything but the table looked flat. This works on
per-pixel buffers (unlit colour, direct light with shadows, depth, geom id): real normals and positions, one key light, and a simple
surrounding (room colour above, table colour below) that glossy things mirror.
"""
import cv2
import numpy as np

# per material: amb, dirct = scale of ambient / direct light; key, w = strength and width (1-cos) of the lamp highlight;
# env = mirror strength head-on, fres = extra at grazing angles, desat = how pale the base colour is
MAT = dict(  # fitted to the pixels of v3 episodes 0, 10, 19, 22 (black: highlight reduced by hand, its fit was polluted by cables)
    pla=dict(amb=.79, dirct=1.22, key=.69, w=.14, env=.03, fres=1.19, desat=0.),
    black=dict(amb=1.1, dirct=.75, key=.6, w=.06, env=.03, fres=.9, desat=0.),
    tape=dict(amb=.92, dirct=.67, key=.73, w=.019, env=.08, fres=.41, desat=.20),
    liner=dict(amb=.90, dirct=1.7, key=.97, w=.056, env=.02, fres=.50, desat=.04),
    steel=dict(amb=.53, dirct=.13, key=.66, w=.022, env=.47, fres=1.2, desat=.07))
KINDS = tuple(MAT)
GAIN = {('tape', 'red'): (0.99, 0.57, 0.63), ('tape', 'green'): (1.03, 1.07, 0.78), ('tape', 'blue'): (1.25, 1.04, 0.91), ('liner', 'red'): (1.05, 0.84, 0.89), ('liner', 'green'): (1.34, 1.31, 1.13), ('liner', 'blue'): (0.89, 0.82, 0.73)}  # (kind, colour) -> RGB correction of the base colour, measured against the same episodes


def kinds(m):
    """geom id -> index into KINDS, or -1 for table, room and floor."""
    out = np.full(m.ngeom, -1); arm = m.body("base").id
    for g in range(m.ngeom):
        n = m.mat(m.geom_matid[g]).name if m.geom_matid[g] >= 0 else ""
        k = "tape" if n.startswith("tape_") else "liner" if n.startswith("liner_") else "steel" if n in ("steel", "lip") else \
            ("pla" if n.endswith("_pla") else "black") if m.body_rootid[m.geom_bodyid[g]] == arm else None
        if k: out[g] = KINDS.index(k)
    return out


def _normals(P, ok):
    """World normals from positions: on each axis the neighbour with the smaller depth jump is used, so edges stay sharp."""
    def d(ax):
        f = np.zeros_like(P); b = np.zeros_like(P); s = [slice(None)] * 2; q = [slice(None)] * 2; s[ax] = slice(0, -1); q[ax] = slice(1, None); s, q = tuple(s), tuple(q)
        f[s] = P[q] - P[s]; b[q] = f[s]; a, c = (f**2).sum(-1), (b**2).sum(-1); a[a == 0] = 9; c[c == 0] = 9; return np.where((a < c)[..., None], f, b)
    n = np.cross(d(0), d(1)); return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12) * ok[..., None]


def _noise(seed, s, n=256):
    r = np.random.default_rng(seed); a = cv2.GaussianBlur(np.tile(r.normal(0, 1, (n, n, 2)).astype(np.float32), (3, 3, 1)), (0, 0), s)[n:2 * n, n:2 * n]; return a / a.std()


WR, WR2 = _noise(1, 14) , _noise(2, 4)


def _slope():
    """height -> dr/dz of the bowl wall."""
    from .scene_real import bowl_profile
    q = bowl_profile(40)[2:]; z = q[:, 1]; return z, np.clip(np.gradient(q[:, 0], z), 0, 6)


def buffers(sim, cam):
    """Everything the shading needs; independent of MAT, so it can be reused while fitting."""
    m = sim.m; am, dif, sp = m.vis.headlight.ambient.copy(), m.light_diffuse.copy(), m.light_specular.copy()
    m.light_specular[:] = 0; lit = sim._raw(cam).astype(np.float32) / 255
    m.light_diffuse[:] = 0; m.vis.headlight.ambient[:] = .9; alb = sim._raw(cam).astype(np.float32) / 255 / .9
    m.vis.headlight.ambient[:] = am; m.light_diffuse[:] = dif; m.light_specular[:] = sp
    seg = sim._raw(cam, seg=True)[..., 0]; z = sim._raw(cam, depth=True); c = sim.cam_pose(cam); h, w = z.shape; y, x = np.mgrid[:h, :w]
    d = np.stack([(x + .5 - w / 2) / c["f"], -(y + .5 - h / 2) / c["f"], -np.ones((h, w))], -1); P = c["t"] + (d * z[..., None]) @ c["R"].T
    K = np.where(seg >= 0, kinds(m)[np.maximum(seg, 0)], -1); N = _normals(P, seg >= 0); V = c["t"] - P; V /= np.linalg.norm(V, axis=-1, keepdims=True)
    N = np.where(((N * V).sum(-1) < 0)[..., None], -N, N)
    # occlusion: how far a pixel lies behind its surroundings, at two scales
    ao = np.ones((h, w), np.float32); zf = np.minimum(z, 1.5).astype(np.float32)
    for s in (5, 14): ao *= 1 - .75 * np.clip((zf - cv2.GaussianBlur(zf, (0, 0), s)) / (.0022 * s), 0, 1)
    ao = cv2.GaussianBlur(ao, (0, 0), 1.2)
    crease = np.zeros((h, w), np.float32); az = np.zeros((h, w, 2), np.float32); gain = np.ones((h, w, 3), np.float32); col_ = np.full((h, w), -1)
    # surface detail in object coordinates, so it moves with the object
    for i, col in enumerate(("red", "green", "blue")):
        for kind, body in (("tape", f"cube_{col}"), ("liner", f"bin_{col}"), ("steel", f"bin_{col}")):
            b = m.body(body).id; o = (K == KINDS.index(kind)) & (m.geom_bodyid[np.maximum(seg, 0)] == b)
            if not o.any(): continue
            R = sim.d.xmat[b].reshape(3, 3); L, n = (P[o] - sim.d.xpos[b]) @ R, N[o] @ R
            gain[o] = GAIN.get((kind, col), 1.); col_[o] = i; az[o] = (L[:, :2] / (np.linalg.norm(L[:, :2], axis=1, keepdims=True) + 1e-9)) @ R[:2, :2].T
            if kind != "tape":  # exact normal of the bowl wall: the mesh facets would show up as a grid in the highlights
                rr = np.hypot(L[:, 0], L[:, 1]) + 1e-9; er = np.c_[L[:, :2] / rr[:, None], 0 * rr]; sl = np.interp(L[:, 2], *_slope()); f = np.stack([er[:, 0], er[:, 1], -sl], 1); f /= np.linalg.norm(f, axis=1, keepdims=True)
                floor = (rr < .034) & (np.abs(n[:, 2]) > .8); f[floor] = [0, 0, -1]; f = -f if kind == "liner" else f; lip = m.geom_matid[seg[o]] == m.mat("lip").id; f[lip] = (er[lip] * .45 + [0, 0, .89]); n = f
            if kind == "tape":  # wrinkled film stretched over flat faces
                a = np.abs(n).argmax(1); f = np.eye(3)[a] * np.sign(n); uv = np.stack([L[np.arange(len(L)), (a + 1) % 3], L[np.arange(len(L)), (a + 2) % 3]], 1)
                j = ((uv / .04 + .5) * 150 + 37 * a[:, None] + 71 * i).astype(int) % 256; w_ = .10 * WR[j[:, 0], j[:, 1]] + .05 * WR2[j[:, 0], j[:, 1]]; n = f.astype(float); n[np.arange(len(n)), (a + 1) % 3] += w_[:, 0]; n[np.arange(len(n)), (a + 2) % 3] += w_[:, 1]
                lin = WR[(j[:, 0] * 2 + 91) % 256, (j[:, 1] // 2 + 17) % 256, 0]; crease[o] = np.exp(-(lin / .10)**2) * np.clip(WR[j[:, 1], j[:, 0], 1] + .2, 0, 1.2)
                hf = sim.half[i]; e = np.sort(np.abs(L), 1)[:, 1] / hf; crease[o] = np.maximum(crease[o], .75 * np.clip((e - .94) / .05, 0, 1) * np.clip(.35 + .6 * WR[j[:, 0], j[:, 1], 1], 0, 1)); n += (np.clip((e - .9) / .1, 0, 1)**2)[:, None] * .5 * np.where(np.abs(L) > .85 * hf, np.sign(L), 0)
            elif kind == "liner":  # overlapping strips of tape: flat facets around the bowl
                t = np.arctan2(L[:, 1], L[:, 0]); q = 2 * np.pi / 9; f = (np.floor(t / q + .3 * i) + .5 - .3 * i) * q; rot = .75 * (f - t); n = np.c_[n[:, 0] * np.cos(rot) - n[:, 1] * np.sin(rot), n[:, 0] * np.sin(rot) + n[:, 1] * np.cos(rot), n[:, 2]]
                j = ((L[:, :2] / .11 + .5) * 200 + 53 * i).astype(int) % 256; n[:, :2] += .06 * WR[j[:, 0], j[:, 1]]
            else: j = (np.arctan2(L[:, 1], L[:, 0]) / np.pi * 128).astype(int) % 256; j2 = (L[:, 2] / .04 * 200).astype(int) % 256; n[:, 2] += .05 * WR2[j2, j // 8, 0]
            N[o] = (n / np.linalg.norm(n, axis=1, keepdims=True)) @ R.T
    on = K >= 0; name = np.array([(m.geom(i).name or "") for i in range(m.ngeom)]); bg = np.isin(seg, [i for i, n in enumerate(name) if n.startswith("bg_")]); tb = np.isin(seg, [i for i, n in enumerate(name) if n.startswith("top_")])
    LK = getattr(sim, "_room", None)
    if bg.sum() > 2000: LK = np.median(lit[bg], 0)
    if LK is None: LK = np.array([.45, .45, .47])
    sim._room = LK; tab = np.median(lit[tb], 0) if tb.sum() > 500 else np.array([.2, .18, .17])
    return dict(lit=lit, on=on, K=K[on], alb=alb[on], gain=gain[on], col=col_[on], crease=crease[on], az=az[on], shine=getattr(sim, "shine", 1.), drc=np.clip(lit[on] - alb[on] * am, 0, None), amb=am, dif=dif.sum(0), P=P[on], N=N[on], V=V[on], ao=ao[on], room=LK, tab=tab, lp=m.light_pos[0].copy(), tz=sim.tz)


def shade(b, mat=None):
    """-> float RGB 0..1 image with everything but table and room re-shaded."""
    mat = mat or MAT; G = {k: np.array([mat[q][k] for q in KINDS])[b["K"]][:, None] for k in MAT["pla"]}
    N, V, a = b["N"], b["V"], b["alb"] * b["gain"]; a = a + G["desat"] * (.9 * a.max(1, keepdims=True) - a).clip(0)
    L = b["lp"] - b["P"]; L = L / np.linalg.norm(L, axis=1, keepdims=True); ndl = np.clip((N * L).sum(1, keepdims=True), 0, 1); ndv = np.clip((N * V).sum(1, keepdims=True), 0, 1)
    ref = b["alb"].max(1, keepdims=True) * b["dif"].mean(); vis = np.clip(b["drc"].max(1, keepdims=True) / (ref * np.maximum(ndl, .15) + 1e-3), 0, 1)  # 0 in shadow
    up = .5 + .5 * N[:, 2:]; occ = b["ao"][:, None]; low = np.clip((b["P"][:, 2:] - b["tz"]) / .03, .15, 1)
    sky = b["room"].mean() * 1.15; env0 = (.35 + .9 * up) * (.25 + .75 * occ); out = a * b["amb"] * env0 * G["amb"] + b["drc"] / np.maximum(b["alb"], 1e-3) * a * G["dirct"] * (.5 + .5 * occ)
    R = 2 * (N * V).sum(1, keepdims=True) * N - V; t = 1 / (1 + np.exp(-(R[:, 2:] + .02) / .09)); E = t * (.6 * b["room"] + .4 * sky) * (1 + .5 * np.clip(R[:, 2:], 0, 1)) + (1 - t) * b["tab"] * low * .8
    F = G["env"] + G["fres"] * (1 - ndv)**5; tint = np.where((b["K"] == KINDS.index("steel"))[:, None], [1.0, .97, .91], 1.)
    c = (R * L).sum(1, keepdims=True); spec = b["shine"] * G["key"] * (np.exp(-(1 - c) / G["w"]) + .25 * np.exp(-(1 - c) / (5 * G["w"]))) * vis
    st = b["K"] == KINDS.index("steel"); H = (L + V)[:, :2]; H = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-9); c2 = (H * b["az"]).sum(1, keepdims=True)  # brushed steel: tall streaks
    c3 = b["az"][:, :1] * np.cos(2.4) + b["az"][:, 1:] * np.sin(2.4); streak = .75 + .75 * np.exp(-(1 - c2) / .05) + .3 * np.exp(-(1 - np.abs(c3)) / .02); E = np.where(st[:, None], E * streak * (.45 + .75 * low), E); F = np.where(st[:, None], np.minimum(F, .95), F)
    out = out + F * E * tint * (.3 + .7 * occ) + spec * b["dif"] / max(b["dif"].max(), 1e-3) * min(1.3, .35 + b["dif"].mean())
    out = out + .30 * b["crease"][:, None] * (b["room"].mean() * (.4 + .6 * up) + .35 * b["dif"].mean() * vis * ndl)
    im = b["lit"].copy(); im[b["on"]] = out; return im
