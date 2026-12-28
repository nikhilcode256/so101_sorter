"""Camera model, point clouds and SE(3) helpers. MuJoCo camera convention: x right, y up, looking along -z."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass
class View:
    """One RGB-D frame with intrinsics and the camera's world pose. `seg` (geom id per pixel, -1 background) is
    privileged sim information: only the oracle tracker and the robot self-filter may read it."""
    name: str
    rgb: np.ndarray
    depth: np.ndarray                 # metric z-depth along the optical axis
    fx: float
    fy: float
    pos: np.ndarray                   # camera origin, world
    R: np.ndarray                     # camera axes in world (columns: x right, y up, z back)
    seg: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def hw(self):
        return self.depth.shape

    def project(self, P):
        """World point(s) -> pixel (u, v) and depth z. Returns (uv[N,2], z[N])."""
        P = np.atleast_2d(P)
        pc = (P - self.pos) @ self.R
        z = -pc[:, 2]
        H, W = self.hw
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.c_[W / 2 + self.fx * pc[:, 0] / z, H / 2 - self.fy * pc[:, 1] / z]
        return uv, z

    def ray_point(self, u, v, z):
        H, W = self.hw
        pc = np.array([(u - W / 2) / self.fx * z, -(v - H / 2) / self.fy * z, -z])
        return self.pos + self.R @ pc

    def backproject(self, u, v, win=2):
        """Surface point under pixel (u, v): median depth of a (2 win + 1)^2 window (ignores holes)."""
        H, W = self.hw
        ui, vi = int(np.clip(round(u), 0, W - 1)), int(np.clip(round(v), 0, H - 1))
        patch = self.depth[max(0, vi - win):vi + win + 1, max(0, ui - win):ui + win + 1]
        patch = patch[(patch > 0.05) & (patch < 5.0)]
        if patch.size == 0:
            return None
        return self.ray_point(u, v, float(np.median(patch)))

    def cloud(self, mask=None, stride=2):
        """World points of the depth image (optionally only where mask is True), every `stride` pixels."""
        H, W = self.hw
        v, u = np.mgrid[0:H:stride, 0:W:stride]
        z = self.depth[::stride, ::stride]
        ok = (z > 0.05) & (z < 5.0)
        if mask is not None:
            ok &= mask[::stride, ::stride]
        u, v, z = u[ok], v[ok], z[ok]
        pc = np.c_[(u - W / 2) / self.fx * z, -(v - H / 2) / self.fy * z, -z]
        return self.pos + pc @ self.R.T

    def visible(self, P, tol=0.015):
        uv, z = self.project(P)
        uv, z = uv[0], z[0]
        H, W = self.hw
        if not (z > 0 and 0 <= uv[0] < W and 0 <= uv[1] < H):
            return False
        vi, ui = int(uv[1]), int(uv[0])
        win = self.depth[max(0, vi - 3):vi + 4, max(0, ui - 3):ui + 4]
        return bool(np.any(np.abs(win - z) < tol))


def pose(R=None, p=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def apply(T, P):
    P = np.asarray(P, float)
    return P @ T[:3, :3].T + T[:3, 3]


def interp_pose(T0, T1, s):
    """Pose at fraction s along the straight line / slerp from T0 to T1."""
    r = Slerp([0, 1], Rotation.from_matrix([T0[:3, :3], T1[:3, :3]]))
    return pose(r([s]).as_matrix()[0], (1 - s) * T0[:3, 3] + s * T1[:3, 3])


def rot_angle_deg(R1, R2):
    c = (np.trace(R1.T @ R2) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def fit_plane(P):
    """(centroid, unit normal, eigenvalues ascending) of a point set by PCA."""
    c = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - c).T))
    return c, V[:, 0], w


def min_jerk(s):
    s = np.clip(s, 0, 1)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
