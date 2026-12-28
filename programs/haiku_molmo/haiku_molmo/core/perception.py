"""Keypoint grounding: words -> 3D points, from Molmo pointing in several RGB-D views.

For each keypoint and view Molmo is asked "Point to <description>."; the pixel is lifted with that view's depth
(median of a small window; pixels on the robot are discarded). Candidates from the views are fused: the largest group
that agrees within `agree_m` wins and its median is the keypoint; the spread and the views that disagreed are kept for
the verifier and Luna. Molmo is never asked for distances.
"""
from __future__ import annotations

import base64
import io
import json
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from .geom import View
from .timing import TIMING, timed


def png_b64(rgb):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class MolmoClient:
    def __init__(self, url="http://127.0.0.1:8775", timeout=600):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.log = []

    def _post(self, path, payload):
        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def alive(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=3) as r:
                return json.loads(r.read())
        except Exception:                          # noqa: BLE001
            return None

    @timed("molmo/point")

    def point(self, rgb, prompt):
        out = self._post("/point", {"image": png_b64(rgb), "prompt": prompt})
        TIMING.add("molmo/point (server)", out.get("latency_s") or 0.0)
        self.log.append(dict(kind="point", prompt=prompt, **{k: out.get(k) for k in ("points", "conf", "latency_s")}))
        return [tuple(p) for p in out.get("points") or []], out.get("conf")

    def how(self, rgb, question):
        """Molmo's steps for a handling question -> {"text", "marks"}; lift.py turns the marks into 3D"""
        out = self._post("/how", {"image": png_b64(rgb), "question": question})
        self.log.append(dict(kind="how", question=question, text=out.get("text"), latency_s=out.get("latency_s")))
        return out

    @timed("molmo/ask")

    def ask(self, rgb, question):
        out = self._post("/ask", {"image": png_b64(rgb), "question": question})
        TIMING.add("molmo/ask (server)", out.get("latency_s") or 0.0)
        self.log.append(dict(kind="ask", question=question, text=out.get("text"), latency_s=out.get("latency_s")))
        return out.get("text", "")


def yes_no(text):
    t = (text or "").strip().lower()
    if t.startswith("yes"):
        return "yes"
    if t.startswith("no"):
        return "no"
    return None


@dataclass
class Grounded:
    name: str
    xyz: np.ndarray | None
    ok: bool
    spread_m: float
    pixels: dict = field(default_factory=dict)      # view -> (u, v) Molmo gave
    candidates: dict = field(default_factory=dict)  # view -> xyz (or None)
    agreeing: list = field(default_factory=list)    # views in the winning group
    note: str = ""


def fuse(cands, agree_m=0.03):
    """Largest group of candidate points within agree_m of its median."""
    pts = {v: p for v, p in cands.items() if p is not None}
    if not pts:
        return None, [], np.inf
    names = list(pts)
    P = np.array([pts[n] for n in names])
    best = None
    for i in range(len(P)):
        grp = [j for j in range(len(P)) if np.linalg.norm(P[j] - P[i]) <= agree_m]
        c = np.median(P[grp], axis=0)
        grp = [j for j in range(len(P)) if np.linalg.norm(P[j] - c) <= agree_m]
        if best is None or len(grp) > len(best):
            best = grp
    c = np.median(P[best], axis=0)
    spread = float(max(np.linalg.norm(P[j] - c) for j in best))
    return c, [names[j] for j in best], spread


class Grounder:
    """Molmo-in-views keypoint grounding. The primary view is the one the planner saw (its descriptions may use that
    picture's left / right / top / bottom); other views only confirm or refine. `robot_mask(view)` drops pixels on
    the robot."""

    def __init__(self, molmo: MolmoClient, robot_mask=None, agree_m=0.03, template="Point to {d}.", primary="top_cam",
                 status=None):
        self.molmo, self.robot_mask, self.agree_m, self.template = molmo, robot_mask, agree_m, template
        self.primary, self.status = primary, status

    def lift(self, v: View, u, w):
        if self.robot_mask is not None:
            H, W = v.hw
            m = self.robot_mask(v)
            if m[int(np.clip(round(w), 0, H - 1)), int(np.clip(round(u), 0, W - 1))]:
                return None
        return v.backproject(u, w)

    def ground(self, keypoints: dict, views: dict):
        """keypoints: name -> {"description": ...}; views: name -> View. Returns name -> Grounded."""
        out = {}
        for name, k in keypoints.items():
            prompt = self.template.format(d=k["description"].rstrip("."))
            pix, cands = {}, {}
            for vn, v in views.items():
                if self.status is not None:
                    self.status.say(f"Molmo [{vn}]: {prompt}")
                try:
                    pts, _ = self.molmo.point(v.rgb, prompt)
                except Exception as e:             # noqa: BLE001
                    pts = []
                    pix[vn] = f"error: {e}"
                if pts:
                    pix[vn] = pts[0]
                    cands[vn] = self.lift(v, *pts[0])
                else:
                    cands[vn] = None
            P0 = cands.get(self.primary)
            if P0 is not None:
                grp = [vn for vn, P in cands.items() if P is not None and np.linalg.norm(P - P0) <= self.agree_m]
                c = np.median([cands[vn] for vn in grp], axis=0)
                spread = float(max(np.linalg.norm(cands[vn] - c) for vn in grp))
                others = [vn for vn in cands if vn != self.primary and cands[vn] is not None]
                note = "" if len(grp) > 1 or not others else f"other views pointed elsewhere ({', '.join(others)})"
                out[name] = Grounded(name, c, True, spread, pix, cands, grp, note)
            else:
                c, grp, spread = fuse({vn: P for vn, P in cands.items() if vn != self.primary}, self.agree_m)
                ok = c is not None and len(grp) >= 2
                note = (f"not found in {self.primary}; " +
                        ("two other views agree" if ok else "no two other views agree"))
                out[name] = Grounded(name, c if ok else None, ok, spread, pix, cands, grp, note)
        return out


class FixedGrounder:
    """Debug: keypoints given as 3D points (e.g. from a previous run's log)."""

    def __init__(self, points: dict):
        self.points = points

    def ground(self, keypoints, views):
        return {n: Grounded(n, np.asarray(self.points[n], float), True, 0.0) for n in keypoints if n in self.points}


def fused_cloud(views: dict, robot_mask=None, stride=2, zmin=0.0015, region=None):
    """World point cloud from several RGB-D views, robot pixels removed, table top (z < zmin) dropped.
    region: (centre, radius) keeps only points within radius of centre."""
    P = []
    for v in views.values():
        mask = None
        if robot_mask is not None:
            mask = ~robot_mask(v)
        c = v.cloud(mask, stride)
        P.append(c)
    P = np.vstack(P) if P else np.zeros((0, 3))
    P = P[P[:, 2] > zmin]
    if region is not None:
        c, r = region
        P = P[np.linalg.norm(P - np.asarray(c), axis=1) < r]
    return P
