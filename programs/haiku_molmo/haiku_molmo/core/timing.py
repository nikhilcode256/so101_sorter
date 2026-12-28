"""Per-call wall-clock timing for the agent loop: where the time goes, per kind of call and per stage.

  with TIMING.span("molmo/point", n=3): ...      # any slow call
  TIMING.stage = "chunk 1, stage 2"               # label later spans with the stage they belong to
  TIMING.summary()                                # {"by_kind": {kind: count/total/mean/p50/p95/max}, "by_stage": ...}

Spans may nest (a close look contains Molmo and LLM calls); "by_kind" totals each kind on its own, so nested kinds
overlap in time. Generic: it knows nothing about the task.
"""
from __future__ import annotations

import contextlib
import functools
import json
import threading
import time
from collections import defaultdict

import numpy as np


class Timing:
    def __init__(self):
        self.rows = []
        self.stage = "setup"
        self.lock = threading.Lock()
        self.t0 = time.perf_counter()

    def reset(self):
        with self.lock:
            self.rows, self.stage, self.t0 = [], "setup", time.perf_counter()

    @contextlib.contextmanager
    def span(self, kind, **meta):
        t = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t
            with self.lock:
                self.rows.append(dict(kind=kind, start_s=round(t - self.t0, 3), wall_s=round(dt, 3),
                                      stage=self.stage, **meta))

    def add(self, kind, wall_s, **meta):
        with self.lock:
            self.rows.append(dict(kind=kind, start_s=round(time.perf_counter() - self.t0 - wall_s, 3),
                                  wall_s=round(wall_s, 3), stage=self.stage, **meta))

    @staticmethod
    def _stats(xs):
        a = np.asarray(xs, float)
        return dict(n=len(a), total_s=round(float(a.sum()), 1), mean_s=round(float(a.mean()), 2),
                    p50_s=round(float(np.percentile(a, 50)), 2), p95_s=round(float(np.percentile(a, 95)), 2),
                    max_s=round(float(a.max()), 2))

    def summary(self):
        with self.lock:
            rows = list(self.rows)
        by_kind, by_stage = defaultdict(list), defaultdict(lambda: defaultdict(float))
        for r in rows:
            by_kind[r["kind"]].append(r["wall_s"])
            by_stage[r["stage"]][r["kind"]] += r["wall_s"]
        return dict(wall_s=round(time.perf_counter() - self.t0, 1),
                    by_kind={k: self._stats(v) for k, v in sorted(by_kind.items(), key=lambda kv: -sum(kv[1]))},
                    by_stage={s: {k: round(v, 1) for k, v in sorted(d.items(), key=lambda kv: -kv[1])}
                              for s, d in by_stage.items()})

    def table(self):
        s = self.summary()
        lines = [f"{'kind':28s} {'n':>4s} {'total s':>8s} {'mean':>6s} {'p95':>6s} {'max':>6s}"]
        for k, v in s["by_kind"].items():
            lines.append(f"{k:28s} {v['n']:4d} {v['total_s']:8.1f} {v['mean_s']:6.2f} {v['p95_s']:6.2f} {v['max_s']:6.2f}")
        return "\n".join(lines)

    def dump(self, path):
        with self.lock:
            rows = list(self.rows)
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


TIMING = Timing()


def timed(kind):
    """Decorator: time every call of a method under `kind` (a string, or a function of self giving one)."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with TIMING.span(kind(args[0]) if callable(kind) else kind):
                return fn(*args, **kwargs)
        return wrapper
    return deco
