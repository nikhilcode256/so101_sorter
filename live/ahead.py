"""The look ahead in compiled form (live/ahead.c): builds the library when needed, hands over the weights of hand and world model, and spreads the members over the processor's cores.

  python live/ahead.py HAND.pt MODEL.pt        compares it with the networks as they were trained, and measures the time"""
import ctypes as ct
import glob
import hashlib
import os
import platform
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
HERE = Path(__file__).resolve().parent
P = ct.POINTER(ct.c_float)


def library():
    """the compiled file, made afresh when the source is another one; None where there is no compiler"""
    src = HERE / "ahead.c"; f = HERE / "out" / f"ahead_{platform.system()}_{platform.machine()}_{hashlib.sha256(src.read_bytes()).hexdigest()[:12]}.so"
    if not f.exists():
        f.parent.mkdir(exist_ok=True); mac = platform.system() == "Darwin"; t = tempfile.mktemp(dir=f.parent)
        for cc in ("clang", "gcc", "cc"):
            try: subprocess.run([cc, "-O3", "-ffast-math", "-mcpu=native" if platform.machine() == "arm64" else "-march=native", "-shared", "-fPIC", "-o", t, str(src), *(["-framework", "Accelerate"] if mac else ["-lm"])], check=True, capture_output=True); os.replace(t, f); break
            except (OSError, subprocess.CalledProcessError): continue
        else: return None
    L = ct.CDLL(str(f))
    if platform.system() != "Darwin":                                        # numpy brings a fast matrix product along
        for g in glob.glob(str(Path(np.__file__).parent.parent / "numpy.libs" / "*openblas*")):
            b = ct.CDLL(g); n = next((n for n in ("scipy_cblas_sgemm64_", "cblas_sgemm64_", "scipy_cblas_sgemm", "cblas_sgemm") if hasattr(b, n)), None)
            if n: L.set_blas.argtypes = [ct.c_void_p, ct.c_int]; L.set_blas(ct.cast(getattr(b, n), ct.c_void_p), int(n.endswith("64_"))); break
    return L


class Net(ct.Structure): _fields_ = [("deep", ct.c_int), ("dim", ct.c_int * 6), ("w", P * 6), ("b", P * 6), ("g", P * 6), ("c", P * 6)]
class Geo(ct.Structure): _fields_ = [("n", ct.c_int), ("which", ct.c_int * 12), ("pos", ct.c_float * 36), ("rot", ct.c_float * 108), ("axis", ct.c_float * 36), ("at", ct.c_float * 36), ("pads", ct.c_int), ("moves", ct.c_int * 8), ("corners", ct.c_float * 192), ("extra", ct.c_float * 8), ("lo", ct.c_float), ("hi", ct.c_float), ("fix", ct.c_float * 3), ("pan", ct.c_float * 2), ("jlo", ct.c_float * 5), ("jhi", ct.c_float * 5), ("mid", ct.c_float * 5), ("vstep", ct.c_float), ("bound", ct.c_float), ("bonus", ct.c_float), ("cm", ct.c_float), ("gamma", ct.c_float)]


class Ahead:
    def __init__(self, net, model, H, threads=None):
        """net: the trained hand; model: the world model; H: motions played ahead"""
        from live.belief import FIX, HI, LO, MID, PAN
        from live.model import CM, GRIP_BONUS, VSTEP
        from live import GAMMA
        from live.train_hand import BOUND
        self.L = library(); self.H, self.k, self.keep = H, model.k, []
        if self.L is None: raise OSError("no C compiler: live/ahead.c could not be built")
        lin = [m for m in net.pi if isinstance(m, torch.nn.Linear)]; norm = [m for m in net.pi if isinstance(m, torch.nn.LayerNorm)]; self.hand = self.net([(m.weight.T, m.bias) for m in lin], norm); part = lambda seq, i: self.net([(m.w[i], m.b[i, 0]) for m in seq if hasattr(m, "w")], [m for m in seq if isinstance(m, torch.nn.LayerNorm)])  # noqa: E731
        self.model = [part(model.net, i) for i in range(self.k)]; self.value = [part(model.value, i) for i in range(self.k)]; self.scales = [self.a(v) for v in (net.om, net.os, model.m, model.s)]; self.vm, self.vs = float(model.vm), float(model.vs)
        A = model.arm; G = self.geo = Geo(); G.n, G.pads = len(A.body), len(A.moves); f = lambda name, v: getattr(G, name).__setitem__(slice(0, len(v)), [float(x) for x in v])  # noqa: E731
        G.which[:G.n] = A.which; G.moves[:G.pads] = [int(x) for x in A.moves]; [f(n, getattr(A, n).flatten().tolist()) for n in ("pos", "rot", "axis", "at", "corners", "extra", "fix")]; f("pan", PAN); f("jlo", LO); f("jhi", HI); f("mid", MID); G.lo, G.hi, G.vstep, G.bound, G.bonus, G.cm, G.gamma = A.lo, A.hi, VSTEP, BOUND, GRIP_BONUS, CM, GAMMA
        self.L.play.argtypes = [ct.POINTER(Geo), ct.POINTER(Net), P, P, ct.POINTER(Net), P, P, ct.POINTER(Net), ct.c_float, ct.c_float, P, ct.c_int, ct.c_int, ct.c_int, P, P, ct.POINTER(ct.c_int), P, P, P, P, P]; n = min(self.k, torch.get_num_threads()) if threads is None else threads; self.pool = ThreadPoolExecutor(n) if n > 1 else None

    def a(self, v): v = np.ascontiguousarray(torch.as_tensor(v).detach().cpu().float().numpy()); self.keep.append(v); return v.ctypes.data_as(P)

    def net(self, lin, norm):
        N = Net(); N.deep = len(lin); N.dim[0] = lin[0][0].shape[0]
        for i, (w, b) in enumerate(lin):
            N.dim[i + 1] = w.shape[1]; N.w[i], N.b[i] = self.a(w), self.a(b)
            if i < len(norm): N.g[i], N.c[i] = self.a(norm[i].weight), self.a(norm[i].bias)
        return N

    def play(self, S0, eps, own, T, z, u):
        n, H, k = eps.shape[1], self.H, self.k; luck = z.shape[1] // k; c = lambda v, t=np.float32: np.ascontiguousarray(np.asarray(v), t); p = lambda v: v.ctypes.data_as(P); S0, eps, own, T = c(S0[0]), c(eps), c(own[..., 0]), c(T, np.int32); z, u = c(z).reshape(H, k, luck, 24).swapaxes(0, 1).copy(), c(u).reshape(H, k, luck, 7).swapaxes(0, 1).copy()  # noqa: E731
        total, first, path = np.zeros((k, luck, n), np.float32), np.zeros((k, n, 6), np.float32), np.zeros((k, H, luck * n, 73), np.float32); om, os_, m, s = self.scales

        def one(i): return self.L.play(self.geo, self.hand, om, os_, self.model[i], m, s, self.value[i], self.vm, self.vs, p(S0), n, luck, H, p(eps), p(own), T.ctypes.data_as(ct.POINTER(ct.c_int)), p(z[i]), p(u[i]), p(total[i]), p(first[i]), p(path[i]))
        if any(self.pool.map(one, range(k)) if self.pool else map(one, range(k))): raise MemoryError
        t = torch.from_numpy; return t(total), t(first[0]), tuple(t(path[:, h, :, 12:30].reshape(k * luck * n, 18)) for h in (0, min(4, H - 1)))


def main():
    import time
    from live.plan import Planner, load
    from live.practice import Practice
    hand, model = sys.argv[1:3]; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4))); net, f = load(hand, model); pl = Planner(net, f); W = Practice(3); T, off = [], []; r = np.random.default_rng(0)
    for k in range(40):
        if k % 10 == 0: W.reset(("fresh", "near", "held", "odd")[k // 10])
        S0 = torch.as_tensor(W.state())[None]; eps, own, C = pl.tries(pl.n, pl.H, 3, k % 3); z, u = torch.randn(pl.H, 10, 24), torch.rand(pl.H, 10, 7)
        with torch.no_grad(): t0 = time.perf_counter(); a = pl.slow(S0, eps, own, C, z, u); t1 = time.perf_counter(); b = pl.fast.play(S0, eps, own, C, z, u); t2 = time.perf_counter()
        T.append((t1 - t0, t2 - t1)); off.append([float((a[0] - b[0]).abs().median()), float(((a[0] - b[0]).abs() > .05).float().mean()), float((a[1] - b[1]).abs().max()), float((a[2][0] - b[2][0]).abs().max()), float(((a[2][1] - b[2][1]).abs().amax(1) > 1e-4).float().mean())]); W.step(pl.choose(W.state(), [0, 1, 2])[0] + r.normal(0, .1, 6))
    off = np.array(off); T = 1e3 * np.median(T, 0); print(f"compiled against trained form, 40 moments of {pl.n * 10} futures: worth differs by {off[:, 0].max():.1e} (middle, worst moment), by more than .05 in {off[:, 1].mean():.4f} of the futures; first motions {off[:, 2].max():.1e}; places after one motion {off[:, 3].max():.1e} m, after five by more than .1 mm in {off[:, 4].mean():.4f}")
    L = [pl.choose(W.state(), [0, 1, 2])[1]["ms"] for _ in range(30)]; print(f"ms: trained form {T[0]:.1f}, compiled {T[1]:.1f}; one whole decision {np.median(L):.1f}, longest {max(L):.1f}")


if __name__ == "__main__": main()
