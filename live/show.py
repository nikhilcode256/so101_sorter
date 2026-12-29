"""The page: what the quick eye and SAM see, where every cube and bowl is, what the arm does now and next. Only on this computer (127.0.0.1); it reads what a run writes down (live/notes.py) and never touches the arm,
with one exception: SPACE on the page stops it.
With --desk (bash ui.sh) the page has buttons to start, stop and restart everything (live/desk.py).

  show.py [--port 8740] [--open]          bash show.sh starts it"""
import argparse
import json
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUN = re.compile(r"(arms/[A-Za-z0-9_-]+/runs|simulated/[A-Za-z0-9_-]+)/[0-9]{4}_[0-9]{6}")
PIC = re.compile(r"[0-9]+\.[0-9]{3}_(phone|wrist)\.jpg")
FRESH = 6.          # s without a new note after which a run no longer counts as going on
maps = {}
desk = None


def runs(most=40):
    L = [p for g in ("arms/*/runs/*/show.jsonl", "simulated/*/*/show.jsonl") for p in ROOT.glob(g) if RUN.fullmatch(str(p.parent.relative_to(ROOT)))]; out = []
    for p in sorted(L, key=lambda p: p.parent.name, reverse=True)[:most]:
        with open(p, "rb") as f: f.seek(max(0, p.stat().st_size - 600)); tail = f.read().decode(errors="ignore")
        over = '"what": "over"' in tail; r = str(p.parent.relative_to(ROOT)); m = p.parent.name; out.append(dict(run=r, arm=r.split("/")[1] if r.startswith("arms") else "simulated", at=f"{m[2:4]}.{m[:2]}. {m[5:7]}:{m[7:9]}", live=not over and time.time() - p.stat().st_mtime < FRESH))
    return out


def straight(run, im):
    """the picture of the hand's camera without the bending of its lens, as the eye gets it"""
    a = run.split("/")[1]
    if a not in maps:
        c = json.loads((ROOT / "arms" / a / "hand_camera.json").read_text()); sys.path.insert(0, str(ROOT))
        from robust.wrist_cam import to_px
        v, u = np.mgrid[0:480, 0:640]; f = c["view"]["f"] if "view" in c else c["f"]; ray = np.c_[(u.ravel() + .5 - 320) / f, (v.ravel() + .5 - 240) / f, np.ones(640 * 480)]; m = (to_px(ray, np.array(c["lens"], float)) - .5).astype(np.float32).reshape(480, 640, 2); maps[a] = m[..., 0], m[..., 1]
    return cv2.remap(im, *maps[a], cv2.INTER_LINEAR)


class Page(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_): pass

    def give(self, body, kind="application/json", code=200, keep="no-store"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode(); self.send_response(code)
        for k, v in (("Content-Type", kind), ("Content-Length", len(body)), ("Cache-Control", keep), ("X-Content-Type-Options", "nosniff")): self.send_header(k, str(v))
        self.end_headers(); self.wfile.write(body)

    def mine(self):
        """only pages of this computer: the pictures show people and rooms"""
        p = self.server.server_port; o = self.headers.get("Origin"); return self.headers.get("Host") in (f"127.0.0.1:{p}", f"localhost:{p}") and o in (None, f"http://127.0.0.1:{p}", f"http://localhost:{p}")

    def run_of(self, q):
        r = q.get("run", [""])[0]; return r if RUN.fullmatch(r) and (ROOT / r).is_dir() else None

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        try:
            if not self.mine(): return self.give(dict(why="only from this computer"), code=403)
            if u.path in ("/", "/world"): return self.give((Path(__file__).parent / "page.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/runs": return self.give(runs())
            if u.path == "/api/desk": return self.give(desk.now() if desk else {})
            r = self.run_of(q)
            if r is None: return self.give(dict(why="no such run"), code=404)
            if u.path == "/api/notes":
                f = ROOT / r / "show.jsonl"; a = max(int(q.get("from", ["0"])[0]), 0)
                with open(f, "rb") as h: h.seek(a); b = h.read(4_000_000)
                b = b[:b.rfind(b"\n") + 1]; self.send_response(200); [self.send_header(k, str(v)) for k, v in (("Content-Type", "application/x-ndjson"), ("Content-Length", len(b)), ("Cache-Control", "no-store"), ("X-Next", a + len(b)))]; self.end_headers(); self.wfile.write(b); return None
            if u.path == "/api/moment":          # questions to the world model, answered here and not in the program that moves the arm
                sys.path.insert(0, str(ROOT))
                from live import foresee
                return self.give(foresee.moment(r, int(q.get("n", ["-1"])[0]), int(q.get("since", ["0"])[0])))
            if u.path == "/api/pic" and PIC.fullmatch(n := q.get("n", [""])[0]):
                f = ROOT / r / "pictures" / n
                if not f.exists(): return self.give(dict(why="not there yet"), code=404)
                b = f.read_bytes()
                if n.endswith("_wrist.jpg") and r.startswith("arms/"):
                    im = cv2.imdecode(np.frombuffer(b, np.uint8), 1)
                    if im is None: return self.give(dict(why="not there yet"), code=404)
                    b = cv2.imencode(".jpg", straight(r, im), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
                return self.give(b, "image/jpeg", keep="max-age=3600")
            return self.give(dict(why="nothing here"), code=404)
        except (BrokenPipeError, ConnectionResetError): return None
        except Exception as e: return self.give(dict(why=repr(e)), code=500)  # noqa: BLE001

    def do_POST(self):
        u = urlparse(self.path); q = parse_qs(u.query); r = self.run_of(q)
        if desk is not None and u.path == "/api/desk" and self.mine() and self.headers.get("Origin") is not None:
            w = q.get("do", [""])[0]
            if w in ("start", "restart"): return self.give(dict(ok=desk.do(w)))
            if w in ("stop", "here"): getattr(desk, w)(); return self.give(dict(ok=True))
            if w in ("yes", "no"): desk.really(w == "yes"); return self.give(dict(ok=True))
        if not self.mine() or self.headers.get("Origin") is None or u.path != "/api/stop" or r is None: return self.give(dict(why="no"), code=403)
        (ROOT / r / "stop").touch(); return self.give(dict(ok=True))


def ready():
    """load the world model now, so that its first answer in a run is quick"""
    sys.path.insert(0, str(ROOT))
    from live import foresee
    with foresee.lock: foresee.model()


def with_desk(a):
    """the page with its buttons. It belongs to a Terminal: only there the Mac allows the camera, and SPACE there stops the arm too"""
    global desk
    if not sys.stdin.isatty(): sys.exit("Start this in the Mac's own Terminal:  bash ui.sh")
    for port in range(a.port, a.port + 10):          # a page that only shows may be open already
        url = f"http://127.0.0.1:{port}/"
        try: s = ThreadingHTTPServer(("127.0.0.1", port), Page); break
        except OSError:
            try: there = "busy" in json.loads(urlopen(url + "api/desk", timeout=2).read())
            except (OSError, ValueError): there = False
            if there: print(f"The page is already there: {url}"); webbrowser.open(url); return
    else: sys.exit("No free port for the page")
    sys.path.insert(0, str(ROOT))
    from live.desk import Desk
    desk = Desk(); desk.do("open"); threading.Thread(target=ready, daemon=True).start(); s.daemon_threads = True; print(f"The page: {url}\nStart and Stop are there. SPACE in this window stops the arm too. Ctrl-C ends the page.", flush=True)
    if a.open: threading.Timer(.4, webbrowser.open, (url,)).start()
    try: s.serve_forever()
    except KeyboardInterrupt: pass
    finally: desk.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8740); ap.add_argument("--open", action="store_true"); ap.add_argument("--desk", action="store_true"); a = ap.parse_args()
    if a.desk: return with_desk(a)
    url = f"http://127.0.0.1:{a.port}/"
    try: s = ThreadingHTTPServer(("127.0.0.1", a.port), Page)
    except OSError:
        try: ours = b"ForeSort" in urlopen(url, timeout=2).read(4000)
        except OSError: ours = False
        if not ours: sys.exit(f"Port {a.port} is used by another program.  bash show.sh --port 8741")
        print(f"The page is already there: {url}"); a.open and webbrowser.open(url); return
    threading.Thread(target=ready, daemon=True).start(); s.daemon_threads = True; print(f"The page: {url}     Ctrl-C ends it", flush=True)
    if a.open: threading.Timer(.4, webbrowser.open, (url,)).start()
    try: s.serve_forever()
    except KeyboardInterrupt: pass


if __name__ == "__main__": main()
