"""Web server for one release: the dashboard, a small JSON API and a health check."""
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def live_release(site):
    """The release a site folder points to, or None if nothing is live."""
    pointer = Path(site) / "current.txt"
    return Path(site) / "releases" / pointer.read_text().strip() if pointer.exists() else None


def verify(release):
    """Recompute every checksum in the manifest. Returns (manifest, damaged files)."""
    manifest = json.loads((release / "manifest.json").read_text())
    bad = [name for name, digest in manifest["files"].items()
           if not (release / name).is_file()
           or hashlib.sha256((release / name).read_bytes()).hexdigest() != digest]
    return manifest, bad


def make_handler(release):
    release = Path(release)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path == "/health":
                    manifest, bad = verify(release)
                    self.reply(503 if bad else 200, {"status": "damaged" if bad else "ok",
                                                     "version": manifest["version"], "damaged": bad})
                elif url.path in ("/", "/index.html"):
                    self.reply(200, (release / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/races":
                    races = json.loads((release / "predictions.json").read_text())["races"]
                    self.reply(200, [{"round": r["round"], "race": r["race"]} for r in races])
                elif url.path == "/api/predictions":
                    races = json.loads((release / "predictions.json").read_text())["races"]
                    wanted = parse_qs(url.query).get("round", [str(races[-1]["round"])])[0]
                    match = [r for r in races if str(r["round"]) == wanted]
                    self.reply(200, match[0]) if match else self.reply(404, {"error": "no such round"})
                else:
                    self.reply(404, {"error": "not found"})
            except Exception as error:     # a broken release must answer 500, not hang up
                self.reply(500, {"error": type(error).__name__})

        def log_message(self, *args):
            pass

    return Handler


def serve(path, port=8000, host="127.0.0.1"):
    """Serve a release folder, or the live release of a site folder."""
    release = live_release(path) or Path(path)
    if not (release / "manifest.json").exists():
        raise SystemExit("nothing deployed yet: run 'python -m f1pipeline deploy' first")
    server = ThreadingHTTPServer((host, port), make_handler(release))
    print(f"serving {release} on http://{host}:{server.server_port}", flush=True)
    server.serve_forever()
