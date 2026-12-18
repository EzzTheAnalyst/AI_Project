"""Minimal reverse proxy standing in for nginx in the simulation.

Reads its upstream from router.json on every request, so switching blue/green is
just rewriting that file (the equivalent of `nginx -s reload`).
"""
import json
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CONF = Path(sys.argv[1])


class Proxy(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        upstream = json.loads(CONF.read_text())["upstream"]
        try:
            with urllib.request.urlopen(upstream + self.path, timeout=5) as r:
                code, headers, body = r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            code, headers, body = e.code, e.headers, e.read()
        self.send_response(code)
        for k in ("Content-Type", "X-Release", "X-Slot"):
            if headers.get(k):
                self.send_header(k, headers[k])
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("0.0.0.0", int(sys.argv[2])), Proxy).serve_forever()
