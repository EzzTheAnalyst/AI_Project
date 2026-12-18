"""Tiny prediction service: serves one immutable release folder.

  GET /                      the dashboard
  GET /health                liveness + release version
  GET /api/races             list of races in the release
  GET /api/races/<key>       full report for one race (predictions, metrics, gates)
  GET /api/manifest          the pipeline run manifest (lineage)

Standard library only, so the container image stays small.
Env: RELEASE_DIR (default ./release), PORT (default 8080), SLOT (blue/green label).
"""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RELEASE = Path(os.environ.get("RELEASE_DIR", "release")).resolve()
SLOT = os.environ.get("SLOT", "default")


def _load():
    meta = json.loads((RELEASE / "release.json").read_text())
    reports = {}
    for p in sorted((RELEASE / "reports").glob("*.json")):
        reports[p.stem] = json.loads(p.read_text())
    return meta, reports


META, REPORTS = _load()


class Handler(BaseHTTPRequestHandler):
    server_version = "f1-predictions"

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Release", META["version"])
        self.send_header("X-Slot", SLOT)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, indent=2).encode(), "application/json")

    def do_GET(self):  # noqa: N802
        path = self.path.split("?")[0].rstrip("/") or "/"
        if path == "/":
            self._send(200, (RELEASE / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/health":
            self._json({"status": "ok", "version": META["version"], "slot": SLOT, "races": len(REPORTS)})
        elif path == "/api/races":
            self._json([{"key": k, "event": r["event"], "round": r["round"],
                         "podium": [d["driver"] for d in r["drivers"][:3]]} for k, r in REPORTS.items()])
        elif path.startswith("/api/races/") and path.split("/")[-1] in REPORTS:
            self._json(REPORTS[path.split("/")[-1]])
        elif path == "/api/manifest":
            self._send(200, (RELEASE / "manifest.json").read_bytes(), "application/json")
        else:
            self._json({"error": "not found"}, 404)

    def log_message(self, fmt, *args):  # quieter access log
        if os.environ.get("ACCESS_LOG"):
            super().log_message(fmt, *args)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    print(f"serving release {META['version']} (slot={SLOT}) on :{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
