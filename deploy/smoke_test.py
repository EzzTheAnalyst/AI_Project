"""Post-deploy smoke tests. Used by CI and by simulate_deploy.py.

  python deploy/smoke_test.py --url http://localhost:8080 [--expect-version v1...]
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def get(url: str):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers, r.read()


def run(base: str, expect_version: str | None = None) -> list[tuple[str, bool, str]]:
    results = []

    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append((name, ok, detail))

    def health():
        code, _, body = get(f"{base}/health")
        h = json.loads(body)
        ok = code == 200 and h["status"] == "ok" and (expect_version is None or h["version"] == expect_version)
        return ok, f"{code} version={h['version']} slot={h['slot']}"

    def dashboard():
        code, hdr, body = get(f"{base}/")
        html = body.decode()
        ok = code == 200 and "F1 2026" in html and "const D = {" in html and len(body) > 20_000
        return ok, f"{code} {len(body) / 1024:.0f} KB {hdr['Content-Type']}"

    def races():
        code, _, body = get(f"{base}/api/races")
        rs = json.loads(body)
        return code == 200 and len(rs) >= 15, f"{len(rs)} races"

    def predictions_sane():
        _, _, body = get(f"{base}/api/races")
        key = json.loads(body)[-1]["key"]
        _, _, body = get(f"{base}/api/races/{key}")
        r = json.loads(body)
        pos = [d["pred_pos"] for d in r["drivers"]]
        laps = [d["pred_lap"] for d in r["drivers"]]
        ok = (sorted(pos) == list(range(1, len(pos) + 1)) and len(pos) >= 18
              and all(60 < x < 200 for x in laps) and laps == sorted(laps)
              and all(r["quality_gates"]["hard"].values()))
        return ok, f"{key}: {len(pos)} drivers, P1 {r['drivers'][0]['driver']}, gates={'pass' if ok else 'FAIL'}"

    def not_found():
        try:
            get(f"{base}/nope")
            return False, "expected 404"
        except urllib.error.HTTPError as e:
            return e.code == 404, f"{e.code}"

    for name, fn in [("health", health), ("dashboard", dashboard), ("races api", races),
                     ("prediction sanity", predictions_sane), ("404 handling", not_found)]:
        check(name, fn)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--expect-version")
    a = ap.parse_args()
    res = run(a.url.rstrip("/"), a.expect_version)
    for name, ok, detail in res:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:18s} {detail}")
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)
