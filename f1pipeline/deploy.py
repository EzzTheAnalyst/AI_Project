"""Stage 6 - deployment, simulated on this machine with real processes.

    package -> quality gate -> staging + smoke test -> promote -> production check
                                                                      | fails
                                                                      v
                                                                  roll back

Releases are immutable folders. "Production" is whichever release deploy/site/current.txt
names, so promoting or rolling back is one atomic file swap. (A plain file rather than a
symbolic link, because Windows needs extra rights to create links.)
"""
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone

from .serve import live_release, verify

FILES = ["dashboard.html", "predictions.json", "predictions.csv", "metrics.json", "model.pkl"]


class DeployError(RuntimeError):
    pass


def say(step, text):
    print(f"  {step:<11} {text}", flush=True)


def package(cfg, site):
    """Copy the build into a release folder named after a hash of its contents."""
    digests = {f: hashlib.sha256((cfg.build / f).read_bytes()).hexdigest() for f in FILES}
    version = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()[:12]
    release = site / "releases" / version
    if (release / "manifest.json").exists() and not verify(release)[1]:
        say("package", f"release {version} already exists, reusing it")
        return release
    shutil.rmtree(release, ignore_errors=True)
    release.mkdir(parents=True)
    for f in FILES:
        shutil.copy2(cfg.build / f, release / f)
    (release / "manifest.json").write_text(json.dumps(
        {"version": version, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "files": digests}, indent=2))
    say("package", f"release {version}, {len(FILES)} files")
    return release


def gate(release, cfg):
    """Refuse a model that misses the minimum or loses to simply copying the grid."""
    m = json.loads((release / "metrics.json").read_text())
    ours, grid = m[m["champion"]]["picks_per_race"], m["grid_order"]["picks_per_race"]
    if ours < cfg.min_picks_per_race or ours < grid:
        raise DeployError(f"quality gate: {ours} correct picks per race "
                          f"(minimum {cfg.min_picks_per_race}, grid order {grid})")
    say("gate", f"passed: {ours} correct picks per race against {grid} for grid order")


@contextmanager
def running(path, cfg):
    """Serve a folder from a separate process, always stopping it afterwards."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen([sys.executable, "-m", "f1pipeline", "serve", "--release", str(path),
                                "--port", str(port)], cwd=cfg.root, stdout=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                if process.poll() is not None:
                    raise DeployError("server exited on start")
                time.sleep(0.1)
        else:
            raise DeployError("server did not start within 10 s")
        yield f"http://127.0.0.1:{port}"
    finally:
        process.terminate()
        process.wait(timeout=10)


def fetch(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def smoke_test(base, version):
    """Check what a visitor would use. Returns the number of checks passed."""
    status, body = fetch(base + "/health")
    health = json.loads(body)
    if status != 200 or health["version"] != version:
        raise DeployError(f"health check answered {status}: {health}")
    status, page = fetch(base + "/")
    if status != 200 or b"<title>" not in page or b"__DATA__" in page:
        raise DeployError("dashboard did not render")
    status, body = fetch(base + "/api/races")
    races = json.loads(body)
    if status != 200 or not races:
        raise DeployError("race list is empty")
    status, body = fetch(f"{base}/api/predictions?round={races[-1]['round']}")
    race = json.loads(body)
    if status != 200 or len(race["model"]) != 3 or not all(0 <= d["prob"] <= 1 for d in race["grid"]):
        raise DeployError("latest prediction is malformed")
    if fetch(base + "/api/predictions?round=999")[0] != 404:
        raise DeployError("unknown round should answer 404")
    return 5


def point(site, release):
    """Atomically change which release is live."""
    temp = site / "current.tmp"
    temp.write_text(release.name)
    os.replace(temp, site / "current.txt")


def deploy(cfg, site=None, after_promote=None, before_staging=None):
    """Run a full deployment. The two hooks let the rehearsal inject faults."""
    site = site or cfg.root / "deploy" / "site"
    site.mkdir(parents=True, exist_ok=True)
    previous = live_release(site)
    release = package(cfg, site)
    gate(release, cfg)
    if before_staging:
        before_staging(release)
    with running(release, cfg) as base:
        say("staging", f"{smoke_test(base, release.name)} smoke checks passed on {base}")
    point(site, release)
    say("promote", f"current -> {release.name}")
    if after_promote:
        after_promote(release)
    try:
        with running(site, cfg) as base:
            say("production", f"{smoke_test(base, release.name)} smoke checks passed on {base}")
    except DeployError as error:
        if previous is None or previous == release:
            (site / "current.txt").unlink()
            raise DeployError(f"{error}; nothing to roll back to, site taken offline") from error
        point(site, previous)
        with running(site, cfg) as base:
            smoke_test(base, previous.name)
        say("rollback", f"current -> {previous.name}, healthy again")
        raise DeployError(f"{error}; rolled back to {previous.name}") from error
    return release


def rehearse(cfg):
    """Prove the safety net: one good release, then three that must not stay live."""
    from dataclasses import replace
    site = cfg.root / "deploy" / "rehearsal"
    shutil.rmtree(site, ignore_errors=True)
    results = []

    def attempt(title, expect_live, **kw):
        print(f"\n{title}")
        settings = kw.pop("settings", cfg)
        try:
            deploy(settings, site=site, **kw)
            outcome = "live"
        except DeployError as e:
            outcome = "stopped"
            say("stopped", str(e))
        live = live_release(site).name
        results.append((title, outcome == ("live" if expect_live else "stopped") and live == good))
        return live

    def damage(release):
        (release / "predictions.json").write_text("{}")

    def new_build():
        """A build with a different version hash, as a retrain would give."""
        path = cfg.build / "metrics.json"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        return lambda: path.write_bytes(original)

    print("\nRelease 1: healthy build")
    good = deploy(cfg, site=site).name
    results.append(("Release 1: healthy build", True))
    restore = new_build()
    try:
        attempt("Release 2: model below the quality bar", False, settings=replace(cfg, min_picks_per_race=2.9))
        attempt("Release 3: file damaged before staging", False, before_staging=damage)
        attempt("Release 4: file damaged after going live", False, after_promote=damage)
    finally:
        restore()
    print("\nRehearsal result")
    for title, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {title}")
    print(f"  live release: {live_release(site).name}")
    if not all(ok for _, ok in results):
        raise SystemExit(1)
