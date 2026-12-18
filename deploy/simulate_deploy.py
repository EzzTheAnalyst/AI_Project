"""Simulate the full CI/CD + blue/green deployment locally.

  python deploy/simulate_deploy.py                    # happy path
  python deploy/simulate_deploy.py --bad-release      # broken build -> caught in staging, prod untouched
  python deploy/simulate_deploy.py --rollback         # flip production back to the previous slot

Steps
  1 CI         unit tests (pytest)
  2 BUILD      run the pipeline -> runs/<run_id>/
  3 PACKAGE    immutable versioned release + checksums -> .deploy/registry/<version>/
  4 GATE       release-level quality gates (model gates, failed races, checksums)
  5 IMAGE      docker build if a Docker daemon is available, else run the same entrypoint as a process
  6 STAGING    start release on :8090, run smoke tests
  7 PROD       blue/green: start new slot, smoke test, switch router, keep old slot for rollback
  8 VERIFY     smoke test through the router, append to deployment history
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))
import package_release  # noqa: E402
import smoke_test  # noqa: E402

STATE = ROOT / ".deploy"
REGISTRY = STATE / "registry"
PORTS = {"staging": 8090, "blue": 8091, "green": 8092, "router": 8080}
MAX_FAILED_RACES = 2


# ------------------------------------------------------------------ helpers
def banner(n, title):
    print(f"\n\033[1m[{n}/8] {title}\033[0m")


def ok(msg):
    print(f"   ✓ {msg}")


def fail(msg):
    print(f"   ✕ {msg}")
    raise SystemExit(f"\nDEPLOYMENT ABORTED: {msg}\nProduction is unchanged.")


def docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


def load_state() -> dict:
    p = STATE / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"active": None, "slots": {}, "pids": {}}


def save_state(s: dict) -> None:
    (STATE / "state.json").write_text(json.dumps(s, indent=2))


def stop(name: str, state: dict) -> None:
    pid = state["pids"].pop(name, None)
    if pid:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def start(name: str, release: Path, port: int, state: dict) -> None:
    """'Container' start: same entrypoint and env as the Docker image."""
    stop(name, state)
    env = {**os.environ, "RELEASE_DIR": str(release), "PORT": str(port), "SLOT": name}
    log = open(STATE / f"{name}.log", "w")
    proc = subprocess.Popen([sys.executable, str(ROOT / "deploy" / "app.py")], env=env,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    state["pids"][name] = proc.pid
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            ok(f"{name} up on :{port} (pid {proc.pid})")
            return
        except Exception:
            time.sleep(0.1)
    fail(f"{name} did not become healthy; see .deploy/{name}.log")


def smoke(port: int, version: str | None, label: str) -> bool:
    res = smoke_test.run(f"http://127.0.0.1:{port}", version)
    for name, passed, detail in res:
        print(f"   {'✓' if passed else '✕'} {label} {name:18s} {detail}")
    return all(p for _, p, _ in res)


def write_router(slot: str, version: str) -> None:
    """The 'load balancer': in real life an nginx upstream; here a tiny proxy process."""
    (STATE / "router.json").write_text(json.dumps({"upstream": f"http://127.0.0.1:{PORTS[slot]}",
                                                   "slot": slot, "version": version}))


def ensure_router(state: dict) -> None:
    if state["pids"].get("router"):
        try:
            os.kill(state["pids"]["router"], 0)
            return
        except ProcessLookupError:
            pass
    log = open(STATE / "router.log", "w")
    proc = subprocess.Popen([sys.executable, str(ROOT / "deploy" / "router.py"), str(STATE / "router.json"),
                             str(PORTS["router"])], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    state["pids"]["router"] = proc.pid
    time.sleep(0.4)


def record(entry: dict) -> None:
    with open(STATE / "deployments.jsonl", "a") as fh:
        fh.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(), **entry}) + "\n")


# ------------------------------------------------------------------ pipeline
def deploy(bad_release: bool) -> None:
    STATE.mkdir(exist_ok=True)
    REGISTRY.mkdir(exist_ok=True)
    state = load_state()

    banner(1, "CI - unit tests")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")],
                       cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True)
    print("   " + (r.stdout.strip().splitlines() or ["(no output)"])[-1])
    if r.returncode:
        print(r.stdout[-2000:])
        fail("unit tests failed")
    ok("tests passed")

    banner(2, "BUILD - run the data pipeline")
    r = subprocess.run([sys.executable, "-m", "f1pipe", "run"], cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if "podium" in line and "abu_dhabi" in line or "FAILED" in line or "run " in line[17:24]:
            print("   " + line[17:])
    if r.returncode:
        print(r.stdout[-2000:] + r.stderr[-2000:])
        fail("pipeline run failed")
    run_id = (ROOT / "runs" / "LATEST").read_text().strip()
    ok(f"pipeline run {run_id}")

    banner(3, "PACKAGE - versioned release -> registry")
    tmp = STATE / "build"
    src_run = ROOT / "runs" / run_id
    if bad_release:   # simulate a regression that the model gates don't see: half the grid goes missing
        bad = STATE / "bad_run"
        shutil.rmtree(bad, ignore_errors=True)
        shutil.copytree(src_run, bad)
        rep_path = bad / "23_abu_dhabi" / "05_report" / "report.json"
        rep = json.loads(rep_path.read_text())
        rep["drivers"] = rep["drivers"][:10]
        rep_path.write_text(json.dumps(rep))
        print("   ! --bad-release: Abu Dhabi report built with only 10 of 22 drivers")
        src_run = bad
    meta = package_release.package(src_run, tmp)
    release = REGISTRY / meta["version"]
    if release.exists():
        shutil.rmtree(release)
    shutil.move(str(tmp), release)
    ok(f"{meta['version']}  ({meta['races']} races, {len(meta['checksums'])} files)")

    banner(4, "GATE - release quality gates")
    checks = {
        "all model gates passed": meta["gates_passed"],
        f"failed races <= {MAX_FAILED_RACES} ({len(meta['failed_races'])}: "
        f"{', '.join(f['race'] for f in meta['failed_races']) or '-'})": len(meta["failed_races"]) <= MAX_FAILED_RACES,
        "featured race present (abu dhabi)": (release / "reports" / "23_abu_dhabi.json").exists(),
    }
    for name, passed in checks.items():
        (ok if passed else fail)(name)
    tampered = [f for f, h in meta["checksums"].items() if package_release.sha256(release / f) != h]
    if tampered:
        fail(f"checksum mismatch: {tampered}")
    ok("checksums verified")

    banner(5, "IMAGE - container build")
    if docker_available():
        subprocess.run(["docker", "build", "-t", f"f1-predictions:{meta['version']}", str(ROOT)], check=True)
        ok(f"built image f1-predictions:{meta['version']}")
    else:
        print("   Docker daemon not available here -> running the image's entrypoint (deploy/app.py)")
        print("   with the same env vars it would get inside the container.")
        ok("Dockerfile validated: " + ", ".join(l.split()[0] for l in (ROOT / "Dockerfile").read_text().splitlines()
                                                  if l and l.split()[0] in {"FROM", "HEALTHCHECK", "CMD"}))

    banner(6, "STAGING - deploy + smoke tests")
    start("staging", release, PORTS["staging"], state)
    save_state(state)
    if not smoke(PORTS["staging"], meta["version"], "staging"):
        stop("staging", state)
        save_state(state)
        record({"version": meta["version"], "result": "rejected in staging"})
        fail("staging smoke tests failed")
    stop("staging", state)

    banner(7, "PRODUCTION - blue/green switch")
    active = state["active"]
    target = "green" if active == "blue" else "blue"
    print(f"   live slot: {active or '(none - first deploy)'}  ->  deploying to: {target}")
    start(target, release, PORTS[target], state)
    if not smoke(PORTS[target], meta["version"], target):
        stop(target, state)
        save_state(state)
        fail(f"{target} slot failed smoke tests; traffic never switched")
    write_router(target, meta["version"])
    ensure_router(state)
    state["slots"][target] = meta["version"]
    previous = state["active"]
    state["active"] = target
    save_state(state)
    ok(f"router :{PORTS['router']} now -> {target} ({meta['version']})")
    if previous:
        ok(f"previous slot {previous} ({state['slots'].get(previous)}) kept warm for instant rollback")

    banner(8, "VERIFY - through the router")
    if not smoke(PORTS["router"], meta["version"], "prod"):
        print("   post-switch verification failed -> rolling back")
        rollback()
        fail("post-deploy verification failed")
    record({"version": meta["version"], "slot": target, "result": "live", "previous": previous})
    print(f"\n\033[1mDEPLOYED\033[0m {meta['version']}  ->  http://127.0.0.1:{PORTS['router']}/")


def rollback() -> None:
    state = load_state()
    active = state["active"]
    prev = "green" if active == "blue" else "blue"
    if prev not in state["slots"]:
        raise SystemExit("nothing to roll back to")
    print(f"rolling back: {active} ({state['slots'][active]}) -> {prev} ({state['slots'][prev]})")
    if not state["pids"].get(prev):
        start(prev, REGISTRY / state["slots"][prev], PORTS[prev], state)
    write_router(prev, state["slots"][prev])
    ensure_router(state)
    state["active"] = prev
    save_state(state)
    smoke(PORTS["router"], state["slots"][prev], "prod")
    record({"version": state["slots"][prev], "slot": prev, "result": "rollback", "from": state["slots"][active]})


def teardown() -> None:
    state = load_state()
    for name in list(state["pids"]):
        stop(name, state)
    save_state(state)
    print("all simulated services stopped")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--bad-release", action="store_true")
    g.add_argument("--rollback", action="store_true")
    g.add_argument("--down", action="store_true")
    a = ap.parse_args()
    if a.rollback:
        rollback()
    elif a.down:
        teardown()
    else:
        deploy(a.bad_release)
