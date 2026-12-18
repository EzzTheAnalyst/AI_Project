"""Orchestrator: runs the stages in order, logs timings, writes a run manifest.

    extract -> validate -> transform -> train -> predict -> report   (per race)
    then: build season dashboard (all races in the run)

Every run gets its own folder runs/<run_id>/ so results are reproducible and
the deploy step can pick up an exact, immutable build.
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .config import ROOT, list_races, load_race, load_settings
from .stages import extract, predict, report, train, transform, validate

log = logging.getLogger("f1pipe")


class StageTimer:
    def __init__(self, manifest: dict, race_key: str):
        self.manifest, self.race_key = manifest, race_key

    def __call__(self, name: str, fn, *args, **kwargs):
        t0 = time.perf_counter()
        log.info("[%s] %-9s ...", self.race_key, name)
        entry = {"race": self.race_key, "stage": name}
        try:
            out = fn(*args, **kwargs)
            entry.update(status="ok", metrics=out.get("metrics", {}) if isinstance(out, dict) else {})
            return out
        except Exception as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            entry["seconds"] = round(time.perf_counter() - t0, 3)
            self.manifest["stages"].append(entry)
            log.info("[%s] %-9s %s (%.2fs)", self.race_key, name, entry["status"], entry["seconds"])


def run_race(key: str, settings: dict, run_dir: Path, mode: str, manifest: dict) -> dict:
    race = load_race(key, settings)
    stage = StageTimer(manifest, race.key)
    d = run_dir / race.key
    ex = stage("extract", extract.run, race, settings, d / "01_raw", mode)
    va = stage("validate", validate.run, ex, race, settings)
    for w in va["warnings"]:
        log.warning("[%s] %s", race.key, w)
    tr = stage("transform", transform.run, ex, race, settings, d / "02_features")
    tm = stage("train", train.run, tr, race, settings, d / "03_model")
    pr = stage("predict", predict.run, tr, tm, ex["weather"], race, settings, d / "04_predictions")
    rp = stage("report", report.build_race_report, race, ex, va, tr, tm, pr, d / "05_report")
    log.info("[%s] podium P1 %s / P2 %s / P3 %s | CV MAE %.3fs (baseline %.3fs) | gates %s%s",
             race.key, *pr["metrics"]["podium"], tm["metrics"]["cv_mae_s"],
             tm["metrics"]["baseline_mae_s"], "PASS" if pr["passed"] else "FAIL",
             "" if pr["quality_gates"]["advisory"]["beats_naive_baseline"] else " (advisory: baseline wins)")
    return rp


def run(races: list[str] | None = None, mode: str | None = None, featured: str | None = None) -> Path:
    settings = load_settings()
    mode = mode or settings["mode"]
    races = races or list_races(settings)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / settings["paths"]["runs"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": run_id, "pipeline_version": __version__, "mode": mode,
                "python": platform.python_version(), "races": races, "stages": [],
                "started_at": datetime.now(timezone.utc).isoformat()}
    log.info("run %s | mode=%s | %d race(s)", run_id, mode, len(races))

    reports, failed = [], []
    for key in races:
        try:
            reports.append(run_race(key, settings, run_dir, mode, manifest))
        except Exception as exc:  # one bad race must not sink the season build
            log.error("[%s] FAILED: %s", key, exc)
            failed.append({"race": key, "error": f"{type(exc).__name__}: {exc}"})

    if not reports:
        raise SystemExit("every race failed - nothing to report")

    featured_key = next((r["key"] for r in reports if featured and featured in r["key"]), None)
    run_info = {"run_id": run_id, "version": __version__, "mode": mode,
                "built_at": manifest["started_at"], "races_ok": len(reports), "races_failed": failed}
    dash = report.build_dashboard(reports, settings, run_info, run_dir / "dashboard.html", featured_key)
    manifest.update(finished_at=datetime.now(timezone.utc).isoformat(), failed=failed,
                    gates_passed=all(r["gates_passed"] for r in reports),
                    dashboard_sha256=hashlib.sha256(dash.read_bytes()).hexdigest())
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (ROOT / settings["paths"]["runs"] / "LATEST").write_text(run_id)
    log.info("dashboard -> %s", dash)
    log.info("manifest  -> %s", run_dir / "manifest.json")
    return run_dir
