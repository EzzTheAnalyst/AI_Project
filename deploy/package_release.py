"""Package a pipeline run into an immutable, versioned release folder.

release/
  release.json      version, run id, git-like content hash, checksums
  dashboard.html
  manifest.json     pipeline lineage (stages, timings, metrics)
  reports/<race>.json
  models/<race>.json   XGBoost model per race
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from f1pipe import __version__  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(run_dir: Path, out: Path) -> dict:
    if out.exists():
        shutil.rmtree(out)
    (out / "reports").mkdir(parents=True)
    (out / "models").mkdir()
    shutil.copy(run_dir / "dashboard.html", out / "dashboard.html")
    shutil.copy(run_dir / "manifest.json", out / "manifest.json")
    for race_dir in sorted(p for p in run_dir.iterdir() if (p / "05_report" / "report.json").exists()):
        shutil.copy(race_dir / "05_report" / "report.json", out / "reports" / f"{race_dir.name}.json")
        shutil.copy(race_dir / "03_model" / "model.json", out / "models" / f"{race_dir.name}.json")

    files = sorted(p for p in out.rglob("*") if p.is_file())
    checksums = {str(p.relative_to(out)): sha256(p) for p in files}
    content_hash = hashlib.sha256("".join(checksums.values()).encode()).hexdigest()[:10]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    meta = {
        "version": f"v{__version__}-{manifest['run_id']}-{content_hash}",
        "pipeline_version": __version__, "run_id": manifest["run_id"], "mode": manifest["mode"],
        "content_hash": content_hash, "packaged_at": datetime.now(timezone.utc).isoformat(),
        "races": len(list((out / "reports").glob("*.json"))), "failed_races": manifest["failed"],
        "gates_passed": manifest["gates_passed"], "checksums": checksums,
    }
    (out / "release.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run id (default: runs/LATEST)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = ROOT / "runs"
    run_id = a.run or (runs / "LATEST").read_text().strip()
    meta = package(runs / run_id, Path(a.out))
    print(f"packaged {meta['version']} -> {a.out} ({meta['races']} races, {len(meta['checksums'])} files)")
