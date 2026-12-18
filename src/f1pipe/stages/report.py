"""Stage 6 - REPORT: per-race report.json + the season dashboard (dashboard.html)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader

from ..config import ROOT, list_races


def _r(x, nd=3):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def build_race_report(race, extracted, validated, transformed, trained, predicted, out_dir: Path) -> dict:
    df = predicted["predictions"]
    sessions = transformed["sessions"]
    session_fastest = {s: df[f"best_{s}"].min() for s in sessions}
    drivers = []
    for row in df.itertuples():
        r = row._asdict()
        drivers.append({
            "driver": row.Driver, "team": row.Team,
            "grid": int(row.GridPos), "penalty": int(row.GridPenalty),
            "pred_pos": int(row.PredictedPos), "pred_lap": _r(row.PredictedLap_s),
            "quali": _r(row.QualifyingTime_s), "gap_to_pole": _r(row.gap_to_pole_s),
            "race_pace": _r(row.race_pace_s), "long_run_laps": int(row.long_run_laps),
            "session_gap": {s: _r(r[f"best_{s}"] - session_fastest[s]) for s in sessions},
        })
    report = {
        "key": race.key, "round": race.round, "event": race.event_name,
        "race_date": race.weather.get("race_date"), "sessions": sessions,
        "weather": {**extracted["weather"], "wet_factor": predicted["wet_factor"]},
        "provenance": extracted["provenance"], "warnings": validated["warnings"],
        "model": trained["metrics"], "quality_gates": predicted["quality_gates"],
        "gates_passed": predicted["passed"], "drivers": drivers,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


def build_dashboard(reports: list[dict], settings: dict, run_info: dict, out_path: Path,
                    featured: str | None = None) -> Path:
    season = pd.read_csv(ROOT / settings["paths"]["reference"] / "season_podiums.csv")
    keys = list_races(settings)            # README table is in calendar order, same as configs
    if len(keys) == len(season):
        season["key"] = keys
    payload = {
        "run": run_info,
        "featured": featured or reports[-1]["key"],
        "races": sorted(reports, key=lambda r: r["round"]),
        "season": season.to_dict("records"),
        "teams": settings["teams"],
    }
    env = Environment(loader=FileSystemLoader(ROOT / "templates"), autoescape=False)
    html = env.get_template("dashboard.html.j2").render(
        data_json=json.dumps(payload, separators=(",", ":")).replace("</", "<\\/"),
        run=run_info)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
