"""Stage 1 - EXTRACT: pull raw laps, qualifying times and weather for one race.

Two interchangeable sources produce the *same* raw schema:
  * LiveSource     - FastF1 timing API + WeatherAPI (what the legacy scripts did)
  * SnapshotSource - replayable files under data/snapshots/<race>/ (offline / CI)

Raw schema
  laps.csv        Driver, Session, LapNumber, LapTime_s
  qualifying.csv  Driver, QualifyingTime_s
  weather.json    temp_c, chance_of_rain, source
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from ..config import ROOT, RaceConfig


class SnapshotSource:
    def __init__(self, settings: dict):
        self.base = ROOT / settings["paths"]["snapshots"]

    def fetch(self, race: RaceConfig) -> dict:
        folder = self.base / race.key
        if not folder.exists():
            raise FileNotFoundError(
                f"No snapshot for {race.key}. Run `make snapshots` or use --mode live.")
        laps = pd.read_csv(folder / "laps.csv")
        weather = json.loads((folder / "weather.json").read_text())
        provenance = json.loads((folder / "provenance.json").read_text())
        return {"laps": laps, "weather": weather, "provenance": provenance}


class LiveSource:
    """Mirrors the legacy scripts' data access, without the copy-paste."""

    def __init__(self, settings: dict):
        self.cache = ROOT / settings["paths"]["fastf1_cache"]

    def fetch(self, race: RaceConfig) -> dict:
        import fastf1  # imported lazily: not needed in offline mode
        import requests

        self.cache.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(self.cache))
        frames = []
        for name in race.sessions:
            session = fastf1.get_session(race.season, race.event_name, name)
            session.load(telemetry=False, weather=False, messages=False)
            laps = session.laps[["Driver", "LapNumber", "LapTime"]].dropna(subset=["LapTime"])
            laps = laps.assign(Session=name, LapTime_s=laps["LapTime"].dt.total_seconds())
            frames.append(laps[["Driver", "Session", "LapNumber", "LapTime_s"]])

        key = os.environ.get("72fb59f6eb9e49ecb10160743260509", "")
        w = race.weather
        if not key:
            raise RuntimeError("Set WEATHERAPI_KEY to use live weather (the legacy scripts hardcoded it).")
        resp = requests.get(
            "https://api.weatherapi.com/v1/forecast.json",
            params={"key": key, "q": w["city"], "dt": w["race_date"]}, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        hour = next((h for h in data["forecast"]["forecastday"][0]["hour"]
                     if h["time"].endswith(w["race_time"])), None)
        weather = {
            "temp_c": hour["temp_c"] if hour else data["current"]["temp_c"],
            "chance_of_rain": hour["chance_of_rain"] if hour else 0,
            "source": "weatherapi.com",
        }
        provenance = {"laps": "FastF1 live timing", "qualifying": "race config",
                      "weather": "weatherapi.com", "synthetic": False}
        return {"laps": pd.concat(frames, ignore_index=True), "weather": weather, "provenance": provenance}


def run(race: RaceConfig, settings: dict, out_dir: Path, mode: str) -> dict:
    source = LiveSource(settings) if mode == "live" else SnapshotSource(settings)
    raw = source.fetch(race)
    quali = pd.DataFrame({"Driver": list(race.qualifying), "QualifyingTime_s": list(race.qualifying.values())})

    out_dir.mkdir(parents=True, exist_ok=True)
    raw["laps"].to_csv(out_dir / "laps.csv", index=False)
    quali.to_csv(out_dir / "qualifying.csv", index=False)
    (out_dir / "weather.json").write_text(json.dumps(raw["weather"], indent=2))
    (out_dir / "provenance.json").write_text(json.dumps(raw["provenance"], indent=2))
    return {"laps": raw["laps"], "qualifying": quali, "weather": raw["weather"],
            "provenance": raw["provenance"],
            "metrics": {"lap_rows": len(raw["laps"]), "drivers_qualified": len(quali),
                        "sessions": sorted(raw["laps"]["Session"].unique().tolist())}}
