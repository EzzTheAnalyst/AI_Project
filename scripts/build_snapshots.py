"""Build replayable offline snapshots for every race config.

Real FastF1 practice data needs network access to F1 live-timing. For offline
runs and CI we generate *synthetic* practice laps anchored on each race's real
qualifying times (from the legacy scripts). Every snapshot carries a
provenance.json with synthetic=true, and the dashboard shows that banner.

With network access, run the pipeline with --mode live --save-snapshot instead
to replace these with real FastF1 laps.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1pipe.config import ROOT, list_races, load_race, load_settings  # noqa: E402

# Assumed race-day weather when no WeatherAPI key/network is available.
ASSUMED_WEATHER = {
    "melbourne": (21, 10), "shanghai": (19, 20), "suzuka": (17, 30), "miami": (29, 25),
    "montreal": (22, 30), "monaco": (23, 10), "barcelona": (26, 5), "austria": (24, 35),
    "britain": (20, 40), "spa": (19, 55), "hungary": (29, 10), "netherlands": (19, 40),
    "italy": (27, 10), "madring": (30, 5), "baku": (24, 5), "malasyia": (31, 60),
    "singapore": (29, 40), "mexico": (21, 20), "brazil": (25, 45), "las_vegas": (14, 0),
    "qatar": (25, 0), "abu_dhabi": (26, 0),
}

SESSION_PUSH = {"FP1": 1.35, "FP2": 0.85, "FP3": 0.45, "SQ": 0.15, "S": 1.9, "Q": 0.0}
SESSION_RUNS = {"FP1": 10, "FP2": 16, "FP3": 9, "SQ": 5, "S": 19, "Q": 6}


def synth_laps(race, rng: np.random.Generator) -> pd.DataFrame:
    q = pd.Series(race.qualifying)
    # a compromised qualifying lap doesn't mean the car is 10 s slower: cap the anchor
    anchor = q.clip(upper=q.median() + 1.5)
    craft = pd.Series(rng.normal(0, 0.22, len(q)), index=q.index)   # tyre management / race craft
    rows = []
    for sess in race.sessions:
        for drv, base in anchor.items():
            if sess != "Q" and rng.random() < 0.04:      # driver missed the session
                continue
            n = SESSION_RUNS[sess]
            for lap in range(1, n + 1):
                if lap <= 2 or sess == "Q":              # push laps
                    t = base + SESSION_PUSH[sess] + abs(rng.normal(0, 0.25))
                else:                                    # long-run laps with fuel burn + degradation
                    t = base + 3.1 + craft[drv] + 0.04 * lap + rng.normal(0, 0.35)
                if rng.random() < 0.12:                  # traffic / cool-down lap
                    t += rng.uniform(5, 12)
                rows.append((drv, sess, lap, round(t, 3)))
    return pd.DataFrame(rows, columns=["Driver", "Session", "LapNumber", "LapTime_s"])


def main() -> None:
    settings = load_settings()
    out_base = ROOT / settings["paths"]["snapshots"]
    for key in list_races(settings):
        race = load_race(key, settings)
        seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        laps = synth_laps(race, np.random.default_rng(seed))
        temp, rain = ASSUMED_WEATHER.get(race.slug, (25, 0))
        folder = out_base / key
        folder.mkdir(parents=True, exist_ok=True)
        laps.to_csv(folder / "laps.csv", index=False)
        (folder / "weather.json").write_text(json.dumps(
            {"temp_c": temp, "chance_of_rain": rain, "source": "assumed (offline)"}, indent=2))
        (folder / "provenance.json").write_text(json.dumps({
            "laps": "synthetic - simulated around real qualifying times",
            "qualifying": "real - from legacy script " + race.legacy_script,
            "weather": "assumed - typical race-day conditions",
            "synthetic": True, "seed": seed}, indent=2))
        print(f"  {key:16s} {len(laps):5d} laps  weather={temp}C/{rain}% rain")


if __name__ == "__main__":
    main()
