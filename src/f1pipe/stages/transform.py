"""Stage 3 - TRANSFORM: raw laps -> one feature row per driver.

Same feature ideas as the legacy scripts, made session-agnostic so normal,
sprint (FP1/SQ/S/Q) and shortened (FP2/FP3/Q) weekends all yield the same columns.

Per driver:
  best_<SESSION>       personal-best quick lap in each session (for the dashboard heatmap)
  QualifyingTime_s     from the race config
  practice_best_s      fastest non-qualifying lap of the weekend
  practice_mean_best_s mean of per-session bests (legacy: fp_mean_best_lap)
  gap_to_pole_s        qualifying gap to pole
  GridPos              qualifying rank + grid penalties, re-ranked
  race_pace_s          TARGET - mean of per-session median quick laps in race-pace sessions
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["QualifyingTime_s", "practice_best_s", "practice_mean_best_s", "gap_to_pole_s", "GridPos"]
TARGET = "race_pace_s"


def quick_laps(laps: pd.DataFrame, threshold: float, lo: float, hi: float) -> pd.DataFrame:
    """Equivalent of fastf1 Laps.pick_quicklaps(): keep laps within threshold x session fastest."""
    laps = laps[(laps.LapTime_s >= lo) & (laps.LapTime_s <= hi)]
    fastest = laps.groupby("Session")["LapTime_s"].transform("min")
    return laps[laps.LapTime_s <= fastest * threshold]


def grid_positions(quali: pd.DataFrame, penalties: dict[str, int]) -> pd.Series:
    grid = quali["QualifyingTime_s"].rank(method="first").astype(float)
    for drv, places in penalties.items():
        grid[quali["Driver"] == drv] += places + 0.5   # 0.5 so a penalised driver drops behind, not level
    return grid.rank(method="first").astype(int)


def run(extracted: dict, race, settings: dict, out_dir: Path) -> dict:
    fcfg, vcfg = settings["features"], settings["validation"]
    quali = extracted["qualifying"].copy()
    laps = quick_laps(extracted["laps"], fcfg["quick_lap_threshold"], vcfg["min_lap_s"], vcfg["max_lap_s"] * 1.5)

    sessions = [s for s in race.sessions if s in set(laps.Session)]
    practice = [s for s in sessions if s != "Q"]
    pace_sessions = [s for s in practice if s in fcfg["pace_sessions"]]

    best = laps.pivot_table(index="Driver", columns="Session", values="LapTime_s", aggfunc="min")
    best = best.reindex(columns=sessions).add_prefix("best_")
    median = laps[laps.Session.isin(pace_sessions)].pivot_table(
        index="Driver", columns="Session", values="LapTime_s", aggfunc="median")

    df = quali.merge(best, left_on="Driver", right_index=True, how="left")
    df["practice_best_s"] = df[[f"best_{s}" for s in practice]].min(axis=1)
    df["practice_mean_best_s"] = df[[f"best_{s}" for s in practice]].mean(axis=1)
    df[TARGET] = df["Driver"].map(median.mean(axis=1))
    df["long_run_laps"] = df["Driver"].map(laps[laps.Session.isin(pace_sessions)].groupby("Driver").size()).fillna(0).astype(int)

    # legacy imputation rule: missing practice pace -> use qualifying time
    for col in ["practice_best_s", "practice_mean_best_s"]:
        df[col] = df[col].fillna(df["QualifyingTime_s"])

    df["gap_to_pole_s"] = df["QualifyingTime_s"] - df["QualifyingTime_s"].min()
    df["GridPos"] = grid_positions(df, race.grid_penalties)
    df["GridPenalty"] = df["Driver"].map(race.grid_penalties).fillna(0).astype(int)
    df["Team"] = df["Driver"].map(settings["driver_team"]).fillna("Unknown")
    df["has_target"] = df[TARGET].notna()

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "features.csv", index=False)
    return {"features": df, "sessions": sessions,
            "metrics": {"drivers": len(df), "with_long_run": int(df.has_target.sum()),
                        "quick_laps_kept": len(laps), "sessions_used": sessions,
                        "pace_sessions": pace_sessions}}
