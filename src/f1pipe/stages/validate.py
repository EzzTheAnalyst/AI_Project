"""Stage 2 - VALIDATE: data-quality checks before anything is trained.

Errors stop the run. Warnings are recorded in the run manifest and shown on the
dashboard (e.g. a qualifying lap outside the 107% rule).
"""
from __future__ import annotations

import pandas as pd


class DataValidationError(Exception):
    pass


def run(extracted: dict, race, settings: dict) -> dict:
    cfg = settings["validation"]
    laps: pd.DataFrame = extracted["laps"]
    quali: pd.DataFrame = extracted["qualifying"]
    errors, warnings = [], []

    missing = {"Driver", "Session", "LapNumber", "LapTime_s"} - set(laps.columns)
    if missing:
        errors.append(f"laps.csv missing columns: {sorted(missing)}")

    if quali["Driver"].duplicated().any():
        errors.append(f"duplicate drivers in qualifying: {quali.loc[quali['Driver'].duplicated(), 'Driver'].tolist()}")
    if len(quali) < cfg["min_drivers"]:
        errors.append(f"only {len(quali)} drivers in qualifying (< {cfg['min_drivers']})")

    bad_q = quali[(quali.QualifyingTime_s < cfg["min_lap_s"]) | (quali.QualifyingTime_s > cfg["max_lap_s"])]
    if len(bad_q):
        errors.append(f"implausible qualifying times: {bad_q.to_dict('records')}")

    if not errors:
        bad_laps = laps[(laps.LapTime_s < cfg["min_lap_s"]) | (laps.LapTime_s > cfg["max_lap_s"] * 1.5)]
        if len(bad_laps):
            warnings.append(f"{len(bad_laps)} lap(s) outside plausible range were ignored")

        pole = quali.QualifyingTime_s.min()
        limit = pole * cfg["rule_107_pct"]
        for row in quali[quali.QualifyingTime_s > limit].itertuples():
            warnings.append(
                f"{row.Driver} qualified {row.QualifyingTime_s:.3f}s - outside 107% of pole "
                f"({limit:.3f}s); likely a compromised lap")

        no_laps = sorted(set(quali.Driver) - set(laps.Driver))
        if no_laps:
            warnings.append(f"no practice laps for {no_laps}; features will be imputed from qualifying")

        unknown = sorted(set(quali.Driver) - set(settings["driver_team"]))
        if unknown:
            warnings.append(f"drivers without a team mapping: {unknown}")

        for drv in race.grid_penalties:
            if drv not in set(quali.Driver):
                warnings.append(f"grid penalty for {drv} ignored - not in this qualifying session (config bug)")

    if errors:
        raise DataValidationError("; ".join(errors))
    return {"warnings": warnings, "metrics": {"checks_passed": True, "warnings": len(warnings)}}
