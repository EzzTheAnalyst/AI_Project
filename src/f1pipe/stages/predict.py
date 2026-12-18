"""Stage 5 - PREDICT: rank drivers by predicted race pace, apply weather, check quality gates."""
from __future__ import annotations

import json
from pathlib import Path

from .transform import FEATURES


class QualityGateError(Exception):
    pass


def wet_factor(chance_of_rain: float, bands: list[dict]) -> float:
    for band in bands:
        if chance_of_rain <= band["max_chance"]:
            return band["factor"]
    return bands[-1]["factor"]


def run(transformed: dict, trained: dict, weather: dict, race, settings: dict, out_dir: Path) -> dict:
    df = transformed["features"].copy()
    factor = wet_factor(weather.get("chance_of_rain", 0), settings["weather"]["wet_factor_bands"])

    df["PredictedLap_s"] = trained["model"].predict(df[FEATURES].to_numpy()) * factor
    df = df.sort_values(["PredictedLap_s", "GridPos"]).reset_index(drop=True)
    df["PredictedPos"] = df.index + 1
    df["PositionsGained"] = df["GridPos"] - df["PredictedPos"]

    gates, m = settings["quality_gates"], trained["metrics"]
    # hard gates block a deployment; advisory gates are reported only
    results = {
        "cv_mae_within_limit": m["cv_mae_s"] <= gates["max_cv_mae_s"],
        "enough_drivers": len(df) >= gates["min_predicted_drivers"],
        "no_missing_predictions": bool(df["PredictedLap_s"].notna().all()),
    }
    advisory = {"beats_naive_baseline": m["cv_mae_s"] < m["baseline_mae_s"]}

    cols = ["PredictedPos", "Driver", "Team", "GridPos", "GridPenalty", "PositionsGained",
            "PredictedLap_s", "QualifyingTime_s", "race_pace_s"]
    out_dir.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "quality_gates.json").write_text(json.dumps({"hard": results, "advisory": advisory}, indent=2))

    podium = df["Driver"].head(3).tolist()
    return {"predictions": df, "wet_factor": factor, "quality_gates": {"hard": results, "advisory": advisory},
            "passed": all(results.values()),
            "metrics": {"podium": podium, "wet_factor": factor, "gates_passed": all(results.values())}}
