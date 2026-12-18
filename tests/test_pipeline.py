import pandas as pd
import pytest

from f1pipe.config import list_races, load_race, load_settings
from f1pipe.stages import predict, transform, validate

SETTINGS = load_settings()


def race(key="23_abu_dhabi"):
    return load_race(key, SETTINGS)


def test_all_legacy_scripts_migrated():
    assert len(list_races(SETTINGS)) == 22          # repo has no round 18


def test_quick_laps_drops_slow_laps():
    laps = pd.DataFrame({"Driver": ["A", "A", "B"], "Session": ["FP1"] * 3,
                         "LapNumber": [1, 2, 1], "LapTime_s": [80.0, 95.0, 81.0]})
    out = transform.quick_laps(laps, 1.07, 60, 200)
    assert out.LapTime_s.tolist() == [80.0, 81.0]


def test_grid_penalty_moves_driver_back():
    q = pd.DataFrame({"Driver": ["A", "B", "C"], "QualifyingTime_s": [80.0, 80.5, 81.0]})
    grid = transform.grid_positions(q, {"A": 1})
    assert dict(zip(q.Driver, grid)) == {"B": 1, "A": 2, "C": 3}


@pytest.mark.parametrize("chance,factor", [(0, 1.0), (25, 1.0), (40, 1.05), (60, 1.10), (90, 1.30)])
def test_wet_factor_bands(chance, factor):
    # legacy bug: a dry forecast got the 1.3 wet multiplier
    assert predict.wet_factor(chance, SETTINGS["weather"]["wet_factor_bands"]) == factor


def test_validation_rejects_bad_qualifying_time():
    r = race()
    q = pd.DataFrame({"Driver": list(r.qualifying), "QualifyingTime_s": list(r.qualifying.values())})
    q.loc[0, "QualifyingTime_s"] = 28.289                   # the Brazil typo
    laps = pd.DataFrame({"Driver": ["VER"], "Session": ["FP1"], "LapNumber": [1], "LapTime_s": [85.0]})
    with pytest.raises(validate.DataValidationError):
        validate.run({"laps": laps, "qualifying": q}, r, SETTINGS)


def test_validation_flags_107_percent():
    r = race()
    q = pd.DataFrame({"Driver": list(r.qualifying), "QualifyingTime_s": list(r.qualifying.values())})
    laps = pd.DataFrame({"Driver": q.Driver, "Session": "FP1", "LapNumber": 1, "LapTime_s": 86.0})
    out = validate.run({"laps": laps, "qualifying": q}, r, SETTINGS)
    assert any("CAM" in w and "107%" in w for w in out["warnings"])


def test_end_to_end_single_race(tmp_path, monkeypatch):
    from f1pipe import pipeline
    monkeypatch.setitem(SETTINGS["paths"], "runs", str(tmp_path))
    monkeypatch.setattr(pipeline, "load_settings", lambda: SETTINGS)
    run_dir = pipeline.run(["23_abu_dhabi"], "offline")
    preds = pd.read_csv(run_dir / "23_abu_dhabi" / "04_predictions" / "predictions.csv")
    assert len(preds) == 22
    assert preds.PredictedPos.tolist() == list(range(1, 23))
    assert (run_dir / "dashboard.html").stat().st_size > 20_000
