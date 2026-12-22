import sys
import types
from dataclasses import replace

import pandas as pd
import pytest

from f1pipeline import deploy, extract, publish, train, transform, validate
from f1pipeline.config import Config

CFG = Config()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The whole pipeline, run in a scratch folder on the real raw data."""
    import shutil
    root = tmp_path_factory.mktemp("run")
    shutil.copytree(CFG.raw, root / "data" / "raw", ignore=shutil.ignore_patterns("fastf1_cache"))
    cfg = replace(CFG, root=root)
    for stage in (extract, validate, transform, train, publish):
        stage.run(cfg)
    return cfg


def frame(times, penalties=None):
    n = len(times)
    return pd.DataFrame({"quali_s": times, "penalty": penalties or [0] * n})


def test_every_script_is_parsed(built):
    q = pd.read_csv(built.bronze / "qualifying.csv")
    assert q["round"].nunique() == 22 and len(q) == 482


def test_comment_beats_driver_list(built):
    q = pd.read_csv(built.silver / "qualifying.csv").set_index(["round", "driver"])["quali_s"]
    assert q[(16, "PIA")] == 95.762      # the script had given Piastri Perez's 98.933
    assert q[(22, "HAD")] == 82.291      # Hadjar and Hamilton were swapped
    assert q[(20, "LEC")] == 88.289      # typed as 28.289
    assert q[(17, "VER")] == 91.373      # Singapore held Malaysia's times


def test_copied_race_is_caught():
    q = pd.DataFrame({"round": [1] * 4 + [2] * 4, "quali_s": [90.1, 90.2, 90.3, 90.4] * 2})
    assert validate.copied_races(q) == [(1, 2)]


def test_impossible_time_stops_the_run(built):
    read = lambda f: pd.read_csv(built.bronze / f"{f}.csv")
    q = pd.read_csv(built.silver / "qualifying.csv")
    q.loc[0, "quali_s"] = 28.289
    with pytest.raises(validate.DataQualityError, match="50-150"):
        validate.check(q, read("races"), read("penalties"), read("podiums"))


def test_grid_penalties():
    assert transform.estimated_grid(frame([80, 81, 82, 83], [2, 0, 0, 0])).tolist() == [3, 1, 2, 4]
    assert transform.estimated_grid(frame([80, 81, 82], [0, 0, 0])).tolist() == [1, 2, 3]
    assert transform.estimated_grid(frame([80, 81, 82], [35, 0, 0])).tolist() == [3, 1, 2]


def test_no_future_information(built):
    """Changing the last race's result must not change any feature."""
    races, pens, pods = (pd.read_csv(built.bronze / f"{f}.csv") for f in ("races", "penalties", "podiums"))
    q = pd.read_csv(built.silver / "qualifying.csv")
    changed = pods.copy()
    changed.loc[changed["race"] == "Abu Dhabi", "actual"] = ["BOT", "PER", "STR"]
    a, b = (transform.build(q, races, pens, p, built)[transform.FEATURES] for p in (pods, changed))
    pd.testing.assert_frame_equal(a, b)


def test_metrics_match_a_hand_count(built):
    data = publish.payload(built)
    for key, name in (("model", "logistic"), ("original", "original_scripts"), ("front", "grid_order")):
        total = sum(len(set(r[key]) & set(r["actual"])) for r in data["races"] if r["scored"])
        assert total == data["metrics"][name]["correct_picks"]


def test_training_races_are_shown_without_a_prediction(built):
    races = publish.payload(built)["races"]
    assert len(races) == 22 and [r["round"] for r in races if not r["scored"]] == [1, 2, 3, 4, 5]
    assert all(r["model"] == [] and len(r["actual"]) == 3 for r in races[:5])


def test_new_race_without_a_result(built, tmp_path):
    """Dropping a CSV into data/incoming predicts a race that has not happened."""
    import shutil
    cfg = replace(built, root=tmp_path)
    shutil.copytree(built.raw, cfg.raw)
    cfg.incoming.mkdir(parents=True)
    last = pd.read_csv(built.silver / "qualifying.csv").query("round == 23")
    pd.DataFrame({"round": 24, "race": "Next race", "driver_listed": last["driver"],
                  "quali_s": last["quali_s"] + 0.5}).to_csv(cfg.incoming / "next.csv", index=False)
    for stage in (extract, validate, transform, train, publish):
        stage.run(cfg)
    data = publish.payload(cfg)
    assert data["races"][-1]["race"] == "Next race" and len(data["races"][-1]["model"]) == 3
    assert data["races"][-1]["actual"] == []
    assert data["metrics"]["logistic"]["races"] == 17


def test_practice_laps_become_features(built, tmp_path, monkeypatch):
    """The FastF1 path, against a stand-in for the library (no network in tests)."""
    class Laps(pd.DataFrame):
        def pick_quicklaps(self):
            return self
    session = types.SimpleNamespace(
        load=lambda **k: None,
        laps=Laps({"Driver": ["VER", "VER", "NOR"], "LapTime": pd.to_timedelta([80, 82, 88], unit="s")}))
    monkeypatch.setitem(sys.modules, "fastf1", types.SimpleNamespace(
        Cache=types.SimpleNamespace(enable_cache=lambda p: None), get_session=lambda *a: session))
    races = pd.DataFrame([{"round": 1, "race": "Australia", "sessions": '["FP1", "FP2", "Q"]'}])
    laps = extract.load_practice(races, tmp_path / "cache", 2026)
    assert len(laps) == 4                                   # two drivers, two sessions, no Q
    f = transform.practice_features(laps).set_index("driver")
    assert f.loc["VER", "practice_gap"] == 0 and f.loc["NOR", "practice_gap"] == pytest.approx(10)


def test_gate_blocks_a_weak_model(built, tmp_path):
    with pytest.raises(deploy.DeployError, match="quality gate"):
        deploy.deploy(replace(built, min_picks_per_race=2.9), site=tmp_path)
    assert not (tmp_path / "current.txt").exists()
