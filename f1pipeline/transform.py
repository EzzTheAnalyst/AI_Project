"""Stage 3 - transformation. Silver -> one model-ready row per driver per race.

Every "form" feature uses earlier races only, so nothing from the race being
predicted (or later) leaks into its own prediction.
"""
import pandas as pd

FEATURES = ["grid", "gap_pct", "form_podiums", "form_gap"]
PRACTICE_FEATURES = ["practice_gap", "long_run_gap"]


def estimated_grid(frame):
    """Qualifying order plus penalties; penalised cars line up behind on a tie."""
    pos = frame["quali_s"].rank(method="first")
    order = pd.DataFrame({"slot": pos + frame["penalty"], "pen": frame["penalty"] > 0, "pos": pos})
    ranked = order.sort_values(["slot", "pen", "pos"]).index
    return pd.Series(range(1, len(frame) + 1), index=ranked).reindex(frame.index)


def add_form(df, window):
    """Podium rate and typical qualifying gap over each driver's last few races."""
    df = df.sort_values(["round", "grid"]).copy()
    past = lambda col, how: df.groupby("driver")[col].transform(
        lambda s: getattr(s.shift(1).rolling(window, min_periods=1), how)())
    df["form_podiums"] = past("podium", "mean").fillna(0.0)
    df["form_gap"] = past("gap_pct", "median")
    df["form_gap"] = df["form_gap"].fillna(df["gap_pct"])   # debut: this qualifying is all we know
    return df


def practice_features(practice):
    """Gap to the best car in each session, averaged over the weekend."""
    p = practice.copy()
    for col, out in (("best_s", "practice_gap"), ("median_s", "long_run_gap")):
        best = p.groupby(["round", "session"])[col].transform("min")
        p[out] = (p[col] / best - 1) * 100
    return p.groupby(["round", "driver"])[PRACTICE_FEATURES].mean().reset_index()


def build(quali, races, penalties, podiums, cfg, practice=None):
    df = quali[["round", "race", "driver", "quali_s"]].merge(penalties, on=["round", "driver"], how="left")
    df["penalty"] = df.pop("places").fillna(0).astype(int)
    df["quali_pos"] = df.groupby("round")["quali_s"].rank(method="first").astype(int)
    df["grid"] = pd.concat([estimated_grid(g) for _, g in df.groupby("round")])
    pole = df.groupby("round")["quali_s"].transform("min")
    df["gap_pct"] = ((df["quali_s"] / pole - 1) * 100).clip(upper=cfg.gap_cap_pct)

    res = podiums.merge(races[["round", "race"]], on="race")
    finish = {(r.round, r.actual): r.position for r in res.itertuples()}
    repo = {(r.round, r.predicted): r.position for r in res.itertuples()}
    keys = list(zip(df["round"], df["driver"]))
    df["podium_pos"] = pd.array([finish.get(k) for k in keys], dtype="Int64")
    df["original_pick"] = pd.array([repo.get(k) for k in keys], dtype="Int64")
    known = df["round"].isin(res["round"])
    df["podium"] = df["podium_pos"].notna().astype(float).where(known)   # NaN = not raced yet
    if practice is not None:
        df = df.merge(practice_features(practice), on=["round", "driver"], how="left")
    return add_form(df, cfg.form_window)


def run(cfg):
    races, podiums, penalties = (pd.read_csv(cfg.bronze / f"{n}.csv")
                                 for n in ("races", "podiums", "penalties"))
    quali = pd.read_csv(cfg.silver / "qualifying.csv")
    path = cfg.bronze / "practice.csv"
    df = build(quali, races, penalties, podiums, cfg, pd.read_csv(path) if path.exists() else None)
    cfg.gold.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.gold / "features.csv", index=False)
    return {"rows": len(df), "drivers": int(df["driver"].nunique()), "features": features_in(df)}


def features_in(df):
    return FEATURES + [f for f in PRACTICE_FEATURES if f in df]
