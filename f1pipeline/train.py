"""Stage 4 - training and evaluation.

The original scripts trained on the average of their own input laps, so their MAE
measured how well the model could re-derive its inputs, not how well it called the
race. Here the target is the real one: did this driver finish on the podium?

Evaluation is walk-forward: race N is predicted by a model fitted on races before N.
"""
import json
import pickle

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .transform import features_in


def make_model(name, seed):
    if name == "logistic":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    if name == "xgboost":
        return XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05,
                             subsample=0.8, random_state=seed, n_jobs=1)
    raise ValueError(f"unknown model {name}")


def fit(df, name, cfg):
    known = df[df["podium"].notna()]
    return make_model(name, cfg.seed).fit(known[features_in(df)], known["podium"].astype(int))


def rank_race(race, scores):
    """Order one race by podium probability; grid position breaks ties."""
    out = race.assign(prob=scores).sort_values(["prob", "grid"], ascending=[False, True])
    return out.assign(rank=range(1, len(out) + 1))


def walk_forward(df, name, cfg):
    rounds = sorted(df["round"].unique())
    parts = []
    for r in rounds[cfg.min_train_races:]:
        race = df[df["round"] == r]
        model = fit(df[df["round"] < r], name, cfg)
        parts.append(rank_race(race, model.predict_proba(race[features_in(df)])[:, 1]))
    return pd.concat(parts, ignore_index=True)


def score(df, rank_col):
    """Compare a ranking's top three with the actual podium, race by race."""
    picks = df[(df[rank_col] <= 3) & df["podium"].notna()]
    n = picks["round"].nunique()
    winners = ((picks[rank_col] == 1) & (picks["podium_pos"] == 1).fillna(False)).sum()
    return {"races": int(n), "correct_picks": int(picks["podium"].sum()),
            "picks_per_race": round(float(picks["podium"].sum() / n), 3),
            "winners_called": int(winners)}


def run(cfg):
    df = pd.read_csv(cfg.gold / "features.csv", dtype={"podium_pos": "Int64", "original_pick": "Int64"})
    backtests = {m: walk_forward(df, m, cfg) for m in ("logistic", "xgboost")}
    champion = backtests[cfg.champion]
    # All four are scored on exactly the same races.
    metrics = {
        "champion": cfg.champion,
        "features": features_in(df),
        "logistic": score(backtests["logistic"], "rank"),
        "xgboost": score(backtests["xgboost"], "rank"),
        "original_scripts": score(champion.assign(o=champion["original_pick"].astype(float)), "o"),
        "grid_order": score(champion, "grid"),
    }
    cfg.build.mkdir(parents=True, exist_ok=True)
    champion.to_csv(cfg.build / "predictions.csv", index=False)
    (cfg.build / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (cfg.build / "model.pkl").write_bytes(pickle.dumps(fit(df, cfg.champion, cfg)))
    return {k: v["picks_per_race"] if isinstance(v, dict) else v for k, v in metrics.items()}
