"""Stage 4 - TRAIN: XGBoost regressor, race pace from one-lap pace.

Changes vs the legacy scripts (same model family and hyper-parameters):
  * Target is long-run race pace, not `fp_mean_best_lap` (which contained the
    qualifying lap it was predicting from - target leakage).
  * Error is measured with K-fold cross-validation over drivers instead of a
    3-driver test split, and compared with a naive baseline.
  * The model is serialised so the deploy step can ship and version it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

from .transform import FEATURES, TARGET


def build_model(params: dict, seed: int):
    return make_pipeline(
        SimpleImputer(strategy="mean"),
        XGBRegressor(n_estimators=params.get("n_estimators", 100),
                     learning_rate=params.get("learning_rate", 0.05),
                     max_depth=params.get("max_depth", 3),
                     random_state=seed, n_jobs=1))


def run(transformed: dict, race, settings: dict, out_dir: Path) -> dict:
    df = transformed["features"]
    train = df[df.has_target]
    X, y = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    seed = settings["model"]["random_state"]

    kf = KFold(n_splits=min(settings["model"]["cv_folds"], len(train)), shuffle=True, random_state=seed)
    oof, baseline = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in kf.split(X):
        m = build_model(race.model, seed).fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
        # naive baseline: qualifying time + the typical quali->race-pace gap
        gap = np.median(y[tr] - X[tr, 0])
        baseline[te] = X[te, 0] + gap

    model = build_model(race.model, seed).fit(X, y)
    importances = dict(zip(FEATURES, model[-1].feature_importances_.round(4).tolist()))

    out_dir.mkdir(parents=True, exist_ok=True)
    model[-1].save_model(out_dir / "model.json")
    metrics = {
        "train_rows": int(len(train)),
        "cv_mae_s": round(float(mean_absolute_error(y, oof)), 4),
        "baseline_mae_s": round(float(mean_absolute_error(y, baseline)), 4),
        "feature_importance": importances,
        "hyperparameters": race.model,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return {"model": model, "metrics": metrics}
