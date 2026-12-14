"""Train and compare several regressors; save the most accurate one.

Cross-validation is grouped by parent area, so a model is always scored on areas
it has never seen (a fair test of "predict a new place").
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .businesses import CATALOG
from .data import ROOT
from .simulate import build_training_set

MODEL_DIR = ROOT / "models"


def candidates():
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=80, min_samples_leaf=10, n_jobs=-1, random_state=0),
        "Extra Trees": ExtraTreesRegressor(n_estimators=80, min_samples_leaf=10, n_jobs=-1, random_state=0),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, max_depth=4, subsample=0.8, random_state=0),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=0),
    }


def score(y, p):
    return {"r2": float(r2_score(y, p)), "mae": float(mean_absolute_error(y, p)),
            "rmse": float(root_mean_squared_error(y, p))}


def main(seed_path=None, verbose=True):
    from .data import load_areas
    areas = load_areas()
    # Train on at most ~250 real areas so training stays quick even with the 3,100-county build.
    if len(areas) > 250:
        top = areas.nlargest(60, "pop")
        areas = pd.concat([top, areas.drop(top.index).sample(190, random_state=0)])
    areas = areas.reset_index(drop=True)
    X, y, yc, g = build_training_set(areas, n_per_seed=8)
    if verbose:
        print(f"training rows: {len(X):,}  features: {X.shape[1]}  parent areas: {len(set(g))}")

    # Noise ceiling: even a perfect model cannot predict the random outcome noise.
    ceiling = score(y, yc)
    if verbose:
        print(f"noise ceiling (perfect model) R2={ceiling['r2']:.3f} MAE={ceiling['mae']:.4f}")

    gkf = GroupKFold(n_splits=5)
    results, oof = {}, {}
    for name, model in candidates().items():
        t = time.time()
        pred = cross_val_predict(model, X, y, groups=g, cv=gkf, n_jobs=1)
        results[name] = {**score(y, pred), "r2_expected": score(yc, pred)["r2"],
                          "mae_expected": score(yc, pred)["mae"], "seconds": round(time.time() - t, 1)}
        oof[name] = pred
        if verbose:
            print(f"{name:22s} R2(noisy)={results[name]['r2']:.3f} R2(expected)={results[name]['r2_expected']:.3f}  MAE={results[name]['mae']:.4f}  ({results[name]['seconds']}s)")

    best_name = max(results, key=lambda k: results[k]["r2_expected"])
    if verbose:
        print("best before tuning:", best_name)

    # Tune the best model family (only tree/boosting families have meaningful knobs).
    tuned = None
    grids = {
        "HistGradientBoosting": {"learning_rate": [0.04, 0.06, 0.1], "max_leaf_nodes": [31, 63, 127],
                                 "min_samples_leaf": [10, 20, 40], "l2_regularization": [0, 0.1, 1.0],
                                 "max_iter": [400, 700]},
        "Gradient Boosting": {"n_estimators": [150, 250], "max_depth": [4, 5, 6], "learning_rate": [0.05, 0.1]},
        "Random Forest": {"min_samples_leaf": [10, 20, 40], "max_features": [0.5, 0.8, 1.0]},
        "Extra Trees": {"min_samples_leaf": [10, 20, 40], "max_features": [0.5, 0.8, 1.0]},
    }
    if best_name in grids:
        search = RandomizedSearchCV(candidates()[best_name], grids[best_name], n_iter=8, cv=GroupKFold(3),
                                    scoring="r2", random_state=0, n_jobs=1)
        search.fit(X, y, groups=g)
        tuned = search.best_estimator_
        pred = cross_val_predict(tuned, X, y, groups=g, cv=gkf)
        tuned_scores = score(y, pred)
        results[f"{best_name} (tuned)"] = {**tuned_scores, "r2_expected": score(yc, pred)["r2"],
                                           "mae_expected": score(yc, pred)["mae"], "seconds": 0.0, "params": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in search.best_params_.items()}}
        oof[f"{best_name} (tuned)"] = pred
        if verbose:
            print(f"{best_name} (tuned): R2(noisy)={tuned_scores['r2']:.3f} R2(expected)={results[f'{best_name} (tuned)']['r2_expected']:.3f}")

    final_name = max(results, key=lambda k: results[k]["r2_expected"])
    final = tuned if final_name.endswith("(tuned)") else candidates()[final_name]
    final.fit(X, y)

    # Split-conformal 80% intervals per business from out-of-fold residuals (vs noisy outcomes).
    # Calibrate on half the parent areas, check coverage on the other half.
    resid = y.to_numpy() - oof[final_name]
    half = (g % 2) == 0
    q80, coverage = {}, {}
    for b in CATALOG:
        m = X[f"biz_{b.key}"].to_numpy() == 1
        if not m.any():
            q80[b.key] = 0.05
            continue
        cal, test = m & half, m & ~half
        q = float(np.quantile(np.abs(resid[cal]), 0.8))
        q80[b.key] = float(np.quantile(np.abs(resid[m]), 0.8))      # production: all folds
        coverage[b.key] = float(np.mean(np.abs(resid[test]) <= q))
    if verbose:
        print("conformal coverage (target 0.80):", {k: round(v, 2) for k, v in coverage.items()})

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": final, "columns": list(X.columns), "name": final_name, "q80": q80},
                MODEL_DIR / "roi_model.joblib", compress=3)
    report = {"best": final_name, "noise_ceiling": ceiling, "rows": int(len(X)), "results": results, "q80": q80, "coverage": coverage,
              "target": "annual net ROI on total capital (fraction)"}
    (MODEL_DIR / "model_report.json").write_text(json.dumps(report, indent=2))
    if verbose:
        print("saved ->", MODEL_DIR, "| best:", final_name)
    return report


if __name__ == "__main__":
    main()
