"""Real-data models built on Zillow history: rental ROI, and rent / home-value forecasts.

Rental label = *realised* 36-month levered return on a financed rental, computed from actual
monthly rents (ZORI), actual prices (ZHVI) and the actual mortgage rate (Freddie Mac) at purchase.
Features are known at purchase time only. Evaluation is purged walk-forward: every test fold is
scored by a model trained on data whose outcomes ended before the fold began.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import DATA_DIR, ROOT, add_features
from .simulate import CLOSING, LTV, payment_factor

HORIZON = 36
EXPENSE_RATIO = 0.40        # taxes, insurance, maintenance, vacancy, management
SALE_COST = 0.06
STATIC = ["log_pop", "log_density", "log_income", "median_age", "tourism"]
REL_SRC = ["gross_yield", "rent_g12", "val_g12", "rent_g24", "val_g24", "price_to_income_t"]
# Dynamic features are expressed relative to the national cross-section at the same date, so the
# model learns "which counties beat the average" and is not thrown by macro regime shifts.
FEATURES = STATIC + [c + "_x" for c in REL_SRC]
MODEL_DIR = ROOT / "models"


def load_inputs():
    areas = add_features(pd.read_csv(DATA_DIR / "areas.csv", dtype={"fips": str})).set_index("fips")
    zhvi = pd.read_pickle(DATA_DIR / "zhvi.pkl")
    zori = pd.read_pickle(DATA_DIR / "zori.pkl")
    rates = pd.read_pickle(DATA_DIR / "rates.pkl")["rate"]
    common = zori.index.intersection(zhvi.index).intersection(areas.index)
    months = zori.columns
    zv = zhvi.loc[common].reindex(columns=zhvi.columns)
    return areas.loc[common], zv, zori.loc[common], rates, months


def _col(df: pd.DataFrame, months, i: int) -> np.ndarray:
    return df[months[i]].to_numpy(dtype=float)


def snapshot(areas, zv, zori, rates, months, i, rate_override=None) -> pd.DataFrame:
    """Features for every county as of month index i of `months`."""
    m = months[i]
    V0, R0 = _col(zv, months, i), _col(zori, months, i)
    V12, R12 = _col(zv, months, i - 12), _col(zori, months, i - 12)
    V24, R24 = _col(zv, months, i - 24), _col(zori, months, i - 24)
    rate = rate_override if rate_override is not None else float(rates.get(m, rates.iloc[-1]))
    f = pd.DataFrame(index=areas.index)
    for c in STATIC:
        f[c] = areas[c].to_numpy()
    f["gross_yield"] = R0 * 12 / V0
    f["rent_g12"], f["val_g12"] = R0 / R12 - 1, V0 / V12 - 1
    f["rent_g24"], f["val_g24"] = (R0 / R24) ** 0.5 - 1, (V0 / V24) ** 0.5 - 1
    f["rate"] = rate
    f["price_to_income_t"] = V0 / areas["median_income"].to_numpy()
    f["V0"], f["R0"] = V0, R0
    for c in REL_SRC:
        f[c + "_x"] = f[c] - f[c].mean()
    return f


def realised_label(zv, zori, months, i, f: pd.DataFrame, horizon=HORIZON) -> np.ndarray:
    """Average annual levered ROI actually earned buying at month i and selling at i+horizon."""
    V0 = f["V0"].to_numpy(); rate = f["rate"].to_numpy()
    rents = np.stack([_col(zori, months, i + k) for k in range(1, horizon + 1)], axis=1)
    pay = LTV * V0 * payment_factor(rate) / 12
    cashflow = ((1 - EXPENSE_RATIO) * rents - pay[:, None]).sum(axis=1)
    r = rate / 12
    bal = LTV * V0 * ((1 + r) ** 360 - (1 + r) ** horizon) / ((1 + r) ** 360 - 1)
    sale = _col(zv, months, i + horizon) * (1 - SALE_COST)
    down = (1 - LTV + CLOSING) * V0
    return (cashflow + sale - bal - down) / down / (horizon / 12)


def baseline_trailing(f: pd.DataFrame, horizon=HORIZON) -> np.ndarray:
    """Naive investor: assume next 3 years repeat the trailing 12-month growth."""
    V0, R0, rate = f["V0"].to_numpy(), f["R0"].to_numpy(), f["rate"].to_numpy()
    g_r, g_v = np.clip(f["rent_g12"], -0.1, 0.2).to_numpy(), np.clip(f["val_g12"], -0.1, 0.2).to_numpy()
    rents = R0[:, None] * (1 + g_r[:, None]) ** (np.arange(1, horizon + 1)[None, :] / 12)
    pay = LTV * V0 * payment_factor(rate) / 12
    cashflow = ((1 - EXPENSE_RATIO) * rents - pay[:, None]).sum(axis=1)
    r = rate / 12
    bal = LTV * V0 * ((1 + r) ** 360 - (1 + r) ** horizon) / ((1 + r) ** 360 - 1)
    sale = V0 * (1 + g_v) ** (horizon / 12) * (1 - SALE_COST)
    down = (1 - LTV + CLOSING) * V0
    return (cashflow + sale - bal - down) / down / (horizon / 12)


def build_panel(areas, zv, zori, rates, months, step=1):
    T = len(months)
    rows = []
    for i in range(24, T - HORIZON, step):
        f = snapshot(areas, zv, zori, rates, months, i)
        f["roi_abs"] = realised_label(zv, zori, months, i, f)
        f["base_trailing"] = baseline_trailing(f)
        f["macro_roi"] = f["roi_abs"].mean()
        f["roi"] = f["roi_abs"] - f["roi_abs"].mean()                   # relative edge (target)
        f["base_trailing"] = f["base_trailing"] - f["base_trailing"].mean()
        fwd = i + 12 < T
        rf = (_col(zori, months, i + 12) / f["R0"].to_numpy() - 1) if fwd else np.full(len(f), np.nan)
        vf = (_col(zv, months, i + 12) / f["V0"].to_numpy() - 1) if fwd else np.full(len(f), np.nan)
        f["rent_fwd12"], f["val_fwd12"] = rf - np.nanmean(rf) if fwd else rf, vf - np.nanmean(vf) if fwd else vf
        f["rent_g12_base"], f["val_g12_base"] = f["rent_g12_x"], f["val_g12_x"]
        f["t0"], f["i"] = months[i], i
        rows.append(f.reset_index())
    return pd.concat(rows, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["roi"])


def _models():
    return {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=300.0)),
        "Extra Trees": ExtraTreesRegressor(n_estimators=150, min_samples_leaf=150, max_features=0.5, n_jobs=-1, random_state=0),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=80, learning_rate=0.03, max_leaf_nodes=8,
                                                                min_samples_leaf=300, l2_regularization=10.0, random_state=0),
    }


def _metrics(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    top = p >= np.quantile(p, 0.9) if np.ptp(p) > 0 else np.zeros(len(p), bool)
    return {"r2": float(r2_score(y, p)), "mae": float(mean_absolute_error(y, p)),
            "spearman": float(spearmanr(y, p).statistic) if np.ptp(p) > 0 else 0.0,
            "top_decile": float(y[top].mean()) if top.any() else 0.0}


def walk_forward(panel: pd.DataFrame, target="roi", baseline="base_trailing", test_years=(2020, 2021, 2022, 2023),
                 horizon=HORIZON):
    """Purged expanding-window evaluation. Returns (per-fold table, pooled results, residuals)."""
    panel = panel.dropna(subset=[target])
    years = pd.PeriodIndex(panel["t0"]).year
    cols = FEATURES
    out, resid = [], {}
    for y in test_years:
        start = pd.Period(f"{y}-01", "M")
        cutoff = start - horizon                        # training outcomes must end before test begins
        tr = panel[pd.PeriodIndex(panel["t0"]) <= cutoff]
        te = panel[years == y]
        if len(tr) < 500 or len(te) < 100:
            continue
        row = {"fold": y, "train_rows": len(tr), "test_rows": len(te)}
        row["Mean (train)"] = _metrics(te[target], np.full(len(te), tr[target].mean()))
        if baseline in te:
            row["Naive trailing-growth"] = _metrics(te[target], te[baseline])
        for name, m in _models().items():
            m.fit(tr[cols], tr[target])
            p = m.predict(te[cols])
            row[name] = _metrics(te[target], p)
            resid.setdefault(name, []).append(te[target].to_numpy() - p)
        out.append(row)
    return out, {k: np.concatenate(v) for k, v in resid.items()}


def conformal_q(residuals: np.ndarray, level=0.8) -> float:
    n = len(residuals)
    k = min(int(np.ceil((n + 1) * level)), n)
    return float(np.sort(np.abs(residuals))[k - 1])


def main(verbose=True):
    areas, zv, zori, rates, months = load_inputs()
    panel = build_panel(areas, zv, zori, rates, months)
    if verbose:
        print("panel rows:", len(panel), "| months", panel["t0"].min(), "->", panel["t0"].max(),
              "| mean realised ROI/yr: %.3f" % panel["roi"].mean())
    report = {"panel_rows": int(len(panel)), "horizon_months": HORIZON}

    folds, resid = walk_forward(panel, "roi", "base_trailing")
    report["rental_folds"] = folds
    names = ["Mean (train)", "Naive trailing-growth", *_models().keys()]
    pooled = {}
    for n in names:
        vals = [f[n] for f in folds if n in f]
        w = np.array([f["test_rows"] for f in folds if n in f], dtype=float)
        pooled[n] = {k: float(np.average([v[k] for v in vals], weights=w)) for k in ("r2", "mae", "spearman", "top_decile")}
    report["rental_pooled"] = pooled
    best = max(_models(), key=lambda n: pooled[n]["spearman"] + pooled[n]["r2"])
    report["rental_best"] = best
    if verbose:
        for n in names:
            print(f"{n:24s} R2={pooled[n]['r2']:.3f} MAE={pooled[n]['mae']:.4f} Spearman={pooled[n]['spearman']:.3f} TopDecile={pooled[n]['top_decile']:+.3f}")
        print("best rental model:", best)

    # Conformal interval: calibrate on all earlier folds' residuals, check coverage on the last fold.
    r_best = resid[best]
    n_last = folds[-1]["test_rows"]
    q_cal = conformal_q(r_best[:-n_last])
    cov = float(np.mean(np.abs(r_best[-n_last:]) <= q_cal))
    q_all = conformal_q(r_best)
    report["rental_conformal"] = {"q80_calibration": q_cal, "coverage_last_fold": cov, "q80_production": q_all}
    if verbose:
        print(f"conformal 80%: calibration q={q_cal:.3f}  coverage on last fold={cov:.2%}")

    # Final rental model on every row with a realised outcome.
    final = _models()[best].fit(panel[FEATURES], panel["roi"])
    joblib.dump({"model": final, "features": FEATURES, "q80": q_all, "name": best, "macro_roi_by_t0": panel.groupby("t0")["macro_roi"].first().astype(float).to_dict()}, MODEL_DIR / "rental_model.joblib")

    # ---- Forecasts: 12-month forward rent and home-value growth
    fc_report = {}
    fc_models = {}
    for tgt, trailing in (("rent_fwd12", "rent_g12"), ("val_fwd12", "val_g12")):
        sub = panel.dropna(subset=[tgt]).copy()
        sub["base"] = sub[trailing + "_x"]
        flds, res = walk_forward(sub, tgt, "base", test_years=(2020, 2021, 2022, 2023), horizon=12)
        pooled = {}
        for n in ["Mean (train)", "Naive trailing-growth", "HistGradientBoosting", "Ridge"]:
            vals = [f[n] for f in flds if n in f]
            w = np.array([f["test_rows"] for f in flds if n in f], dtype=float)
            pooled[n] = {k: float(np.average([v[k] for v in vals], weights=w)) for k in ("r2", "mae", "spearman", "top_decile")}
        m = _models()["HistGradientBoosting"].fit(sub[FEATURES], sub[tgt])
        useful = pooled["HistGradientBoosting"]["r2"] > 0          # must beat the plain average out-of-time
        fc_models[tgt] = {"model": m, "q80": conformal_q(res["HistGradientBoosting"]), "useful": bool(useful)}
        fc_report[tgt] = {"pooled": pooled, "folds": flds, "q80": fc_models[tgt]["q80"]}
        if verbose:
            print(tgt, {k: round(v["r2"], 3) for k, v in pooled.items()})
    joblib.dump({"models": fc_models, "features": FEATURES}, MODEL_DIR / "forecast_model.joblib")
    report["forecast"] = fc_report

    # ---- Current predictions for every county (latest month)
    i = len(months) - 1
    cur = snapshot(areas, zv, zori, rates, months, i, rate_override=float(rates.iloc[-1]))
    cur["rental_rel_pred"] = final.predict(cur[FEATURES])
    cur["rent_growth_rel_fc"] = fc_models["rent_fwd12"]["model"].predict(cur[FEATURES]) if fc_models["rent_fwd12"]["useful"] else 0.0
    cur["value_growth_rel_fc"] = fc_models["val_fwd12"]["model"].predict(cur[FEATURES]) if fc_models["val_fwd12"]["useful"] else 0.0
    cur.reset_index().rename(columns={"index": "fips"}).to_csv(DATA_DIR / "current_realdata.csv", index=False)
    report["macro_roi_history"] = {"mean": float(panel["macro_roi"].mean()), "std": float(panel.groupby("t0")["macro_roi"].first().std())}
    report["asof"] = str(months[i]); report["rate_asof"] = float(rates.iloc[-1])
    (MODEL_DIR / "realdata_report.json").write_text(json.dumps(report, indent=2, default=float))
    if verbose:
        print("as of", months[i], "| counties scored:", len(cur))
    return report


if __name__ == "__main__":
    main()
