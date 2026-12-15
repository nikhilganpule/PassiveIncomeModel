"""Real market-intensity data: observed local revenue and competition, per county.

Sources (US Census, 2022, no key): Nonemployer Statistics (receipts + firms by NAICS) and
County Business Patterns (establishments). Outputs per county:
  laundry_idx / lodging_idx  observed revenue-per-firm relative to the national median
                             (shrunk toward a model prediction where few firms exist)
  carwash_sat / storage_sat / vending_sat   competitors per capita relative to the national median
A revenue model (laundry, lodging) is trained on real receipts and scored with state-grouped CV.
"""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import AREA_FEATURES, DATA_DIR, MARKET_FEATURES, ROOT, add_features

RAW = DATA_DIR / "raw"
MODEL_DIR = ROOT / "models"
MIN_FIRMS = 5            # nonemployer cells below this are too noisy to treat as observations
SHRINK_K = 8             # empirical-Bayes weight: n / (n + K)
REVENUE_TARGETS = {"laundry_idx": "81231", "lodging_idx": "7211"}      # NAICS (nonemployer)
CBP_SAT = {"carwash_sat": "811192", "storage_sat": "531130"}   # vending (454210) is too sparse in CBP


def _norm(naics: pd.Series) -> pd.Series:
    return naics.str.replace("-", "", regex=False).str.replace("/", "", regex=False)


def load_nonemployer() -> pd.DataFrame:
    d = pd.read_csv(zipfile.ZipFile(RAW / "nonemp.zip").open("nonemp22co.txt"), dtype=str)
    d["fips"] = d["ST"] + d["CTY"]
    d["code"] = _norm(d["NAICS"])
    d["firms"] = pd.to_numeric(d["ESTAB"], errors="coerce")
    d["rcpt"] = pd.to_numeric(d["RCPTOT"], errors="coerce") * 1000
    return d


def load_cbp_est() -> pd.DataFrame:
    with zipfile.ZipFile(RAW / "cbp.zip") as z:
        c = pd.read_csv(z.open(z.namelist()[0]), dtype=str, usecols=["fipstate", "fipscty", "naics", "est"])
    c["fips"] = c["fipstate"] + c["fipscty"]
    c["code"] = _norm(c["naics"])
    c["est"] = pd.to_numeric(c["est"], errors="coerce")
    return c


def load_permits(years=(2021, 2022, 2023)) -> pd.Series:
    """Average new housing units permitted per year, by county (Census Building Permits Survey)."""
    frames = []
    for y in years:
        d = pd.read_csv(RAW / f"permits{y}.txt", skiprows=3, header=None, dtype={1: str, 2: str},
                        usecols=[1, 2, 7, 10, 13, 16], names=None)
        d.columns = ["st", "cty", "u1", "u2", "u34", "u5"]
        d["fips"] = d["st"].str.strip() + d["cty"].str.strip()
        d["units"] = d[["u1", "u2", "u34", "u5"]].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        frames.append(d.set_index("fips")["units"])
    return pd.concat(frames, axis=1).mean(axis=1)


def _models():
    return {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                                                              min_samples_leaf=20, l2_regularization=5.0, random_state=0),
    }


def build_market(verbose=True) -> tuple[pd.DataFrame, dict]:
    areas = add_features(pd.read_csv(DATA_DIR / "areas.csv", dtype={"fips": str}))
    ne, cbp = load_nonemployer(), load_cbp_est()
    out = pd.DataFrame({"fips": areas["fips"]}).set_index("fips")
    X = areas.set_index("fips")[AREA_FEATURES]
    report: dict = {}

    for col, code in REVENUE_TARGETS.items():
        cell = ne[ne["code"] == code].set_index("fips")[["firms", "rcpt"]].dropna()
        cell = cell[cell["firms"] >= MIN_FIRMS]
        cell["y"] = np.log(cell["rcpt"] / cell["firms"])
        idx = cell.index.intersection(X.index)
        Xo, yo = X.loc[idx], cell.loc[idx, "y"]
        groups = areas.set_index("fips").loc[idx, "state"].to_numpy()
        res = {"n_counties": int(len(idx)), "median_receipts_per_firm": float(np.exp(yo.median()))}
        base = np.full(len(yo), yo.median())
        res["Median baseline"] = {"r2": float(r2_score(yo, base)), "mae": float(mean_absolute_error(yo, base)), "spearman": 0.0}
        best, best_r2, best_name = None, -9, ""
        for name, m in _models().items():
            p = cross_val_predict(m, Xo, yo, groups=groups, cv=GroupKFold(5))
            r = {"r2": float(r2_score(yo, p)), "mae": float(mean_absolute_error(yo, p)),
                 "spearman": float(spearmanr(yo, p).statistic)}
            res[name] = r
            if r["r2"] > best_r2:
                best, best_r2, best_name = m, r["r2"], name
        res["best"] = best_name
        best.fit(Xo, yo)
        pred = pd.Series(best.predict(X), index=X.index)
        center = float(yo.median())
        n = cell["firms"].reindex(X.index)
        obs = cell["y"].reindex(X.index)
        w = (n / (n + SHRINK_K)).fillna(0.0)
        blend = w * obs.fillna(0) + (1 - w) * pred
        out[col] = np.exp(blend - center).clip(0.3, 3.0)
        report[col] = res
        if verbose:
            print(col, {k: (round(v["r2"], 3) if isinstance(v, dict) else v) for k, v in res.items()})

    pop = areas.set_index("fips")["pop"]
    for col, code in CBP_SAT.items():
        est = cbp[cbp["code"] == code].groupby("fips")["est"].sum().reindex(X.index).fillna(0)
        per10k = est / pop * 1e4
        med = float(per10k[per10k > 0].median())
        out[col] = ((per10k + 0.1 * med) / (1.1 * med)).clip(0.2, 4.0)
        report[col] = {"median_per_10k": med, "counties_with_zero": int((est == 0).sum())}
    permits = load_permits().reindex(X.index).fillna(0)
    per_k = permits / pop * 1000
    med = float(per_k[per_k > 0].median())
    out["supply_idx"] = ((per_k + 0.1 * med) / (1.1 * med)).clip(0.2, 4.0)
    report["supply_idx"] = {"median_units_per_1000": med, "counties_with_zero": int((permits == 0).sum())}
    return out.reset_index(), report


def main(verbose=True):
    market, report = build_market(verbose)
    market.to_csv(DATA_DIR / "market.csv", index=False)
    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / "market_report.json").write_text(json.dumps(report, indent=2))
    if verbose:
        print(market[MARKET_FEATURES].describe().loc[["min", "50%", "max"]].round(2).to_string())
    return report


if __name__ == "__main__":
    main()
