"""Prediction, stress testing, explanation and similarity on top of the trained models."""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import requests

from .businesses import BY_KEY, CATALOG, closure_rate, evidence
from .data import DATA_DIR, ROOT, add_features, load_areas, load_places
from .simulate import DEFAULT_RATE, model_row_features, realised_roi, unit_economics

MODEL_DIR = ROOT / "models"
FREDDIE_URL = "https://www.freddiemac.com/pmms/docs/PMMS_history.csv"

FEATURE_LABELS = {
    "log_pop": "county population", "log_density": "population density", "log_income": "median household income",
    "log_rent": "typical rent", "log_home_value": "home prices", "gross_yield": "rent-to-price ratio",
    "price_to_income": "home price vs income", "pop_growth_pct": "recent population growth",
    "median_age": "median age", "tourism": "tourism activity", "mortgage_rate": "mortgage rates",
    "log_capital": "size of your capital", "log_cap_ratio": "capital vs. cost of one unit",
    "gross_yield_x": "rent-to-price ratio (vs. national)", "rent_g12_x": "recent rent growth (vs. national)",
    "val_g12_x": "recent price growth (vs. national)", "rent_g24_x": "2-year rent growth (vs. national)",
    "val_g24_x": "2-year price growth (vs. national)", "price_to_income_t_x": "home price vs income (vs. national)",
}
SIMILARITY_FEATURES = ["log_pop", "log_density", "log_income", "log_rent", "log_home_value", "gross_yield",
                       "pop_growth_pct", "median_age", "tourism"]
MACRO = {"rent_growth": 0.030, "value_growth": 0.035}     # long-run assumptions for projections


@dataclass
class Resources:
    areas: pd.DataFrame            # county features (add_features applied), indexed by position
    real: pd.DataFrame             # current_realdata.csv indexed by fips
    places: pd.DataFrame
    bundle: dict                   # general ROI model
    rental: dict                   # real-data relative rental model
    report: dict
    real_report: dict
    rate_now: float
    macro_rental: float


def _read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def fetch_live_rate(timeout=6) -> tuple[float, str]:
    """Latest Freddie Mac 30-year rate. Falls back to the stored history if offline."""
    try:
        r = requests.get(FREDDIE_URL, timeout=timeout)
        r.raise_for_status()
        df = pd.read_csv(pd.io.common.StringIO(r.text), usecols=["date", "pmms30"]).dropna()
        return float(df["pmms30"].iloc[-1]) / 100, f"live (week of {df['date'].iloc[-1]})"
    except Exception:
        stored = pd.read_pickle(DATA_DIR / "rates.pkl")["rate"]
        return float(stored.iloc[-1]), f"stored ({stored.index[-1]})"


def macro_rental_roi(areas: pd.DataFrame, rate: float) -> float:
    """National typical unit ROI for a financed rental under neutral (2.5%) appreciation."""
    flat = areas.copy()
    flat["pop_growth_pct"] = 0.0
    _, roi = unit_economics(BY_KEY["rental"], flat, rate=rate)
    return float(np.median(roi))


def load_resources(rate: float | None = None) -> Resources:
    areas = add_features(load_areas()).reset_index(drop=True)
    real_path = DATA_DIR / "current_realdata.csv"
    real = pd.read_csv(real_path, dtype={"fips": str}).set_index("fips") if real_path.exists() else pd.DataFrame()
    rate = DEFAULT_RATE if rate is None else rate
    return Resources(
        areas=areas, real=real, places=load_places(),
        bundle=joblib.load(MODEL_DIR / "roi_model.joblib"),
        rental=joblib.load(MODEL_DIR / "rental_model.joblib"),
        report=_read_json(MODEL_DIR / "model_report.json"),
        real_report=_read_json(MODEL_DIR / "realdata_report.json"),
        rate_now=rate, macro_rental=macro_rental_roi(areas, rate))


def area_frame(res: Resources, rows: pd.DataFrame | pd.Series, rate: float) -> pd.DataFrame:
    df = rows.to_frame().T if isinstance(rows, pd.Series) else rows.copy()
    for c in ["pop", "median_income", "median_rent", "median_home_value", "pop_growth_pct", "median_age",
              "tourism", "density"]:
        df[c] = pd.to_numeric(df[c])
    df = add_features(df).reset_index(drop=True)
    df["mortgage_rate"] = rate
    rel = res.real["rental_rel_pred"].reindex(df["fips"].astype(str)).to_numpy() if len(res.real) else np.nan
    df["rental_rel"] = np.nan_to_num(rel, nan=0.0)
    df["has_real"] = ~np.isnan(rel) if len(res.real) else False
    return df


def predict_roi(res: Resources, af: pd.DataFrame, biz, capital, rate: float):
    """ROI on total capital for each row of `af`. Returns dict of arrays."""
    cap = np.broadcast_to(np.asarray(capital, dtype=float), (len(af),)).copy()
    cost, unit_f = unit_economics(biz, af, rate=rate)
    if biz.key == "rental":
        unit_roi = np.clip(res.macro_rental + af["rental_rel"].to_numpy(), -0.5, 0.6)
        roi, feasible, units = realised_roi(biz, cost, unit_roi, cap, None)
        q = np.full(len(af), res.real_report.get("rental_conformal", {}).get("q80_production", 0.14))
        q = q * np.where(af["has_real"].to_numpy(), 1.0, 1.4)       # wider when no county history
        return {"roi": roi, "feasible": feasible, "units": units, "unit_cost": cost, "q": q}
    X = model_row_features(af, biz, cap)[res.bundle["columns"]]
    pred = res.bundle["model"].predict(X)
    _, feasible, units = realised_roi(biz, cost, unit_f, cap, None)
    q = np.full(len(af), res.bundle["q80"].get(biz.key, 0.08))
    return {"roi": pred, "feasible": feasible, "units": units, "unit_cost": cost, "q": q}


def year_profits(roi: float, capital: float, ramp_months: int, years=5, growth=0.02) -> list[float]:
    steady = capital * roi
    y1 = steady * (1 - min(0.8, 0.8 * ramp_months / 12))
    out = [y1]
    for k in range(1, years):
        out.append(steady * (1 + growth) ** k)
    return out


def recommend(res: Resources, area: pd.Series, capital: float, rate: float, max_hours: float = 40,
              max_risk: float = 1.0) -> pd.DataFrame:
    af = area_frame(res, area, rate)
    rows = []
    for biz in CATALOG:
        p = predict_roi(res, af, biz, capital, rate)
        if not p["feasible"][0]:
            continue
        roi, q = float(p["roi"][0]), float(p["q"][0])
        profits = year_profits(roi, capital, biz.ramp_months)
        cum = float(np.sum(profits))
        rows.append({
            "key": biz.key, "Business": biz.name, "Type": biz.category,
            "ROI": roi, "ROI low": roi - q, "ROI high": roi + q,
            "Annual profit": capital * roi, "Year-1 profit": profits[0], "5-yr profit": cum,
            "Units": int(p["units"][0]), "Min capital": float(p["unit_cost"][0]),
            "Evidence": evidence(biz), "Risk": biz.risk, "Hours/wk": biz.hours_per_week, "Ramp (mo)": biz.ramp_months,
            "Conservative ROI": roi - q,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[(df["Hours/wk"] <= max_hours) & (df["Risk"] <= max_risk)]
    return df.sort_values("Conservative ROI", ascending=False).reset_index(drop=True)


def predict_all_counties(res: Resources, biz, capital: float, rate: float) -> pd.DataFrame:
    af = area_frame(res, res.areas, rate)
    p = predict_roi(res, af, biz, capital, rate)
    out = af[["fips", "label", "state", "pop"]].copy()
    out["ROI"] = p["roi"]
    out["feasible"] = p["feasible"]
    return out


# ---------------------------------------------------------------- Monte Carlo
SCENARIOS = {
    "Base case": dict(rate=0.0, growth=0.0, vacancy=0.0, demand=0.0),
    "Rates +2 pts": dict(rate=0.02, growth=-0.01, vacancy=0.0, demand=0.01),
    "Recession": dict(rate=-0.01, growth=-0.06, vacancy=0.08, demand=0.10),
    "Boom": dict(rate=-0.015, growth=0.05, vacancy=0.0, demand=-0.04),
}


def _shifted(res, biz, af, capital, rate, d_rate, growth, vacancy, demand, rng=None):
    a2 = af.copy()
    cost, unit = unit_economics(biz, a2, rate=rate + d_rate, growth_shock=growth, vacancy_shock=vacancy,
                                demand_shock=demand)
    cap = np.broadcast_to(np.asarray(capital, dtype=float), unit.shape)
    roi, _, _ = realised_roi(biz, cost, unit, cap, rng)
    return roi


def scenario_table(res: Resources, area: pd.Series, biz_key: str, capital: float, rate: float) -> pd.DataFrame:
    biz = BY_KEY[biz_key]
    af = area_frame(res, area, rate)
    pred = float(predict_roi(res, af, biz, capital, rate)["roi"][0])
    base = _shifted(res, biz, af, capital, rate, 0, 0, 0, 0)[0]
    rows = []
    for name, s in SCENARIOS.items():
        roi = pred + _shifted(res, biz, af, capital, rate, s["rate"], s["growth"], s["vacancy"], s["demand"])[0] - base
        rows.append({"Scenario": name, "ROI": roi, "Annual profit": roi * capital})
    return pd.DataFrame(rows)


def monte_carlo(res: Resources, area: pd.Series, biz_key: str, capital: float, rate: float,
                n: int = 4000, seed: int = 0, rate_vol=0.01, growth_vol=0.025, recession_prob=0.15,
                closure_loss: float = 0.4) -> dict:
    """ML prediction as the centre, perturbed by random macro scenarios and business noise."""
    rng = np.random.default_rng(seed)
    biz = BY_KEY[biz_key]
    af = area_frame(res, area, rate)
    af_n = pd.concat([af] * n, ignore_index=True)
    pred = float(predict_roi(res, af, biz, capital, rate)["roi"][0])
    base = _shifted(res, biz, af, capital, rate, 0, 0, 0, 0)[0]
    d_rate = rng.normal(0, rate_vol, n)
    rec = rng.random(n) < recession_prob
    growth = rng.normal(0, growth_vol, n) - rec * rng.uniform(0.02, 0.08, n)
    vacancy = np.abs(rng.normal(0, 0.03, n)) + rec * rng.uniform(0.03, 0.10, n)
    demand = rec * rng.uniform(0.04, 0.14, n)
    cost, unit = unit_economics(biz, af_n, rate=rate + d_rate, growth_shock=growth, vacancy_shock=vacancy,
                                demand_shock=demand)
    roi_s, _, units = realised_roi(biz, cost, unit, np.full(n, capital), rng)
    total = pred + roi_s - base
    # Observed closure risk (Census BDS, sector-level): each year an operating business closes with that
    # probability and loses `closure_loss` of the capital deployed in it (assumption: partial asset recovery).
    p_close = closure_rate(biz) if biz.category in ("Operating", "Digital") else None
    if p_close:
        invested = np.minimum(units * cost / capital, 1.0)
        total = total - (rng.random(n) < p_close) * closure_loss * invested
    total = np.clip(total, -0.9, 2.0)
    cum5 = capital * total * 5
    return {"roi": total, "p_loss": float((total < 0).mean()), "p10": float(np.quantile(total, 0.1)),
            "p50": float(np.quantile(total, 0.5)), "p90": float(np.quantile(total, 0.9)),
            "mean": float(total.mean()), "cum5": cum5, "closure_rate": p_close, "p_loss_5y": float((cum5 < 0).mean())}


def break_even_rate(res: Resources, area: pd.Series, biz_key: str, capital: float, rate: float) -> float | None:
    """Mortgage rate at which a rate-sensitive business hits 0% ROI (None if not rate-sensitive)."""
    if biz_key not in ("rental", "str"):
        return None
    biz = BY_KEY[biz_key]
    af = area_frame(res, area, rate)
    pred = float(predict_roi(res, af, biz, capital, rate)["roi"][0])
    base = _shifted(res, biz, af, capital, rate, 0, 0, 0, 0)[0]
    grid = np.linspace(0.02, 0.16, 71)
    vals = np.array([pred + _shifted(res, biz, af, capital, g, 0, 0, 0, 0)[0] - base for g in grid])
    if vals[0] < 0:
        return float(grid[0])
    if vals[-1] > 0:
        return None
    k = int(np.argmax(vals < 0))
    return float(np.interp(0, [vals[k], vals[k - 1]], [grid[k], grid[k - 1]]))


# ---------------------------------------------------------------- explanations (SHAP)
_EXPLAINERS: dict = {}


def explain(res: Resources, area: pd.Series, biz_key: str, capital: float, rate: float, top=5):
    """Top drivers of the prediction as (label, ROI-points contribution), via SHAP."""
    import shap

    biz = BY_KEY[biz_key]
    af = area_frame(res, area, rate)
    if biz.key == "rental":
        if not af["has_real"].iloc[0]:
            return []
        model, cols = res.rental["model"], res.rental["features"]
        rd = res.real.loc[[str(af["fips"].iloc[0])], cols]
        X, key = rd, "rental"
    else:
        model, cols = res.bundle["model"], res.bundle["columns"]
        X, key = model_row_features(af, biz, capital)[cols], "general"
    if key not in _EXPLAINERS:
        _EXPLAINERS[key] = shap.TreeExplainer(model)
    sv = _EXPLAINERS[key].shap_values(X)
    contrib = pd.Series(np.asarray(sv).reshape(-1)[: len(cols)], index=cols)
    contrib = contrib[~contrib.index.str.startswith("biz_")]
    contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:top]
    return [(FEATURE_LABELS.get(k, k), float(v)) for k, v in contrib.items()]


# ---------------------------------------------------------------- similar areas
def similar_areas(res: Resources, area: pd.Series, k=5) -> pd.DataFrame:
    A = res.areas
    cols = SIMILARITY_FEATURES
    z = (A[cols] - A[cols].mean()) / A[cols].std()
    a = add_features(area.to_frame().T.assign(**{c: pd.to_numeric(area[c]) for c in
                     ["pop", "median_income", "median_rent", "median_home_value", "pop_growth_pct",
                      "median_age", "tourism", "density"]}))
    za = (a[cols].astype(float) - A[cols].mean()) / A[cols].std()
    d = np.sqrt(((z.to_numpy() - za.to_numpy()) ** 2).sum(axis=1))
    out = A.assign(distance=d)
    out = out[out["fips"] != str(area.get("fips"))].nsmallest(k, "distance")
    return out[["label", "pop", "median_income", "median_rent", "median_home_value", "distance"]]


# ---------------------------------------------------------------- narrative helpers
def area_notes(a: pd.Series, biz_key: str, rate: float) -> list[str]:
    y = float(a["median_rent"]) * 12 / float(a["median_home_value"])
    pti = float(a["median_home_value"]) / float(a["median_income"])
    notes = []
    if biz_key in ("rental", "str", "reit"):
        notes.append(f"Rent-to-price ratio here is {y:.1%} (price is {pti:.1f}x local income); at a "
                     f"{rate:.1%} mortgage, a ratio under ~7% usually means thin or negative cash flow.")
    sp = float(a.get("supply_idx", 1.0) or 1.0)
    if biz_key in ("rental", "storage", "str") and sp > 1.5:
        notes.append(f"New-housing permits here run {sp:.1f}x the national median, so expect more competition from new supply.")
    if biz_key in ("rental", "storage", "str") and sp < 0.6:
        notes.append("Little new housing is being permitted, which limits future competition for existing properties.")
    if biz_key == "rental" and float(a["pop_growth_pct"]) > 4:
        notes.append(f"Population grew {a['pop_growth_pct']:.1f}% since 2020, so rent growth tailwinds are likely.")
    if biz_key == "str":
        t = float(a["tourism"])
        notes.append("Visitor economy index: %.0f/100 (%s)." % (t * 100, "strong demand" if t > 0.7 else
                     "moderate demand" if t > 0.4 else "weak demand, so stress-test occupancy first"))
    if biz_key in ("vending", "laundromat", "carwash", "storage") and float(a["density"]) < 80:
        notes.append("Low population density: fewer customers per route or site, so expect slower ramp-up.")
    if biz_key == "laundromat" and float(a["median_income"]) < 60000:
        notes.append("Lower-income areas rent more and use laundromats more, a tailwind for this business.")
    if biz_key == "ev" and float(a["median_income"]) > 85000:
        notes.append("Higher incomes correlate with EV adoption, so charger utilization should ramp faster.")
    return notes


def locked(res: Resources, area: pd.Series, capital: float, rate: float) -> pd.DataFrame:
    """Businesses the user cannot afford yet, with the capital needed for one unit."""
    af = area_frame(res, area, rate)
    rows = []
    for biz in CATALOG:
        p = predict_roi(res, af, biz, capital, rate)
        if not p["feasible"][0]:
            rows.append({"Business": biz.name, "Capital needed": float(p["unit_cost"][0]), "Short by": float(p["unit_cost"][0]) - capital})
    return pd.DataFrame(rows).sort_values("Capital needed") if rows else pd.DataFrame(columns=["Business", "Capital needed", "Short by"])
