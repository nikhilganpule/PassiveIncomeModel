"""Economic simulator that produces (area, business, capital) -> annual ROI labels.

There is no public dataset of "passive-income outcomes by county", so labels come from
transparent unit-economics (see Business.weights and the real-estate formulas below),
applied to real area demographics with realistic noise. The ML models learn this
response surface, which lets the app generalise to any area quickly and show
uncertainty. Replace `simulate_roi` with real outcome data if you ever collect it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .businesses import CATALOG, Business
from .data import AREA_FEATURES, MARKET_FEATURES, add_features

DEFAULT_RATE = 0.066      # investor loan rate when none is supplied
LTV = 0.75
CLOSING = 0.03
SKIP_IN_SIM = {"rental"}   # long-term rentals use the real-data model (realdata.py)
IDLE_RATE = 0.04          # return on capital that cannot be deployed (cash)

# Reference points used to standardise features so catalog weights are interpretable.
REF = {"log_pop": 5.5, "log_density": 3.3, "log_income": np.log(65000), "log_home_value": np.log(300000),
       "gross_yield": 0.06, "pop_growth_pct": 2.0, "tourism": 0.4}


def payment_factor(rate) -> np.ndarray:
    """Annual debt service per $1 of a 30-year fixed loan."""
    r = np.asarray(rate, dtype=float) / 12
    return 12 * r / (1 - (1 + r) ** -360)


def unit_economics(biz: Business, a: pd.DataFrame, rate=None, growth_shock=0.0, vacancy_shock=0.0,
                   demand_shock=0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (unit_cost, expected unit ROI) for every area row in `a`.

    Scenario knobs (used by the Monte Carlo / stress tests, zero by default):
      growth_shock   added to annual home-price appreciation
      vacancy_shock  fraction of rental income lost
      demand_shock   additive hit to operating-business ROI (recession), scaled by risk
    """
    n = len(a)
    if rate is None:
        rate = a["mortgage_rate"].to_numpy() if "mortgage_rate" in a else np.full(n, DEFAULT_RATE)
    rate = np.broadcast_to(np.asarray(rate, dtype=float), (n,))
    if biz.key in ("rental", "str", "house_hack"):
        price = 0.85 * a["median_home_value"].to_numpy()
        apprec = 0.025 + 0.004 * a["pop_growth_pct"].to_numpy() + growth_shock
        equity_gain = apprec + 0.0075                     # appreciation + principal paydown
        ltv = 0.95 if biz.key == "house_hack" else LTV      # owner-occupant loan
        debt = ltv * payment_factor(rate) * price         # annual debt service
        if biz.key == "rental":
            noi = 0.58 * a["gross_yield"].to_numpy() * price * (1 - vacancy_shock)
            cost = (1 - LTV + CLOSING) * price
        elif biz.key == "house_hack":
            noi = 0.58 * 1.5 * a["gross_yield"].to_numpy() * price * (1 - vacancy_shock)   # rooms rented out
            cost = (1 - ltv + CLOSING) * price
        else:
            rev = a["median_rent"].to_numpy() * 12 * (1.05 + 1.5 * a["tourism"].to_numpy())
            rev = rev * np.prod([a[f].to_numpy() ** e for f, e in biz.market.items()], axis=0)
            noi = 0.42 * rev * (1 - vacancy_shock)
            cost = (1 - LTV + CLOSING) * price + 25000
        roi = (noi - debt + equity_gain * price) / cost
        return cost, np.clip(roi, -0.5, 0.6)
    z = np.full(n, biz.base_roi, dtype=float)
    for feat, w in biz.weights.items():
        z += w * (a[feat].to_numpy() - REF[feat])
    for feat, e in biz.market.items():                       # observed revenue / competition indexes
        z = z * a[feat].to_numpy() ** e
    z = z - demand_shock * biz.risk if biz.category in ("Operating", "Digital") else z
    return np.full(n, float(biz.unit_cost)), np.clip(z, -0.4, 1.0)


def realised_roi(biz: Business, unit_cost, unit_roi, capital, rng: np.random.Generator | None):
    """Blend unit economics with capital size -> ROI on *total* capital."""
    units = np.minimum(np.floor(capital / unit_cost), biz.max_units)
    feasible = units >= 1
    units = np.maximum(units, 1)
    invested = units * unit_cost
    saturation = 1.0 / (1.0 + 0.04 * (units - 1)) if biz.category in ("Operating", "Digital") else 1.0
    roi_u = unit_roi * saturation
    if rng is not None and biz.noise > 0:
        # Independent units diversify like 1/sqrt(n); digital projects share an owner, niche and algorithm,
        # so their outcomes are strongly correlated and diversify far less.
        power = 0.25 if biz.category == "Digital" else 0.5
        roi_u = roi_u + rng.normal(0, biz.noise, size=len(roi_u)) / units**power
    fixed = biz.fixed_cost * (1 + 0.25 * (units - 1))
    profit = invested * roi_u - fixed + (capital - invested) * IDLE_RATE
    return np.clip(profit / capital, -0.6, 1.5), feasible, units


def sample_areas(seed_df: pd.DataFrame, n_per_seed: int, rng: np.random.Generator) -> pd.DataFrame:
    """Jitter real areas to create many plausible synthetic ones (parent id kept for grouped CV)."""
    rows = []
    for pid, (_, r) in enumerate(seed_df.iterrows()):
        for k in range(n_per_seed):
            j = 0 if k == 0 else 1  # first copy = the real area, unjittered
            rows.append({
                "parent": pid,
                "pop": r["pop"] * np.exp(rng.normal(0, 0.5) * j),
                "density": r["density"] * np.exp(rng.normal(0, 0.4) * j),
                "median_income": r["median_income"] * np.exp(rng.normal(0, 0.12) * j),
                "median_rent": r["median_rent"] * np.exp(rng.normal(0, 0.12) * j),
                "median_home_value": r["median_home_value"] * np.exp(rng.normal(0, 0.18) * j),
                "pop_growth_pct": r["pop_growth_pct"] + rng.normal(0, 2.5) * j,
                "median_age": float(np.clip(r["median_age"] + rng.normal(0, 3) * j, 22, 60)),
                "tourism": float(np.clip(r["tourism"] + rng.normal(0, 0.12) * j, 0, 1)),
                "mortgage_rate": float(rng.uniform(0.04, 0.095)),
                **{m: float(np.clip(r.get(m, 1.0) * np.exp(rng.normal(0, 0.15) * j), 0.2, 4.0)) for m in MARKET_FEATURES},
            })
    return add_features(pd.DataFrame(rows))


def model_row_features(a: pd.DataFrame, biz: Business, capital) -> pd.DataFrame:
    """Feature frame for one business over the rows of `a` (area features + capital terms)."""
    cost, _ = unit_economics(biz, a)
    X = a[AREA_FEATURES + MARKET_FEATURES].copy().reset_index(drop=True)
    X["mortgage_rate"] = a["mortgage_rate"].to_numpy() if "mortgage_rate" in a else DEFAULT_RATE
    cap = np.broadcast_to(np.asarray(capital, dtype=float), (len(a),))
    X["log_capital"] = np.log10(cap)
    X["log_cap_ratio"] = np.log10(cap / cost)
    for b in CATALOG:
        X[f"biz_{b.key}"] = 1.0 if b.key == biz.key else 0.0
    return X


def build_training_set(seed_df: pd.DataFrame, n_per_seed: int = 25, caps_per_area: int = 3,
                       seed: int = 7) -> tuple[pd.DataFrame, pd.Series, pd.Series, np.ndarray]:
    rng = np.random.default_rng(seed)
    areas = sample_areas(seed_df, n_per_seed, rng)
    Xs, ys, yc, groups = [], [], [], []
    for biz in CATALOG:
        if biz.key in SKIP_IN_SIM:
            continue
        for _ in range(caps_per_area):
            capital = 10 ** rng.uniform(3.0, 6.3, size=len(areas))      # $1k .. $2M
            cost, uroi = unit_economics(biz, areas)
            y, ok, _ = realised_roi(biz, cost, uroi, capital, rng)
            y_clean, _, _ = realised_roi(biz, cost, uroi, capital, None)
            if not ok.any():
                continue
            X = model_row_features(areas, biz, capital)
            Xs.append(X[ok]); ys.append(pd.Series(y[ok])); yc.append(pd.Series(y_clean[ok])); groups.append(areas["parent"].to_numpy()[ok])
    X = pd.concat(Xs, ignore_index=True)
    return X, pd.concat(ys, ignore_index=True), pd.concat(yc, ignore_index=True), np.concatenate(groups)
