import numpy as np
import pytest

from pif import advisor as adv
from pif.businesses import BY_KEY, CATALOG
from pif.data import load_areas, load_places, search_area
from pif.simulate import payment_factor, realised_roi, unit_economics


@pytest.fixture(scope="module")
def res():
    return adv.load_resources(0.07)


def test_payment_factor_matches_known_value():
    assert payment_factor(0.06) == pytest.approx(0.07195, abs=1e-4)   # $100k @ 6% -> ~$7,196/yr


@pytest.mark.parametrize("query,expect", [("Austin, TX", "Travis County, TX"), ("Brooklyn, NY", "Kings County, NY"),
                                          ("Travis County TX", "Travis County, TX")])
def test_search(query, expect):
    row, how, _ = search_area(query, load_areas(), load_places())
    assert row["label"] == expect


def test_search_state_fallback_and_none():
    a, p = load_areas(), load_places()
    assert search_area("Ohio", a, p)[1] == "state"
    assert search_area("zzzzqq", a, p)[0] is None


def test_capital_feasibility_and_idle_cash():
    biz = BY_KEY["vending"]
    cost, unit = np.array([4500.0]), np.array([0.2])
    _, ok, _ = realised_roi(biz, cost, unit, np.array([1000.0]), None)
    assert not ok[0]
    roi, ok, units = realised_roi(biz, cost, unit, np.array([45000.0]), None)
    assert ok[0] and units[0] == 10 and 0 < roi[0] < 0.25


def test_rate_hurts_leveraged_real_estate(res):
    a = adv.area_frame(res, res.areas.iloc[0], 0.07)
    lo = unit_economics(BY_KEY["rental"], a, rate=0.04)[1][0]
    hi = unit_economics(BY_KEY["rental"], a, rate=0.09)[1][0]
    assert lo > hi


def test_recommend_shape_and_sorting(res):
    area = search_area("Travis County, TX", res.areas, res.places)[0]
    df = adv.recommend(res, area, 150_000, 0.07)
    assert not df.empty and df["Conservative ROI"].is_monotonic_decreasing
    assert (df["ROI low"] <= df["ROI"]).all() and (df["ROI"] <= df["ROI high"]).all()
    assert (df["Min capital"] <= 150_000).all()


def test_monte_carlo_is_reproducible_and_ordered(res):
    area = res.areas.iloc[5]
    a = adv.monte_carlo(res, area, "str", 250_000, 0.07, n=500, seed=1)
    b = adv.monte_carlo(res, area, "str", 250_000, 0.07, n=500, seed=1)
    assert a["p50"] == pytest.approx(b["p50"]) and a["p10"] <= a["p50"] <= a["p90"] and 0 <= a["p_loss"] <= 1


def test_every_business_has_playbook():
    for b in CATALOG:
        assert b.steps and b.optimize, b.key


def test_similar_areas_excludes_self(res):
    area = res.areas.iloc[10]
    assert area["label"] not in adv.similar_areas(res, area)["label"].tolist()


def test_market_features_present_and_directional(res):
    from pif.data import MARKET_FEATURES
    assert all(c in res.areas for c in MARKET_FEATURES)
    a = adv.area_frame(res, res.areas.iloc[20], 0.07)
    hi, lo = a.copy(), a.copy()
    hi["laundry_idx"], lo["laundry_idx"] = 1.5, 0.7
    assert unit_economics(BY_KEY["laundromat"], hi)[1][0] > unit_economics(BY_KEY["laundromat"], lo)[1][0]
    hi["carwash_sat"], lo["carwash_sat"] = 3.0, 0.5
    assert unit_economics(BY_KEY["carwash"], hi)[1][0] < unit_economics(BY_KEY["carwash"], lo)[1][0]


def test_closure_shock_lowers_operating_outcomes(res):
    area = res.areas.iloc[7]
    with_c = adv.monte_carlo(res, area, "vending", 50_000, 0.07, n=3000, seed=2)
    no_c = adv.monte_carlo(res, area, "vending", 50_000, 0.07, n=3000, seed=2, closure_loss=0.0)
    assert with_c["closure_rate"] and with_c["mean"] < no_c["mean"]


def test_catalog_breadth_and_evidence():
    from pif.businesses import evidence
    assert len(CATALOG) >= 30 and len({b.key for b in CATALOG}) == len(CATALOG)
    assert {evidence(b) for b in CATALOG} == {"Observed", "Partly observed", "Modelled"}
    assert evidence(BY_KEY["index"]) == "Observed" and evidence(BY_KEY["kdp"]) == "Modelled"


def test_new_types_predict_for_a_tourist_county(res):
    area = search_area("Sevier County TN", res.areas, res.places)[0]
    df = adv.recommend(res, area, 200_000, 0.07)
    assert {"gear_rental", "rv_rental", "house_hack"} & set(df["key"]) and df["Evidence"].notna().all()
