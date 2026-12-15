"""Catalog of passive-income business types.

Each entry is both (a) the parameters of the economic simulator that generates
training labels (see simulate.py) and (b) the human-facing playbook shown in the app.
`weights` are the effect of a standardised area feature on the unit ROI.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Business:
    key: str
    name: str
    category: str
    summary: str
    unit_cost: float            # capital per "unit" (machine, car, site ...). 0 => computed from area.
    unit_label: str
    max_units: int
    base_roi: float             # unit ROI in an average area
    weights: dict               # standardised-feature -> ROI effect
    fixed_cost: float           # annual fixed cost (insurance, licences, software)
    risk: float                 # 0 (safe) .. 1 (can lose most of it)
    hours_per_week: float       # owner time once running
    ramp_months: int            # months until steady-state income
    noise: float                # idiosyncratic outcome volatility (sd of unit ROI)
    steps: list = field(default_factory=list)
    optimize: list = field(default_factory=list)
    pitfalls: list = field(default_factory=list)
    market: dict = field(default_factory=dict)   # elasticities on observed market indexes (multiplicative)
    sector: str = ""                              # NAICS sector, set from real benchmarks below


CATALOG: list[Business] = [
    Business(
        "hysa", "High-yield savings / T-bills", "Financial",
        "Cash parked in FDIC-insured high-yield savings, CDs or Treasury bills.",
        1, "dollar", 10**9, 0.045, {}, 0, 0.0, 0.0, 0, 0.004,
        steps=["Open a high-yield savings account or Treasury Direct account (5 minutes online).",
               "Fund it and set a ladder: 1/3 savings, 1/3 3-month T-bills, 1/3 12-month CDs.",
               "Turn on auto-roll so maturing funds reinvest."],
        optimize=["Compare rates quarterly; move if the gap is above 0.4 points.",
                  "Treasury interest is exempt from state income tax, which matters in high-tax states."],
        pitfalls=["Rates fall when the Fed cuts; this is a safe floor, not a growth engine."]),
    Business(
        "index", "Index funds / dividend ETFs", "Financial",
        "Broad-market index and dividend funds held in a brokerage account.",
        100, "dollar", 10**9, 0.072, {}, 0, 0.30, 0.1, 0, 0.14,
        steps=["Open a brokerage account (and max any IRA/Roth first for tax benefits).",
               "Buy a low-cost total-market fund plus a dividend-growth fund.",
               "Automate monthly contributions and reinvest dividends."],
        optimize=["Keep expense ratios under 0.10%.", "Hold dividend funds in tax-advantaged accounts.",
                  "Rebalance once a year, not constantly."],
        pitfalls=["Returns are lumpy: a 30% drawdown is normal, and you should not need this cash soon."]),
    Business(
        "reit", "REITs / real-estate crowdfunding", "Financial",
        "Public REITs or vetted crowdfunding funds that own property for you.",
        500, "dollar", 10**9, 0.075,
        {"gross_yield": 0.35}, 0, 0.35, 0.2, 1, 0.09,
        steps=["Pick 2–3 diversified REIT ETFs, or a vetted crowdfunding platform if you are accredited.",
               "Split across property types (residential, industrial, healthcare).",
               "Reinvest distributions for the first few years."],
        optimize=["Prefer REITs with falling payout ratios and low leverage.",
                  "Hold in a Roth/IRA because distributions are taxed as ordinary income."],
        pitfalls=["Crowdfunding deals can be illiquid for 3–7 years."]),
    Business(
        "rental", "Long-term rental property", "Real estate",
        "Buy a single-family or small multi-family home with a mortgage and rent it long term.",
        0, "property", 6, 0.0, {}, 0, 0.35, 5.0, 3, 0.05,
        steps=["Get pre-approved (investor loans typically need 20–25% down plus closing costs and reserves).",
               "Run the numbers on 10+ listings: rent ÷ price, taxes, insurance, vacancy, repairs.",
               "Buy below the area median price in a stable school/job district.",
               "Inspect, insure, and screen tenants rigorously (income 3x rent, background, references).",
               "Hire a property manager (8–10% of rent) to keep it hands-off."],
        optimize=["Target a gross rent-to-price ratio above 0.7–1% unless appreciation is strong.",
                  "Refinance when rates drop; use a cost-segregation study to cut taxes.",
                  "Raise rents to market annually; light renovations (paint, flooring) often return 2–3x."],
        pitfalls=["Vacancy, big repairs and rate changes can turn cash flow negative."]),
    Business(
        "str", "Short-term rental (Airbnb-style)", "Real estate",
        "Furnished property rented by the night; strongest where visitors are plentiful.",
        0, "property", 4, 0.0, {}, 0, 0.55, 9.0, 3, 0.10,
        market={"lodging_idx": 0.5},
        steps=["Check local STR rules and HOA/zoning first (many cities cap or ban them).",
               "Buy or lease a property near the demand driver (beach, downtown, attractions).",
               "Furnish professionally; invest in photos and a keyless lock.",
               "List on Airbnb + Vrbo; use dynamic pricing software.",
               "Hire a cleaner/co-host for turnovers."],
        optimize=["Dynamic pricing (PriceLabs/Wheelhouse) typically lifts revenue 10–25%.",
                  "Add 1–2 high-value amenities (hot tub, game room) that unlock premium rates.",
                  "Offer mid-term (30+ day) stays in the off-season."],
        pitfalls=["Regulation risk and seasonality; model the downside at 50% occupancy."]),
    Business(
        "storage", "Self-storage units", "Real estate",
        "Small storage facility or portable-unit lots rented monthly; low maintenance.",
        100000, "facility share", 12, 0.115,
        {"log_density": 0.020, "pop_growth_pct": 0.0018, "log_home_value": -0.018},
        2500, 0.30, 4.0, 9, 0.04,
        market={"storage_sat": -0.3, "supply_idx": -0.15},
        steps=["Scout towns with growing population and few existing facilities.",
               "Buy a small existing facility, or lease land and add portable units.",
               "Install online rentals, keypad gates and cameras.",
               "Market on Google Maps and a local landing page; price below the nearest competitor.",
               "Automate billing and late fees."],
        optimize=["Raise rents 5–10% on existing tenants annually (sticky demand).",
                  "Add climate-controlled and vehicle/RV parking tiers.",
                  "Offer tenant insurance and locks for ancillary income."],
        pitfalls=["New competitor construction is the main risk; check city permit pipelines."]),
    Business(
        "vending", "Vending machines / micro-markets", "Operating",
        "Snack, drink or specialty vending machines in gyms, offices and hospitals.",
        4500, "machine", 25, 0.21,
        {"log_pop": 0.030, "log_density": 0.030, "log_income": 0.030},
        700, 0.35, 5.0, 3, 0.07,
        steps=["Form an LLC, get a sales-tax permit and food-handler licence if required.",
               "Pitch 20+ high-traffic locations (gyms, apartment complexes, clinics, warehouses).",
               "Buy 2–3 refurbished card-reader machines; sign location agreements (0–10% commission).",
               "Stock via Costco/Sam's; use telemetry to restock only when needed.",
               "Add machines one at a time, only once the first ones hit >$500/month."],
        optimize=["Use telemetry to stock best sellers and cut slow SKUs every 30 days.",
                  "Price 15–25% over retail; healthy options sell better in affluent areas.",
                  "Cluster machines on one route to minimise drive time."],
        pitfalls=["A bad location earns almost nothing; do not buy a machine without a signed placement."]),
    Business(
        "laundromat", "Semi-absentee laundromat", "Operating",
        "Buy an existing laundromat with an attendant; strongest in dense renter neighborhoods.",
        220000, "laundromat", 3, 0.165,
        {"log_density": 0.030, "log_income": -0.035, "pop_growth_pct": 0.0010, "gross_yield": 0.25},
        4000, 0.40, 10.0, 6, 0.05,
        market={"laundry_idx": 0.6},
        steps=["Find listings via brokers; target stores with 3 years of verified utility-metered revenue.",
               "Analyse the surrounding renter households within 2 miles.",
               "Negotiate a long lease (10+ years with options) before purchase.",
               "Upgrade to card payment and efficient machines; hire an attendant.",
               "Add wash-and-fold service for premium revenue."],
        optimize=["Add wash-and-fold and pickup/delivery for 25–40% revenue lift.",
                  "Energy-efficient machines cut utilities, the largest cost.",
                  "Use card/app payments to boost average ticket."],
        pitfalls=["Equipment failures and lease terms; always get a 12-month equipment inspection."]),
    Business(
        "carwash", "Self-serve / automatic car wash", "Operating",
        "Coin/card self-serve bays or in-bay automatics on a busy road.",
        380000, "site", 2, 0.155,
        {"log_pop": 0.020, "log_income": 0.015, "pop_growth_pct": 0.0012, "log_density": -0.01},
        5000, 0.45, 8.0, 8, 0.06,
        market={"carwash_sat": -0.3},
        steps=["Pick a site with 15,000+ daily vehicles and easy ingress.",
               "Check water/sewer permits and zoning.",
               "Buy an existing site or build with equipment financing.",
               "Install card readers and a subscription program.",
               "Schedule preventive maintenance and chemical deliveries."],
        optimize=["Monthly unlimited subscriptions smooth cash flow and lift revenue per car.",
                  "Vacuums and vending add high-margin ancillary income."],
        pitfalls=["Weather and water costs; subscription churn in recessions."]),
    Business(
        "ev", "EV fast-charging stations", "Operating",
        "DC fast chargers on leased commercial land or at hosts' lots.",
        65000, "charger pair", 8, 0.10,
        {"log_income": 0.035, "log_density": 0.020, "pop_growth_pct": 0.0010},
        1800, 0.50, 2.0, 12, 0.09,
        steps=["Check state/federal grants and utility make-ready programs first.",
               "Find host sites with 10+ minute dwell time (grocers, cafes, hotels).",
               "Pick a charging network operator and apply for demand-charge programs.",
               "Install and register on charging apps.",
               "Monitor uptime remotely."],
        optimize=["Pair with host revenue-share and utility time-of-use rates.",
                  "Prioritise reliability: high uptime drives repeat use."],
        pitfalls=["Demand charges and slow utilization in low-EV areas."]),
    Business(
        "turo", "Peer-to-peer car rental (Turo-style)", "Operating",
        "Reliable cars rented via a peer-to-peer platform; works best in tourist/airport markets.",
        26000, "car", 8, 0.17,
        {"tourism": 0.12, "log_density": 0.015, "log_income": 0.010},
        1500, 0.50, 6.0, 3, 0.09,
        steps=["Check your insurance/tax setup and platform rules.",
               "Buy a reliable, in-demand model (Corolla, Model 3, minivan).",
               "Set up keyless entry and airport delivery.",
               "Use dynamic pricing and professional photos.",
               "Hire a cleaning/delivery contractor to keep hours low."],
        optimize=["Peak-event pricing (festivals, holidays) can double daily rates.",
                  "Add a second car only after the first reaches 70%+ utilization."],
        pitfalls=["Depreciation, damage, and insurance claims erode profit."]),
    Business(
        "leadgen", "Local lead-gen websites (rank & rent)", "Digital",
        "Own local-service websites and rent the leads to contractors.",
        2500, "site", 8, 0.42,
        {"log_pop": 0.080, "log_density": 0.030, "log_income": 0.050},
        400, 0.60, 5.0, 6, 0.30,
        steps=["Pick a service + city (e.g. \"roof repair\" in a mid-size city).",
               "Build a fast site with local content, reviews and a call-tracking number.",
               "Earn rankings: local citations, Google Business Profile, a few quality links.",
               "Rent leads to a local contractor on a flat monthly fee or per lead.",
               "Repeat across niches."],
        optimize=["Choose high-ticket niches (roofing, towing, water damage).",
                  "Charge per lead initially to prove value, then switch to flat monthly."],
        pitfalls=["Search algorithm changes can erase rankings; do not rely on a single site."]),
    Business(
        "digital", "Digital products / affiliate content", "Digital",
        "Templates, courses or niche content sites monetised via sales and affiliates.",
        3000, "project", 6, 0.28,
        {"log_income": 0.030},
        0, 0.80, 8.0, 12, 0.45,
        steps=["Choose a niche you know and validate demand (search volume, existing paid products).",
               "Publish a free asset to build an email list.",
               "Create one paid product (template pack or mini-course).",
               "Automate delivery and payments (Gumroad, Stripe).",
               "Promote via SEO/YouTube; add affiliates."],
        optimize=["Email list conversion is the key lever, so focus on list building.",
                  "Bundle and raise prices once you have testimonials."],
        pitfalls=["Highly uncertain: most projects earn little; treat results as a lottery ticket with skill."]),
]

from .catalog_extra import extra_businesses  # noqa: E402

CATALOG += extra_businesses(Business)
BY_KEY = {b.key: b for b in CATALOG}


# ---- real benchmarks (data/benchmarks.json, built by pif.benchmarks) --------------------------
import json  # noqa: E402
from pathlib import Path  # noqa: E402

SECTOR_OF = {"vending": "44-45", "laundromat": "81", "carwash": "81", "storage": "53", "str": "53", "turo": "53",
             "ev": "44-45", "leadgen": "54", "digital": "51", "rental": "53", "atm": "52", "ice_water": "44-45",
             "party_rental": "53", "gear_rental": "53", "rv_rental": "53", "rv_storage": "53", "parking": "81",
             "mobile_home": "53", "kdp": "51", "pod": "44-45", "youtube": "51", "microsaas": "51", "newsletter": "51",
             "stock_media": "51"}
for _b in CATALOG:
    _b.sector = SECTOR_OF.get(_b.key, "")

_BENCH_PATH = Path(__file__).resolve().parent.parent / "data" / "benchmarks.json"
BENCH: dict = json.loads(_BENCH_PATH.read_text()) if _BENCH_PATH.exists() else {}
if BENCH:
    BY_KEY["hysa"].base_roi, BY_KEY["hysa"].noise = BENCH["financial"]["hysa"]["expected"], max(BENCH["financial"]["hysa"]["sd"], 0.002)
    BY_KEY["index"].base_roi, BY_KEY["index"].noise = BENCH["financial"]["index"]["expected"], BENCH["financial"]["index"]["sd"]
    for _k in ("bond_ladder", "tips", "corp_bonds"):
        if _k in BENCH["financial"]:
            BY_KEY[_k].base_roi = BENCH["financial"][_k]["expected"]

OBSERVED = {"hysa", "index", "rental", "bond_ladder", "tips", "corp_bonds"}


def evidence(biz: "Business") -> str:
    """How much of this option's numbers come from observed data rather than assumptions."""
    if biz.key in OBSERVED:
        return "Observed"
    if biz.market or (biz.category == "Operating" and biz.sector):
        return "Partly observed"
    return "Modelled"


def closure_rate(biz: "Business") -> float | None:
    """Observed annual establishment closure rate for the business's NAICS sector (Census BDS)."""
    return BENCH.get("sectors", {}).get(biz.sector, {}).get("exit_rate") if biz.sector else None
