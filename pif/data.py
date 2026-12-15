"""Area data loading, feature engineering and location search."""
from __future__ import annotations

import difflib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon",
    "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia",
    "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}
NAME_TO_ABBR = {v.lower(): k for k, v in STATES.items()}

# Raw columns describing an area (what the CSV files contain).
RAW_COLS = ["pop", "median_income", "median_rent", "median_home_value", "pop_growth_pct",
            "median_age", "tourism", "density"]

# Model-ready features derived from the raw columns.
MARKET_FEATURES = ["laundry_idx", "lodging_idx", "carwash_sat", "storage_sat", "supply_idx"]   # real revenue / competition (market.py)
AREA_FEATURES = ["log_pop", "log_density", "log_income", "log_rent", "log_home_value",
                 "gross_yield", "price_to_income", "pop_growth_pct", "median_age",
                 "tourism"]


def load_areas() -> pd.DataFrame:
    """County table from the pipeline (data/areas.csv); falls back to the bundled starter set."""
    full = DATA_DIR / "areas.csv"
    path = full if full.exists() else DATA_DIR / "areas_seed.csv"
    df = pd.read_csv(path, dtype={"fips": str})
    if "fips" not in df:
        df["fips"] = [f"seed{i}" for i in range(len(df))]
    market = DATA_DIR / "market.csv"
    if market.exists() and "fips" in df:
        df = df.merge(pd.read_csv(market, dtype={"fips": str}), on="fips", how="left")
    df["label"] = df["name"] + ", " + df["state"]
    df.attrs["source"] = "Zillow + US Census (county level)" if path == full else "bundled starter set (approximate)"
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_pop"] = np.log10(out["pop"].clip(lower=500))
    out["log_density"] = np.log10(out["density"].clip(lower=1))
    out["log_income"] = np.log(out["median_income"].clip(lower=10000))
    out["log_rent"] = np.log(out["median_rent"].clip(lower=300))
    out["log_home_value"] = np.log(out["median_home_value"].clip(lower=20000))
    out["gross_yield"] = out["median_rent"] * 12 / out["median_home_value"].clip(lower=20000)
    out["price_to_income"] = out["median_home_value"] / out["median_income"].clip(lower=10000)
    for c in MARKET_FEATURES:                      # neutral (1.0) when no market data for the area
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(1.0) if c in out else 1.0
    return out


def load_places() -> pd.DataFrame:
    path = DATA_DIR / "places.csv"
    return pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=["place", "state", "fips"])


def _parse_query(q: str) -> tuple[str, str | None]:
    """Split 'Austin, TX' / 'austin texas' / 'Travis County TX' into (place, state_abbr)."""
    q = " ".join(q.replace(".", " ").split()).strip()
    if "," in q:
        place, st = [x.strip() for x in q.rsplit(",", 1)]
        st_l = st.lower()
        if st.upper() in STATES:
            return place, st.upper()
        if st_l in NAME_TO_ABBR:
            return place, NAME_TO_ABBR[st_l]
        return q, None
    low = q.lower()
    for name, ab in sorted(NAME_TO_ABBR.items(), key=lambda kv: -len(kv[0])):
        if low == name:
            return "", ab
        if low.endswith(" " + name):
            return q[: -len(name)].strip(), ab
    parts = q.split()
    if len(parts) > 1 and parts[-1].upper() in STATES:
        return " ".join(parts[:-1]), parts[-1].upper()
    if q.upper() in STATES and len(q) == 2:
        return "", q.upper()
    return q, None


BOROUGHS = {"brooklyn": "Kings County", "manhattan": "New York County", "queens": "Queens County",
            "the bronx": "Bronx County", "bronx": "Bronx County", "staten island": "Richmond County"}


def state_typical(areas: pd.DataFrame, state: str) -> pd.Series | None:
    st = areas[areas["state"] == state]
    if st.empty:
        return None
    row = st[RAW_COLS].median(numeric_only=True)
    row["name"] = f"{STATES.get(state, state)} (typical county)"
    row["state"] = state
    row["fips"] = f"state-{state}"
    row["label"] = row["name"]
    return row


def search_area(query: str, areas: pd.DataFrame, places: pd.DataFrame | None = None):
    """Resolve free text to a county. Returns (row, how, suggestions).

    how: 'exact' | 'place' | 'close' | 'state' | 'none'
    """
    q = query.strip()
    if not q:
        return None, "none", []
    place, state = _parse_query(q)
    pl = place.lower()
    by_fips = areas.set_index("fips", drop=False)

    if not pl and state:
        row = state_typical(areas, state)
        return (row, "state", []) if row is not None else (None, "none", [])

    pool = areas[areas["state"] == state] if state else areas
    plain = pl.replace(" county", "").replace(" parish", "").replace(" borough", "").strip()

    explicit_county = any(w in pl for w in (" county", " parish", " borough"))
    alias = BOROUGHS.get(plain)
    if alias and (state in (None, "NY")):
        hit = areas[(areas["state"] == "NY") & (areas["name"] == alias)]
        if len(hit):
            return hit.iloc[0], "place", []
    if explicit_county:
        names = pool["name"].str.lower().str.replace(r"\s+(county|parish|borough|census area|municipio)$", "", regex=True)
        hits = pool[names == plain]
        if len(hits):
            hits = hits.sort_values("pop", ascending=False)
            return hits.iloc[0], "exact", hits["label"].iloc[1:5].tolist()


    # 2) city / town -> county
    if places is not None and len(places):
        pp = places[places["state"] == state] if state else places
        m = pp[pp["place"].str.lower() == plain]
        m = m[m["fips"].isin(by_fips.index)]
        if len(m):
            m = m.assign(pop=m["fips"].map(by_fips["pop"])).sort_values("pop", ascending=False)
            row = by_fips.loc[m.iloc[0]["fips"]]
            return row, "place", [by_fips.loc[f]["label"] for f in m["fips"].iloc[1:5]]

    # 1) county name (when no city of that name exists)
    names = pool["name"].str.lower().str.replace(r"\s+(county|parish|borough|census area|municipio)$", "", regex=True)
    hits = pool[names == plain]
    if len(hits):
        hits = hits.sort_values("pop", ascending=False)
        return hits.iloc[0], "exact", hits["label"].iloc[1:5].tolist()

    # 3) fuzzy over places and counties
    cand = {}
    for n, f in zip(names, pool["fips"]):
        cand.setdefault(n, f)
    if places is not None and len(places):
        pp = places[places["state"] == state] if state else places
        for n, f in zip(pp["place"].str.lower(), pp["fips"]):
            if f in by_fips.index:
                cand.setdefault(n, f)
    close = difflib.get_close_matches(plain, list(cand), n=5, cutoff=0.72)
    if close:
        row = by_fips.loc[cand[close[0]]]
        return row, "close", [by_fips.loc[cand[c]]["label"] for c in close[1:]]

    if state:
        row = state_typical(areas, state)
        if row is not None:
            return row, "state", []
    return None, "none", [by_fips.loc[cand[c]]["label"] for c in difflib.get_close_matches(plain, list(cand), n=5, cutoff=0.5)]
