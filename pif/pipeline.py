"""Build the county dataset from public, keyless sources.

Sources (all free, no API key):
  Zillow ZHVI / ZORI  county home values & rents, monthly history
  Census Population Estimates  population + 2020-23 growth, median age
  Census SAIPE        median household income (2022)
  Census Gazetteer    land area -> density
  Census CBP          establishment counts (lodging / recreation) -> tourism index
  Freddie Mac PMMS    30-yr mortgage rate history
Run:  python -m pif.pipeline   (downloads to data/raw, writes data/areas.csv etc.)
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import requests

from .data import DATA_DIR

RAW = DATA_DIR / "raw"
URLS = {
    "zhvi.csv": "https://files.zillowstatic.com/research/public_csvs/zhvi/County_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv",
    "zori.csv": "https://files.zillowstatic.com/research/public_csvs/zori/County_zori_uc_sfrcondomfr_sm_month.csv",
    "gaz.zip": "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2023_Gazetteer/2023_Gaz_counties_national.zip",
    "popest.csv": "https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/counties/totals/co-est2023-alldata.csv",
    "age.csv": "https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/counties/asrh/cc-est2023-agesex-all.csv",
    "saipe.xls": "https://www2.census.gov/programs-surveys/saipe/datasets/2022/2022-state-and-county/est22all.xls",
    "cbp.zip": "https://www2.census.gov/programs-surveys/cbp/datasets/2022/cbp22co.zip",
    "nonemp.zip": "https://www2.census.gov/programs-surveys/nonemployer-statistics/datasets/2022/historical-datasets/nonemp22co.zip",
    "fred_dgs5.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS5",
    "fred_dbaa.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DBAA",
    "fred_dfii10.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10",
    "fred_dtb3.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3",
    "shiller.xls": "http://www.econ.yale.edu/~shiller/data/ie_data.xls",
    "bds_sec.csv": "https://www2.census.gov/programs-surveys/bds/tables/time-series/2023/bds2023_sec.csv",
    **{f"permits{y}.txt": f"https://www2.census.gov/econ/bps/County/co{y}a.txt" for y in (2021, 2022, 2023)},
    "pmms.csv": "https://www.freddiemac.com/pmms/docs/PMMS_history.csv",
    "counties.geojson": "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json",
    "places.txt": "https://www2.census.gov/geo/docs/reference/codes2020/national_place_by_county2020.txt",
}


def download(force: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for fname, url in URLS.items():
        dest = RAW / fname
        if dest.exists() and dest.stat().st_size > 0 and not force:
            continue
        print("downloading", fname)
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        dest.write_bytes(r.content)


def _fips(state, county) -> pd.Series:
    return state.astype(int).astype(str).str.zfill(2) + county.astype(int).astype(str).str.zfill(3)


def _zillow_long(path: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"StateCodeFIPS": str, "MunicipalCodeFIPS": str})
    df["fips"] = df["StateCodeFIPS"].str.zfill(2) + df["MunicipalCodeFIPS"].str.zfill(3)
    dates = [c for c in df.columns if c[:2] in ("19", "20") and c[4] == "-"]
    wide = df.set_index("fips")[dates]
    wide.columns = pd.to_datetime(wide.columns).to_period("M")
    return wide


def load_zillow() -> tuple[pd.DataFrame, pd.DataFrame]:
    return _zillow_long(RAW / "zhvi.csv", "zhvi"), _zillow_long(RAW / "zori.csv", "zori")


def load_rates() -> pd.Series:
    df = pd.read_csv(RAW / "pmms.csv", usecols=["date", "pmms30"])
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    s = df.dropna().set_index("date")["pmms30"].astype(float) / 100
    return s.resample("MS").mean().to_period("M")


def build_counties() -> pd.DataFrame:
    zhvi, zori = load_zillow()
    latest_v = zhvi.iloc[:, -1].rename("median_home_value")
    latest_r = zori.iloc[:, -1].rename("median_rent")

    pop = pd.read_csv(RAW / "popest.csv", encoding="latin-1")
    pop = pop[pop["SUMLEV"] == 50].copy()
    pop["fips"] = _fips(pop["STATE"], pop["COUNTY"])
    pop["pop"] = pop["POPESTIMATE2023"]
    pop["pop_growth_pct"] = (pop["POPESTIMATE2023"] / pop["ESTIMATESBASE2020"] - 1) * 100
    pop = pop.set_index("fips")[["STNAME", "CTYNAME", "pop", "pop_growth_pct"]]

    age = pd.read_csv(RAW / "age.csv", encoding="latin-1", usecols=["STATE", "COUNTY", "YEAR", "MEDIAN_AGE_TOT"])
    age = age[age["YEAR"] == age["YEAR"].max()]
    age = age.assign(fips=_fips(age["STATE"], age["COUNTY"])).set_index("fips")["MEDIAN_AGE_TOT"].rename("median_age")

    sai = pd.read_excel(RAW / "saipe.xls", header=3)
    sai = sai[sai["County FIPS Code"].astype(str).str.zfill(3) != "000"].copy()
    sai["fips"] = sai["State FIPS Code"].astype(str).str.zfill(2) + sai["County FIPS Code"].astype(str).str.zfill(3)
    inc = pd.to_numeric(sai.set_index("fips")["Median Household Income"], errors="coerce").rename("median_income")
    state_abbr = sai.set_index("fips")["Postal Code"].rename("state")

    with zipfile.ZipFile(RAW / "gaz.zip") as z:
        gaz = pd.read_csv(z.open(z.namelist()[0]), sep="\t", dtype={"GEOID": str})
    gaz.columns = [c.strip() for c in gaz.columns]
    gaz = gaz.set_index("GEOID")[["ALAND_SQMI", "INTPTLAT", "INTPTLONG"]]

    with zipfile.ZipFile(RAW / "cbp.zip") as z:
        cbp = pd.read_csv(z.open(z.namelist()[0]), dtype={"fipstate": str, "fipscty": str, "naics": str},
                          usecols=["fipstate", "fipscty", "naics", "est"])
    cbp["fips"] = cbp["fipstate"] + cbp["fipscty"]
    lodging = cbp[cbp["naics"] == "721///"].set_index("fips")["est"].rename("lodging_est")
    recreation = cbp[cbp["naics"] == "71----"].set_index("fips")["est"].rename("recreation_est")

    df = pop.join([latest_v, latest_r, age, inc, state_abbr, gaz, lodging, recreation], how="inner")
    df = df.dropna(subset=["median_home_value", "median_rent", "median_income", "median_age", "pop"])
    df["density"] = df["pop"] / df["ALAND_SQMI"].clip(lower=1)
    # Tourism proxy: lodging + recreation establishments per 1,000 residents, as a percentile rank.
    per_k = (df["lodging_est"].fillna(0) * 3 + df["recreation_est"].fillna(0)) / (df["pop"] / 1000)
    df["tourism"] = per_k.rank(pct=True) ** 2
    df["name"] = df["CTYNAME"]
    df = df.reset_index().rename(columns={"index": "fips", "INTPTLAT": "lat", "INTPTLONG": "lon"})
    cols = ["fips", "name", "state", "pop", "median_income", "median_rent", "median_home_value",
            "pop_growth_pct", "median_age", "tourism", "density", "lat", "lon"]
    return df[cols].sort_values("pop", ascending=False).reset_index(drop=True)


def build_place_lookup(counties: pd.DataFrame) -> pd.DataFrame:
    """City / town name -> primary county FIPS (lets users search 'Austin, TX')."""
    p = pd.read_csv(RAW / "places.txt", sep="|", dtype=str)
    p = p[p["FUNCSTAT"] == "A"].copy()
    p["fips"] = p["STATEFP"] + p["COUNTYFP"]
    p["place"] = (p["PLACENAME"].str.replace(r"\s+(city|town|village|borough|CDP|municipality|"
                                             r"city and borough|urban county|consolidated government.*)$",
                                             "", regex=True))
    p = p.merge(counties[["fips", "pop"]], on="fips", how="inner")
    p = p.sort_values("pop", ascending=False).drop_duplicates(["STATE", "place"])
    return p[["place", "STATE", "fips"]].rename(columns={"STATE": "state"}).reset_index(drop=True)


def main(force: bool = False) -> None:
    download(force)
    counties = build_counties()
    counties.to_csv(DATA_DIR / "areas.csv", index=False)
    build_place_lookup(counties).to_csv(DATA_DIR / "places.csv", index=False)
    zhvi, zori = load_zillow()
    keep = counties["fips"]
    zhvi.loc[zhvi.index.intersection(keep)].astype("float32").to_pickle(DATA_DIR / "zhvi.pkl")
    zori.loc[zori.index.intersection(keep)].astype("float32").to_pickle(DATA_DIR / "zori.pkl")
    load_rates().to_frame("rate").to_pickle(DATA_DIR / "rates.pkl")
    (DATA_DIR / "counties.geojson").write_bytes((RAW / "counties.geojson").read_bytes())
    print(f"counties: {len(counties)}  zhvi: {zhvi.shape}  zori: {zori.shape}")
    print(counties.describe().T[["min", "50%", "max"]].round(2))


if __name__ == "__main__":
    main()
