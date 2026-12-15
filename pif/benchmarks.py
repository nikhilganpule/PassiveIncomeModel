"""Real benchmarks that replace hand-set assumptions.

Financial: 3-month Treasury bill yield (FRED) for savings/T-bills, and S&P 500 total returns since 1871
(Shiller) for index funds: expected return, volatility, worst year, probability of a losing year.
Business risk: Census Business Dynamics Statistics establishment closure rates by NAICS sector.
REITs have no keyless history source here, so they stay an explicit assumption.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .data import DATA_DIR

RAW = DATA_DIR / "raw"
OUT = DATA_DIR / "benchmarks.json"
INFLATION = 0.025          # assumed long-run inflation to convert historical real returns to nominal
SECTOR_NAMES = {"52": "Finance & insurance", "44-45": "Retail trade", "53": "Real estate & rental/leasing", "81": "Other services",
                "51": "Information", "54": "Professional services", "72": "Accommodation & food"}


def financial() -> dict:
    tb = pd.read_csv(RAW / "fred_dtb3.csv")
    tb.columns = ["date", "rate"]
    tb["rate"] = pd.to_numeric(tb["rate"], errors="coerce") / 100
    tb["date"] = pd.to_datetime(tb["date"])
    tb = tb.dropna().set_index("date")["rate"]
    last12 = tb[tb.index > tb.index[-1] - pd.DateOffset(years=1)]
    yearly = tb.resample("YE").mean()

    sh = pd.read_excel(RAW / "shiller.xls", sheet_name="Data", header=None, skiprows=8)
    sh = sh.iloc[:, [0, 1, 2, 4]]
    sh.columns = ["date", "price", "div", "cpi"]
    sh = sh[pd.to_numeric(sh["date"], errors="coerce").notna()].astype(float)
    sh["year"] = sh["date"].astype(int)
    sh["month"] = ((sh["date"] - sh["year"]) * 100).round().astype(int)
    sh = sh.dropna(subset=["price", "div", "cpi"]).reset_index(drop=True)
    tr = (sh["price"] + sh["div"] / 12) / sh["price"].shift(1)          # monthly total-return factor
    sh["tr_nominal"] = tr
    sh["tr_real"] = tr / (sh["cpi"] / sh["cpi"].shift(1))
    roll12 = sh["tr_nominal"].rolling(12).apply(np.prod, raw=True) - 1
    since = sh["year"] >= 1950
    r10 = sh["tr_real"].rolling(120).apply(np.prod, raw=True) ** (1 / 10) - 1
    real_med_10y = float(r10[since].median())
    real_p25_10y = float(r10[since].quantile(0.25))     # conservative planning case
    def fred(name, years=1):
        d = pd.read_csv(RAW / name)
        d.columns = ["date", "v"]
        d["v"] = pd.to_numeric(d["v"], errors="coerce") / 100
        d["date"] = pd.to_datetime(d["date"])
        d = d.dropna().set_index("date")["v"]
        return d[d.index > d.index[-1] - pd.DateOffset(years=years)], d.index[-1]

    dgs5, a5 = fred("fred_dgs5.csv")
    baa, ab = fred("fred_dbaa.csv")
    tips, at = fred("fred_dfii10.csv")
    bonds = {
        "bond_ladder": {"expected": float(dgs5.mean()), "series": "5-year Treasury yield (FRED DGS5), trailing 12-month mean", "asof": str(a5.date())},
        "corp_bonds": {"expected": float(baa.mean()) - 0.005, "series": "Moody's Baa yield (FRED DBAA) minus 0.5% assumed default loss", "asof": str(ab.date())},
        "tips": {"expected": float(tips.mean()) + INFLATION, "series": "10-year TIPS real yield (FRED DFII10) + assumed inflation", "asof": str(at.date())},
    }
    return {
        **bonds,
        "hysa": {"expected": float(last12.mean()), "sd": float(yearly.tail(30).diff().std()),
                 "series": "3-month Treasury bill (FRED DTB3), trailing 12-month mean", "asof": str(tb.index[-1].date())},
        "index": {"expected": real_p25_10y + INFLATION, "real_p25_10y": real_p25_10y, "real_median_10y": real_med_10y, "inflation_assumed": INFLATION,
                  "sd": float(roll12[since].std()), "worst_12m": float(roll12[since].min()),
                  "p_losing_year": float((roll12[since] < 0).mean()),
                  "series": "S&P 500 total return since 1950 (Shiller), 25th-percentile rolling 10-year real return + assumed inflation (conservative)",
                  "asof": f"{int(sh['year'].iloc[-1])}-{int(sh['month'].iloc[-1]):02d}"},
    }


def sector_risk(years: int = 10) -> dict:
    b = pd.read_csv(RAW / "bds_sec.csv", dtype={"sector": str})
    b = b[b["year"] > b["year"].max() - years]
    g = b.groupby("sector")["estabs_exit_rate"].mean() / 100
    return {s: {"exit_rate": float(g[s]), "name": SECTOR_NAMES.get(s, s)} for s in g.index}


def main(verbose=True) -> dict:
    out = {"financial": financial(), "sectors": sector_risk()}
    OUT.write_text(json.dumps(out, indent=2))
    if verbose:
        f = out["financial"]
        print("T-bill %.2f%% | index expected %.2f%% sd %.1f%% worst12m %.0f%% P(loss yr) %.0f%%" % (
            f["hysa"]["expected"] * 100, f["index"]["expected"] * 100, f["index"]["sd"] * 100,
            f["index"]["worst_12m"] * 100, f["index"]["p_losing_year"] * 100))
        print({k: round(v["exit_rate"], 3) for k, v in out["sectors"].items() if k in SECTOR_NAMES})
    return out


if __name__ == "__main__":
    main()
