"""Data lineage manifest and sanity checks. Fails loudly so a bad monthly refresh is never committed."""
from __future__ import annotations

import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd

from .data import DATA_DIR, ROOT

MODEL_DIR = ROOT / "models"
TRACKED = ["areas.csv", "market.csv", "places.csv", "current_realdata.csv", "benchmarks.json", "zhvi.pkl", "zori.pkl", "rates.pkl"]


def manifest() -> dict:
    files = {}
    for name in TRACKED:
        p = DATA_DIR / name
        if p.exists():
            rows = len(pd.read_csv(p)) if name.endswith(".csv") else None
            files[name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16], "bytes": p.stat().st_size, "rows": rows}
    return {"built": str(date.today()), "files": files}


def check() -> list[str]:
    """Return a list of failed checks (empty = healthy)."""
    bad: list[str] = []

    def ok(cond, msg):
        if not bool(cond):
            bad.append(msg)

    a = pd.read_csv(DATA_DIR / "areas.csv", dtype={"fips": str})
    ok(len(a) > 1000, f"too few counties: {len(a)}")
    ok(a["fips"].is_unique, "duplicate county FIPS")
    ok(a["median_income"].between(15_000, 300_000).all(), "median income out of range")
    ok(a["median_rent"].between(300, 15_000).all(), "median rent out of range")
    ok(a["median_home_value"].between(20_000, 5_000_000).all(), "home value out of range")
    ok(((a["median_rent"] * 12 / a["median_home_value"]).between(0.01, 0.25)).all(), "rent-to-price out of range")
    ok(a["tourism"].between(0, 1).all(), "tourism index out of [0,1]")
    ok(a.drop(columns=["name", "state", "fips"]).notna().all().all(), "NaN in county table")

    m = pd.read_csv(DATA_DIR / "market.csv")
    ok(np.isfinite(m.drop(columns="fips")).all().all(), "non-finite market index")
    mv = m.drop(columns="fips").to_numpy()
    ok(((mv >= 0.1) & (mv <= 5)).all(), "market index out of range")

    z = pd.read_pickle(DATA_DIR / "zori.pkl")
    ok(z.iloc[:, -1].notna().mean() > 0.9, "latest ZORI month mostly missing (stale feed?)")
    r = pd.read_pickle(DATA_DIR / "rates.pkl")["rate"]
    ok(0.01 < float(r.iloc[-1]) < 0.20, "mortgage rate out of range")

    b = json.loads((DATA_DIR / "benchmarks.json").read_text())
    ok(0.0 <= b["financial"]["hysa"]["expected"] < 0.12, "T-bill rate out of range")
    ok(0.03 < b["financial"]["index"]["expected"] < 0.14, "index return out of range")
    ok(all(0.01 < v["exit_rate"] < 0.30 for v in b["sectors"].values()), "sector closure rate out of range")

    rep = json.loads((MODEL_DIR / "model_report.json").read_text())
    ok(rep["results"][rep["best"]]["r2_expected"] > 0.85, "general model accuracy regressed")
    ok(all(0.70 <= c <= 0.90 for c in rep["coverage"].values()), "conformal coverage drifted from 80%")
    rd = json.loads((MODEL_DIR / "realdata_report.json").read_text())
    ok(rd["rental_conformal"]["coverage_last_fold"] > 0.70, "rental interval coverage too low")
    return bad


def main() -> None:
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest(), indent=2))
    problems = check()
    if problems:
        raise SystemExit("DATA VALIDATION FAILED:\n - " + "\n - ".join(problems))
    print("validation passed;", len(manifest()["files"]), "files in manifest")


if __name__ == "__main__":
    main()
