"""Passive Income Finder: Streamlit app."""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pif import advisor as adv
from pif.businesses import BENCH, BY_KEY, CATALOG, closure_rate, evidence
from pif.data import DATA_DIR, ROOT, search_area
from pif.ui import ACCENT, CSS, FOOTER, HERO, LAYOUT, MUTED, NEG, pick_cards, stat_grid

st.set_page_config(page_title="Passive Income Finder", page_icon="💵", layout="wide", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)



@st.cache_resource
def get_resources():
    rate, src = adv.fetch_live_rate()
    return adv.load_resources(rate), rate, src


@st.cache_data(ttl=3600)
def live_rate():
    return adv.fetch_live_rate()


@st.cache_data
def county_geojson(keep: tuple):
    gj = json.loads((DATA_DIR / "counties.geojson").read_text())
    keep = set(keep)
    gj["features"] = [f for f in gj["features"] if f["id"] in keep]
    return gj


@st.cache_data(show_spinner=False)
def map_data(biz_key: str, capital: float, rate: float, _res):
    return adv.predict_all_counties(_res, BY_KEY[biz_key], capital, rate)


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def usd(x):
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


res, base_rate, rate_src = get_resources()
rep, rrep = res.report, res.real_report

# ------------------------------------------------------------------ hero + inputs
st.markdown(HERO, unsafe_allow_html=True)
with st.container(border=True):
    i1, i2 = st.columns([3, 2])
    query = i1.text_input("Where?", value="Austin, TX", placeholder="City, county or state",
                          help="Try 'Asheville, NC', 'Travis County TX', or just 'Ohio'.")
    capital = i2.number_input("Starting capital ($)", min_value=1000, max_value=5_000_000, value=100_000, step=5_000)
    with st.expander("Fine-tune: types, time, risk, ranking, mortgage rate"):
        cats = sorted({b.category for b in CATALOG})
        chosen = st.multiselect("Income types to consider", cats, default=cats)
        f1, f2, f3, f4 = st.columns(4)
        hours = f1.slider("Max hours / week", 0, 40, 10)
        risk_tol = f2.slider("Risk tolerance", 0.0, 1.0, 0.6, 0.05, help="0 = only very safe options, 1 = anything")
        rank_by = f3.selectbox("Rank by", ["Conservative ROI (low end of range)", "Expected ROI", "Annual profit"])
        live, live_src = live_rate()
        use_live = f4.checkbox(f"Live 30-yr rate: {pct(live, 2)}", value=True, help=f"Source: {live_src}")
        rate = live if use_live else f4.slider("Mortgage rate", 0.03, 0.10, float(round(base_rate, 3)), 0.0025, format="%.4f")

if rate != res.rate_now:
    res.macro_rental = adv.macro_rental_roi(res.areas, rate)
    res.rate_now = rate

area, how, suggestions = search_area(query, res.areas, res.places)
if area is None:
    st.error("Couldn't find that place. Try 'City, ST' or a county name.")
    if suggestions:
        st.write("Did you mean:", ", ".join(suggestions))
    st.stop()
if suggestions and how in ("place", "close", "exact"):
    alt = st.selectbox("Other matches", [area["label"]] + suggestions)
    if alt != area["label"]:
        area = res.areas[res.areas["label"] == alt].iloc[0]
        how = "exact"

st.markdown(f"## {area['label']}")
msgs = {"place": "Matched your city to its county (data is county-level).",
        "close": "Closest match to what you typed.",
        "state": "No county of that name in the dataset, so this is a *typical county* for the state (approximate)."}
if how in msgs:
    st.info(msgs[how])

st.markdown(stat_grid([
    ("Population", f"{float(area['pop']):,.0f}"), ("Median income", usd(float(area["median_income"]))),
    ("Typical rent", usd(float(area["median_rent"]))), ("Typical home value", usd(float(area["median_home_value"]))),
    ("Rent ÷ price (yr)", pct(float(area["median_rent"]) * 12 / float(area["median_home_value"]))),
    ("Pop. growth since 2020", f"{float(area['pop_growth_pct']):+.1f}%")]), unsafe_allow_html=True)

recs = adv.recommend(res, area, float(capital), rate, hours, risk_tol)
if not recs.empty:
    recs = recs[recs["Type"].isin(chosen or cats)]
sort_col = {"Conservative ROI (low end of range)": "Conservative ROI", "Expected ROI": "ROI",
            "Annual profit": "Annual profit"}[rank_by]
if not recs.empty:
    recs = recs.sort_values(sort_col, ascending=False).reset_index(drop=True)

tabs = st.tabs(["Recommendations", "Playbook", "Stress test", "Opportunity map", "Similar areas", "Model & data"])

# ------------------------------------------------------------------ 1. recommendations
with tabs[0]:
    if recs.empty:
        st.warning("Nothing fits those filters. Raise the hours or risk tolerance, or add capital.")
    else:
        st.markdown(pick_cards(recs.head(3).to_dict("records"), pct, usd), unsafe_allow_html=True)
        st.caption(f"Top picks for {usd(capital)}, ranked by {rank_by[0].lower() + rank_by[1:] if not rank_by.startswith(("Conservative", "Expected")) else rank_by}. Ranges are 80% intervals.")
        ch = recs.head(15)
        fig = go.Figure(go.Bar(
            y=ch["Business"][::-1], x=ch["ROI"][::-1] * 100, orientation="h",
            marker_color=[ACCENT if r >= 0 else NEG for r in ch["ROI"][::-1]],
            error_x=dict(type="data", symmetric=False, array=((ch["ROI high"] - ch["ROI"])[::-1] * 100),
                         arrayminus=((ch["ROI"] - ch["ROI low"])[::-1] * 100), color=MUTED),
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        fig.update_layout(height=60 + 38 * len(ch), margin=dict(l=0, r=10, t=10, b=0),
                          xaxis_title="Expected annual return on your capital (%), with 80% range",
                          yaxis_title=None, **LAYOUT)
        fig.update_xaxes(gridcolor="#e2e8f0", zeroline=True, zerolinecolor="#444")
        st.plotly_chart(fig, width="stretch")

        show = recs[["Business", "Type", "Evidence", "ROI", "ROI low", "ROI high", "Annual profit", "Year-1 profit", "5-yr profit",
                     "Risk", "Hours/wk", "Ramp (mo)"]].copy()
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "ROI": st.column_config.NumberColumn("Expected ROI", format="percent"),
            "ROI low": st.column_config.NumberColumn("Low (80%)", format="percent"),
            "ROI high": st.column_config.NumberColumn("High (80%)", format="percent"),
            "Annual profit": st.column_config.NumberColumn(format="dollar"),
            "Year-1 profit": st.column_config.NumberColumn(format="dollar"),
            "5-yr profit": st.column_config.NumberColumn(format="dollar"),
            "Risk": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
            "Hours/wk": st.column_config.NumberColumn(format="%.0f")})
        st.caption("Ranking uses the conservative end of the range by default, so a flashy but uncertain option "
                   "does not beat a steady one. Real-estate returns include unrealised equity gains.")
    lk = adv.locked(res, area, float(capital), rate)
    if len(lk):
        with st.expander(f"Options that need more capital ({len(lk)})"):
            st.dataframe(lk, hide_index=True, width="stretch", column_config={
                "Capital needed": st.column_config.NumberColumn(format="dollar"),
                "Short by": st.column_config.NumberColumn(format="dollar")})

# ------------------------------------------------------------------ 2. playbook
with tabs[1]:
    if recs.empty:
        st.info("No options to show.")
    else:
        choice = st.selectbox("Business", recs["Business"].tolist(), key="pb_choice")
        row = recs[recs["Business"] == choice].iloc[0]
        biz = BY_KEY[row["key"]]
        st.markdown(f"**{biz.summary}**")
        st.caption(f"Evidence level: **{evidence(biz)}**. " + {"Observed": "Numbers come from observed market history.", "Partly observed": "Modelled economics scaled by observed local revenue, competition or closure rates.", "Modelled": "Transparent assumptions only; treat as structured reasoning, not data."}[evidence(biz)])
        bench = BENCH
        cr = closure_rate(biz)
        if cr and biz.category in ("Operating", "Digital"):
            st.caption(f"Real-world check: about {cr:.0%} of establishments in this sector ({bench['sectors'][biz.sector]['name']}) "
                       "close each year (Census Business Dynamics Statistics, 10-year average). The stress test includes this.")
        if biz.key == "index":
            ix = bench["financial"]["index"]
            st.caption(f"Real-world check: since 1950 the S&P 500 had a losing 12-month stretch {ix['p_losing_year']:.0%} of the time, "
                       f"worst {ix['worst_12m']:.0%}; return assumption is conservative (25th-percentile rolling 10-year real return + inflation).")
        if biz.key == "hysa":
            st.caption(f"Based on the 3-month Treasury bill yield ({bench['financial']['hysa']['expected']:.2%}, trailing 12 months, FRED).")
        m = st.columns(4)
        m[0].metric("Expected ROI", pct(row["ROI"]), f"{pct(row['ROI low'])} to {pct(row['ROI high'])}", delta_color="off")
        m[1].metric("Annual profit", usd(row["Annual profit"]))
        m[2].metric("Capital per unit", usd(row["Min capital"]) if row["Min capital"] > 100 else "any amount")
        m[3].metric("Time to steady income", f"{biz.ramp_months} months")

        left, right = st.columns(2)
        with left:
            st.subheader("Why the model says this")
            try:
                drivers = adv.explain(res, area, biz.key, float(capital), rate)
            except Exception:  # pragma: no cover
                drivers = []
            if drivers:
                d = pd.DataFrame(drivers, columns=["Driver", "pts"])
                d["pts"] *= 100
                f2 = px.bar(d[::-1], x="pts", y="Driver", orientation="h",
                            color=d[::-1]["pts"] >= 0, color_discrete_map={True: ACCENT, False: NEG})
                f2.update_layout(showlegend=False, height=260, margin=dict(l=0, r=10, t=10, b=0),
                                 xaxis_title="Effect on ROI vs. a typical case (percentage points)", yaxis_title=None,
                                 **LAYOUT)
                st.plotly_chart(f2, width="stretch")
                st.caption("SHAP values from the trained model: how much each factor pushed this prediction up or down.")
            else:
                st.caption("No county-level drivers available for this option.")
            for n in adv.area_notes(area, biz.key, rate):
                st.write("• " + n)
        with right:
            st.subheader("5-year outlook")
            yp = adv.year_profits(float(row["ROI"]), float(capital), biz.ramp_months)
            f3 = go.Figure(go.Bar(x=[f"Year {i + 1}" for i in range(5)], y=yp, marker_color=ACCENT))
            f3.update_layout(height=260, margin=dict(l=0, r=10, t=10, b=0), yaxis_title="Profit ($)", **LAYOUT)
            f3.update_yaxes(gridcolor="#e2e8f0")
            st.plotly_chart(f3, width="stretch")
            fips = str(area.get("fips"))
            if biz.key in ("rental", "str") and fips in res.real.index:
                r0 = res.real.loc[fips]
                vg = adv.MACRO["value_growth"] + float(r0.get("value_growth_rel_fc", 0))
                st.write(f"Projected home-value growth here: **{vg:+.1%}/yr** "
                         f"(long-run {adv.MACRO['value_growth']:.1%} plus the model's county edge).")

        st.subheader("Step-by-step launch plan")
        for i, s in enumerate(biz.steps, 1):
            st.write(f"**{i}.** {s}")
        st.subheader("How to optimize for more profit")
        for s in biz.optimize:
            st.write("• " + s)
        if biz.pitfalls:
            st.warning("**Watch out:** " + " ".join(biz.pitfalls))

# ------------------------------------------------------------------ 3. stress test
with tabs[2]:
    if recs.empty:
        st.info("No options to show.")
    else:
        pick = st.selectbox("Business to stress-test", recs["Business"].tolist(), key="mc_pick")
        key = recs[recs["Business"] == pick].iloc[0]["key"]
        s1, s2, s3 = st.columns(3)
        rate_vol = s1.slider("Rate volatility (± pts)", 0.0, 0.03, 0.01, 0.0025)
        growth_vol = s2.slider("Price-growth volatility (± pts)", 0.0, 0.06, 0.025, 0.005)
        rec_p = s3.slider("Recession probability", 0.0, 0.5, 0.15, 0.05)
        mc = adv.monte_carlo(res, area, key, float(capital), rate, rate_vol=rate_vol, growth_vol=growth_vol,
                             recession_prob=rec_p)
        k = st.columns(5)
        k[0].metric("Chance of losing money", pct(mc["p_loss"], 0))
        k[1].metric("Bad year (10th pct)", pct(mc["p10"]))
        k[2].metric("Typical (median)", pct(mc["p50"]))
        k[3].metric("Good year (90th pct)", pct(mc["p90"]))
        be = adv.break_even_rate(res, area, key, float(capital), rate)
        k[4].metric("Break-even mortgage rate", pct(be, 2) if be else "n/a")
        h = px.histogram(x=mc["roi"] * 100, nbins=60, color_discrete_sequence=[ACCENT])
        h.add_vline(x=0, line_color="#444")
        h.update_layout(height=300, margin=dict(l=0, r=10, t=10, b=0), xaxis_title="Annual return (%)",
                        yaxis_title="Simulations", **LAYOUT, bargap=0.02)
        st.plotly_chart(h, width="stretch")
        st.subheader("Named scenarios")
        sc = adv.scenario_table(res, area, key, float(capital), rate)
        st.dataframe(sc, hide_index=True, width="stretch", column_config={
            "ROI": st.column_config.NumberColumn(format="percent"),
            "Annual profit": st.column_config.NumberColumn(format="dollar")})
        if key in ("rental", "str"):
            grid = np.linspace(0.04, 0.10, 13)
            line = []
            af = adv.area_frame(res, area, rate)
            pred = float(adv.predict_roi(res, af, BY_KEY[key], float(capital), rate)["roi"][0])
            base0 = adv._shifted(res, BY_KEY[key], af, float(capital), rate, 0, 0, 0, 0)[0]
            for g in grid:
                line.append(pred + adv._shifted(res, BY_KEY[key], af, float(capital), g, 0, 0, 0, 0)[0] - base0)
            f4 = go.Figure(go.Scatter(x=grid * 100, y=np.array(line) * 100, mode="lines+markers", line_color=ACCENT))
            f4.add_hline(y=0, line_color="#444")
            f4.update_layout(height=260, margin=dict(l=0, r=10, t=10, b=0), xaxis_title="30-yr mortgage rate (%)",
                             yaxis_title="Annual ROI (%)", **LAYOUT)
            st.plotly_chart(f4, width="stretch")
        st.caption("Method: the trained model sets the centre; random rate, price-growth, vacancy and recession "
                   "shocks plus business-specific noise are layered on via the same unit-economics used in training.")

# ------------------------------------------------------------------ 4. map
with tabs[3]:
    mb = st.selectbox("Business type", [b.name for b in CATALOG if b.key not in ("hysa", "index", "reit")],
                      index=[b.key for b in CATALOG if b.key not in ("hysa", "index", "reit")].index("rental"))
    bkey = next(b.key for b in CATALOG if b.name == mb)
    md = map_data(bkey, float(capital), rate, res)
    md = md[md["feasible"]]
    if md.empty:
        st.warning("No county in the dataset is affordable at this capital for that business.")
    else:
        lo, hi = float(md["ROI"].quantile(0.02)), float(md["ROI"].quantile(0.98))
        gj = county_geojson(tuple(md["fips"]))
        fm = px.choropleth(md, geojson=gj, locations="fips", color=md["ROI"] * 100, hover_name="label",
                           color_continuous_scale="RdYlBu", range_color=(lo * 100, hi * 100), scope="usa",
                           labels={"color": "ROI %"})
        fm.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fm, width="stretch")
        st.caption(f"{len(md):,} counties where {usd(capital)} is enough to start. Counties without Zillow rent "
                   "history are not shown.")
        states = ["All"] + sorted(md["state"].unique())
        sel = st.selectbox("Filter list by state", states)
        lst = md if sel == "All" else md[md["state"] == sel]
        st.dataframe(lst.sort_values("ROI", ascending=False).head(15)[["label", "pop", "ROI"]], hide_index=True,
                     width="stretch", column_config={"label": "County", "pop": st.column_config.NumberColumn("Population", format="localized"),
                                                     "ROI": st.column_config.NumberColumn("Expected ROI", format="percent")})

# ------------------------------------------------------------------ 5. similar areas
with tabs[4]:
    sim = adv.similar_areas(res, area, 5)
    st.write("Counties with the most similar demographics and housing economics. Useful as a sanity check, and "
             "as evidence to lean on when a place has little history of its own.")
    st.dataframe(sim, hide_index=True, width="stretch", column_config={
        "label": "County", "pop": st.column_config.NumberColumn("Population", format="localized"),
        "median_income": st.column_config.NumberColumn("Income", format="dollar"),
        "median_rent": st.column_config.NumberColumn("Rent", format="dollar"),
        "median_home_value": st.column_config.NumberColumn("Home value", format="dollar"),
        "distance": st.column_config.NumberColumn("Distance", format="%.2f", help="Lower is more similar")})
    rows = []
    for _, s in sim.iterrows():
        a2 = res.areas[res.areas["label"] == s["label"]].iloc[0]
        r2 = adv.recommend(res, a2, float(capital), rate, hours, risk_tol)
        rows.append({"County": s["label"], "Best option": r2.iloc[0]["Business"] if len(r2) else "n/a",
                     "Expected ROI": r2.iloc[0]["ROI"] if len(r2) else np.nan})
    st.subheader("Their best options at your capital")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Expected ROI": st.column_config.NumberColumn(format="percent")})

# ------------------------------------------------------------------ 6. model & data
with tabs[5]:
    st.subheader("What is real and what is modelled")
    st.markdown(
        "- **Real data:** county demographics (US Census), home values and rents (Zillow), mortgage rates "
        "(Freddie Mac). Long-term rental returns are learned from **realised** past outcomes.\n"
        "- **Simulated labels:** no public dataset of returns exists for vending, laundromats, storage, car washes, EV "
        "charging, short-term rentals, Turo-style rentals and online businesses. For these, "
        "training labels come from transparent unit-economics assumptions (see `pif/businesses.py`) applied to real "
        "county features. The model generalises that logic and shows uncertainty, but its accuracy is measured "
        "against the simulator, **not real outcomes**. Treat those estimates as structured reasoning, not data.\n"
        "- **Safe options:** savings use the real Treasury bill yield and index funds use S&P 500 history since 1950 (conservative "
        "percentile); REITs remain an explicit assumption.\n- **Business risk:** observed establishment closure rates (Census BDS) feed the stress test.")

    st.subheader("Model comparison: operating and digital businesses")
    if rep:
        ceil = rep.get("noise_ceiling", {})
        tbl = pd.DataFrame(rep["results"]).T.reset_index().rename(columns={"index": "Model"})
        keep = [c for c in ["Model", "r2_expected", "r2", "mae"] if c in tbl]
        tbl = tbl[keep].rename(columns={"r2_expected": "R² vs expected ROI", "r2": "R² vs noisy outcomes", "mae": "MAE"})
        st.dataframe(tbl.sort_values("R² vs expected ROI", ascending=False), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in tbl.columns if c != "Model"})
        st.caption(f"Winner: **{rep['best']}**. Scored on counties it never saw during training (grouped cross-validation). "
                   f"Outcome noise is built in, so even a perfect model scores R² {ceil.get('r2', 0):.2f} against noisy "
                   "outcomes; the first column is the fairer measure. Linear regression cannot capture the "
                   "interactions (capital × business × location), which is why tree models win.")
        cov = rep.get("coverage", {})
        if cov:
            st.write(f"**Interval calibration:** the stated 80% ranges covered {np.mean(list(cov.values())):.0%} of "
                     "held-out outcomes on average (min "
                     f"{min(cov.values()):.0%}, max {max(cov.values()):.0%}).")

    st.subheader("Real market data: local revenue and competition")
    mrep = json.loads((ROOT / "models" / "market_report.json").read_text()) if (ROOT / "models" / "market_report.json").exists() else {}
    if mrep:
        rows = []
        for col, label in (("laundry_idx", "Laundries (coin-op)"), ("lodging_idx", "Lodging / short-term rentals")):
            r = mrep[col]
            rows.append({"Market": label, "Counties with data": r["n_counties"],
                         "Median receipts per firm": r["median_receipts_per_firm"], "Best model": r["best"],
                         "Held-out R²": r[r["best"]]["r2"], "Baseline R²": r["Median baseline"]["r2"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "Median receipts per firm": st.column_config.NumberColumn(format="dollar"),
            "Held-out R²": st.column_config.NumberColumn(format="%.3f"), "Baseline R²": st.column_config.NumberColumn(format="%.3f")})
        st.markdown(
            "- **Observed, not assumed:** Census Nonemployer Statistics give real receipts per small firm by county; "
            "County Business Patterns give competitor counts (car washes, self-storage). These scale the modelled "
            "economics for laundromats, short-term rentals, car washes and storage.\n"
            "- **Finding:** county demographics explain little of local small-business revenue (held-out R² "
            "about 0.1, scored on unseen states), so where a county has enough firms the app trusts the observed value "
            "and uses the model only to fill gaps.\n"
            "- **Limit:** nonemployer firms are small owner-operators, so receipts are used as a *relative* demand index, "
            "not an absolute revenue forecast.")

    st.subheader("Real-data backtest: rental returns (walk-forward, trained only on the past)")
    if rrep:
        pooled = pd.DataFrame(rrep["rental_pooled"]).T.reset_index().rename(columns={"index": "Model"})
        pooled = pooled.rename(columns={"r2": "R²", "mae": "MAE", "spearman": "Rank corr.", "top_decile": "Top-decile edge"})
        st.dataframe(pooled, hide_index=True, width="stretch", column_config={
            "R²": st.column_config.NumberColumn(format="%.3f"), "MAE": st.column_config.NumberColumn(format="%.3f"),
            "Rank corr.": st.column_config.NumberColumn(format="%.3f"),
            "Top-decile edge": st.column_config.NumberColumn(format="percent")})
        yrs = [f["fold"] for f in rrep["rental_folds"]]
        bt = pd.DataFrame({
            "Purchase year": yrs * 3,
            "Strategy": ["Model's top 10% of counties"] * len(yrs) + ["Naive: extrapolate recent growth"] * len(yrs)
                        + ["Average county"] * len(yrs),
            "Edge vs national avg (pts/yr)": [f[rrep["rental_best"]]["top_decile"] * 100 for f in rrep["rental_folds"]]
                        + [f["Naive trailing-growth"]["top_decile"] * 100 for f in rrep["rental_folds"]] + [0.0] * len(yrs)})
        fb = px.bar(bt, x="Purchase year", y="Edge vs national avg (pts/yr)", color="Strategy", barmode="group",
                    color_discrete_map={"Model's top 10% of counties": ACCENT, "Naive: extrapolate recent growth": MUTED,
                                        "Average county": "#cbd5e1"})
        fb.update_layout(height=300, margin=dict(l=0, r=10, t=10, b=0), xaxis=dict(type="category"), **LAYOUT)
        fb.update_yaxes(gridcolor="#e2e8f0")
        st.plotly_chart(fb, width="stretch")
        st.caption("If you had bought in the counties the model ranked in its top 10% (trained only on data available "
                   "before each year), how much faster did your realised 3-year levered return grow than the national average?")
        cf = rrep.get("rental_conformal", {})
        st.markdown(
            f"- Target: each county's realised 36-month levered return versus the national average that month, tested on "
            f"{', '.join(str(f['fold']) for f in rrep['rental_folds'])} purchase years with a purge so training outcomes "
            "never overlap the test period.\n"
            f"- **Best model: {rrep['rental_best']}.** Counties it ranked in the top 10% beat the national average by "
            f"{pooled.set_index('Model').loc[rrep['rental_best'], 'Top-decile edge']:+.1%} a year, against "
            f"{pooled.set_index('Model').loc['Naive trailing-growth', 'Top-decile edge']:+.1%} for naively extrapolating recent growth.\n"
            f"- 80% intervals covered **{cf.get('coverage_last_fold', 0):.0%}** of outcomes in the final, unseen fold.\n"
            "- **Limits:** the overall level of returns swung enormously between 2017 and 2023 (rates, pandemic boom), "
            "and no model here can forecast that; it is handled by explicit assumptions and the stress test. County "
            "ranking skill is real but modest. The 12-month rent forecast did not beat a plain average, so it is not used.")

    st.subheader("Data freshness")
    mf = DATA_DIR / "manifest.json"
    if mf.exists():
        st.caption(f"Data manifest built {json.loads(mf.read_text())['built']}; every refresh runs range and accuracy checks and "
                   "fails rather than publishing bad data.")
    st.write(f"Housing data through **{rrep.get('asof', 'n/a')}**; mortgage rate fetched {live_src}; "
             f"geography: {len(res.areas):,} counties ({res.areas.attrs.get('source', '')}). "
             "A scheduled job (`.github/workflows/refresh.yml`) refreshes data and retrains monthly.")

st.markdown(FOOTER, unsafe_allow_html=True)
