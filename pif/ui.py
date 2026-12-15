"""Presentation helpers: CSS, HTML cards and shared chart styling."""
from __future__ import annotations

ACCENT, ACCENT_DARK, NEG, MUTED = "#0f766e", "#134e4a", "#b91c1c", "#94a3b8"
LAYOUT = dict(font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", color="#0f172a", size=13),
              plot_bgcolor="white", paper_bgcolor="white")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame { font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }
#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
.block-container { padding-top: 1.2rem; max-width: 1180px; }
h1, h2, h3 { letter-spacing: -0.02em; font-weight: 700; }
.hero { background: linear-gradient(135deg, #134e4a 0%, #0f766e 55%, #0e7490 100%); color: #fff;
        padding: 2.2rem 2.4rem; border-radius: 18px; margin-bottom: 1.1rem;
        box-shadow: 0 10px 30px rgba(15,118,110,.25); }
.hero .eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; opacity: .8; font-weight: 600; }
.hero h1 { color: #fff; font-size: 2.3rem; line-height: 1.15; margin: .35rem 0 .5rem; padding: 0; }
.hero p { opacity: .92; font-size: 1.02rem; margin: 0; max-width: 760px; }
.hero .pills { margin-top: 1rem; display: flex; gap: .5rem; flex-wrap: wrap; }
.pill { background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.25); padding: .2rem .7rem;
        border-radius: 999px; font-size: .78rem; font-weight: 500; }
.stats { display: grid; grid-template-columns: repeat(6, 1fr); gap: .7rem; margin: .8rem 0 1.2rem; }
@media (max-width: 900px) { .stats { grid-template-columns: repeat(3, 1fr); } .hero h1 { font-size: 1.7rem; } }
.stat { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: .75rem .9rem; }
.stat .l { font-size: .7rem; text-transform: uppercase; letter-spacing: .08em; color: #64748b; font-weight: 600; }
.stat .v { font-size: 1.25rem; font-weight: 700; color: #0f172a; margin-top: .15rem; }
.cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: .9rem; margin: .6rem 0 1.2rem; }
@media (max-width: 900px) { .cards { grid-template-columns: 1fr; } }
.card { background: #fff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 1.1rem 1.2rem;
        box-shadow: 0 1px 2px rgba(15,23,42,.04); position: relative; }
.card.first { border: 2px solid #0f766e; box-shadow: 0 8px 24px rgba(15,118,110,.14); }
.card .rank { position: absolute; top: .9rem; right: 1rem; font-size: .72rem; font-weight: 700; color: #0f766e;
              background: #ccfbf1; border-radius: 999px; padding: .1rem .55rem; }
.card .name { font-weight: 700; font-size: 1.02rem; padding-right: 3rem; min-height: 2.6rem; }
.card .roi { font-size: 2.1rem; font-weight: 800; color: #0f766e; line-height: 1.1; margin-top: .2rem; }
.card .roi.neg { color: #b91c1c; }
.card .sub { color: #475569; font-size: .88rem; margin-top: .15rem; }
.card .chips { margin-top: .7rem; display: flex; gap: .4rem; flex-wrap: wrap; }
.chip { background: #f1f5f9; color: #334155; border-radius: 999px; padding: .15rem .6rem; font-size: .74rem; font-weight: 600; }
.chip.low { background: #dcfce7; color: #166534; } .chip.mod { background: #fef9c3; color: #854d0e; }
.chip.high { background: #fee2e2; color: #991b1b; }
.chip.ev-observed { background: #dbeafe; color: #1e40af; } .chip.ev-partly { background: #e0f2fe; color: #075985; }
.chip.ev-modelled { background: #f1f5f9; color: #475569; border: 1px dashed #94a3b8; }
.stTabs [data-baseweb="tab-list"] { gap: .3rem; border-bottom: 1px solid #e2e8f0; }
.stTabs [data-baseweb="tab"] { font-weight: 600; padding: .55rem .9rem; border-radius: 8px 8px 0 0; }
[data-testid="stMetric"] { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: .7rem .9rem; }
[data-testid="stMetricLabel"] p { font-size: .74rem; text-transform: uppercase; letter-spacing: .06em; color: #64748b; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
.foot { margin: 2.2rem 0 .5rem; padding-top: 1rem; border-top: 1px solid #e2e8f0; color: #64748b; font-size: .8rem; }
</style>
"""

HERO = """
<div class="hero">
  <div class="eyebrow">Passive Income Finder</div>
  <h1>Find the best passive income for any US county</h1>
  <p>Enter a place and your starting capital. Get ranked options, honest uncertainty ranges, stress tests
  and a step-by-step plan, backed by real housing data and a backtested model.</p>
  <div class="pills"><span class="pill">1,349 counties</span><span class="pill">Zillow + US Census data</span>
  <span class="pill">Backtested</span><span class="pill">Live mortgage rates</span></div>
</div>
"""


def stat_grid(items: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div class="stat"><div class="l">{l}</div><div class="v">{v}</div></div>' for l, v in items)
    return f'<div class="stats">{cells}</div>'


def risk_chip(risk: float) -> str:
    label, cls = ("Low risk", "low") if risk < 0.3 else ("Moderate risk", "mod") if risk < 0.55 else ("High risk", "high")
    return f'<span class="chip {cls}">{label}</span>'


def pick_cards(rows, pct, usd) -> str:
    out = []
    for i, r in enumerate(rows):
        cls = "first" if i == 0 else ""
        neg = "neg" if r["ROI"] < 0 else ""
        out.append(
            f'<div class="card {cls}"><span class="rank">#{i + 1}</span><div class="name">{r["Business"]}</div>'
            f'<div class="roi {neg}">{pct(r["ROI"])}</div>'
            f'<div class="sub">{usd(r["Annual profit"])} / year &middot; range {pct(r["ROI low"])} to {pct(r["ROI high"])}</div>'
            f'<div class="chips">{risk_chip(r["Risk"])}<span class="chip">{r["Hours/wk"]:.0f} hrs/week</span>'
            f'<span class="chip">{r["Ramp (mo)"]} mo to ramp</span>'
            f'<span class="chip ev-{r["Evidence"].split()[0].lower()}">{r["Evidence"]}</span></div></div>')
    return f'<div class="cards">{"".join(out)}</div>'


FOOTER = """
<div class="foot"><b>Passive Income Finder</b> &middot; Data: Zillow ZHVI/ZORI, US Census, Freddie Mac. Models: scikit-learn
(Extra Trees, HistGradientBoosting), conformal intervals, SHAP. Estimates only, not financial advice; operating-business
figures come from modelled assumptions, not observed outcomes (see the Model &amp; data tab).</div>
"""
