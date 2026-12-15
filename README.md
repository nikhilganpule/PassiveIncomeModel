# Passive Income Finder

Search any US county or city, enter your starting capital, and get ranked passive-income options with expected
returns, uncertainty ranges, stress tests, and step-by-step launch and optimization playbooks.

## Features
- **Ranked recommendations** for 35 income types across financial assets, real estate, operating and digital businesses
  (bonds/TIPS, index funds, rentals, house hacking, syndications, parking, storage, vending, ATMs, laundromats, rentals of gear/RVs/party
  equipment, books, print-on-demand, video, apps, newsletters and more), each tagged Observed / Partly observed / Modelled, filtered by your
  capital, weekly hours and risk tolerance.
- **Model comparison**: linear/ridge regression, random forest, extra trees, gradient boosting and HistGradientBoosting,
  tuned and scored on held-out counties; the winner is saved.
- **Real market data**: observed local revenue per firm (Census Nonemployer Statistics) and competitor density (County Business
  Patterns) scale the economics of laundromats, short-term rentals, car washes and storage; a revenue model is scored on held-out states.
- **Real benchmarks:** savings use the Treasury bill yield (FRED), index funds use S&P 500 history since 1950 (Shiller, conservative
  percentile), and Census BDS closure rates per sector feed a closure shock in the stress test.
- **Data validation:** each refresh writes a lineage manifest and fails on out-of-range data or accuracy/coverage regressions.
- **Supply pressure:** Census Building Permits (new units per 1,000 residents) adjust storage economics and appear in rental/storage notes.
- **Real-data rental model**: realised 36-month levered returns from Zillow rents/prices and Freddie Mac rates, evaluated with a
  purged walk-forward backtest against naive baselines.
- **Calibrated uncertainty**: split-conformal 80% intervals, with coverage checks.
- **Stress tests**: Monte Carlo (rates, price growth, vacancy, recession), named scenarios, break-even mortgage rate.
- **Explanations**: SHAP drivers for every recommendation.
- **Opportunity map** of expected ROI across ~1,350 counties, and **similar-county** search.
- **Live inputs**: the current mortgage rate is fetched on load; a monthly GitHub Action refreshes data and retrains.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pif.pipeline      # download public data (no API keys)
python -m pif.benchmarks   # real financial returns + sector closure rates
python -m pif.market        # real revenue + competition indexes
python -m pif.realdata      # real-data backtest + rental/forecast models
python -m pif.train         # compare and save the general ROI model
streamlit run app.py
pytest
```
Trained models and processed data are committed, so `streamlit run app.py` works straight after cloning.

## Honest limitations
- No public dataset of passive-income returns exists for most business types. For those, training labels come from
  transparent unit-economics assumptions (`pif/businesses.py`, `pif/simulate.py`) applied to real county data. Their reported
  accuracy is **relative to the simulator**, not real-world outcomes.
- Rental results use real outcomes, but overall return *levels* swung hugely (2017 to 2023) and can't be forecast from this data. The
  model predicts which counties beat the national average (top-decile edge and rank correlation are shown in the app) and
  levels come from explicit assumptions plus the stress test.
- The 12-month rent forecast didn't beat a plain average out of time, so it is disabled; the home-value forecast is only slightly better.
- County coverage is limited to counties with Zillow rent history (~1,350, most of the population). Other places fall back to a
  state-typical county and are labelled as such.
- Not financial advice.

## Layout
`pif/pipeline.py` data build · `pif/realdata.py` real-data models and backtest · `pif/simulate.py` + `pif/train.py` general model ·
`pif/advisor.py` predictions, Monte Carlo, SHAP, similarity · `app.py` UI · `tests/` · `.github/workflows/` CI and monthly refresh.

## Data sources
Zillow ZHVI/ZORI, US Census (Population Estimates, SAIPE, Gazetteer, County Business Patterns, Nonemployer Statistics), Freddie Mac PMMS, FRED (T-bills), Shiller S&P 500 data, Census Business Dynamics Statistics. REITs remain an assumption.
