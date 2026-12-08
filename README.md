# VaxInsight — DTP Immunization Intelligence

A Streamlit academic prototype for exploring WHO/UNICEF WUENIC DTP1 and DTP3 coverage, calculating DTP1→DTP3 dropout,
predicting next-year dropout and risk tier, and explaining tree-model predictions with SHAP.

## Quick start (Windows)

1. Install Python 3.11 from python.org (tick **Add to PATH** and the **py launcher**).
2. Unzip the project, then run `.\run_windows.ps1` in PowerShell.
   The first run creates `.venv`, installs `requirements.txt`, verifies the install (`check_install.py`) and opens
   http://localhost:8501.
3. Run the tests any time with `.\run_tests.ps1`.

Manual route:

```powershell
cd path\to\VaxInsight_DTP
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_install.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If PowerShell blocks scripts, use `powershell -ExecutionPolicy Bypass -File .\run_windows.ps1`.

## Current data snapshot

`data/processed/vaxinsight_dtp_wuenic_country_year.csv`: 5,051 country-year rows, 195 countries, **2000–2025**, no missing
DTP1/DTP3 values. The requested 1980–2025 range is not available in these extracts; the app shows the observed range and
never fills missing years. Confidence grades and extrapolation flags are not in the extracts and are not inferred.

To replace or extend the data, open the app's **Data workspace** and upload the DTP1 and DTP3 country workbooks (or a
processed panel CSV). The loader keeps `COVERAGE_CATEGORY = WUENIC`, `GROUP = COUNTRIES`, `ANTIGEN = DTPCV1/DTPCV3`,
merges by ISO3/country/year and reports data-quality checks on the *Data & Sources* page.

## Model design

- Features use only data available through year `t` (verified by a leakage test); the target is DTP1→DTP3 dropout at `t+1`.
  Features: current coverage/dropout/gap, lags, changes, 3-year rolling mean/std, expanding mean/max, years observed.
- Risk tiers (Low/Medium/High) use cut-offs at the 60th/85th percentile of **training** targets only.
- Validation is chronological: train on feature years before 2020, test on 2020–2024.
- Classifiers: Logistic Regression (baseline) and XGBoost (Random Forest fallback if XGBoost is absent), class-balanced.
- Regressor: Random Forest for next-year dropout %, with a 10–90th-percentile tree range per country.
- Reported: macro-F1, High-risk recall, accuracy, confusion matrix, MAE, RMSE, R², and a **persistence benchmark**
  ("next year = this year") for both tasks.
- Explanations: SHAP `TreeExplainer` on the tree model; if SHAP is not installed the app shows a clearly labelled
  occlusion fallback instead. Global importance falls back to permutation importance.

### Honest performance summary

Measured on the 2020–2024 hold-out with the Random Forest fallback (no XGBoost in the build sandbox; your numbers with
XGBoost will differ slightly):

| | Macro-F1 | High-risk recall | MAE (pp) |
|---|---|---|---|
| Logistic Regression | 0.772 | 0.750 | – |
| Random Forest / XGBoost | 0.777 | 0.743 | 2.25 |
| Persistence benchmark | 0.796 | – | 1.87 |

The models detect High-risk countries well above chance, but **they do not beat the persistence benchmark**. This held at
every rolling origin from 2008–2024, not only during COVID, and blending model + persistence did not help: WUENIC series are
smooth, integer-rounded and strongly autocorrelated, so coverage history alone adds little beyond the current value. The app
shows this comparison and warns when it applies. Treat results as exploratory screening, not forecasts. Adding external
predictors (income group, health expenditure, WHO AFRO indicators) is the most promising next step.

## Tests

```powershell
.\run_tests.ps1                      # or: .venv\Scripts\python.exe -m pytest tests -v
```

- `test_pipeline_features.py`: workbook merge/filtering, dropout formula, no-future-leakage, year-gap handling.
- `test_modeling.py`: chronological split, training-only thresholds, metric validity, predictions, explanations, save/reload.
- `test_app_headless.py`: runs every app page's logic against a stubbed UI (no Streamlit needed).
- `test_app_streamlit.py`: real Streamlit `AppTest` rendering of every page, training and SHAP country switching.

## Project layout

```text
app.py                  Streamlit dashboard (5 pages)
check_install.py        environment + end-to-end verification
run_windows.ps1         one-step Windows launcher;  run_tests.ps1
src/data_pipeline.py    workbook loading, merging, validation
src/features.py         leakage-safe features
src/modeling.py         training, evaluation, scoring, SHAP/fallbacks, save/load
data/raw/  data/processed/  models/  tests/  .streamlit/config.toml
```

## Sources

- WHO Immunization Data Portal: https://immunizationdata.who.int/
- UNICEF immunization datasets: https://data.unicef.org/resources/dataset/immunization/
- WHO/UNICEF WUENIC methodology: https://www.who.int/teams/immunization-vaccines-and-biologicals/immunization-analysis-and-insights/global-monitoring/immunization-coverage/who-unicef-estimates-of-national-immunization-coverage

WUENIC historical estimates are revised between annual releases; record the dataset vintage with each refresh. The model is
exploratory and country-level; it does not establish causality or support clinical/policy decisions.
