"""Verifies the environment end to end. `python check_install.py` (full) or `--quick` (imports + tiny model)."""
import importlib
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
quick = "--quick" in sys.argv
REQUIRED = ["streamlit", "pandas", "numpy", "sklearn", "plotly", "openpyxl", "joblib"]
OPTIONAL = {"xgboost": "advanced model falls back to Random Forest", "shap": "explanations fall back to occlusion values"}
bad = False
print(f"Python {sys.version.split()[0]}")
for name in REQUIRED:
    try:
        print(f"  OK       {name:<10} {getattr(importlib.import_module(name), '__version__', '')}")
    except Exception as e:
        bad = True
        print(f"  MISSING  {name:<10} {e}")
for name, why in OPTIONAL.items():
    try:
        print(f"  OK       {name:<10} {getattr(importlib.import_module(name), '__version__', '')}")
    except Exception as e:
        print(f"  WARNING  {name:<10} not usable ({type(e).__name__}); {why}")
if bad:
    sys.exit("Required packages missing: run  pip install -r requirements.txt")

from src.data_pipeline import load_panel, validate_panel  # noqa: E402
from src import modeling as M  # noqa: E402

panel = load_panel()
if panel.empty:
    sys.exit("data/processed/vaxinsight_dtp_wuenic_country_year.csv is missing or empty")
rep = validate_panel(panel)
print(f"  Data: {len(panel):,} rows, {panel.iso3.nunique()} countries, {panel.year.min()}-{panel.year.max()}; "
      f"validation {'clean' if (rep.Status == 'OK').all() else 'has items to review'}")
t0 = time.time()
res = M.train_models(panel if not quick else panel[panel.year >= 2008])
print(f"  Models trained in {time.time() - t0:.0f}s: advanced={res['metrics']['advanced_model_name']}, "
      f"macro-F1={res['metrics']['advanced']['macro_f1']:.3f}, {len(res['scored'])} countries scored")
df, err = M.shap_explanation(res["bundle"], res["latest"].iloc[0])
if err:
    sys.exit(f"Explanation failed: {err}")
print(f"  Explanation OK via: {df.method.iloc[0]}")
print("\nAll checks passed. Start the app with:  python -m streamlit run app.py")
