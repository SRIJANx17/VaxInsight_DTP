"""Chronological training, evaluation, scoring and explanation for DTP dropout risk."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from .features import FEATURES, TARGET, build_feature_table, split_supervised_latest

try:  # optional heavy dependencies
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None
try:
    import shap
except Exception:  # pragma: no cover
    shap = None

CLASSES = ["Low", "Medium", "High"]
HIGH = 2
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
RESULT_PATH = MODELS_DIR / "vaxinsight_result.joblib"
PREDICTIONS_PATH = MODELS_DIR / "vaxinsight_dtp_risk_predictions.csv"


# --------------------------------------------------------------------------- helpers
def risk_thresholds(y_train, quantiles=(0.60, 0.85)) -> tuple[float, float]:
    """Medium / High cut-offs estimated from *training* targets only."""
    lo, hi = np.quantile(np.asarray(y_train, float), quantiles)
    if hi <= lo:
        raise ValueError("Degenerate risk thresholds: training targets have too little spread.")
    return float(lo), float(hi)


def assign_tier(values, thresholds) -> np.ndarray:
    v = np.asarray(values, float)
    lo, hi = thresholds
    return np.where(v >= hi, 2, np.where(v >= lo, 1, 0)).astype(int)


def data_fingerprint(panel: pd.DataFrame) -> str:
    cols = ["iso3", "year", "DTP1_coverage", "DTP3_coverage"]
    h = pd.util.hash_pandas_object(panel[cols].reset_index(drop=True), index=False).sum()
    return hashlib.sha1(f"{len(panel)}-{h}".encode()).hexdigest()[:12]


def _make_lr(seed):
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed))])


def _make_advanced(seed):
    if XGBClassifier is not None:
        clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                            colsample_bytree=0.9, objective="multi:softprob", eval_metric="mlogloss",
                            random_state=seed, n_jobs=1, verbosity=0)
        return "XGBoost", Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", clf)]), True
    clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample",
                                 random_state=seed, n_jobs=-1)
    return "Random Forest (XGBoost unavailable)", Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("clf", clf)]), False


def _make_reg(seed):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("reg", RandomForestRegressor(n_estimators=400, min_samples_leaf=3,
                                                   random_state=seed, n_jobs=-1))])


def _fit_clf(pipe, X, y, balanced_weights: bool):
    if balanced_weights:
        pipe.fit(X, y, clf__sample_weight=compute_sample_weight("balanced", y))
    else:
        pipe.fit(X, y)
    return pipe


def _clf_metrics(y_true, y_pred) -> dict:
    has_high = (np.asarray(y_true) == HIGH).any()
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "high_risk_recall": float(recall_score(y_true, y_pred, labels=[HIGH], average=None,
                                               zero_division=0)[0]) if has_high else float("nan"),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def _proba_full(pipe, X) -> np.ndarray:
    """predict_proba as an (n, 3) array even if a class was absent from training."""
    p = pipe.predict_proba(X)
    full = np.zeros((len(X), 3))
    full[:, pipe.classes_.astype(int)] = p
    return full


def _reg_interval(reg_pipe, X, lo=10, hi=90):
    Xt = reg_pipe.named_steps["imputer"].transform(X)
    per_tree = np.column_stack([t.predict(Xt) for t in reg_pipe.named_steps["reg"].estimators_])
    return np.percentile(per_tree, lo, axis=1), np.percentile(per_tree, hi, axis=1)


# --------------------------------------------------------------------------- training
def train_models(panel: pd.DataFrame, test_years: int = 5, quantiles=(0.60, 0.85),
                 random_state: int = 42) -> dict:
    table = build_feature_table(panel)
    sup, latest = split_supervised_latest(table)
    if sup.empty or latest.empty:
        raise ValueError("Not enough country-year history to build supervised rows.")
    last_feat_year = int(sup["year"].max())
    test_start = last_feat_year - test_years + 1
    train, test = sup[sup["year"] < test_start], sup[sup["year"] >= test_start]
    if len(train) < 200 or len(test) < 50:
        raise ValueError(f"Chronological split too small (train={len(train)}, test={len(test)}).")

    thr_eval = risk_thresholds(train[TARGET], quantiles)
    ytr, yte = assign_tier(train[TARGET], thr_eval), assign_tier(test[TARGET], thr_eval)
    Xtr, Xte = train[FEATURES], test[FEATURES]

    # --- evaluation-stage models: trained on the past only
    lr = _make_lr(random_state).fit(Xtr, ytr)
    adv_name, adv_pipe, adv_is_xgb = _make_advanced(random_state)
    adv = _fit_clf(adv_pipe, Xtr, ytr, adv_is_xgb)
    reg = _make_reg(random_state).fit(Xtr, train[TARGET])

    m_lr, m_adv = _clf_metrics(yte, lr.predict(Xte)), _clf_metrics(yte, adv.predict(Xte))
    persist_tier = assign_tier(test["dropout"], thr_eval)
    pred_reg = np.clip(reg.predict(Xte), 0, None)
    persist_reg = test["dropout"].to_numpy()
    rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))  # noqa: E731
    selected = "Logistic Regression" if m_lr["macro_f1"] > m_adv["macro_f1"] else adv_name
    metrics = {
        "baseline": m_lr, "advanced": m_adv, "advanced_model_name": adv_name, "selected_model": selected,
        "persistence_macro_f1": float(f1_score(yte, persist_tier, average="macro", labels=[0, 1, 2], zero_division=0)),
        "persistence_mae": float(mean_absolute_error(test[TARGET], persist_reg)),
        "persistence_rmse": rmse(test[TARGET], persist_reg),
        "dropout_mae": float(mean_absolute_error(test[TARGET], pred_reg)),
        "dropout_rmse": rmse(test[TARGET], pred_reg),
        "dropout_r2": float(r2_score(test[TARGET], pred_reg)),
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "test_start_feature_year": int(test_start), "last_feature_year": last_feat_year,
        "thresholds_eval": {"medium": thr_eval[0], "high": thr_eval[1]},
        "test_class_counts": {CLASSES[i]: int((yte == i).sum()) for i in range(3)},
    }
    sel_pipe_eval = lr if selected == "Logistic Regression" else adv
    selected_pred = sel_pipe_eval.predict(Xte)
    test_eval = test[["iso3", "country", "year"]].copy()
    test_eval["actual_dropout"], test_eval["predicted_dropout"] = test[TARGET].to_numpy(), pred_reg
    test_eval["persistence_dropout"] = test["dropout"].to_numpy()
    test_eval["actual_tier"] = [CLASSES[i] for i in yte]
    test_eval["predicted_tier"] = [CLASSES[i] for i in selected_pred]
    metrics["selected_confusion_matrix"] = confusion_matrix(yte, selected_pred, labels=[0, 1, 2]).tolist()

    # global importance on the held-out period (permutation: model-agnostic, always available)
    perm = permutation_importance(adv, Xte, yte, scoring="f1_macro", n_repeats=8,
                                  random_state=random_state, n_jobs=1)
    importance = pd.DataFrame({"feature": FEATURES, "importance": perm.importances_mean,
                               "std": perm.importances_std}).sort_values("importance", ascending=False)

    # --- final models: refit on every labelled row (thresholds re-estimated from labelled targets)
    thr_final = risk_thresholds(sup[TARGET], quantiles)
    yall = assign_tier(sup[TARGET], thr_final)
    Xall = sup[FEATURES]
    lr_f = _make_lr(random_state).fit(Xall, yall)
    _, adv_pipe_f, _ = _make_advanced(random_state)
    adv_f = _fit_clf(adv_pipe_f, Xall, yall, adv_is_xgb)
    reg_f = _make_reg(random_state).fit(Xall, sup[TARGET])
    sel_f = lr_f if selected == "Logistic Regression" else adv_f

    Xlat = latest[FEATURES]
    proba = _proba_full(sel_f, Xlat)
    lo, hi = _reg_interval(reg_f, Xlat)
    pred_drop = np.clip(reg_f.predict(Xlat), 0, None)
    scored = pd.DataFrame({
        "iso3": latest["iso3"], "country": latest["country"], "year": latest["year"].astype(int),
        "predicted_year": latest["year"].astype(int) + 1,
        "current_dropout_percent": latest["dropout"].round(2),
        "predicted_dropout_percent": np.round(pred_drop, 2),
        "predicted_range_low": np.round(np.clip(lo, 0, None), 2),
        "predicted_range_high": np.round(np.clip(hi, 0, None), 2),
        "predicted_change_pp": np.round(pred_drop - latest["dropout"].to_numpy(), 2),
        "high_risk_probability": np.round(proba[:, HIGH], 4),
        "risk_tier": [CLASSES[i] for i in proba.argmax(axis=1)],
        "model": selected,
    })
    bundle = {
        "features": FEATURES, "classes": CLASSES, "adv_name": adv_name, "adv": adv_f, "lr": lr_f,
        "reg": reg_f, "selected": selected, "thresholds_final": thr_final,
        "feature_medians": Xall.median().to_dict(), "background": Xall.sample(min(200, len(Xall)), random_state=0),
        "explainer": None,
    }
    metrics["thresholds_final"] = {"medium": thr_final[0], "high": thr_final[1]}
    result = {
        "scored": scored, "metrics": metrics, "model_name": selected, "bundle": bundle,
        "supervised": sup, "latest": latest, "test_eval": test_eval, "importance": importance,
        "fingerprint": data_fingerprint(panel), "shap_available": shap is not None,
        "xgboost_available": XGBClassifier is not None,
    }
    try:  # persist so the app can reload without retraining
        save_result(result)
    except Exception:
        pass
    return result


# --------------------------------------------------------------------------- persistence
def save_result(result: dict) -> None:
    import joblib
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    result["bundle"]["explainer"] = None            # explainer is rebuilt lazily
    joblib.dump(result, RESULT_PATH)
    result["scored"].to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig")


def load_result(panel: pd.DataFrame | None = None):
    """Load a saved result; returns None if missing, unreadable or built from different data."""
    if not RESULT_PATH.exists():
        return None
    try:
        import joblib
        res = joblib.load(RESULT_PATH)
        if panel is not None and res.get("fingerprint") != data_fingerprint(panel):
            return None
        # models built without XGBoost/SHAP must not be reused once those are installed (and vice versa)
        if res.get("xgboost_available") != (XGBClassifier is not None) or res.get("shap_available") != (shap is not None):
            return None
        return res
    except Exception:
        return None


# --------------------------------------------------------------------------- explanation
def _high_class_values(sv, n_features: int) -> np.ndarray:
    """Normalise the different shapes shap returns to one vector for the High class."""
    if isinstance(sv, list):                      # old API: list[class] -> (n, f)
        return np.asarray(sv[HIGH])[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:                              # (n, f, classes)
        return sv[0, :, HIGH]
    if sv.ndim == 2 and sv.shape[1] == n_features:
        return sv[0]
    raise ValueError(f"Unexpected SHAP output shape {sv.shape}")


def _occlusion(bundle, row_df) -> np.ndarray:
    """Fallback local explanation: change in P(High) when one feature is set to its training median."""
    pipe = bundle["adv"]
    base = _proba_full(pipe, row_df)[0, HIGH]
    out = []
    for f in bundle["features"]:
        alt = row_df.copy()
        alt[f] = bundle["feature_medians"][f]
        out.append(base - _proba_full(pipe, alt)[0, HIGH])
    return np.array(out)


def shap_explanation(bundle: dict, row: pd.Series):
    """Local explanation of P(High risk) for one country-year.

    Returns (DataFrame[feature, feature_value, shap_value, method], error). Uses SHAP's TreeExplainer on
    the tree model when SHAP is installed; otherwise a clearly labelled occlusion fallback.
    """
    feats = bundle["features"]
    row_df = pd.DataFrame([row[feats].astype(float).to_dict()])[feats]
    method, values = None, None
    if shap is not None:
        try:
            if bundle.get("explainer") is None:
                bundle["explainer"] = shap.TreeExplainer(bundle["adv"].named_steps["clf"])
            Xt = pd.DataFrame(bundle["adv"].named_steps["imputer"].transform(row_df), columns=feats)
            values = _high_class_values(bundle["explainer"].shap_values(Xt), len(feats))
            method = f"SHAP TreeExplainer ({bundle['adv_name']}, log-odds/margin units for the High class)"
        except Exception as exc:
            method = f"Occlusion fallback (SHAP failed: {type(exc).__name__})"
    else:
        method = "Occlusion fallback (SHAP not installed; values are change in High-risk probability, not SHAP)"
    if values is None:
        try:
            values = _occlusion(bundle, row_df)
        except Exception as exc:
            return None, f"Explanation failed: {exc}"
    df = pd.DataFrame({"feature": feats, "feature_value": row_df.iloc[0].to_numpy(),
                       "shap_value": np.asarray(values, float), "method": method})
    df = df.reindex(df["shap_value"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return df, None


def global_shap(bundle: dict, X: pd.DataFrame, max_rows: int = 400):
    """Mean |SHAP| for the High class over a sample of rows, or None if SHAP is unavailable."""
    if shap is None:
        return None
    try:
        feats = bundle["features"]
        Xs = X[feats].sample(min(max_rows, len(X)), random_state=0)
        Xt = pd.DataFrame(bundle["adv"].named_steps["imputer"].transform(Xs), columns=feats)
        sv = shap.TreeExplainer(bundle["adv"].named_steps["clf"]).shap_values(Xt)
        arr = np.asarray(sv[HIGH]) if isinstance(sv, list) else np.asarray(sv)
        arr = arr[:, :, HIGH] if arr.ndim == 3 else arr
        return pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(arr).mean(axis=0)}
                            ).sort_values("mean_abs_shap", ascending=False)
    except Exception:
        return None
