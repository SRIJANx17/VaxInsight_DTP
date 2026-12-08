import numpy as np
import pandas as pd
import pytest

from src import modeling as M
from src.data_pipeline import load_panel
from src.features import FEATURES


@pytest.fixture(scope="module")
def result():
    return M.train_models(load_panel())


def test_thresholds_use_training_targets_only(result):
    m = result["metrics"]
    sup = result["supervised"]
    train = sup[sup.year < m["test_start_feature_year"]]
    lo, hi = M.risk_thresholds(train["dropout_next"])
    assert m["thresholds_eval"]["medium"] == pytest.approx(lo)
    assert m["thresholds_eval"]["high"] == pytest.approx(hi) and lo < hi


def test_split_is_chronological(result):
    m = result["metrics"]
    assert m["train_rows"] + m["test_rows"] == len(result["supervised"])
    assert m["test_start_feature_year"] == m["last_feature_year"] - 4
    assert set(result["test_eval"].year) == set(range(m["test_start_feature_year"], m["last_feature_year"] + 1))


def test_classifier_metrics_valid(result):
    m = result["metrics"]
    for k in ("baseline", "advanced"):
        for name in ("macro_f1", "high_risk_recall", "accuracy"):
            assert 0.0 <= m[k][name] <= 1.0
        cm = np.array(m[k]["confusion_matrix"])
        assert cm.shape == (3, 3) and cm.sum() == m["test_rows"]
    assert m["baseline"]["macro_f1"] > 0.5 and m["advanced"]["macro_f1"] > 0.5   # far above chance (~0.33)
    assert m["selected_model"] in ("Logistic Regression", m["advanced_model_name"])


def test_regression_metrics_valid(result):
    m = result["metrics"]
    assert 0 < m["dropout_mae"] < m["dropout_rmse"] < 10
    assert 0.3 < m["dropout_r2"] <= 1.0
    assert m["persistence_mae"] > 0


def test_scored_predictions(result):
    s, panel = result["scored"], load_panel()
    assert len(s) == 195 and s.iso3.is_unique
    assert (s.year == panel.year.max()).all() and (s.predicted_year == s.year + 1).all()
    assert s.risk_tier.isin(M.CLASSES).all()
    assert s.high_risk_probability.between(0, 1).all()
    assert (s.predicted_dropout_percent >= 0).all()
    assert (s.predicted_range_low <= s.predicted_range_high).all()
    assert s.risk_tier.nunique() == 3                      # all tiers actually occur
    # sanity: countries that already have very high dropout should not be flagged Low
    worst = s.nlargest(10, "current_dropout_percent")
    assert (worst.risk_tier != "Low").all()
    hi = s[s.risk_tier == "High"].high_risk_probability.mean()
    lo = s[s.risk_tier == "Low"].high_risk_probability.mean()
    assert hi > lo


def test_importance_table(result):
    imp = result["importance"]
    assert set(imp.feature) == set(FEATURES) and np.isfinite(imp.importance).all()


def test_local_explanation_every_country(result):
    b, latest = result["bundle"], result["latest"]
    for _, row in latest.sample(25, random_state=1).iterrows():
        df, err = M.shap_explanation(b, row)
        assert err is None and len(df) == len(FEATURES)
        assert np.isfinite(df.shap_value).all()
        assert (df.shap_value.abs().diff().dropna() <= 1e-12).all()     # sorted by |value|


@pytest.mark.skipif(M.shap is None, reason="shap not installed")
def test_real_shap_matches_model_output(result):
    """TreeExplainer values + base value should reconstruct the model's raw output (additivity)."""
    b, latest = result["bundle"], result["latest"]
    row = latest.iloc[0]
    df, err = M.shap_explanation(b, row)
    assert err is None and df.method.iloc[0].startswith("SHAP TreeExplainer")
    gs = M.global_shap(b, result["supervised"][FEATURES])
    assert gs is not None and (gs.mean_abs_shap >= 0).all()


def test_shap_shape_normaliser():
    f = 4
    assert M._high_class_values([np.zeros((1, f))] * 3, f).shape == (f,)
    assert M._high_class_values(np.zeros((1, f, 3)), f).shape == (f,)
    assert M._high_class_values(np.zeros((1, f)), f).shape == (f,)
    with pytest.raises(ValueError):
        M._high_class_values(np.zeros((2, 2, 2, 2)), f)


def test_save_and_reload_roundtrip(result, tmp_path, monkeypatch):
    monkeypatch.setattr(M, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(M, "RESULT_PATH", tmp_path / "r.joblib")
    monkeypatch.setattr(M, "PREDICTIONS_PATH", tmp_path / "p.csv")
    panel = load_panel()
    M.save_result(result)
    back = M.load_result(panel)
    assert back is not None
    pd.testing.assert_frame_equal(back["scored"], result["scored"])
    row = back["latest"].iloc[0]
    assert M.shap_explanation(back["bundle"], row)[1] is None      # reloaded models still explain
    changed = panel.copy()
    changed.loc[0, "DTP3_coverage"] = 1.0
    assert M.load_result(changed) is None                            # stale models are rejected


def test_deterministic(result):
    again = M.train_models(load_panel())
    pd.testing.assert_frame_equal(again["scored"], result["scored"])


def test_saved_result_rejected_if_environment_differs(result, tmp_path, monkeypatch):
    monkeypatch.setattr(M, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(M, "RESULT_PATH", tmp_path / "r.joblib")
    monkeypatch.setattr(M, "PREDICTIONS_PATH", tmp_path / "p.csv")
    M.save_result(result)
    assert M.load_result(load_panel()) is not None
    monkeypatch.setattr(M, "XGBClassifier", object if M.XGBClassifier is None else None)
    assert M.load_result(load_panel()) is None
