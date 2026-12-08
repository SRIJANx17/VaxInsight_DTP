import io
import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import load_panel, prepare_dtp_dataset, validate_panel, PANEL_COLUMNS
from src.features import FEATURES, TARGET, build_feature_table, split_supervised_latest


@pytest.fixture(scope="module")
def panel():
    return load_panel()


def test_processed_panel_loads(panel):
    assert list(panel.columns) == PANEL_COLUMNS
    assert panel.iso3.nunique() == 195 and panel.year.min() == 2000 and panel.year.max() == 2025
    assert not panel.duplicated(["iso3", "year"]).any()


def test_dropout_formula(panel):
    calc = (panel.DTP1_coverage - panel.DTP3_coverage) / panel.DTP1_coverage * 100
    assert np.allclose(calc, panel.DTP_dropout_percent)


def test_validation_report_clean(panel):
    assert (validate_panel(panel).Status == "OK").all()


def _workbook(antigen, rows):
    """Synthetic WHO-portal-style workbook: title rows above the header, mixed categories/groups."""
    header = ["GROUP", "CODE", "NAME", "YEAR", "ANTIGEN", "COVERAGE_CATEGORY", "COVERAGE"]
    body = [["Immunization coverage estimates"], [], header] + rows
    buf = io.BytesIO()
    pd.DataFrame(body).to_excel(buf, index=False, header=False, sheet_name="Sheet1")
    buf.seek(0)
    buf.name = f"{antigen}.xlsx"
    return buf


def test_xlsx_merge_filters_wuenic_countries_only():
    d1 = _workbook("DTPCV1", [
        ["COUNTRIES", "AAA", "Aland", 2020, "DTPCV1", "WUENIC", 90],
        ["COUNTRIES", "AAA", "Aland", 2020, "DTPCV1", "ADMIN", 99],       # must be ignored
        ["WHOREGIONS", "AFR", "Africa", 2020, "DTPCV1", "WUENIC", 80],    # aggregate, ignored
        ["COUNTRIES", "AAA", "Aland", 2021, "DTPCV1", "WUENIC", 95],
    ])
    d3 = _workbook("DTPCV3", [
        ["COUNTRIES", "AAA", "Aland", 2020, "DTPCV3", "WUENIC", 72],
        ["COUNTRIES", "AAA", "Aland", 2021, "DTPCV3", "WUENIC", 95],
    ])
    panel, raw = prepare_dtp_dataset([d1, d3])
    assert len(panel) == 2 and set(panel.iso3) == {"AAA"}
    r = panel.set_index("year")
    assert r.loc[2020, "DTP1_coverage"] == 90 and r.loc[2020, "DTP3_coverage"] == 72
    assert r.loc[2020, "DTP_dropout_percent"] == pytest.approx(20.0)
    assert r.loc[2021, "DTP_dropout_percent"] == pytest.approx(0.0)


def test_missing_antigen_is_rejected():
    d1 = _workbook("DTPCV1", [["COUNTRIES", "AAA", "Aland", 2020, "DTPCV1", "WUENIC", 90]])
    with pytest.raises(ValueError, match="Both DTP1 and DTP3"):
        prepare_dtp_dataset([d1])


def test_unusable_upload_is_rejected():
    junk = io.BytesIO(b"not,a,real\n1,2,3\n")
    junk.name = "junk.csv"
    with pytest.raises(ValueError):
        prepare_dtp_dataset([junk])


def test_processed_panel_csv_passthrough(panel):
    buf = io.BytesIO(panel.to_csv(index=False).encode("utf-8-sig"))
    buf.name = "panel.csv"
    out, _ = prepare_dtp_dataset([buf])
    assert len(out) == len(panel)


def test_features_target_is_next_year(panel):
    t = build_feature_table(panel)
    row = t[(t.iso3 == "AFG") & (t.year == 2010)].iloc[0]
    nxt = panel[(panel.iso3 == "AFG") & (panel.year == 2011)].DTP_dropout_percent.iloc[0]
    assert row[TARGET] == pytest.approx(nxt)
    assert t[t.year == t.year.max()][TARGET].isna().all()


def test_features_do_not_leak_future(panel):
    """Changing any data after year t must not change features at year t."""
    t0 = build_feature_table(panel)
    p2 = panel.copy()
    p2.loc[p2.year > 2015, ["DTP1_coverage", "DTP3_coverage", "DTP_dropout_percent", "coverage_gap_pp"]] = 1.0
    t1 = build_feature_table(p2)
    a = t0[t0.year <= 2015].sort_values(["iso3", "year"])[FEATURES].reset_index(drop=True)
    b = t1[t1.year <= 2015].sort_values(["iso3", "year"])[FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_year_gaps_become_nan_not_misaligned():
    p = pd.DataFrame({"iso3": "XXX", "country": "X", "year": [2000, 2001, 2003, 2004],
                      "DTP1_coverage": [90, 90, 90, 90.0], "DTP3_coverage": [80, 85, 70, 70.0]})
    p["DTP_dropout_percent"] = (p.DTP1_coverage - p.DTP3_coverage) / p.DTP1_coverage * 100
    p["coverage_gap_pp"] = p.DTP1_coverage - p.DTP3_coverage
    t = build_feature_table(p).set_index("year")
    assert np.isnan(t.loc[2003, "dropout_lag1"])          # 2002 missing -> NaN, not 2001's value
    assert np.isnan(t.loc[2001, TARGET])                  # t+1 (2002) missing
