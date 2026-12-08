"""Real Streamlit rendering tests (needs `pip install streamlit`). Skipped automatically if absent.

Run on your own machine:  python -m pytest tests/test_app_streamlit.py -v
"""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["Global Overview", "Country Explorer", "Risk Intelligence", "Model Lab & SHAP", "Data & Sources"]


def _open(page=None):
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    if page:
        at.radio(key="nav").set_value(page).run()
    return at


def _click_train(at):
    btn = [b for b in at.button if b.label.startswith("Train")][0]
    btn.click().run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_each_page_renders(page):
    at = _open(page)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_train_from_risk_page_then_every_page():
    at = _click_train(_open("Risk Intelligence"))
    assert not at.exception and "model_result" in at.session_state
    for page in PAGES:
        at.radio(key="nav").set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])


def test_model_lab_shap_country_switch():
    at = _click_train(_open("Model Lab & SHAP"))
    assert not at.exception
    sel = at.selectbox(key="shap_country")
    for c in sel.options[:5]:
        sel.set_value(c).run()
        assert not at.exception, c
