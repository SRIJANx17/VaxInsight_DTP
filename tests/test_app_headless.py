"""Executes the real app.py for every navigation page against a recording stub of the UI layer.

This checks the Python logic of each page (data handling, model calls, column names, charts' inputs)
without needing Streamlit/Plotly. Real rendering is covered by test_app_streamlit.py (AppTest).
"""
import runpy
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["Global Overview", "Country Explorer", "Risk Intelligence", "Model Lab & SHAP", "Data & Sources"]


class _State(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


def _make_streamlit(page, state):
    st = types.ModuleType("streamlit")
    st.calls = {"error": [], "warning": [], "plotly": 0, "dataframe": 0, "metric": 0}

    def cache_data(*a, **k):
        def deco(f):
            f.clear = lambda: None
            return f
        return deco(a[0]) if a and callable(a[0]) else deco
    cache_data.clear = lambda: None
    st.cache_data = cache_data
    st.session_state = state
    st.radio = lambda *a, **k: page
    st.button = lambda label, *a, **k: label.startswith("Train") and "model_result" not in state
    st.select_slider = lambda label, options=None, value=None, **k: value
    st.selectbox = lambda label, options, *a, **k: list(options)[0]
    st.multiselect = lambda label, options, default=None, **k: default or []
    st.text_input = lambda *a, **k: ""
    st.file_uploader = lambda *a, **k: []
    class Col:                                   # a column forwards widget calls to the stub UI
        def __getattr__(self, name):
            return getattr(st, name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    st.columns = lambda spec, **k: [Col() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.stop = MagicMock(side_effect=RuntimeError("st.stop() called"))
    st.error = lambda m, *a, **k: st.calls["error"].append(str(m))
    st.warning = lambda m, *a, **k: st.calls["warning"].append(str(m))

    def count(name):
        def f(*a, **k):
            st.calls[name] += 1
        return f
    st.plotly_chart, st.dataframe, st.metric = count("plotly"), count("dataframe"), count("metric")
    st.expander = st.spinner = st.container = lambda *a, **k: Col()
    st.column_config = MagicMock()
    for n in ("set_page_config", "markdown", "caption", "subheader", "write", "info", "success", "download_button"):
        setattr(st, n, MagicMock())
    # a search for regex metacharacters must not crash the Risk page
    st.text_input = lambda label, value="", **k: "(" if label == "Search country" and state.get("_regex_probe") else ""
    return st


def _make_plotly():
    px = MagicMock(name="plotly.express")
    plotly = types.ModuleType("plotly")
    plotly.express = px
    return plotly, px


def run_page(page, state=None):
    state = _State() if state is None else state
    st = _make_streamlit(page, state)
    plotly, px = _make_plotly()
    saved = {k: sys.modules.get(k) for k in ("streamlit", "plotly", "plotly.express")}
    sys.modules.update({"streamlit": st, "plotly": plotly, "plotly.express": px})
    cwd_before = Path.cwd()
    try:
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return st, state


@pytest.fixture(scope="module")
def trained_state():
    st, state = run_page("Risk Intelligence")      # clicking "Train..." trains and stores the result
    assert not st.calls["error"], st.calls["error"]
    assert "model_result" in state
    return state


def test_every_page_runs_without_errors(trained_state):
    for page in PAGES:
        st, _ = run_page(page, _State(trained_state))
        assert not st.calls["error"], (page, st.calls["error"])
        assert st.calls["plotly"] >= 1 or page == "Data & Sources", page


def test_pages_work_before_training():
    """Country Explorer and Risk/Model pages must degrade gracefully with no trained model."""
    for page in ("Global Overview", "Country Explorer", "Data & Sources"):
        st, _ = run_page(page)
        assert not st.calls["error"], (page, st.calls["error"])


def test_risk_search_with_regex_characters(trained_state):
    for q in ("(", "[", "*", "Ni"):
        s = _State(trained_state)
        s["_regex_probe"] = True
        st, _ = run_page("Risk Intelligence", s)
        assert not st.calls["error"]


def test_model_lab_trains_from_button():
    st, state = run_page("Model Lab & SHAP")
    assert not st.calls["error"] and "model_result" in state
