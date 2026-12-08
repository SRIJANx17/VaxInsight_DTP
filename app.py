import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_pipeline import load_panel
from src.modeling import CLASSES, global_shap, load_result, shap_explanation, train_models

st.set_page_config(page_title="VaxInsight | DTP Intelligence", page_icon="🩺", layout="wide",
                   initial_sidebar_state="collapsed")
# ------------------------------------------------------------------ theme
DARK = bool(st.session_state.get("dark_mode", False))
LIGHT_T = dict(bg1="#f4f7fb", bg2="#edf2f7", text="#17304a", head="#0b1f33", muted="#5b6f84", card="#ffffff",
               line="#d5dfea", input="#ffffff", nav="#12314d", navline="#0b2236", navtext="#c3d4e4", navhover="#1d4668",
               hero="linear-gradient(115deg,#071726 0%,#0b1f33 45%,#124a62 100%)", herotext="#c9dde9",
               note="#e8f2f5", shadow="rgba(11,31,51,.07)", dfilter="none")
DARK_T = dict(bg1="#08121d", bg2="#0c1a29", text="#d6e2ee", head="#f1f6fa", muted="#8da3b8", card="#132337",
              line="#243c55", input="#0f1f31", nav="#17395a", navline="#2a4f75", navtext="#b4c9dc", navhover="#21496f",
              hero="linear-gradient(115deg,#0f2f4a 0%,#13405d 50%,#17798a 100%)", herotext="#cfe3ee",
              note="#10303e", shadow="rgba(0,0,0,.35)", dfilter="invert(.93) hue-rotate(180deg)")
T = DARK_T if DARK else LIGHT_T
ACC, ACC2, AMB = ("#2bb8bd", "#7ea3d6", "#d9a05b") if DARK else ("#167d83", "#6285b3", "#c18a45")
RED, GREEN = ("#e0757d", "#3fae96") if DARK else ("#bd5960", "#27836f")
LAND, GRID, FONT = ("#2a3f56", "#223a52", "#b4c7d8") if DARK else ("#dce5ed", "#e8eef3", "#435a70")
CM_LOW = "#132337" if DARK else "#f0f5f8"

css_vars = ":root{" + "".join(f"--{k}:{v};" for k, v in T.items()) + f"--teal:{'#1fa7ad' if DARK else '#14919b'};--teal-dark:#0f737b}}"
st.markdown("<style>\n@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Outfit:wght@500;600;700;800&display=swap');\n"
            + css_vars + """
html,body,.stApp,.stApp p,.stApp li,.stApp label,.stApp button,.stApp input,.stApp textarea,
[data-testid="stMetricLabel"] *,[data-testid="stMetricValue"],[data-testid="stCaptionContainer"] *,
[data-testid="stExpander"] summary p,div[data-baseweb="select"] *,div[data-baseweb="popover"] li{
  font-family:'Plus Jakarta Sans','Segoe UI',sans-serif !important}
.stApp p,.stApp li,[data-testid="stMarkdownContainer"] p{font-size:1.06rem;line-height:1.6}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{font-size:.95rem !important}
[data-testid="stMetricLabel"] *{font-size:1rem !important;font-weight:600}
[data-testid="stMetricValue"]{font-size:2.15rem !important;font-weight:700}
.stApp label{font-size:1rem}
.stApp{background:linear-gradient(180deg,var(--bg1) 0%,var(--bg2) 100%);color:var(--text)}
.stApp p,.stApp li,.stApp label,[data-testid="stMarkdownContainer"],[data-testid="stCaptionContainer"],
[data-testid="stMetricLabel"] *,[data-testid="stMetricValue"],[data-testid="stSliderThumbValue"],
[data-testid="stTickBarMin"],[data-testid="stTickBarMax"]{color:var(--text)}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{color:var(--muted)}
h1,h2,h3,h4,h5{font-family:'Outfit','Plus Jakarta Sans',sans-serif !important;color:var(--head) !important;letter-spacing:-.015em;font-weight:700}
h2,[data-testid="stHeadingWithActionElements"] h3{font-size:2.1rem !important;margin-top:.6rem}
h4{font-size:1.55rem !important}
.block-container{max-width:1480px;padding-top:1.1rem;padding-bottom:3rem}
[data-testid="stSidebar"]{display:none}

/* remove Deploy button, 3-dot menu, footer */
.stAppDeployButton,[data-testid="stAppDeployButton"],[data-testid="stToolbar"],[data-testid="stMainMenu"],
[data-testid="stDecoration"],#MainMenu,footer{display:none !important;visibility:hidden !important}
header[data-testid="stHeader"]{background:transparent}

/* cards */
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-top:3px solid var(--teal);
  padding:15px;border-radius:12px;box-shadow:0 1px 4px var(--shadow)}
[data-testid="stExpander"]{background:var(--card);border:1px solid var(--line);border-radius:12px}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{color:var(--text)}
[data-testid="stFileUploaderDropzone"]{background:var(--input);border:1px dashed var(--line)}
[data-testid="stFileUploaderDropzone"] *{color:var(--text)}
[data-testid="stDataFrame"]{filter:var(--dfilter);border-radius:10px;overflow:hidden}

/* inputs */
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,div[data-baseweb="base-input"],input,textarea{
  background:var(--input) !important;color:var(--text) !important;border-color:var(--line) !important}
div[data-baseweb="select"] *{color:var(--text)}
div[data-baseweb="popover"] ul,div[data-baseweb="popover"] li{background:var(--card) !important;color:var(--text) !important}
div[data-baseweb="popover"] li:hover{background:var(--line) !important}

/* navigation bar */
div[role="radiogroup"]{display:flex;flex-wrap:wrap;gap:6px;background:var(--nav);border:1px solid var(--navline);
  padding:7px;border-radius:12px;box-shadow:0 3px 10px var(--shadow)}
div[role="radiogroup"] label{padding:10px 22px;border-radius:9px;font-weight:600;font-size:1.05rem;cursor:pointer;color:var(--navtext);transition:background .15s}
div[role="radiogroup"] label *{color:inherit !important}
div[role="radiogroup"] label p{font-size:1.08rem !important;font-weight:600 !important;margin:0}
div[role="radiogroup"] label:hover{background:var(--navhover);color:#fff}
div[role="radiogroup"] label:has(input:checked){background:var(--teal);color:#fff;box-shadow:0 1px 4px rgba(0,0,0,.3)}
div[role="radiogroup"] label>div:first-child{display:none}

/* hero */
.vhero{padding:30px 34px 28px;border-radius:18px;background:var(--hero);color:#fff;margin:4px 0 14px;
  border:1px solid var(--navline);box-shadow:0 6px 18px var(--shadow)}
.vhero .kicker{font-size:12.5px;letter-spacing:.2em;color:#9ee3df;font-weight:700}
.vhero h1{font-family:'Outfit',sans-serif !important;font-weight:800;font-size:72px;line-height:1.02;letter-spacing:-.035em;
  margin:8px 0 10px;color:#fff !important}
.vhero h1 span{background:linear-gradient(90deg,#5fe0d8,#8fd0ff);-webkit-background-clip:text;background-clip:text;
  -webkit-text-fill-color:transparent;color:transparent}
.vhero p{color:var(--herotext) !important;margin:0;font-size:1.2rem !important;max-width:820px}
@media (max-width:700px){.vhero h1{font-size:44px}}

/* buttons */
.stButton>button[kind="primary"],.stDownloadButton>button{background:var(--teal);border:1px solid var(--teal-dark);color:#fff;font-weight:600;border-radius:8px}
.stButton>button[kind="primary"]:hover,.stDownloadButton>button:hover{background:var(--teal-dark);color:#fff}
.stButton>button[kind="primary"] *,.stDownloadButton>button *{color:#fff !important}

.note{background:var(--note);border-left:4px solid var(--teal);border-radius:8px;padding:14px 16px;font-size:15px;line-height:1.55;color:var(--text)}
</style>""", unsafe_allow_html=True)

_top_l, _top_r = st.columns([6, 1])
with _top_r:
    st.toggle("🌙 Dark mode", key="dark_mode")
st.markdown('<div class="vhero"><div class="kicker">PUBLIC HEALTH · PREDICTIVE ANALYTICS · EXPLAINABLE AI</div>'
            '<h1>Vax<span>Insight</span></h1>'
            '<p>DTP immunization coverage, country-level dropout trends and explainable next-year risk intelligence.</p></div>',
            unsafe_allow_html=True)
PAGES = ["Global Overview", "Country Explorer", "Risk Intelligence", "Risk Drivers"]
page = st.radio("Navigation", PAGES, horizontal=True, label_visibility="collapsed", key="nav")


@st.cache_data(show_spinner=False)
def load_local():
    return load_panel()


def layout(fig, height=360):
    fig.update_layout(template="plotly_dark" if DARK else "plotly_white", height=height, margin=dict(l=15, r=15, t=35, b=15),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=FONT, family="Plus Jakarta Sans, Segoe UI, sans-serif", size=13))
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_xaxes(showgrid=False)
    return fig


@st.cache_resource(show_spinner=False)
def _train_cached(fingerprint, _panel):
    return train_models(_panel)


def ensure_models():
    """Run the risk models automatically (once per dataset) and return the result, or None if they cannot run.
    Saved models are reused; otherwise they are trained once and cached for every session."""
    if "model_result" in st.session_state:
        return st.session_state["model_result"]
    with st.spinner("Running the risk models in the background — this only happens once per dataset..."):
        try:
            res = load_result(panel)
            if res is None:
                fp = (len(panel), int(panel.year.min()), int(panel.year.max()),
                      round(float(panel.DTP3_coverage.sum()), 2), round(float(panel.DTP1_coverage.sum()), 2))
                res = _train_cached(fp, panel)
            st.session_state["model_result"] = res
            return res
        except Exception as e:
            st.session_state["model_error"] = str(e)
            return None


def models_unavailable():
    st.warning("Risk predictions could not be generated for this dataset. "
               f"{st.session_state.get('model_error', '')}")


# ------------------------------------------------------------------ data
panel = load_local().copy()
if panel.empty:
    st.error("No processed DTP dataset found. Expected file: data/processed/vaxinsight_dtp_wuenic_country_year.csv")
    st.stop()

panel["year"] = pd.to_numeric(panel["year"], errors="coerce")
panel = panel.dropna(subset=["year"]).copy()
panel["year"] = panel["year"].astype(int)
years = sorted(panel.year.unique())
latest_year = max(years)

st.caption(f"Active dataset: WHO/UNICEF WUENIC · observed years {min(years)}–{latest_year} · "
           f"{panel.country.nunique()} countries. Requested period: 1980–2025.")
f1, f2 = st.columns([1, 2])
with f1:
    selected_year = st.select_slider("Analysis year", options=years, value=latest_year)
with f2:
    st.caption("Country-level WUENIC extracts do not include a consistent region field; regional filters are not inferred.")

# ------------------------------------------------------------------ pages
if page == "Global Overview":
    st.subheader("Global DTP snapshot")
    current = panel[panel.year.eq(selected_year)]
    dtp1, dtp3, dropout = (current.DTP1_coverage.mean(), current.DTP3_coverage.mean(),
                           current.DTP_dropout_percent.mean())
    a, b, c, d, e = st.columns(5)
    a.metric("Mean country DTP1", f"{dtp1:.1f}%" if pd.notna(dtp1) else "—")
    b.metric("Mean country DTP3", f"{dtp3:.1f}%" if pd.notna(dtp3) else "—")
    c.metric("Mean country dropout", f"{dropout:.1f}%" if pd.notna(dropout) else "—")
    d.metric("Countries represented", f"{current.country.nunique():,}")
    e.metric("Countries with DTP3 < 80%", f"{int((current.DTP3_coverage < 80).sum()):,}")
    st.markdown('<div class="note">These are unweighted means across available country estimates, not official WHO global coverage estimates. The country-level extracts supplied do not contain population weights for a global roll-up.</div>', unsafe_allow_html=True)
    trend = panel.groupby("year", as_index=False).agg(DTP1=("DTP1_coverage", "mean"), DTP3=("DTP3_coverage", "mean"),
                                                      Dropout=("DTP_dropout_percent", "mean"))
    st.subheader("DTP coverage trend")
    fig = px.line(trend, x="year", y=["DTP1", "DTP3"], markers=True,
                  labels={"value": "Mean country coverage (%)", "year": "Year", "variable": "Dose"},
                  color_discrete_sequence=[ACC, ACC2])
    st.plotly_chart(layout(fig, 390), use_container_width=True)
    st.subheader("Country-level dropout trend")
    fig = px.area(trend, x="year", y="Dropout", labels={"Dropout": "Mean country dropout (%)", "year": "Year"},
                  color_discrete_sequence=[AMB])
    st.plotly_chart(layout(fig, 300), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.subheader(f"Coverage distribution · {selected_year}")
        fig = px.histogram(current, x="DTP3_coverage", nbins=20, labels={"DTP3_coverage": "DTP3 coverage (%)"},
                           color_discrete_sequence=[ACC])
        st.plotly_chart(layout(fig, 300), use_container_width=True)
    with right:
        st.subheader(f"Highest dropout · {selected_year}")
        top = current.nlargest(10, "DTP_dropout_percent")[["country", "DTP1_coverage", "DTP3_coverage", "DTP_dropout_percent"]]
        st.dataframe(top.round(1), use_container_width=True, hide_index=True)

elif page == "Country Explorer":
    st.subheader("Country explorer")
    countries = sorted(panel.country.dropna().unique())
    country = st.selectbox("Select country", countries)
    d = panel[panel.country.eq(country)].sort_values("year")
    latest = d.dropna(subset=["DTP1_coverage", "DTP3_coverage"]).tail(1)
    result = ensure_models()
    pred = None
    if result is not None:
        hit = result["scored"][result["scored"].country.eq(country)]
        pred = hit.iloc[0] if not hit.empty else None
    x, y, z, w = st.columns(4)
    if not latest.empty:
        r = latest.iloc[0]
        x.metric("Latest DTP1", f"{r.DTP1_coverage:.1f}%")
        y.metric("Latest DTP3", f"{r.DTP3_coverage:.1f}%")
        z.metric("Latest dropout", f"{r.DTP_dropout_percent:.1f}%" if pd.notna(r.DTP_dropout_percent) else "—")
    if pred is not None:
        w.metric(f"Predicted {int(pred.predicted_year)} dropout", f"{pred.predicted_dropout_percent:.1f}%",
                 delta=f"{pred.predicted_change_pp:+.1f} pp · {pred.risk_tier} risk", delta_color="inverse")
    else:
        w.metric("Predicted next-year dropout", "—", help="Prediction unavailable for this dataset.")
    fig = px.line(d, x="year", y=["DTP1_coverage", "DTP3_coverage"], markers=True,
                  labels={"value": "Coverage (%)", "year": "Year", "variable": "Dose"},
                  color_discrete_sequence=[ACC, ACC2])
    st.plotly_chart(layout(fig, 380), use_container_width=True)
    fig = px.bar(d, x="year", y="DTP_dropout_percent", labels={"DTP_dropout_percent": "Dropout (%)", "year": "Year"},
                 color_discrete_sequence=[AMB])
    st.plotly_chart(layout(fig, 280), use_container_width=True)
    others = st.multiselect("Compare DTP3 coverage with other countries", [c for c in countries if c != country], default=[])
    if others:
        cmp = panel[panel.country.isin([country] + others)]
        fig = px.line(cmp, x="year", y="DTP3_coverage", color="country", markers=True,
                      labels={"DTP3_coverage": "DTP3 coverage (%)", "year": "Year"})
        st.plotly_chart(layout(fig, 340), use_container_width=True)
    st.dataframe(d, use_container_width=True, hide_index=True)
    st.download_button("Download country history (CSV)", d.to_csv(index=False).encode("utf-8-sig"),
                       f"{country.lower().replace(' ', '_')}_dtp_history.csv", "text/csv")

elif page == "Risk Intelligence":
    st.subheader("Next-year DTP dropout risk")
    result = ensure_models()
    if result is None:
        models_unavailable()
    else:
        scored, m = result["scored"], result["metrics"]
        thr = m["thresholds_final"]
        st.caption(f"Risk tiers use next-year dropout cut-offs estimated from historical targets: "
                   f"Low < {thr['medium']:.1f}% · Medium {thr['medium']:.1f}–{thr['high']:.1f}% · High ≥ {thr['high']:.1f}%. "
                   f"Model: {result['model_name']}.")
        a, b, c = st.columns(3)
        a.metric("High risk", int((scored.risk_tier == "High").sum()))
        b.metric("Medium risk", int((scored.risk_tier == "Medium").sum()))
        c.metric("Low risk", int((scored.risk_tier == "Low").sum()))
        fig = px.choropleth(scored.dropna(subset=["iso3"]), locations="iso3", locationmode="ISO-3", color="risk_tier",
                            hover_name="country", hover_data=["predicted_dropout_percent", "high_risk_probability"],
                            category_orders={"risk_tier": CLASSES},
                            color_discrete_map={"High": RED, "Medium": AMB, "Low": GREEN})
        fig.update_geos(showframe=False, showcoastlines=False, bgcolor="rgba(0,0,0,0)", landcolor=LAND)
        st.plotly_chart(layout(fig, 470), use_container_width=True)
        st.caption(f"Predictions are for {int(scored.predicted_year.max())}, using features through {int(scored.year.max())}.")
        worse = scored.nlargest(10, "predicted_change_pp")
        st.markdown("#### Countries where dropout is expected to rise the most")
        fig = px.bar(worse.sort_values("predicted_change_pp"), x="predicted_change_pp", y="country", orientation="h",
                     color="risk_tier", category_orders={"risk_tier": CLASSES},
                     color_discrete_map={"High": RED, "Medium": AMB, "Low": GREEN},
                     labels={"predicted_change_pp": "Expected change in dropout (percentage points)", "country": ""})
        st.plotly_chart(layout(fig, 360), use_container_width=True)
        if m["dropout_mae"] >= m["persistence_mae"]:
            st.markdown('<div class="note">Predictions are a screening aid: they highlight countries already close to or above the '
                        'risk thresholds and expected direction of change. Year-to-year coverage moves slowly, so treat them as '
                        'early warnings rather than precise forecasts.</div>', unsafe_allow_html=True)
        f_tier, f_search = st.columns([2, 1])
        tiers = f_tier.multiselect("Show risk tiers", CLASSES, default=CLASSES)
        query = f_search.text_input("Search country", "")
        view = scored[scored.risk_tier.isin(tiers)]
        if query:
            view = view[view.country.str.contains(query, case=False, na=False, regex=False)]
        view = view.sort_values("high_risk_probability", ascending=False)
        top = view.head(15)
        if not top.empty:
            fig = px.bar(top.sort_values("high_risk_probability"), x="high_risk_probability", y="country", orientation="h",
                         color="risk_tier", category_orders={"risk_tier": CLASSES},
                         color_discrete_map={"High": RED, "Medium": AMB, "Low": GREEN},
                         labels={"high_risk_probability": "P(High risk)", "country": ""})
            st.plotly_chart(layout(fig, 430), use_container_width=True)
        st.dataframe(view, use_container_width=True, hide_index=True, column_config={
            "high_risk_probability": st.column_config.ProgressColumn("high_risk_probability", min_value=0.0, max_value=1.0, format="%.2f")})
        st.download_button("Export country risk table", scored.to_csv(index=False).encode("utf-8-sig"),
                           "vaxinsight_dtp_risk_predictions.csv", "text/csv")

else:
    st.subheader("What drives dropout risk")
    st.caption("Which factors push a country's predicted DTP dropout risk up or down. Explanations describe the model's "
               "reading of the data, not proven causes.")
    result = ensure_models()
    if result is None:
        models_unavailable()
    else:
        st.markdown("#### Main factors across all countries")
        gs = global_shap(result["bundle"], result["supervised"][result["bundle"]["features"]])
        if gs is not None:
            fig = px.bar(gs.sort_values("mean_abs_shap"), x="mean_abs_shap", y="feature", orientation="h",
                         labels={"mean_abs_shap": "Influence on High-risk prediction", "feature": ""}, color_discrete_sequence=[ACC])
        else:
            imp = result["importance"]
            fig = px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                         labels={"importance": "Influence on High-risk prediction", "feature": ""}, color_discrete_sequence=[ACC])
        st.plotly_chart(layout(fig, 400), use_container_width=True)

        st.markdown("#### Why is a country flagged?")
        countries = sorted(result["scored"].country.unique())
        country = st.selectbox("Select country", countries, key="shap_country")
        pred = result["scored"][result["scored"].country.eq(country)].iloc[0]
        row = result["latest"][result["latest"].country.eq(country)].iloc[0]
        a, b, c = st.columns(3)
        a.metric("Risk tier", str(pred.risk_tier))
        b.metric(f"Predicted {int(pred.predicted_year)} dropout", f"{pred.predicted_dropout_percent:.1f}%",
                 delta=f"{pred.predicted_change_pp:+.1f} pp vs latest", delta_color="inverse")
        c.metric("High-risk probability", f"{pred.high_risk_probability:.0%}")
        shap_df, error = shap_explanation(result["bundle"], row)
        if error:
            st.warning(error)
        elif shap_df is not None:
            st.caption(f"Factors behind the High-risk probability for {country}, using data through {int(row.year)}. "
                       "Teal pushes risk up, red pulls it down.")
            fig = px.bar(shap_df.sort_values("shap_value"), x="shap_value", y="feature", orientation="h",
                         color="shap_value", color_continuous_scale=[RED, LAND, ACC],
                         labels={"shap_value": "Effect on risk", "feature": "Factor"})
            st.plotly_chart(layout(fig, 400), use_container_width=True)
