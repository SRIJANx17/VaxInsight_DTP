"""Load, validate and merge WHO/UNICEF WUENIC DTP1 / DTP3 country data."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_PATH = ROOT / "data" / "processed" / "vaxinsight_dtp_wuenic_country_year.csv"
LONG_PATH = ROOT / "data" / "processed" / "vaxinsight_dtp_wuenic_long.csv"

SOURCE = "WHO/UNICEF WUENIC"
SOURCE_URL = "https://immunizationdata.who.int/"
NOT_SUPPLIED = "Not supplied in uploaded extract"
PANEL_COLUMNS = [
    "iso3", "country", "year", "DTP1_coverage", "DTP3_coverage",
    "DTP_dropout_percent", "coverage_gap_pp", "source", "source_url",
    "confidence_grade", "extrapolation_status",
]
_ANTIGEN_MAP = {"DTPCV1": "DTP1_coverage", "DTP1": "DTP1_coverage",
                "DTPCV3": "DTP3_coverage", "DTP3": "DTP3_coverage"}


# --------------------------------------------------------------------------- reading
def _upload_name(upload) -> str:
    return str(getattr(upload, "name", upload))


def _upload_bytes(upload) -> bytes:
    if hasattr(upload, "getvalue"):          # Streamlit UploadedFile
        return upload.getvalue()
    if hasattr(upload, "read"):
        return upload.read()
    return Path(upload).read_bytes()


def _find_header_row(raw: pd.DataFrame, max_scan: int = 25) -> int | None:
    for i in range(min(max_scan, len(raw))):
        vals = {str(v).strip().upper() for v in raw.iloc[i].tolist() if pd.notna(v)}
        if "YEAR" in vals and "ANTIGEN" in vals:
            return i
    return None


def _tables_from_upload(upload) -> list[pd.DataFrame]:
    """Return candidate tables (one per sheet) from an .xlsx / .csv upload."""
    name, data = _upload_name(upload).lower(), _upload_bytes(upload)
    if name.endswith(".csv"):
        return [pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")]
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None)
    tables = []
    for _, raw in sheets.items():
        h = _find_header_row(raw)
        if h is None:
            continue
        t = raw.iloc[h + 1:].copy()
        t.columns = [str(c).strip() for c in raw.iloc[h].tolist()]
        tables.append(t.reset_index(drop=True))
    return tables


def _pick(cols: dict[str, str], *candidates: str) -> str | None:
    for c in candidates:
        if c in cols:
            return cols[c]
    return None


def _long_from_table(t: pd.DataFrame) -> pd.DataFrame:
    cols = {str(c).strip().upper(): c for c in t.columns}
    code = _pick(cols, "CODE", "ISO3", "ISO_3_CODE")
    nm = _pick(cols, "NAME", "COUNTRY")
    yr = _pick(cols, "YEAR")
    ag = _pick(cols, "ANTIGEN")
    cv = _pick(cols, "COVERAGE", "COVERAGE_PERCENT")
    if None in (code, nm, yr, ag, cv):
        return pd.DataFrame()
    df = t.copy()
    if (cat := _pick(cols, "COVERAGE_CATEGORY")) is not None:
        df = df[df[cat].astype(str).str.strip().str.upper() == "WUENIC"]
    if (grp := _pick(cols, "GROUP")) is not None:
        df = df[df[grp].astype(str).str.strip().str.upper() == "COUNTRIES"]
    df = df[df[ag].astype(str).str.strip().str.upper().isin(_ANTIGEN_MAP)]
    out = pd.DataFrame({
        "iso3": df[code].astype(str).str.strip().str.upper(),
        "country": df[nm].astype(str).str.strip(),
        "year": pd.to_numeric(df[yr], errors="coerce"),
        "antigen": df[ag].astype(str).str.strip().str.upper().map(_ANTIGEN_MAP),
        "coverage": pd.to_numeric(df[cv], errors="coerce"),
    })
    return out.dropna(subset=["year", "coverage"])


# --------------------------------------------------------------------------- panel
def build_panel(long: pd.DataFrame) -> pd.DataFrame:
    wide = (long.assign(year=long["year"].astype(int))
                .pivot_table(index=["iso3", "country", "year"], columns="antigen",
                             values="coverage", aggfunc="first")
                .reset_index())
    wide.columns.name = None
    for c in ("DTP1_coverage", "DTP3_coverage"):
        if c not in wide:
            wide[c] = np.nan
    wide = wide.dropna(subset=["DTP1_coverage", "DTP3_coverage"], how="all")
    d1, d3 = wide["DTP1_coverage"], wide["DTP3_coverage"]
    wide["DTP_dropout_percent"] = np.where(d1 > 0, (d1 - d3) / d1 * 100, np.nan)
    wide["coverage_gap_pp"] = d1 - d3
    wide["source"], wide["source_url"] = SOURCE, SOURCE_URL
    wide["confidence_grade"] = np.nan
    wide["extrapolation_status"] = NOT_SUPPLIED
    return wide[PANEL_COLUMNS].sort_values(["country", "year"]).reset_index(drop=True)


def prepare_dtp_dataset(uploads) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge uploaded DTP1/DTP3 WUENIC workbooks -> (country-year panel, filtered long table).

    An already-processed panel CSV is also accepted and returned as-is.
    """
    if not uploads:
        raise ValueError("No files were uploaded.")
    longs, problems = [], []
    for up in uploads:
        try:
            tables = _tables_from_upload(up)
        except Exception as exc:  # unreadable workbook
            problems.append(f"{_upload_name(up)}: could not be read ({exc})")
            continue
        found = False
        for t in tables:
            if {"DTP1_coverage", "DTP3_coverage", "iso3", "year"} <= set(t.columns):
                panel = t.copy()
                for c in PANEL_COLUMNS:
                    if c not in panel:
                        panel[c] = np.nan
                panel = panel[PANEL_COLUMNS].sort_values(["country", "year"]).reset_index(drop=True)
                return panel, panel
            lg = _long_from_table(t)
            if not lg.empty:
                longs.append(lg)
                found = True
        if not found:
            problems.append(f"{_upload_name(up)}: no WUENIC / COUNTRIES / DTPCV1-DTPCV3 rows found")
    if not longs:
        raise ValueError("No usable WUENIC DTP rows found. " + "; ".join(problems))
    long = pd.concat(longs, ignore_index=True).drop_duplicates(["iso3", "year", "antigen"])
    present = set(long["antigen"])
    if present != {"DTP1_coverage", "DTP3_coverage"}:
        raise ValueError(f"Both DTP1 and DTP3 workbooks are required; found only {sorted(present)}.")
    return build_panel(long), long.reset_index(drop=True)


def save_dataset(panel: pd.DataFrame, raw: pd.DataFrame | None = None) -> None:
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PROCESSED_PATH, index=False, encoding="utf-8-sig")
    if raw is not None:
        raw.to_csv(LONG_PATH, index=False, encoding="utf-8-sig")


def load_panel(path: Path | str = PROCESSED_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


# --------------------------------------------------------------------------- validation
def validate_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Data-quality report: one row per check with status OK / Review."""
    rows = []

    def add(check, value, ok):
        rows.append({"Check": check, "Result": value, "Status": "OK" if ok else "Review"})

    dup = int(panel.duplicated(["iso3", "year"]).sum())
    add("Duplicate country-year rows", dup, dup == 0)
    for c in ("DTP1_coverage", "DTP3_coverage"):
        bad = int(((panel[c] < 0) | (panel[c] > 100)).sum())
        add(f"{c} outside 0-100", bad, bad == 0)
    inv = int((panel["DTP3_coverage"] > panel["DTP1_coverage"]).sum())
    add("DTP3 higher than DTP1 (negative dropout)", inv, inv == 0)
    per = panel.groupby("iso3")["year"].nunique()
    short = int((per < 10).sum())
    add("Countries with fewer than 10 observed years", short, short == 0)
    gaps = int(panel.groupby("iso3")["year"].agg(lambda s: s.max() - s.min() + 1 - s.nunique()).sum())
    add("Missing years inside country series", gaps, gaps == 0)
    stale = int((panel.groupby("iso3")["year"].max() < panel["year"].max()).sum())
    add("Countries lacking the latest year", stale, stale == 0)
    add("Years spanned", int(panel["year"].max() - panel["year"].min() + 1), True)
    return pd.DataFrame(rows)
