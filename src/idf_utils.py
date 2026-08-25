# Copyright (c) 2026 Herpoel et al.
# This file is licensed under the MIT license (https://opensource.org/license/MIT).

"""
idf_utils.py -- IDF (Intensity-Duration-Frequency) helpers for the
design-storm pipeline (Sect. 2.4.1, 3.3.2 of the manuscript).

This module resolves rainfall parameters (Montana IDF coefficients and
the P24 reference depth) from two Wallonia-wide master tables, keyed by
Belgian municipality code ("niscode"):
  - master_montana.csv    : Montana a/b coefficients by niscode and
                             return period (short/medium/long duration
                             classes: a1/b1, a2/b2, a3/b3)
  - master_precipitations.csv : rainfall depths (mm) by niscode,
                             duration, and return period

Both tables cover all Walloon municipalities; this deposit only ever
looks up a single one -- Chastre, niscode 25117 (see
config.BV_TO_NISCODE) -- via resolve_idf_context().

This is a lightly trimmed version of the author's original module (used
across their larger, Wallonia-wide production codebase): the only piece
removed is `read_outlet_niscode_from_metadata`, which read a niscode from
a per-outlet `outlet_metadata.json` file in a multi-catchment,
tile-based folder structure that does not apply to this deposit (the
niscode is supplied directly via config.BV_TO_NISCODE instead). All
table-parsing and lookup logic is otherwise unchanged, since it already
matches the real data format of master_montana.csv /
master_precipitations.csv as provided.

Most helper functions are intentionally small and private because they
each solve one parsing/normalisation task (duration parsing, niscode
normalisation, column-name detection, numeric coercion, cached table
loading).
"""

from pathlib import Path
import logging
import re
import unicodedata

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RETURN_PERIODS_IDF = [2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 200]
DUREE_LIST_MIN_IDF = [
    10, 20, 30, 60, 120, 180, 360, 720, 1440, 2880,
    4320, 5760, 7200, 10080, 14400, 21600, 28800, 36000, 43200,
]

_IDF_MASTER_CACHE = {}


# ============================================================
# Double-triangle design hyetograph (Sect. 2.4.1, Chocat et al. 1981)
# ============================================================

def pluie_de_projet_double_triangle(duree_de_pluie_idx, montana_a, montana_b):
    """
    Compute the double-triangle design-storm parameters (Sect. 2.4.1):
    peak intensity i1, base intensity i2 (both mm/h), and total event
    rainfall depth h_pluie (mm), from the site's Montana IDF coefficients
    (a, b) and a duration class index.
    """
    t3 = DUREE_LIST_MIN_IDF[duree_de_pluie_idx]
    t1 = t3 / 10.0
    t2 = (t3 - t1) / 2.0
    a = montana_a / 60.0
    b = montana_b

    i1 = (
        pow(t1 / 2.0, -b)
        * (pow(0.1, -b) - 1)
        / (0.9 * pow(0.1, -b))
        * 120.0
        * a
        * pow(2.0, -b)
    )
    i2 = (
        pow(t1 / 2.0, -b)
        * (1 - pow(0.1, (-b + 1)))
        / (0.9 * pow(0.1, -b))
        * 120.0
        * a
        * pow(2.0, -b)
    )
    hauteur_de_pluie = a * pow(t3, 1.0 - b)

    return i1, i2, hauteur_de_pluie


# ============================================================
# Generic parsing / normalisation helpers
# ============================================================

def _is_nan(value) -> bool:
    """Return True when value behaves like NaN."""
    try:
        return value != value
    except Exception:
        return False


def _normalize_text_key(value) -> str:
    """Normalize text keys to a comparable ascii snake_case form."""
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def normalize_niscode(value):
    """Normalize a commune identifier to a 5-digit numeric string, or None."""
    if value is None or _is_nan(value):
        return None
    digits = re.sub(r"\D", "", str(value))
    if not digits:
        return None
    return digits.zfill(5)


def _to_float(value):
    """Parse heterogeneous numeric strings into float, returning NaN on failure."""
    if value is None or _is_nan(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    text = str(value).strip()
    if not text:
        return np.nan

    text = text.replace(" ", "").replace(",", ".")
    text = re.sub(r"[^0-9eE+\-.]", "", text)
    if not text:
        return np.nan

    try:
        return float(text)
    except Exception:
        return np.nan


def _extract_number(value):
    """Extract the first numeric token from a value."""
    if value is None or _is_nan(value):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    text = str(value).replace(",", ".")
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return None

    try:
        return float(match.group(1))
    except Exception:
        return None


def _parse_return_period_years(value):
    """Convert return-period labels (e.g. 'T25', '25 ans', or a bare int
    column header like 25) to integer years."""
    number = _extract_number(value)
    if number is None:
        return None
    return int(round(number))


def _parse_duration_minutes(value):
    """Parse duration values with units (e.g. '10 min', '1 h', '1 d') to minutes."""
    if value is None or _is_nan(value):
        return None

    if isinstance(value, (int, float, np.integer, np.floating)):
        val = float(value)
        return val if val > 0 else None

    text = str(value).strip().lower().replace(",", ".")
    if not text:
        return None

    number = _extract_number(text)
    if number is None or number <= 0:
        return None

    unit_match = re.search(r"[a-zA-Z]+", text)
    unit = unit_match.group(0).lower() if unit_match else ""

    day_units = {"d", "day", "days", "jour", "jours", "j", "dag", "dagen"}
    hour_units = {"h", "hr", "hrs", "hour", "hours", "heure", "heures", "uur"}
    minute_units = {"min", "mn", "minute", "minutes"}

    if unit in day_units:
        return number * 1440.0
    if unit in hour_units:
        return number * 60.0
    if unit in minute_units:
        return number

    return number


def resolve_return_period_years(default_ret):
    """Resolve a return-period input (index into RETURN_PERIODS_IDF, or
    an explicit label/year value) into years."""
    try:
        idx = int(default_ret)
    except Exception:
        years = _parse_return_period_years(default_ret)
        return years if years is not None else 2

    if 0 <= idx < len(RETURN_PERIODS_IDF):
        return int(RETURN_PERIODS_IDF[idx])
    return max(idx, 2)


def _duration_minutes_to_index(duration_minutes):
    """Map a duration in minutes to the nearest index in DUREE_LIST_MIN_IDF."""
    if duration_minutes is None:
        return 3
    arr = np.asarray(DUREE_LIST_MIN_IDF, dtype=np.float64)
    return int(np.argmin(np.abs(arr - float(duration_minutes))))


def _resolve_duration_index(default_duree):
    """Resolve a duration input (index, minutes, or text) to a canonical index."""
    try:
        idx = int(default_duree)
        if 0 <= idx < len(DUREE_LIST_MIN_IDF):
            return idx
    except Exception:
        pass

    duration_minutes = _parse_duration_minutes(default_duree)
    return _duration_minutes_to_index(duration_minutes)


# ============================================================
# Master-table column detection and loading
# ============================================================

def _find_nis_column(df):
    """Detect the niscode-like column name in a dataframe."""
    preferred = {"niscode", "nis", "ins", "inscode", "nis_code", "code_nis", "code_ins"}
    for col in df.columns:
        norm = _normalize_text_key(col)
        if norm in preferred:
            return col
        if "nis" in norm and "code" in norm:
            return col
        if "ins" in norm and "code" in norm:
            return col
    return None


def _find_return_period_column(df):
    """Detect the return-period column name (Montana table)."""
    for col in df.columns:
        norm = _normalize_text_key(col)
        if norm in {"periode_retour_ans", "return_period_years", "return_period"}:
            return col
        if "retour" in norm and "ans" in norm:
            return col
        if "return" in norm and "period" in norm:
            return col
    return None


def _find_duration_column(df):
    """Detect the duration column name (precipitation table)."""
    for col in df.columns:
        norm = _normalize_text_key(col)
        if norm in {"duree", "duration", "duur_duree", "duur_duration", "duur"}:
            return col
        if "duree" in norm or "duration" in norm or "duur" in norm:
            return col
    return None


def _find_montana_coeff_columns(df):
    """Locate the Montana coefficient columns (a1/b1/a2/b2/a3/b3)."""
    coeffs = {}
    for col in df.columns:
        norm = _normalize_text_key(col)
        if norm == "a1" or norm.startswith("a1_") or norm.startswith("a_1"):
            coeffs["a1"] = col
        elif norm == "b1" or norm.startswith("b1_") or norm.startswith("b_1"):
            coeffs["b1"] = col
        elif norm == "a2" or norm.startswith("a2_") or norm.startswith("a_2"):
            coeffs["a2"] = col
        elif norm == "b2" or norm.startswith("b2_") or norm.startswith("b_2"):
            coeffs["b2"] = col
        elif norm == "a3" or norm.startswith("a3_") or norm.startswith("a_3"):
            coeffs["a3"] = col
        elif norm == "b3" or norm.startswith("b3_") or norm.startswith("b_3"):
            coeffs["b3"] = col

    required = {"a1", "b1", "a2", "b2", "a3", "b3"}
    if not required.issubset(coeffs.keys()):
        missing = sorted(required - set(coeffs.keys()))
        raise ValueError(f"Missing Montana coefficient columns: {missing}")

    return coeffs


def _load_master_table(path, preferred_sheet=None):
    """Load a master table from CSV or Excel, with tolerant CSV
    delimiter/encoding handling (master_montana.csv and
    master_precipitations.csv are semicolon-separated)."""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"Master table not found: {path}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        if preferred_sheet is None:
            return pd.read_excel(path)
        try:
            return pd.read_excel(path, sheet_name=preferred_sheet)
        except Exception:
            try:
                xls = pd.ExcelFile(path)
                wanted = _normalize_text_key(preferred_sheet)
                for sheet_name in xls.sheet_names:
                    if _normalize_text_key(sheet_name) == wanted:
                        return pd.read_excel(path, sheet_name=sheet_name)
            except Exception:
                pass
            return pd.read_excel(path)

    last_exc = None
    for encoding in ["utf-8-sig", "latin-1"]:
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=encoding)
        except Exception as exc:
            last_exc = exc
    raise ValueError(f"Could not read CSV ({path}): {last_exc}")


def _get_master_montana(path):
    """Load, standardise and cache the Montana master table."""
    key = ("montana", str(Path(path).expanduser()))
    if key in _IDF_MASTER_CACHE:
        return _IDF_MASTER_CACHE[key]

    raw = _load_master_table(path, preferred_sheet="master_montana")
    nis_col = _find_nis_column(raw)
    ret_col = _find_return_period_column(raw)
    if nis_col is None or ret_col is None:
        raise ValueError("niscode/return-period columns not found in master_montana")

    coeff_cols = _find_montana_coeff_columns(raw)
    standardized = pd.DataFrame(
        {
            "_nis_norm": raw[nis_col].apply(normalize_niscode),
            "_ret_year": raw[ret_col].apply(_parse_return_period_years),
            "_a1": raw[coeff_cols["a1"]].apply(_to_float),
            "_b1": raw[coeff_cols["b1"]].apply(_to_float),
            "_a2": raw[coeff_cols["a2"]].apply(_to_float),
            "_b2": raw[coeff_cols["b2"]].apply(_to_float),
            "_a3": raw[coeff_cols["a3"]].apply(_to_float),
            "_b3": raw[coeff_cols["b3"]].apply(_to_float),
        }
    )

    standardized = standardized.dropna(subset=["_nis_norm", "_ret_year"])
    _IDF_MASTER_CACHE[key] = standardized
    return standardized


def _get_master_precip(path):
    """Load, standardise and cache the precipitation master table."""
    key = ("precip", str(Path(path).expanduser()))
    if key in _IDF_MASTER_CACHE:
        return _IDF_MASTER_CACHE[key]

    raw = _load_master_table(path, preferred_sheet="master_precipitations")
    nis_col = _find_nis_column(raw)
    dur_col = _find_duration_column(raw)
    if nis_col is None or dur_col is None:
        raise ValueError("niscode/duration columns not found in master_precipitations")

    return_cols = {}
    for col in raw.columns:
        if col in {nis_col, dur_col}:
            continue
        years = _parse_return_period_years(col)
        if years is not None and years > 0:
            return_cols[int(years)] = col

    if not return_cols:
        raise ValueError("No return-period column detected in master_precipitations")

    standardized = raw.copy()
    standardized["_nis_norm"] = standardized[nis_col].apply(normalize_niscode)
    standardized["_duree_min"] = standardized[dur_col].apply(_parse_duration_minutes)
    payload = {"df": standardized, "return_cols": return_cols}
    _IDF_MASTER_CACHE[key] = payload
    return payload


def _select_duration_minutes_for_nis(master_precip, niscode_norm, target_minutes):
    """Pick the available duration (in the precip master table) closest
    to the target, for one niscode."""
    if master_precip is None or niscode_norm is None:
        return target_minutes

    df = master_precip["df"]
    subset = df.loc[df["_nis_norm"] == niscode_norm, "_duree_min"].dropna()
    if subset.empty:
        return target_minutes

    arr = subset.to_numpy(dtype=np.float64)
    idx = int(np.argmin(np.abs(arr - float(target_minutes))))
    return float(arr[idx])


def _select_p24y2_from_master(master_precip, niscode_norm):
    """Estimate P24 (24-h, 2-year depth, Eq. 7) from the precip master
    table for one niscode (nearest available duration to 24 h, T=2 yr,
    or the nearest available return period if T=2 is absent)."""
    if master_precip is None or niscode_norm is None:
        return None

    df = master_precip["df"]
    return_cols = master_precip["return_cols"]
    if not return_cols:
        return None

    if 2 in return_cols:
        ret_col = return_cols[2]
    else:
        nearest = min(return_cols.keys(), key=lambda x: abs(float(x) - 2.0))
        ret_col = return_cols[nearest]

    subset = df[df["_nis_norm"] == niscode_norm].copy()
    subset = subset[subset["_duree_min"].notna()]
    if subset.empty:
        return None

    idx = (subset["_duree_min"] - 1440.0).abs().idxmin()
    value = _to_float(subset.loc[idx, ret_col])
    if np.isnan(value):
        return None
    return float(value)


def _select_montana_coeffs_master(master_montana_df, niscode_norm, retour_years, duree_minutes):
    """Select the a/b Montana coefficient pair for one niscode, return
    period, and duration class (<=20 min -> a1/b1; 20-5760 min -> a2/b2;
    >5760 min -> a3/b3)."""
    subset = master_montana_df[
        (master_montana_df["_nis_norm"] == niscode_norm)
        & (master_montana_df["_ret_year"] == int(retour_years))
    ]
    if subset.empty:
        raise ValueError(f"No Montana row for niscode={niscode_norm}, T={retour_years}")

    row = subset.iloc[0]

    if float(duree_minutes) <= 20.0:
        mont_a, mont_b = row["_a1"], row["_b1"]
    elif float(duree_minutes) > 5760.0:
        mont_a, mont_b = row["_a3"], row["_b3"]
    else:
        mont_a, mont_b = row["_a2"], row["_b2"]

    if np.isnan(mont_a) or np.isnan(mont_b):
        raise ValueError(f"Invalid Montana coefficients for niscode={niscode_norm}, T={retour_years}")

    return float(mont_a), float(mont_b)


# ============================================================
# Main entry point
# ============================================================

def resolve_idf_context(master_precip_path, master_montana_path, niscode, default_ret, default_duree):
    """
    Resolve the full design-storm rainfall context for one commune
    (niscode), from the Wallonia-wide master tables.

    Args:
        master_precip_path: path to master_precipitations.csv
        master_montana_path: path to master_montana.csv
        niscode: Belgian municipality code (e.g. "25117" for Chastre;
            see config.BV_TO_NISCODE)
        default_ret: return-period index (into RETURN_PERIODS_IDF) or an
            explicit year value (e.g. 25 or 100 for Sect. 3.3.2)
        default_duree: duration index (into DUREE_LIST_MIN_IDF) or an
            explicit minutes value

    Returns:
        dict: source, niscode, retour_years, duree_idx, duree_minutes,
        mont_a, mont_b, i1, i2, h_pluie, h_pluie_ref, p24y2.

    Raises:
        RuntimeError if the niscode or the required master tables are
        unavailable -- this should never happen once
        config.MONTANA_TABLE_PATH / config.PRECIP_TABLE_PATH /
        config.BV_TO_NISCODE are correctly set.
    """
    retour_years = resolve_return_period_years(default_ret)
    duree_idx_default = _resolve_duration_index(default_duree)
    duree_minutes_default = float(DUREE_LIST_MIN_IDF[duree_idx_default])

    niscode_norm = normalize_niscode(niscode)
    if not niscode_norm:
        raise RuntimeError(
            "IDF unavailable: missing niscode. Check config.BV_TO_NISCODE."
        )

    if master_montana_path is None or not Path(master_montana_path).exists():
        raise RuntimeError(
            f"IDF unavailable for niscode={niscode_norm}: "
            f"master_montana file not found ({master_montana_path})."
        )
    if master_precip_path is None or not Path(master_precip_path).exists():
        raise RuntimeError(
            f"IDF unavailable for niscode={niscode_norm}: "
            f"master_precipitations file not found ({master_precip_path})."
        )

    master_montana = _get_master_montana(master_montana_path)
    master_precip = _get_master_precip(master_precip_path)

    duree_minutes = _select_duration_minutes_for_nis(master_precip, niscode_norm, duree_minutes_default)
    duree_idx = _duration_minutes_to_index(duree_minutes)
    duree_minutes = float(DUREE_LIST_MIN_IDF[duree_idx])

    mont_a, mont_b = _select_montana_coeffs_master(master_montana, niscode_norm, retour_years, duree_minutes)
    i1, i2, h_pluie = pluie_de_projet_double_triangle(duree_idx, mont_a, mont_b)

    # Reference (T=2 years) event, same duration class -- for the
    # Meyersohn extreme-event travel-time adjustment (Eq. 14).
    mont_a_ref, mont_b_ref = _select_montana_coeffs_master(master_montana, niscode_norm, 2, duree_minutes)
    _, _, h_pluie_ref = pluie_de_projet_double_triangle(duree_idx, mont_a_ref, mont_b_ref)

    p24y2 = _select_p24y2_from_master(master_precip, niscode_norm)
    if p24y2 is None:
        raise RuntimeError(f"IDF unavailable for niscode={niscode_norm}: P24y2 not found in master_precipitations.")

    return {
        "source": "master",
        "niscode": niscode_norm,
        "retour_years": int(retour_years),
        "duree_idx": int(duree_idx),
        "duree_minutes": float(duree_minutes),
        "mont_a": float(mont_a),
        "mont_b": float(mont_b),
        "i1": float(i1),
        "i2": float(i2),
        "h_pluie": float(h_pluie),
        "h_pluie_ref": float(h_pluie_ref),
        "p24y2": float(p24y2),
    }
