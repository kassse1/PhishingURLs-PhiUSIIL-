"""Loading, schema validation and cleaning of the PhiUSIIL CSV."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

log = logging.getLogger(__name__)

# Second-level labels that commonly sit under a ccTLD (co.uk, com.au, ac.jp, ...).
_SLD_UNDER_CCTLD = {"co", "com", "net", "org", "ac", "gov", "edu", "or", "ne", "go", "gob", "nic"}


def registered_domain(host: str) -> str:
    """Approximate eTLD+1 of a hostname without a public-suffix list.

    ASSUMPTION: the heuristic is good enough for grouping -- ``a.b.example.co.uk`` ->
    ``example.co.uk``, ``abc.web.app`` -> ``web.app``. Grouping all sub-domains of a
    hosting platform (web.app, firebaseapp.com, ...) together is *stricter*: the model
    must generalise to platforms it has not seen, which is what honest validation wants.
    """
    host = str(host).lower().strip().strip(".")
    if host.startswith("www."):
        host = host[4:]
    host = host.split(":")[0]
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    if parts[-1].isdigit():  # IPv4
        return host
    if len(parts[-1]) == 2 and parts[-2] in _SLD_UNDER_CCTLD:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def load_raw(path: Path | str = C.DATA_RAW) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first "
            "(see README, section Data)."
        )
    # The original file starts with a UTF-8 BOM -> utf-8-sig, otherwise the first
    # column is read as '﻿FILENAME'.
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in C.EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in C.EXPECTED_COLUMNS]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    if extra:
        log.warning("Unexpected extra columns are ignored: %s", extra)
    bad = sorted(set(df[C.LABEL_COL].unique()) - {0, 1})
    if bad:
        raise ValueError(f"label must be binary 0/1, got extra values {bad}")
    non_numeric = [c for c in C.NUMERIC_FEATURES if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"Expected numeric feature columns are not numeric: {non_numeric}")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return a cleaned frame + a dict describing what was done (for the audit report)."""
    info: dict = {"rows_raw": len(df)}
    df = df.copy()
    df[C.TARGET] = (df[C.LABEL_COL] != C.LEGIT_LABEL_VALUE).astype(int)

    # 1) Missing values: PhiUSIIL has none, but do not assume it silently.
    n_na = int(df[C.NUMERIC_FEATURES].isna().sum().sum())
    info["numeric_nans"] = n_na
    if n_na:
        df[C.NUMERIC_FEATURES] = df[C.NUMERIC_FEATURES].fillna(df[C.NUMERIC_FEATURES].median())

    # 2) Exact duplicate URLs: keep one. Conflicting labels for the same URL -> drop all.
    df["URL"] = df["URL"].astype(str).str.strip()
    conflicts = df.groupby("URL")[C.TARGET].nunique()
    conflict_urls = set(conflicts[conflicts > 1].index)
    info["url_label_conflicts"] = len(conflict_urls)
    df = df[~df["URL"].isin(conflict_urls)]
    info["duplicate_urls_removed"] = int(df["URL"].duplicated().sum())
    df = df.drop_duplicates("URL", keep="first")

    # 3) Group key for leakage-free splitting: same registered domain never appears in
    #    both train and test.
    host = df["URL"].str.replace(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", regex=True)
    host = host.str.split(r"[/?#]", n=1, regex=True).str[0]
    df["group"] = host.map(registered_domain)
    info["n_groups"] = int(df["group"].nunique())
    info["rows_clean"] = len(df)
    info["class_counts"] = df[C.TARGET].value_counts().sort_index().to_dict()
    return df.reset_index(drop=True), info


def load_clean(path: Path | str = C.DATA_RAW) -> tuple[pd.DataFrame, dict]:
    return clean(load_raw(path))


def phishing_rate(y: np.ndarray) -> float:
    return float(np.mean(y))
