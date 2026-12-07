"""Feature matrices.

Two sources of features:

* ``dataset`` -- the precomputed numeric columns of PhiUSIIL (selected per FeatureSet).
* ``url_host`` -- our own lexical features computed from the HOSTNAME of a raw URL.

Why hostname only? In PhiUSIIL every legitimate URL is ``https://www.<domain>`` with no
path, while ~28% of phishing URLs have a path. A model fed with the full URL string
learns "has path / no https / no www" == phishing, which is a collection artifact and
would block every legitimate deep link in practice. Stripping scheme, ``www.`` and the
path makes train-time and real-world inputs comparable.
"""
from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from . import config as C
from .data import registered_domain

SUSPICIOUS_WORDS = (
    "login", "signin", "sign-in", "verify", "verification", "account", "secure", "update",
    "confirm", "banking", "wallet", "support", "service", "billing", "password", "auth",
    "recover", "unlock", "webmail", "office", "paypal", "apple", "microsoft", "netflix",
    "amazon", "metamask", "binance", "coinbase",
)
_VOWELS = set("aeiou")
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")

HOST_FEATURE_NAMES = [
    "host_len", "host_n_labels", "host_n_sub_labels", "host_sld_len", "host_tld_len",
    "host_max_label_len", "host_n_digits", "host_digit_ratio", "host_n_hyphens",
    "host_n_other_special", "host_is_ip", "host_has_punycode", "host_entropy",
    "host_vowel_ratio", "host_max_consonant_run", "host_digit_letter_switches",
    "host_n_suspicious_words",
]
HOST_CATEGORICAL = ["host_tld"]


def url_to_host(url: str) -> str:
    """'HTTPS://www.Example.co.uk:443/a?b' -> 'example.co.uk'."""
    s = str(url).strip()
    s = _SCHEME_RE.sub("", s)
    s = re.split(r"[/?#]", s, maxsplit=1)[0]
    s = s.rsplit("@", 1)[-1]          # drop user-info
    s = s.split(":")[0].lower().strip(".")
    if s.startswith("www."):
        s = s[4:]
    return s


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def host_features(url: str) -> dict:
    host = url_to_host(url)
    labels = [p for p in host.split(".") if p] or [""]
    is_ip = _is_ip(host)
    reg = host if is_ip else registered_domain(host)
    n_reg_labels = len(reg.split("."))
    sld = reg.split(".")[0]
    tld = "<ip>" if is_ip else (labels[-1] if len(labels) > 1 else "<none>")
    letters = sum(ch.isalpha() for ch in host)
    digits = sum(ch.isdigit() for ch in host)
    max_cons = cur = 0
    for ch in host:
        cur = cur + 1 if (ch.isalpha() and ch not in _VOWELS) else 0
        max_cons = max(max_cons, cur)
    switches = sum(
        1 for a, b in zip(host, host[1:])
        if (a.isdigit() and b.isalpha()) or (a.isalpha() and b.isdigit())
    )
    return {
        "host_len": len(host),
        "host_n_labels": len(labels),
        "host_n_sub_labels": 0 if is_ip else max(len(labels) - n_reg_labels, 0),
        "host_sld_len": len(sld),
        "host_tld_len": 0 if is_ip else len(labels[-1]),
        "host_max_label_len": max(len(p) for p in labels),
        "host_n_digits": digits,
        "host_digit_ratio": digits / max(len(host), 1),
        "host_n_hyphens": host.count("-"),
        "host_n_other_special": sum(not (ch.isalnum() or ch in ".-") for ch in host),
        "host_is_ip": int(is_ip),
        "host_has_punycode": int("xn--" in host),
        "host_entropy": _entropy(host),
        "host_vowel_ratio": sum(ch in _VOWELS for ch in host) / max(letters, 1),
        "host_max_consonant_run": max_cons,
        "host_digit_letter_switches": switches,
        "host_n_suspicious_words": sum(w in host for w in SUSPICIOUS_WORDS),
        "host_tld": tld,
    }


def extract_host_features(urls) -> pd.DataFrame:
    return pd.DataFrame([host_features(u) for u in urls],
                        columns=HOST_FEATURE_NAMES + HOST_CATEGORICAL)


def feature_columns(feature_set: str) -> tuple[list[str], list[str]]:
    """(numeric_columns, categorical_columns) used by the model for a feature set."""
    fs = C.FEATURE_SETS[feature_set]
    if fs.source == "url_host":
        return list(HOST_FEATURE_NAMES), list(HOST_CATEGORICAL)
    return list(fs.columns), []


def build_X(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    fs = C.FEATURE_SETS[feature_set]
    if fs.source == "url_host":
        return extract_host_features(df["URL"].tolist()).set_index(df.index)
    return df[fs.columns].astype(float)
