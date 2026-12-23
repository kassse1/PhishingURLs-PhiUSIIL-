"""Inference wrapper used by the CLI and the API.

Two entry points, because the dataset's content features need the downloaded HTML page:

* ``predict_urls``     -- raw URL strings -> `url_host` model (hostname features only).
* ``predict_features`` -- rows with PhiUSIIL's precomputed columns -> `robust` (default)
                          or `full` model, e.g. rows taken from the dataset.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from . import config as C
from .explain import explain_rows
from .features import extract_host_features, url_to_host


class Predictor:
    def __init__(self, models_dir: Path | str = C.MODELS_DIR):
        self.models_dir = Path(models_dir)
        meta_path = self.models_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} missing: run `python -m phishguard.train` first")
        self.meta: dict = json.loads(meta_path.read_text(encoding="utf-8"))
        self._models: dict = {}

    @property
    def feature_sets(self) -> list[str]:
        return list(self.meta)

    def model(self, feature_set: str):
        if feature_set not in self.meta:
            raise KeyError(f"no trained model for feature set {feature_set!r}; "
                           f"available: {self.feature_sets}")
        if feature_set not in self._models:
            self._models[feature_set] = joblib.load(
                self.models_dir / f"{feature_set}_lightgbm.joblib")
        return self._models[feature_set]

    def _score(self, feature_set: str, X: pd.DataFrame, top_k: int) -> list[dict]:
        pipe = self.model(feature_set)
        thr = float(self.meta[feature_set]["threshold"])
        scores = pipe.predict_proba(X)[:, 1]
        reasons = explain_rows(pipe, X, top_k=top_k)
        return [{"phishing_score": round(float(s), 5), "threshold": round(thr, 5),
                 "verdict": "phishing" if s >= thr else "legitimate",
                 "model": f"{feature_set}/lightgbm", "top_reasons": r}
                for s, r in zip(scores, reasons)]

    def predict_urls(self, urls: list[str], top_k: int = 5) -> list[dict]:
        urls = [str(u).strip() for u in urls if str(u).strip()]
        if not urls:
            return []
        X = extract_host_features(urls)
        out = self._score("url_host", X, top_k)
        for u, o in zip(urls, out):
            o["url"] = u
            o["host_analyzed"] = url_to_host(u)
        return out

    def predict_features(self, rows: list[dict] | pd.DataFrame, feature_set: str = "robust",
                         top_k: int = 5) -> list[dict]:
        df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows
        cols = self.meta[feature_set]["numeric"]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"missing columns for feature set {feature_set!r}: {missing}")
        X = df[cols].astype(float).reset_index(drop=True)
        out = self._score(feature_set, X, top_k)
        if "URL" in df.columns:
            for u, o in zip(df["URL"], out):
                o["url"] = u
        return out


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor()


def load_demo_samples(models_dir: Path | str = C.MODELS_DIR) -> pd.DataFrame:
    path = Path(models_dir) / "demo_samples.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()
