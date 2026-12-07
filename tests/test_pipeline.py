"""Pipeline smoke tests on synthetic data (no dataset download needed)."""
import numpy as np
import pandas as pd

from phishguard import config as C
from phishguard.data import clean
from phishguard.explain import explain_rows, global_importance
from phishguard.features import build_X, feature_columns
from phishguard.models import MODEL_NAMES, make_model


def synthetic_raw(n=400, seed=0):
    rng = np.random.default_rng(seed)
    legit = rng.random(n) < 0.6
    df = pd.DataFrame({c: rng.random(n) for c in C.NUMERIC_FEATURES})
    df["LineOfCode"] = np.where(legit, 2000, 50) + rng.integers(0, 100, n)
    df["FILENAME"] = [f"{i}.txt" for i in range(n)]
    tlds = np.where(legit, "com", rng.choice(["top", "xyz", "com"], n))
    names = [f"site{i}" for i in range(n)]
    df["URL"] = [f"https://www.{a}.{t}" if l else f"http://{a}-login.{t}/x{i}"
                 for i, (a, t, l) in enumerate(zip(names, tlds, legit))]
    df["Domain"] = df["URL"].str.replace(r"^https?://", "", regex=True).str.split("/").str[0]
    df["TLD"] = tlds
    df["Title"] = "t"
    df["label"] = legit.astype(int)            # 1 == legitimate, as in PhiUSIIL
    df = pd.concat([df, df.iloc[:5]])          # exact duplicates must be removed
    return df[C.EXPECTED_COLUMNS]


def test_clean_target_and_dedup():
    raw = synthetic_raw()
    df, info = clean(raw)
    assert info["duplicate_urls_removed"] == 5
    assert (df[C.TARGET] == 1 - df["label"]).all()
    assert df["group"].notna().all()


def test_all_models_fit_and_explain():
    df, _ = clean(synthetic_raw())
    y = df[C.TARGET].to_numpy()
    for fs in ("robust", "url_host"):
        X = build_X(df, fs)
        num, cat = feature_columns(fs)
        for m in MODEL_NAMES:
            pipe = make_model(m, num, cat, n_jobs=1).fit(X, y)
            p = pipe.predict_proba(X)[:, 1]
            assert p.shape == (len(df),) and np.all((p >= 0) & (p <= 1))
        pipe = make_model("lightgbm", num, cat, n_jobs=1).fit(X, y)
        exp = explain_rows(pipe, X.head(3), top_k=3)
        assert len(exp) == 3 and len(exp[0]) == 3
        imp = global_importance(pipe, X)
        assert abs(imp["share"].sum() - 1) < 1e-6
