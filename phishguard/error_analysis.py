"""False-positive / false-negative analysis on the held-out test set."""
from __future__ import annotations

import pandas as pd

from .explain import explain_rows, format_explanation


def error_tables(test_df: pd.DataFrame, X_test: pd.DataFrame, y_test, score, threshold: float,
                 pipe, max_rows: int = 25) -> dict:
    df = test_df[["URL", "group", "TLD"]].copy().reset_index(drop=True)
    df["y_true"] = list(y_test)
    df["score"] = list(score)
    df["pred"] = (df["score"] >= threshold).astype(int)
    X = X_test.reset_index(drop=True)

    out = {}
    for kind, mask, order in (("false_positives", (df.y_true == 0) & (df.pred == 1), False),
                              ("false_negatives", (df.y_true == 1) & (df.pred == 0), True)):
        # FP: most confident (highest score) first; FN: lowest score first
        sub = df[mask].sort_values("score", ascending=order)
        top = sub.head(max_rows).copy()
        if len(top):
            top["top_reasons"] = [format_explanation(e)
                                  for e in explain_rows(pipe, X.loc[top.index], top_k=4)]
        out[kind] = top
        out[kind + "_count"] = int(mask.sum())
        out[kind + "_by_tld"] = sub["TLD"].value_counts().head(10)
        out[kind + "_by_group"] = sub["group"].value_counts().head(10)
    # rates per TLD (only TLDs with enough support) to see where errors concentrate
    legit = df[df.y_true == 0]
    phish = df[df.y_true == 1]
    fpr_tld = legit.groupby("TLD")["pred"].agg(["mean", "size"]).query("size >= 200")
    fnr_tld = (1 - phish.groupby("TLD")["pred"].agg(["mean"])["mean"]).to_frame("fnr")
    fnr_tld["size"] = phish.groupby("TLD").size()
    out["fpr_by_tld"] = fpr_tld.sort_values("mean", ascending=False).head(10).rename(
        columns={"mean": "fpr"})
    out["fnr_by_tld"] = fnr_tld.query("size >= 200").sort_values("fnr", ascending=False).head(10)
    return out


def errors_markdown(name: str, err: dict, max_rows: int = 12) -> str:
    cols = ["URL", "score", "top_reasons"]
    lines = [f"### {name}", "",
             f"- False positives (legit blocked): **{err['false_positives_count']}**",
             f"- False negatives (phishing missed): **{err['false_negatives_count']}**", ""]
    for kind, title in (("false_positives", "Most confident false positives"),
                        ("false_negatives", "Most confident false negatives")):
        lines += [f"**{title}** (top SHAP reasons; `+` → phishing, `−` → legitimate)", ""]
        t = err[kind]
        lines += [t[cols].head(max_rows).to_markdown(index=False, floatfmt=".3f")
                  if len(t) else "_none_", ""]
        groups = ", ".join(f"`{k}` ({v})" for k, v in err[kind + "_by_group"].items())
        lines += [f"All {kind.replace('_', ' ')} by registered domain (top 10): "
                  f"{groups or '—'}", ""]
    if len(err["fnr_by_tld"]):
        lines += ["**Miss rate (FNR) by TLD, TLDs with ≥200 phishing test rows**", "",
                  err["fnr_by_tld"].to_markdown(floatfmt=".3f"), ""]
    if len(err["fpr_by_tld"]):
        lines += ["**FPR by TLD, TLDs with ≥200 legitimate test rows**", "",
                  err["fpr_by_tld"].to_markdown(floatfmt=".4f"), ""]
    return "\n".join(lines)
