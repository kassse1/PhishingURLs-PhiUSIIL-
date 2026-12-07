"""Explainability via exact TreeSHAP built into LightGBM (``pred_contrib=True``).

No extra `shap` dependency is needed: LightGBM returns per-feature SHAP values in
log-odds space (last column = expected value / bias). Positive value -> pushes the
prediction towards PHISHING, negative -> towards LEGITIMATE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def _split(pipe: Pipeline):
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    return prep, clf


def transformed_feature_names(pipe: Pipeline) -> list[str]:
    prep, _ = _split(pipe)
    return list(prep.get_feature_names_out())


def shap_values(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP values (log-odds) for each row; columns = model features + 'bias'."""
    prep, clf = _split(pipe)
    if not hasattr(clf, "booster_"):
        raise TypeError("TreeSHAP explanations are implemented for the LightGBM model only")
    Xt = prep.transform(X)
    contrib = clf.booster_.predict(np.asarray(Xt, dtype=float), pred_contrib=True)
    return pd.DataFrame(contrib, columns=transformed_feature_names(pipe) + ["bias"],
                        index=X.index)


def global_importance(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    sv = shap_values(pipe, X).drop(columns="bias")
    Xt = pd.DataFrame(np.asarray(pipe.named_steps["prep"].transform(X), dtype=float),
                      columns=sv.columns, index=X.index)
    # sign of association: correlation between feature value and its SHAP value
    direction = [np.corrcoef(Xt[c], sv[c])[0, 1] if Xt[c].std() > 0 and sv[c].std() > 0
                 else 0.0 for c in sv.columns]
    out = pd.DataFrame({"feature": sv.columns, "mean_abs_shap": sv.abs().mean().values,
                        "corr_value_vs_shap": direction})
    out["share"] = out["mean_abs_shap"] / out["mean_abs_shap"].sum()
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def explain_rows(pipe: Pipeline, X: pd.DataFrame, top_k: int = 5) -> list[list[dict]]:
    """For each row: top_k features by |SHAP| with value, contribution and direction."""
    sv = shap_values(pipe, X).drop(columns="bias")
    Xt = pd.DataFrame(np.asarray(pipe.named_steps["prep"].transform(X), dtype=float),
                      columns=sv.columns, index=X.index)
    raw = X.reset_index(drop=True)
    result = []
    for i in range(len(sv)):
        row = sv.iloc[i]
        top = row.reindex(row.abs().sort_values(ascending=False).index[:top_k])
        items = []
        for feat, val in top.items():
            shown = raw.at[i, feat] if feat in raw.columns else Xt.iloc[i][feat]
            if isinstance(shown, (np.floating, float)):
                shown = round(float(shown), 4)
            elif isinstance(shown, np.integer):
                shown = int(shown)
            items.append({"feature": feat, "value": shown, "shap": round(float(val), 4),
                          "pushes_to": "phishing" if val > 0 else "legitimate"})
        result.append(items)
    return result


def format_explanation(items: list[dict]) -> str:
    return "; ".join(f"{d['feature']}={d['value']} ({d['shap']:+.2f})" for d in items)
