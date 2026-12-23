"""End-to-end training & evaluation pipeline.

    python -m phishguard.train            # full run (~10-15 min on 4 CPU cores)
    python -m phishguard.train --fast     # 30k-row subsample, smoke test (~1 min)

Protocol (no leakage):
1. Clean data, build group key = registered domain.
2. Hold out 20% of *domains* as TEST (StratifiedGroupKFold). Test is touched once.
3. On TRAIN: 5-fold StratifiedGroupKFold -> out-of-fold (OOF) scores for every model.
4. Threshold = max recall s.t. OOF FPR <= target_fpr. Frozen.
5. Refit on all TRAIN, score TEST, report metrics at 0.5 and at the frozen threshold.
6. LightGBM models are saved + explained (TreeSHAP); errors on TEST are analysed.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config as C  # noqa: E402
from .data import load_clean  # noqa: E402
from .error_analysis import error_tables, errors_markdown  # noqa: E402
from .evaluate import (choose_threshold, group_cv, group_train_test_split,  # noqa: E402
                       metrics_at, ranking_metrics, recall_at_fpr)
from .explain import global_importance  # noqa: E402
from .features import build_X, feature_columns  # noqa: E402
from .models import MODEL_NAMES, make_model  # noqa: E402

log = logging.getLogger("phishguard.train")


def oof_scores(model, X: pd.DataFrame, y: np.ndarray, folds) -> np.ndarray:
    oof = np.zeros(len(y), dtype=float)
    for tr, va in folds:
        m = clone(model).fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    return oof


def run(fast: bool = False, feature_sets=("full", "robust", "robust_no_size", "url_host"),
        models=MODEL_NAMES, cfg: C.TrainConfig = C.TrainConfig()) -> dict:
    t0 = time.time()
    df, info = load_clean()
    if fast:
        df = df.sample(30_000, random_state=cfg.random_state).reset_index(drop=True)
    y_all = df[C.TARGET].to_numpy()
    groups = df["group"].to_numpy()

    tr_idx, te_idx = group_train_test_split(y_all, groups, cfg.test_size_folds, cfg.random_state)
    train_df, test_df = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    y_tr, y_te = y_all[tr_idx], y_all[te_idx]
    folds = group_cv(y_tr, train_df["group"].to_numpy(), cfg.cv_folds, cfg.random_state)
    log.info("train=%d test=%d (domain-disjoint), phishing share train=%.3f test=%.3f",
             len(y_tr), len(y_te), y_tr.mean(), y_te.mean())

    C.MODELS_DIR.mkdir(exist_ok=True)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results: dict = {"data": {**info, "n_train": len(y_tr), "n_test": len(y_te),
                              "fast_mode": fast},
                     "config": cfg.__dict__, "runs": {}, "split_comparison": {}}
    curves: dict = {}
    importances: dict = {}
    errors_md: list[str] = []
    meta: dict = {}

    for fs in feature_sets:
        X_tr, X_te = build_X(train_df, fs), build_X(test_df, fs)
        num, cat = feature_columns(fs)
        for mname in models:
            t1 = time.time()
            model = make_model(mname, num, cat)
            oof = oof_scores(model, X_tr, y_tr, folds)
            thr = choose_threshold(y_tr, oof, cfg.target_fpr)
            fitted = clone(model).fit(X_tr, y_tr)
            score = fitted.predict_proba(X_te)[:, 1]
            key = f"{fs}/{mname}"
            res = {
                "oof": {**ranking_metrics(y_tr, oof), **recall_at_fpr(y_tr, oof)},
                "threshold_from_oof": thr,
                "test_ranking": {**ranking_metrics(y_te, score), **recall_at_fpr(y_te, score)},
                "test_at_0.5": metrics_at(y_te, score, 0.5),
                "test_at_tuned": metrics_at(y_te, score, thr["threshold"]),
                "seconds": round(time.time() - t1, 1),
            }
            results["runs"][key] = res
            curves[key] = (y_te, score)
            log.info("%-24s OOF AUC=%.4f | TEST AUC=%.4f PR-AUC=%.4f | thr=%.4f -> "
                     "recall=%.4f FPR=%.4f precision=%.4f (%.0fs)", key, res["oof"]["roc_auc"],
                     res["test_ranking"]["roc_auc"], res["test_ranking"]["pr_auc"],
                     thr["threshold"], res["test_at_tuned"]["recall"],
                     res["test_at_tuned"]["fpr"], res["test_at_tuned"]["precision"],
                     res["seconds"])

            if mname == "lightgbm":
                joblib.dump(fitted, C.MODELS_DIR / f"{fs}_lightgbm.joblib")
                meta[fs] = {"threshold": thr["threshold"], "target_fpr": cfg.target_fpr,
                            "numeric": num, "categorical": cat,
                            "description": C.FEATURE_SETS[fs].description,
                            "test_at_tuned": res["test_at_tuned"]}
                n_exp = min(len(X_te), 20_000)
                imp = global_importance(fitted, X_te.sample(n_exp, random_state=0))
                importances[fs] = imp
                imp.to_csv(C.REPORTS_DIR / f"importance_{fs}.csv", index=False)
                err = error_tables(test_df, X_te, y_te, score, thr["threshold"], fitted)
                for kind in ("false_positives", "false_negatives"):
                    err[kind].to_csv(C.REPORTS_DIR / f"errors_{fs}_{kind}.csv", index=False)
                errors_md.append(errors_markdown(f"`{fs}` / LightGBM", err))

    # ---- does the split strategy matter? random row split vs domain-group split
    for fs in [f for f in ("robust", "url_host") if f in feature_sets]:
        X_tr = build_X(train_df, fs)
        num, cat = feature_columns(fs)
        model = make_model("lightgbm", num, cat)
        rnd = list(StratifiedKFold(cfg.cv_folds, shuffle=True,
                                   random_state=cfg.random_state).split(X_tr, y_tr))
        oof_r = oof_scores(model, X_tr, y_tr, rnd)
        grp_key = f"{fs}/lightgbm"
        results["split_comparison"][fs] = {
            "random_split_cv": {**ranking_metrics(y_tr, oof_r), **recall_at_fpr(y_tr, oof_r)},
            "group_split_cv": {k: results["runs"][grp_key]["oof"][k]
                               for k in results["runs"][grp_key]["oof"]},
        }

    # ---- persist
    (C.MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    demo = test_df.groupby(C.TARGET).sample(n=100, random_state=0)
    demo.drop(columns=["Title"]).to_csv(C.MODELS_DIR / "demo_samples.csv", index=False)
    results["total_seconds"] = round(time.time() - t0, 1)
    (C.REPORTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    _plot_curves(curves, cfg.target_fpr)
    _plot_importance(importances)
    (C.REPORTS_DIR / "results.md").write_text(render_results(results, importances, errors_md), encoding="utf-8")
    log.info("done in %.0fs -> reports/results.md", time.time() - t0)
    return results


# ------------------------------------------------------------------------- reporting
def _plot_curves(curves: dict, target_fpr: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    # colour = feature set, line style = model
    palette = {"full": "#7f7f7f", "robust": "#1f77b4", "robust_no_size": "#2ca02c",
               "url_host": "#d62728"}
    styles = {"lightgbm": "-", "random_forest": "--", "logreg": ":"}
    for key, (y, s) in curves.items():
        fs, model = key.split("/")
        fpr, tpr, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        kw = dict(color=palette.get(fs), linestyle=styles.get(model, "-"), label=key,
                  lw=1.8 if model == "lightgbm" else 1.2)
        axes[0].plot(np.clip(fpr, 1e-5, 1), tpr, **kw)
        axes[1].plot(r, p, **kw)
    axes[0].axvline(target_fpr, color="grey", lw=0.8)
    axes[0].set(xscale="log", xlabel="FPR (log scale, legit blocked)", ylabel="Recall (TPR)",
                title="ROC on held-out test (domain-disjoint)", ylim=(0.5, 1.005))
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall on test",
                ylim=(0.8, 1.005), xlim=(0.5, 1.005))
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "roc_pr_test.png", dpi=120)
    plt.close(fig)


def _plot_importance(importances: dict) -> None:
    if not importances:
        return
    fig, axes = plt.subplots(1, len(importances), figsize=(6 * len(importances), 6))
    axes = np.atleast_1d(axes)
    for ax, (fs, imp) in zip(axes, importances.items()):
        top = imp.head(15).iloc[::-1]
        ax.barh(top["feature"], top["mean_abs_shap"], color="#4C72B0")
        ax.set(title=f"{fs}: mean |SHAP| (log-odds)", xlabel="mean |SHAP|")
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "shap_importance.png", dpi=120)
    plt.close(fig)


def render_results(res: dict, importances: dict, errors_md: list[str]) -> str:
    rows = []
    for key, r in res["runs"].items():
        t, o = r["test_at_tuned"], r["test_ranking"]
        rows.append({"feature_set/model": key, "OOF ROC-AUC": r["oof"]["roc_auc"],
                     "TEST ROC-AUC": o["roc_auc"], "TEST PR-AUC": o["pr_auc"],
                     "thr (OOF)": r["threshold_from_oof"]["threshold"],
                     "precision": t["precision"], "recall": t["recall"], "FPR": t["fpr"],
                     "FP": t["fp"], "FN": t["fn"],
                     "recall@0.5": r["test_at_0.5"]["recall"], "FPR@0.5": r["test_at_0.5"]["fpr"]})
    table = pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4f")
    split_rows = []
    for fs, d in res["split_comparison"].items():
        for name, m in d.items():
            split_rows.append({"feature_set": fs, "CV scheme": name, **m})
    split_tbl = pd.DataFrame(split_rows).to_markdown(index=False, floatfmt=".4f") \
        if split_rows else "_not run_"
    imp_md = []
    for fs, imp in importances.items():
        imp_md += [f"**{fs}** (top 10; `corr` > 0 → higher value pushes to phishing)", "",
                   imp.head(10).to_markdown(index=False, floatfmt=".3f"), ""]
    d = res["data"]
    return "\n".join([
        "# Results",
        "",
        f"_Generated by `python -m phishguard.train`{' --fast (SUBSAMPLE!)' if d['fast_mode'] else ''}. "
        f"Train {d['n_train']:,} rows / test {d['n_test']:,} rows, registered domains are "
        f"disjoint between them. Target FPR for threshold: {res['config']['target_fpr']:.2%}._",
        "",
        "## Model comparison on the held-out test set",
        "",
        "Threshold `thr (OOF)` is chosen on out-of-fold predictions of the train part only "
        "(max recall with OOF FPR ≤ target) and then frozen. Positive class = phishing.",
        "",
        table,
        "",
        "![ROC/PR](figures/roc_pr_test.png)",
        "",
        "## Random vs domain-grouped cross-validation (LightGBM, train part)",
        "",
        split_tbl,
        "",
        "## Global feature importance (TreeSHAP, test sample)",
        "",
        *imp_md,
        "![SHAP](figures/shap_importance.png)",
        "",
        "## Error analysis (test set, tuned threshold)",
        "",
        *errors_md,
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="30k-row subsample smoke run")
    ap.add_argument("--feature-sets", nargs="+", default=["full", "robust", "robust_no_size", "url_host"],
                    choices=list(C.FEATURE_SETS))
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    ap.add_argument("--target-fpr", type=float, default=C.TrainConfig.target_fpr)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(fast=a.fast, feature_sets=a.feature_sets, models=a.models,
        cfg=C.TrainConfig(target_fpr=a.target_fpr))


if __name__ == "__main__":
    main()
