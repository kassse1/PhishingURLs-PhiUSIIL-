"""Generates A1_solution.ipynb (cells as plain strings). Run:  python build_notebook.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# ----------------------------------------------------------------------------- 0
md("""
# Assignment 1: Incident investigation with an MLP intrusion detector
**CIC-IDS2017 flow logs · Deep Learning in Cybersecurity · Week 2**

**Team size:** 1 &nbsp;&nbsp; **Members:** _<name(s)>_

> Sections 0–10 and 12 are the core tasks. Section 11 (Extensions 1 and 2) is required only for teams of 2 / 3 — a solo submission may delete it (it changes none of the main results; it uses separate variables).

Dataset: I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*, ICISSP 2018 (sample of the MachineLearningCVE CSV files).

## 0. Setup
""")
code("""
import copy, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
                             precision_score, recall_score, confusion_matrix,
                             precision_recall_curve)

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

SEED = 42
DATA_PATH = "cicids2017_a1.csv.gz"
torch.set_num_threads(4)
print("torch", torch.__version__, "| device: cpu")
""")

# ----------------------------------------------------------------------------- 1
md("## 1. Load the data")
code("""
raw = pd.read_csv(DATA_PATH)          # pandas reads .gz directly
raw.columns = raw.columns.str.strip() # some CIC-IDS2017 headers have leading spaces
print("shape:", raw.shape)
print(raw["Label"].value_counts().to_string())
""")

# ----------------------------------------------------------------------------- 2
md("""
## 2. Feature decision: `Destination Port`

**Decision: `Destination Port` is NOT used as a feature in the main pipeline.**

The port identifies the *service*, not the *behaviour* of a flow. In CIC-IDS2017 each attack tool
targeted one fixed service (FTP-Patator → 21, SSH-Patator → 22, web attacks / DoS → 80, …), so a model
can reach a high score by memorising "port 21 with these sizes = attack". On a real network the
same ports carry mostly benign traffic and attackers can use any port, so this shortcut would not
transfer. The decision is taken *before* cleaning, because removing a column changes which rows are
duplicates or conflicting. (Extension 1 repeats the pipeline with the port kept.)
""")
code("""
USE_DST_PORT = False
LABEL_COL = "Label"

def select_columns(df, use_port):
    cols = [c for c in df.columns if c != LABEL_COL]
    if not use_port:
        cols = [c for c in cols if c != "Destination Port"]
    return df[cols + [LABEL_COL]].copy()

data = select_columns(raw, USE_DST_PORT)
print("feature columns:", data.shape[1] - 1)
""")

# ----------------------------------------------------------------------------- 3
md("""
## 3. Cleaning (whole file, before the split — required by the assignment, not leakage)
Steps: infinite / missing values → constant columns → duplicate columns → duplicate rows (keep one)
→ conflicting rows (same features, different label: all copies removed).
""")
code("""
def clean(df, verbose=True):
    log = []
    feats = [c for c in df.columns if c != LABEL_COL]

    # 1) rows with +-inf or NaN in any feature
    X = df[feats].replace([np.inf, -np.inf], np.nan)
    bad = X.isna().any(axis=1)
    df = df.loc[~bad].copy()
    log.append(("rows with inf/NaN removed", int(bad.sum())))

    # 2) constant columns (one unique value)
    const = [c for c in feats if df[c].nunique(dropna=False) <= 1]
    df = df.drop(columns=const)
    feats = [c for c in feats if c not in const]
    log.append(("constant columns removed", len(const)))

    # 3) duplicate columns (identical values to an earlier column)
    dup_cols = df[feats].T.duplicated()
    dup_cols = list(dup_cols[dup_cols].index)
    df = df.drop(columns=dup_cols)
    feats = [c for c in feats if c not in dup_cols]
    log.append(("duplicate columns removed", len(dup_cols)))

    # 4) duplicate rows (features AND label identical) -> keep the first copy
    n = len(df)
    df = df.drop_duplicates(keep="first")
    log.append(("duplicate rows removed", n - len(df)))

    # 5) conflicting rows: identical features, different labels -> drop every copy
    n_lab = df.groupby(feats, sort=False, dropna=False)[LABEL_COL].transform("nunique")
    conflict = n_lab > 1
    df = df.loc[~conflict]
    log.append(("conflicting rows removed", int(conflict.sum())))

    if verbose:
        for k, v in log:
            print(f"{k:32s} {v:>7,}")
        print(f"{'remaining rows':32s} {len(df):>7,}   features: {len(feats)}")
        print("  constant:", const)
        print("  duplicate columns:", dup_cols)
    return df.reset_index(drop=True), feats, dict(log)

clean_df, FEATURES, clean_log = clean(data)
print()
print(clean_df[LABEL_COL].value_counts().to_string())
""")

# ----------------------------------------------------------------------------- 4
md("""
## 4. Target, stratified 70/15/15 split, leakage check, scaling
The attack name (`attack`) is kept only for stratification and analysis; it is never a model input.
""")
code("""
def make_target(df):
    attack = df[LABEL_COL].astype(str)
    y = (attack != "BENIGN").astype(int).to_numpy()
    return y, attack.to_numpy()

def split_70_15_15(df, seed=SEED):
    y, attack = make_target(df)
    strat = pd.Series(attack)
    counts = strat.value_counts()
    rare = counts[counts < 7].index
    strat = strat.where(~strat.isin(rare), "RARE").to_numpy()
    print("types merged into RARE:", list(rare) or "none")
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=strat, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=strat[tmp], random_state=seed)
    return tr, va, te

def leakage_check(df, feats, *index_sets):
    names = ["train", "val", "test"][:len(index_sets)]
    # (a) no row index in two splits, (b) no identical feature vector in two splits
    for i in range(len(index_sets)):
        for j in range(i + 1, len(index_sets)):
            assert not set(index_sets[i]) & set(index_sets[j]), f"index overlap {names[i]}/{names[j]}"
    h = pd.util.hash_pandas_object(df[feats], index=False).to_numpy()
    hs = [set(h[s]) for s in index_sets]
    for i in range(len(hs)):
        for j in range(i + 1, len(hs)):
            n = len(hs[i] & hs[j])
            assert n == 0, f"{n} identical feature rows shared by {names[i]} and {names[j]}"
    print("leakage check passed: splits are disjoint, no identical flow in two splits")

y_all, attack_all = make_target(clean_df)
tr_idx, va_idx, te_idx = split_70_15_15(clean_df)
leakage_check(clean_df, FEATURES, tr_idx, va_idx, te_idx)

X_all = clean_df[FEATURES].to_numpy(dtype=np.float64)
y_tr, y_va, y_te = y_all[tr_idx], y_all[va_idx], y_all[te_idx]
att_tr, att_va, att_te = attack_all[tr_idx], attack_all[va_idx], attack_all[te_idx]

summary = pd.DataFrame({s: pd.Series(a).value_counts() for s, a in
                        [("train", att_tr), ("val", att_va), ("test", att_te)]}).fillna(0).astype(int)
print(f"train {len(tr_idx):,} | val {len(va_idx):,} | test {len(te_idx):,}")
print("attack share:", {s: round(float(v.mean()), 4) for s, v in [("train", y_tr), ("val", y_va), ("test", y_te)]})
summary
""")
code("""
# Scaling. Flow features are extremely heavy-tailed (bytes/s up to 1e9), so a fixed, stateless
# signed log1p is applied first (it uses no statistics, so it cannot leak), then a StandardScaler
# whose mean/std are computed on the TRAIN rows only and merely applied to val/test.
def signed_log1p(a):
    return np.sign(a) * np.log1p(np.abs(a))

def fit_scaler(X_train):
    return StandardScaler().fit(signed_log1p(X_train))

def transform(scaler, X):
    return scaler.transform(signed_log1p(X)).astype(np.float32)

scaler = fit_scaler(X_all[tr_idx])          # <- train only
X_tr, X_va, X_te = (transform(scaler, X_all[i]) for i in (tr_idx, va_idx, te_idx))
print("train mean/std after scaling: %.3f / %.3f" % (X_tr.mean(), X_tr.std()))
print("test  mean/std after scaling: %.3f / %.3f (not exactly 0/1 -> scaler did not see test)"
      % (X_te.mean(), X_te.std()))
""")

# ----------------------------------------------------------------------------- 5
md("""
## 5. Metrics, threshold selection and `make_record`
Threshold rule (decided on **validation** only): the threshold that maximises F1 on the validation
set. It is then frozen and applied to the test set. Accuracy is not reported (class imbalance).
""")
code("""
def choose_threshold(y_val, p_val):
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])

def make_record(name, y_true, p_test, threshold, train_time_s, infer_time_s, n_infer):
    pred = (p_test >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "model": name,
        "PR-AUC": average_precision_score(y_true, p_test),
        "ROC-AUC": roc_auc_score(y_true, p_test),
        "F1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "FPR": fp / (fp + tn),
        "threshold": threshold,
        "FP": int(fp), "FN": int(fn),
        "train_time_s": train_time_s,
        "infer_ms_per_1k": 1000 * infer_time_s / n_infer * 1000,
    }

def timed_predict(predict_fn, X):
    t = time.perf_counter(); p = predict_fn(X); return p, time.perf_counter() - t
""")

# ----------------------------------------------------------------------------- 6
md("## 6. Classical baselines (same preprocessed splits)")
code("""
records, test_scores, thresholds = [], {}, {}

def fit_eval_sklearn(name, model):
    t = time.perf_counter(); model.fit(X_tr, y_tr); train_time = time.perf_counter() - t
    p_va = model.predict_proba(X_va)[:, 1]
    thr = choose_threshold(y_va, p_va)                       # decided on validation
    p_te, inf_time = timed_predict(lambda X: model.predict_proba(X)[:, 1], X_te)
    rec = make_record(name, y_te, p_te, thr, train_time, inf_time, len(X_te))
    print(f"{name:20s} val PR-AUC={average_precision_score(y_va, p_va):.4f}  threshold={thr:.4f}  "
          f"train {train_time:.1f}s")
    return model, rec, p_te, thr

logreg, rec, p, thr = fit_eval_sklearn("LogisticRegression", LogisticRegression(max_iter=2000))
records.append(rec); test_scores["LogisticRegression"] = p; thresholds["LogisticRegression"] = thr

rf, rec, p, thr = fit_eval_sklearn("RandomForest", RandomForestClassifier(
    n_estimators=200, min_samples_leaf=1, n_jobs=-1, random_state=SEED))
records.append(rec); test_scores["RandomForest"] = p; thresholds["RandomForest"] = thr
""")

# ----------------------------------------------------------------------------- 7
md("""
## 7. MLP in PyTorch
Architecture: `input → 128 → 64 → 1` with ReLU and dropout after each hidden layer; the output is a
logit (no sigmoid in the model, `BCEWithLogitsLoss` applies it internally in a numerically stable way).
Training: Adam, mini-batches of 512, up to 40 epochs, **early stopping on validation PR-AUC**
(patience 6) that restores the weights of the best epoch.
""")
code("""
class MLP(nn.Module):
    def __init__(self, n_in, hidden=(128, 64), dropout=0.2):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))          # logit
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)

@torch.no_grad()
def predict_proba(model, X, batch=8192):
    model.eval()                                 # dropout off
    out = [torch.sigmoid(model(torch.from_numpy(X[i:i + batch]))) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()

def train_mlp(X_train, y_train, X_val, y_val, seed=0, dropout=0.2, weight_decay=0.0,
              lr=1e-3, epochs=40, patience=6, batch_size=512, verbose=True):
    set_seed(seed)
    model = MLP(X_train.shape[1], dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)      # reproducible shuffling
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32))),
                        batch_size=batch_size, shuffle=True, generator=g)
    Xv_t, yv_t = torch.from_numpy(X_val), torch.from_numpy(y_val.astype(np.float32))

    hist = {"train_loss": [], "val_loss": [], "val_pr_auc": []}
    best_score, best_state, best_epoch, bad = -1.0, None, -1, 0
    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()                            # dropout on
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val_logits = model(Xv_t)
            val_loss = loss_fn(val_logits, yv_t).item()
        val_pr = average_precision_score(y_val, torch.sigmoid(val_logits).numpy())
        hist["train_loss"].append(total / len(X_train)); hist["val_loss"].append(val_loss)
        hist["val_pr_auc"].append(val_pr)
        if val_pr > best_score:                  # early stopping on validation PR-AUC
            best_score, best_epoch, bad = val_pr, epoch, 0
            best_state = copy.deepcopy(model.state_dict())   # a COPY, not a reference
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)            # restore the best epoch
    train_time = time.perf_counter() - t0
    if verbose:
        print(f"seed={seed} dropout={dropout} wd={weight_decay}: stopped after {epoch + 1} epochs, "
              f"best epoch {best_epoch + 1}, best val PR-AUC={best_score:.5f}, {train_time:.1f}s")
    return model, hist, {"best_epoch": best_epoch + 1, "best_val_pr_auc": best_score,
                         "epochs_run": epoch + 1, "train_time_s": train_time}

def plot_curves(hist, title):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    ax[0].plot(hist["train_loss"], label="train loss"); ax[0].plot(hist["val_loss"], label="val loss")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("BCE"); ax[0].legend(); ax[0].set_title(title)
    ax[1].plot(hist["val_pr_auc"], color="C2"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val PR-AUC")
    best = int(np.argmax(hist["val_pr_auc"])); ax[1].axvline(best, ls="--", color="grey")
    ax[1].set_title(f"best epoch {best + 1}")
    plt.tight_layout(); plt.show()
""")
code("""
# Run A: dropout 0.2, no weight decay
mlp_a, hist_a, info_a = train_mlp(X_tr, y_tr, X_va, y_va, seed=0, dropout=0.2, weight_decay=0.0)
plot_curves(hist_a, "Run A: dropout 0.2, wd 0")

# Run B: stronger regularisation, dropout 0.5 + weight decay 1e-4
mlp_b, hist_b, info_b = train_mlp(X_tr, y_tr, X_va, y_va, seed=0, dropout=0.5, weight_decay=1e-4)
plot_curves(hist_b, "Run B: dropout 0.5, wd 1e-4")
""")
code("""
# Compare the two regularisation settings on the VALIDATION set only and pick one.
def val_summary(model, info, name):
    p = predict_proba(model, X_va)
    thr = choose_threshold(y_va, p); pred = p >= thr
    tn, fp, fn, tp = confusion_matrix(y_va, pred).ravel()
    return {"run": name, "val PR-AUC": average_precision_score(y_va, p), "val F1": f1_score(y_va, pred),
            "val FPR": fp / (fp + tn), "val recall": tp / (tp + fn), "best epoch": info["best_epoch"],
            "final train-val loss gap": hist_gap(info, name)}

def hist_gap(info, name):
    h = hist_a if name.startswith("A") else hist_b
    return h["val_loss"][info["best_epoch"] - 1] - h["train_loss"][info["best_epoch"] - 1]

reg_cmp = pd.DataFrame([val_summary(mlp_a, info_a, "A: dropout 0.2, wd 0"),
                        val_summary(mlp_b, info_b, "B: dropout 0.5, wd 1e-4")])
BEST_CFG = ({"dropout": 0.2, "weight_decay": 0.0} if reg_cmp.loc[0, "val PR-AUC"] >= reg_cmp.loc[1, "val PR-AUC"]
            else {"dropout": 0.5, "weight_decay": 1e-4})
print("chosen on validation PR-AUC:", BEST_CFG)
reg_cmp.round(5)
""")

# ----------------------------------------------------------------------------- 8
md("""
## 8. Comparison on the test set (MLP: 3 seeds, mean ± std)
For each seed the threshold is chosen on validation. The test set is used here for reporting only.
""")
code("""
mlp_records, mlp_models = [], {}
for seed in (0, 1, 2):
    m, h, info = train_mlp(X_tr, y_tr, X_va, y_va, seed=seed, **BEST_CFG)
    thr = choose_threshold(y_va, predict_proba(m, X_va))
    p_te, inf_time = timed_predict(lambda X: predict_proba(m, X), X_te)
    r = make_record(f"MLP seed {seed}", y_te, p_te, thr, info["train_time_s"], inf_time, len(X_te))
    mlp_records.append(r); mlp_models[seed] = m
    if seed == 0:
        test_scores["MLP (seed 0)"] = p_te; thresholds["MLP (seed 0)"] = thr

metric_cols = ["PR-AUC", "ROC-AUC", "F1", "precision", "recall", "FPR", "train_time_s", "infer_ms_per_1k"]
mlp_df = pd.DataFrame(mlp_records)
base_df = pd.DataFrame(records)

rows = []
for _, r in base_df.iterrows():
    rows.append({"model": r["model"], **{c: f"{r[c]:.4f}" for c in metric_cols}, "FP": r["FP"], "FN": r["FN"]})
rows.append({"model": "MLP (3 seeds)",
             **{c: f"{mlp_df[c].mean():.4f} ± {mlp_df[c].std(ddof=1):.4f}" for c in metric_cols},
             "FP": f"{mlp_df['FP'].mean():.1f}", "FN": f"{mlp_df['FN'].mean():.1f}"})
comparison = pd.DataFrame(rows).set_index("model")
print("Per-seed MLP results:")
display(mlp_df[["model"] + metric_cols + ["threshold", "FP", "FN"]].round(5))
print("Comparison table (test set):")
comparison
""")
code("""
# False alerts per day for the SOC: FPR x number of benign flows per day.
alerts = pd.DataFrame({
    "model": ["LogisticRegression", "RandomForest", "MLP (3-seed mean)"],
    "FPR": [base_df.loc[0, "FPR"], base_df.loc[1, "FPR"], mlp_df["FPR"].mean()]})
for n in (1_000_000, 10_000_000):
    alerts[f"false alerts/day @ {n:,} benign flows"] = (alerts["FPR"] * n).round(0).astype(int)
alerts
""")

# ----------------------------------------------------------------------------- 9
md("## 9. Per-attack detection rates and error analysis (test set)")
code("""
def per_attack_table(scores, thrs, attack, y):
    out = pd.DataFrame({"test rows": pd.Series(attack).value_counts()})
    for name, p in scores.items():
        pred = p >= thrs[name]
        out[name] = pd.Series(pred).groupby(pd.Series(attack)).mean()
    out = out.rename(index={"BENIGN": "BENIGN (= FPR)"})
    out["reliable (n >= 30)"] = out["test rows"] >= 30
    return out.sort_values("test rows", ascending=False)

det = per_attack_table(test_scores, thresholds, att_te, y_te)
det.style.format({c: "{:.3f}" for c in test_scores}).background_gradient(
    subset=list(test_scores), cmap="RdYlGn", vmin=0, vmax=1)
""")
code("""
# Missed attacks (false negatives) per model and per type
fn_tab = {}
for name, p in test_scores.items():
    miss = (y_te == 1) & (p < thresholds[name])
    fn_tab[name] = pd.Series(att_te[miss]).value_counts()
fn_tab = pd.DataFrame(fn_tab).fillna(0).astype(int)
print("False negatives per attack type:")
display(fn_tab)

# Which missed flows look like? compare a few key features of missed vs detected attacks (MLP)
p = test_scores["MLP (seed 0)"]; thr = thresholds["MLP (seed 0)"]
raw_te = clean_df.iloc[te_idx].reset_index(drop=True)
key = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
       "Flow Bytes/s", "Init_Win_bytes_forward"]
key = [k for k in key if k in raw_te.columns]
grp = np.where(y_te == 0, "benign", np.where(p >= thr, "attack detected", "attack missed"))
print("Median feature values (MLP seed 0):")
raw_te.assign(group=grp).groupby("group")[key].median().round(1)
""")
code("""
# False positives: benign flows flagged as attacks
fp_mask = {name: (y_te == 0) & (p >= thresholds[name]) for name, p in test_scores.items()}
print({k: int(v.sum()) for k, v in fp_mask.items()}, "false positives out of", int((y_te == 0).sum()), "benign test flows")
all3 = fp_mask["LogisticRegression"] & fp_mask["RandomForest"] & fp_mask["MLP (seed 0)"]
print("benign flows flagged by ALL three models:", int(all3.sum()))
m = fp_mask["MLP (seed 0)"]
print("\\nMLP false positives vs. all benign test flows (medians):")
pd.DataFrame({"benign (all)": raw_te.loc[y_te == 0, key].median(),
              "benign flagged (FP)": raw_te.loc[m, key].median()}).round(1).T
""")
code("""
# The most confident MLP false positives and false negatives
show = key + ["Label"]
ranked = raw_te.assign(score=p)
print("Top-5 MLP false positives (highest attack score among benign):")
display(ranked[(y_te == 0)].nlargest(5, "score")[show + ["score"]])
print("Top-5 MLP false negatives (lowest attack score among attacks):")
display(ranked[(y_te == 1)].nsmallest(5, "score")[show + ["score"]])
""")

# ----------------------------------------------------------------------------- 10
md("## 10. Answers\n\n_(numbers are taken from the outputs above)_")
md("__ANSWERS__")

# ----------------------------------------------------------------------------- 11
md("""
## 11. Extensions (teams of 2 / 3 only)
### Extension 1: opposite `Destination Port` decision (port kept as a feature)
Same SEED, cleaning repeated (keeping the port changes duplicates/conflicts), scaler fitted on the new
train set. Results are stored in new variables (`ext1_*`); the main results above are unchanged.
""")
code("""
ext1_data = select_columns(raw, use_port=True)
ext1_df, ext1_feats, _ = clean(ext1_data)
ext1_y, ext1_att = make_target(ext1_df)
ext1_tr, ext1_va, ext1_te = split_70_15_15(ext1_df)
leakage_check(ext1_df, ext1_feats, ext1_tr, ext1_va, ext1_te)
ext1_X = ext1_df[ext1_feats].to_numpy(dtype=np.float64)
ext1_scaler = fit_scaler(ext1_X[ext1_tr])
ext1_Xtr, ext1_Xva, ext1_Xte = (transform(ext1_scaler, ext1_X[i]) for i in (ext1_tr, ext1_va, ext1_te))

def run_rf_mlp(Xtr, ytr, Xva, yva, Xte, yte, tag):
    out, scores, thrs = [], {}, {}
    t = time.perf_counter()
    rf_ = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    tt = time.perf_counter() - t
    thr = choose_threshold(yva, rf_.predict_proba(Xva)[:, 1])
    p, it = timed_predict(lambda X: rf_.predict_proba(X)[:, 1], Xte)
    out.append(make_record(f"RandomForest {tag}", yte, p, thr, tt, it, len(Xte))); scores["RF"], thrs["RF"] = p, thr
    m, _, info = train_mlp(Xtr, ytr, Xva, yva, seed=0, verbose=False, **BEST_CFG)
    thr = choose_threshold(yva, predict_proba(m, Xva))
    p, it = timed_predict(lambda X: predict_proba(m, X), Xte)
    out.append(make_record(f"MLP seed 0 {tag}", yte, p, thr, info["train_time_s"], it, len(Xte)))
    scores["MLP"], thrs["MLP"] = p, thr
    return out, scores, thrs

ext1_records, ext1_scores, ext1_thr = run_rf_mlp(ext1_Xtr, ext1_y[ext1_tr], ext1_Xva, ext1_y[ext1_va],
                                                 ext1_Xte, ext1_y[ext1_te], "(with port)")
main_rows = [base_df.loc[1].to_dict() | {"model": "RandomForest (no port, main)"},
             mlp_df.loc[0].to_dict() | {"model": "MLP seed 0 (no port, main)"}]
ext1_table = pd.DataFrame(main_rows + ext1_records).set_index("model")[["PR-AUC", "recall", "FPR", "FP", "FN"]]
ext1_det = pd.DataFrame({"test rows": pd.Series(ext1_att[ext1_te]).value_counts(),
                         "RF (with port)": pd.Series(ext1_scores["RF"] >= ext1_thr["RF"]).groupby(pd.Series(ext1_att[ext1_te])).mean(),
                         "MLP (with port)": pd.Series(ext1_scores["MLP"] >= ext1_thr["MLP"]).groupby(pd.Series(ext1_att[ext1_te])).mean()})
display(ext1_table.round(5))
ext1_det.join(det[["RandomForest", "MLP (seed 0)"]].rename(index={"BENIGN (= FPR)": "BENIGN"})
              .add_suffix(" (no port)")).sort_values("test rows", ascending=False).round(3)
""")
md("""
### Extension 2: an attack never seen in training — `PortScan`
All PortScan flows are removed from train and validation; the test set is the normal 15 % test
split plus all PortScan flows. The scaler is fitted on the new train set (no PortScan in it).
""")
code("""
UNSEEN = "PortScan"
ext2_tr = tr_idx[att_tr != UNSEEN]
ext2_va = va_idx[att_va != UNSEEN]
ext2_te = np.union1d(te_idx, np.where(attack_all == UNSEEN)[0])
leakage_check(clean_df, FEATURES, ext2_tr, ext2_va, ext2_te)
ext2_scaler = fit_scaler(X_all[ext2_tr])
ext2_Xtr, ext2_Xva, ext2_Xte = (transform(ext2_scaler, X_all[i]) for i in (ext2_tr, ext2_va, ext2_te))
ext2_records, ext2_scores, ext2_thr = run_rf_mlp(ext2_Xtr, y_all[ext2_tr], ext2_Xva, y_all[ext2_va],
                                                 ext2_Xte, y_all[ext2_te], f"(no {UNSEEN} in training)")
att_ext2 = attack_all[ext2_te]
is_unseen = att_ext2 == UNSEEN
ext2_summary = pd.DataFrame([{
    "model": r["model"], "test PR-AUC": r["PR-AUC"], "test FPR": r["FPR"],
    f"{UNSEEN} test rows": int(is_unseen.sum()),
    f"{UNSEEN} detection (unseen)": float((ext2_scores[k][is_unseen] >= ext2_thr[k]).mean()),
    f"{UNSEEN} detection in section 9 (seen)": float(det.loc[UNSEEN, "RandomForest" if k == "RF" else "MLP (seed 0)"]),
} for r, k in zip(ext2_records, ("RF", "MLP"))]).set_index("model")
ext2_summary.round(4)
""")
md("__EXT_ANSWERS__")

# ----------------------------------------------------------------------------- 12
md("""
## 12. Statements and sources

**Contribution statement.** _<name>: all parts (solo submission).>_

**AI-use statement.** Tool: Claude (Anthropic), used through Claude Code. Purpose: the notebook code
(cleaning, split, scaling, baselines, MLP training loop, evaluation, analysis) and the draft of the
written answers were generated by the AI from the assignment PDF and the data file, at the student's
request; the student states that the instructor allowed AI use for this assignment. How it was
checked: the notebook was run top to bottom (Restart & Run All); the leakage check passes; the
numbers in the answers were compared with the printed outputs; _<add how you reviewed / what you changed>_.

**Sources.**
- I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018. DOI: 10.5220/0006639801080116. Dataset: https://www.unb.ca/cic/datasets/ids-2017.html
- G. Engelen, V. Rimmer, W. Joosen. *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study.* IEEE SPW 2021, pp. 7–12.
- scikit-learn documentation (train_test_split, StandardScaler, LogisticRegression, RandomForestClassifier, metrics); PyTorch documentation (nn.Module, BCEWithLogitsLoss, Adam, DataLoader).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
import sys
answers = open("answers.md").read() if len(sys.argv) > 1 else "_(answers are filled in after the first run)_"
ext_answers = open("ext_answers.md").read() if len(sys.argv) > 1 else "_(X1/X2 filled in after the first run)_"
for c in nb["cells"]:
    if c["source"] == "__ANSWERS__":
        c["source"] = answers
    if c["source"] == "__EXT_ANSWERS__":
        c["source"] = ext_answers
nbf.write(nb, "A1_solution.ipynb")
print("written A1_solution.ipynb with", len(cells), "cells")
