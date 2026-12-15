"""Single-variable baselines: how much does a multi-variable score add over one good variable?

Three outputs (aggregated only, no patient-level data):
 1. Single_Variable_AUC_<suffix>.csv : AUC of every candidate variable on its own (descriptive; the best of
    ~300 is optimistic by construction).
 2. Pre-specified clinical variables with a bootstrap CI over patients.
 3. Honest baseline: the best single variable is chosen INSIDE each CV fold (5x20), then evaluated on the
    held-out patients. This is the number to compare with the honest AUC of the multi-variable score.
"""
import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from common import RANDOM_STATE, TARGET_COL, load_dataset, prepare_fold

parser = argparse.ArgumentParser(description="Single-variable baselines for the necrosis score.")
parser.add_argument("-no_ct2", action="store_true", help="Exclude every CT2-derived variable")
parser.add_argument("-exclude_days", type=int, default=None,
                    help="Exclude patients operated within this many days of symptom onset")
parser.add_argument("-min_count", type=int, default=None,
                    help="Binary variables need at least this many patients in each category")
parser.add_argument("-max_missing", type=float, default=None,
                    help="Maximum fraction of missing values allowed (default 0.90)")
parser.add_argument("-no_ct_signs", action="store_true",
                    help="Exclude direct CT signs of necrosis (pneumatosis, portomesenteric gas, wall enhancement) in every CT block")
args = parser.parse_args()

SUFFIX = ("noCT2" if args.no_ct2 else "all") + (f"_T{args.exclude_days}d" if args.exclude_days is not None else "") \
    + (f"_min{args.min_count}" if args.min_count else "") \
    + (f"_miss{int(round(args.max_missing * 100))}" if args.max_missing is not None else "") \
    + ("_noCTsigns" if args.no_ct_signs else "")
N_SPLITS, N_REPEATS, N_BOOTSTRAP = 5, 20, 1000
# Variables that came up repeatedly in earlier runs and with Paul (the choice is data-informed: see notes)
PRESPECIFIED = ["Morphine_survibase", "morphine", "Lactate_H48_15", "1_SOFA12_sup2", "1_SOFA_sup2", "Delta_SF_to_Bio_days"]

df, features = load_dataset(no_ct2=args.no_ct2, exclude_days=args.exclude_days,
                            min_count=args.min_count, max_missing=args.max_missing,
                            no_ct_signs=args.no_ct_signs)
X_full = df[features].values
y_full = df[TARGET_COL].values
rng = np.random.default_rng(RANDOM_STATE)


def auc_columns(X, y):
    """AUC of each column (no missing values), via ranks. >0.5 means higher value -> more necrosis."""
    ranks = rankdata(X, axis=0)
    n1, n0 = int(y.sum()), int((y == 0).sum())
    return (ranks[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---- 1. Every variable on its own (complete cases for that variable) ----
rows = []
for c in features:
    m = df[c].notna().values
    y, x = y_full[m], df[c].values[m]
    if len(np.unique(y)) < 2 or np.unique(x).size < 2:
        continue
    a = roc_auc_score(y, x)
    rows.append({"Feature": c, "AUC": round(a, 3), "AUC_distance_from_0.5": round(abs(a - 0.5), 3),
                 "Direction": "higher = more necrosis" if a >= 0.5 else "higher = less necrosis",
                 "N_valid": int(m.sum()), "Is_binary": bool(set(np.unique(x)) <= {0, 1})})
single = pd.DataFrame(rows).sort_values("AUC_distance_from_0.5", ascending=False)
os.makedirs("reports", exist_ok=True)
single.to_csv(f"reports/Single_Variable_AUC_{SUFFIX}.csv", index=False)
print("\n=== 1. Best single variables (descriptive; best of many = optimistic) ===")
print(single.head(15).to_string(index=False))

# ---- 2. Pre-specified variables with a bootstrap CI over patients ----
print("\n=== 2. Pre-specified clinical variables (bootstrap CI over patients) ===")
pre_rows = []
for c in PRESPECIFIED:
    if c not in df.columns:
        print(f"[WARNING] {c} not in the data")
        continue
    m = df[c].notna().values
    y, x = y_full[m], pd.to_numeric(df[c], errors="coerce").values[m]
    if len(np.unique(y)) < 2 or np.unique(x).size < 2:
        continue
    a = roc_auc_score(y, x)
    boots = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(roc_auc_score(y[idx], x[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    pre_rows.append({"Feature": c, "AUC": round(a, 3), "CI95_low": round(lo, 3), "CI95_high": round(hi, 3),
                     "N_valid": int(m.sum())})
print(pd.DataFrame(pre_rows).to_string(index=False))

# ---- 3. Honest baseline: best single variable chosen inside each fold ----
rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
oof = np.zeros((N_REPEATS, len(y_full)))
chosen = Counter()
fold_aucs = []
for i, (tr, te) in enumerate(rskf.split(X_full, y_full)):
    rep = i // N_SPLITS
    X_tr_imp, X_te_imp, X_tr_sc, X_te_sc, kept = prepare_fold(X_full[tr], X_full[te])
    a = auc_columns(X_tr_imp, y_full[tr])
    j = int(np.argmax(np.abs(a - 0.5)))
    # One-variable logistic model: the score is a probability, so folds that picked different
    # variables (different units) can be pooled. Pooling raw values would underestimate the AUC.
    small = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)
    small.fit(X_tr_sc[:, [j]], y_full[tr])
    p_te = small.predict_proba(X_te_sc[:, [j]])[:, 1]
    oof[rep, te] = p_te
    fold_aucs.append(roc_auc_score(y_full[te], p_te))
    chosen[features[kept[j]]] += 1

rep_aucs = np.array([roc_auc_score(y_full, oof[r]) for r in range(N_REPEATS)])
boots = [rng.choice(rep_aucs, size=len(rep_aucs), replace=True).mean() for _ in range(N_BOOTSTRAP)]
lo, hi = np.percentile(boots, [2.5, 97.5])
print("\n=== 3. Honest baseline: best single variable chosen inside each CV fold ===")
print(f"AUC (pooled out-of-fold) {rep_aucs.mean():.3f} (95% CI over repeats {lo:.3f}-{hi:.3f})")
print(f"AUC (mean of the {len(fold_aucs)} per-fold AUCs) {np.mean(fold_aucs):.3f}")
freq = pd.DataFrame(chosen.most_common(10), columns=["Feature", "Chosen_in_folds"])
freq["Pct_of_folds"] = (100 * freq["Chosen_in_folds"] / (N_SPLITS * N_REPEATS)).round(1)
print(freq.to_string(index=False))
pd.DataFrame([{"baseline": "best_single_variable_in_fold", "no_ct2": args.no_ct2,
               "auc_mean": round(rep_aucs.mean(), 3), "auc_ci95_low": round(lo, 3),
               "auc_ci95_high": round(hi, 3)}]).to_csv(f"reports/Baseline_Evaluation_{SUFFIX}.csv", index=False)

print("\n[NOTE] Compare section 3 with the honest AUC of the multi-variable score (evaluate_pipeline.py).")
print("[NOTE] The CI reflects variability across repeated partitions of the same patients: treat it as optimistic.")
print("[NOTE] The pre-specified list was informed by earlier runs on these same data, so section 2 is not independent.")
print(f"[SUCCESS] Saved reports/Single_Variable_AUC_{SUFFIX}.csv and reports/Baseline_Evaluation_{SUFFIX}.csv")
