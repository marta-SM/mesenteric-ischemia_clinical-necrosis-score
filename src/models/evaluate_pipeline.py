import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from common import (RANDOM_STATE, TARGET_COL, load_dataset, make_lasso, prepare_fold,
                    run_suffix, to_class_weight, top_n_nonzero)

parser = argparse.ArgumentParser(description="Honest evaluation: variable selection is redone inside every CV fold.")
parser.add_argument("-n_var", type=int, default=4, help="Number of top Lasso-ranked variables in the score")
parser.add_argument("-class_weight", choices=["balanced", "none"], default="none")
parser.add_argument("-no_ct2", action="store_true", help="Exclude every CT2-derived variable (sensitivity analysis)")
parser.add_argument("-var_type", choices=["all", "binary", "continuous"], default="all",
                    help="Restrict the candidate pool to binary or to continuous variables")
parser.add_argument("-exclude_days", type=int, default=None,
                    help="Exclude patients operated within this many days of symptom onset (scenario: score used later)")
parser.add_argument("-min_count", type=int, default=None,
                    help="Binary variables need at least this many patients in each category")
parser.add_argument("-max_missing", type=float, default=None,
                    help="Maximum fraction of missing values allowed (default 0.90)")
parser.add_argument("-no_ct_signs", action="store_true",
                    help="Exclude direct CT signs of necrosis (pneumatosis, portomesenteric gas, wall enhancement) in every CT block")
args = parser.parse_args()

CLASS_WEIGHT = to_class_weight(args.class_weight)
SUFFIX = run_suffix(args.class_weight, args.no_ct2, args.n_var, args.var_type, args.exclude_days,
                    args.min_count, args.max_missing, args.no_ct_signs)
N_SPLITS, N_REPEATS, N_BOOTSTRAP = 5, 20, 1000
SCHEMES = ["binary_points", "logistic_probability"]

df, features = load_dataset(no_ct2=args.no_ct2, var_type=args.var_type, exclude_days=args.exclude_days,
                            min_count=args.min_count, max_missing=args.max_missing,
                            no_ct_signs=args.no_ct_signs)
X_full = df[features].values
y_full = df[TARGET_COL].values


def fold_scores(X_train, y_train, X_test):
    """Select variables on the training fold only, then score the held-out patients."""
    X_train_imp, X_test_imp, X_train_sc, X_test_sc, kept = prepare_fold(X_train, X_test)
    lasso = make_lasso(CLASS_WEIGHT).fit(X_train_sc, y_train)
    selected = top_n_nonzero(lasso.coef_[0], args.n_var)
    if len(selected) == 0:  # no variable survived: counted and reported
        return {s: np.zeros(len(X_test)) for s in SCHEMES}, []
    # Small model on the top-N variables (what an online calculator would use); mild L2 for stability
    small = LogisticRegression(C=1.0, class_weight=CLASS_WEIGHT, max_iter=2000, random_state=RANDOM_STATE)
    small.fit(X_train_sc[:, selected], y_train)
    scores = {
        "binary_points": (X_test_imp[:, selected] > 0).sum(axis=1),  # only meaningful for binary variables
        "logistic_probability": small.predict_proba(X_test_sc[:, selected])[:, 1],
    }
    return scores, kept[selected].tolist()


def threshold_table(y, oof, thresholds):
    """Sensitivity / specificity / NPV / PPV at each threshold, averaged over the CV repeats."""
    rows = []
    for t in thresholds:
        sens, spec, npv, ppv = [], [], [], []
        for r in range(oof.shape[0]):
            pred = oof[r] >= t
            tp, fn = np.sum(pred & (y == 1)), np.sum(~pred & (y == 1))
            tn, fp = np.sum(~pred & (y == 0)), np.sum(pred & (y == 0))
            sens.append(tp / (tp + fn))
            spec.append(tn / (tn + fp))
            npv.append(tn / (tn + fn) if (tn + fn) else np.nan)
            ppv.append(tp / (tp + fp) if (tp + fp) else np.nan)
        rows.append({"threshold": t, "sensitivity": np.mean(sens), "specificity": np.mean(spec),
                     "NPV": np.nanmean(npv), "PPV": np.nanmean(ppv)})
    return pd.DataFrame(rows).round(3)


def main():
    os.makedirs("reports", exist_ok=True)
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    oof = {s: np.full((N_REPEATS, len(y_full)), np.nan) for s in SCHEMES}
    selection_counts = Counter()
    n_selected = []

    for i, (train_idx, test_idx) in enumerate(rskf.split(X_full, y_full)):
        repeat = i // N_SPLITS
        scores, selected = fold_scores(X_full[train_idx], y_full[train_idx], X_full[test_idx])
        for s in SCHEMES:
            oof[s][repeat, test_idx] = scores[s]
        selection_counts.update(selected)
        n_selected.append(len(selected))

    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for s in SCHEMES:
        aucs = [roc_auc_score(y_full, oof[s][r]) for r in range(N_REPEATS)]
        boot = rng.choice(aucs, size=(N_BOOTSTRAP, N_REPEATS), replace=True).mean(axis=1)
        low, high = np.percentile(boot, [2.5, 97.5])
        rows.append({
            "scoring_scheme": s, "top_n_var": args.n_var, "class_weight": args.class_weight,
            "no_ct2": args.no_ct2, "var_type": args.var_type, "exclude_days": args.exclude_days, "min_count": args.min_count, "max_missing": args.max_missing, "no_ct_signs": args.no_ct_signs, "auc_mean": round(np.mean(aucs), 3),
            "auc_ci95_low": round(low, 3), "auc_ci95_high": round(high, 3),
            "folds_with_no_variable": int(sum(n == 0 for n in n_selected)),
        })
        thresholds = list(range(1, args.n_var + 1)) if s == "binary_points" else np.arange(0.05, 0.95, 0.05).round(2)
        threshold_table(y_full, oof[s], thresholds).to_csv(f"reports/Threshold_Table_{SUFFIX}_{s}.csv", index=False)

    results = pd.DataFrame(rows)
    results.to_csv(f"reports/Pipeline_Evaluation_Summary_{SUFFIX}.csv", index=False)

    n_folds = N_SPLITS * N_REPEATS
    freq = pd.DataFrame({
        "Feature": [features[i] for i in selection_counts],
        "Selected_in_folds": list(selection_counts.values()),
    })
    freq["Pct_of_folds"] = (freq["Selected_in_folds"] / n_folds * 100).round(1)
    freq["Is_binary"] = [df[f].nunique() <= 2 for f in freq["Feature"]]
    freq = freq.sort_values("Pct_of_folds", ascending=False)
    freq.to_csv(f"reports/Variable_Selection_Frequency_{SUFFIX}.csv", index=False)

    print("\n==================================================")
    print(f" HONEST EVALUATION ({N_SPLITS}-fold x {N_REPEATS} repeats) | {SUFFIX}")
    print("==================================================\n")
    print(results.to_string(index=False))
    print("\n--- Most frequently selected variables ---")
    print(freq.head(15).to_string(index=False))
    print("\n[NOTE] The CI reflects variability across repeated partitions of the same patients, "
          "not sampling uncertainty of a new cohort: treat it as optimistic.")
    print("[NOTE] 'binary_points' is only meaningful if the selected variables are binary (see Is_binary).")
    if args.var_type == "continuous":
        print("[NOTE] var_type=continuous: ignore 'binary_points' (it counts values > 0 and is meaningless here).")


if __name__ == "__main__":
    main()
