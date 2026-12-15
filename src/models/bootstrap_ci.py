"""Bootstrap of the WHOLE selection procedure (Lasso ranking -> top-N variables -> small logistic model).

Two complementary answers to "how good is the score on a new cohort?", both with the variable selection
redone from scratch every time (nothing is decided on the patients used to evaluate it):

1. Bootstrap correction of the whole procedure. For each bootstrap resample the procedure is refitted and
   evaluated (a) on the resample, (b) on all original patients, (c) on the out-of-bag patients only.
   - Harrell: corrected AUC = apparent AUC - mean(AUC on resample - AUC on original patients). It tends to be
     too optimistic when many candidate variables compete for few events.
   - .632+ (Efron & Tibshirani), built from the apparent and out-of-bag AUC: designed for strong overfitting,
     the better of the two here. Treat it as the main bootstrap estimate.
2. Confidence interval of the honest cross-validated AUC. The out-of-fold predictions of the repeated CV
   (same folds and seed as evaluate_pipeline.py) are kept and the patients are resampled, so the interval
   reflects the finite number of patients and events, not only the choice of partitions.

It also reports how often each variable is selected across the bootstrap resamples.
Only aggregated results are printed or saved: nothing per patient.

Check built in: the cross-validated AUC printed here must equal the one from evaluate_pipeline.py run with the
same options. If it does not, the two scripts have diverged.
"""
import argparse
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from common import (RANDOM_STATE, TARGET_COL, load_dataset, make_lasso, prepare_fold, run_suffix,
                    to_class_weight, top_n_nonzero)

SCHEMES = ["binary_points", "logistic_probability"]
N_SPLITS, N_REPEATS = 5, 20


def make_fold_scores(n_var, class_weight):
    """Same procedure as evaluate_pipeline.fold_scores (keep both in step)."""

    def fold_scores(X_train, y_train, X_test):
        X_train_imp, X_test_imp, X_train_sc, X_test_sc, kept = prepare_fold(X_train, X_test)
        lasso = make_lasso(class_weight).fit(X_train_sc, y_train)
        selected = top_n_nonzero(lasso.coef_[0], n_var)
        if len(selected) == 0:
            return {s: np.zeros(len(X_test)) for s in SCHEMES}, []
        small = LogisticRegression(C=1.0, class_weight=class_weight, max_iter=2000, random_state=RANDOM_STATE)
        small.fit(X_train_sc[:, selected], y_train)
        scores = {
            "binary_points": (X_test_imp[:, selected] > 0).sum(axis=1),
            "logistic_probability": small.predict_proba(X_test_sc[:, selected])[:, 1],
        }
        return scores, kept[selected].tolist()

    return fold_scores


def cross_validated_oof(X, y, fold_scores):
    """Out-of-fold scores of the repeated CV, with the same splits as evaluate_pipeline.py."""
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    oof = {s: np.full((N_REPEATS, len(y)), np.nan) for s in SCHEMES}
    for i, (train_idx, test_idx) in enumerate(rskf.split(X, y)):
        scores, _ = fold_scores(X[train_idx], y[train_idx], X[test_idx])
        for s in SCHEMES:
            oof[s][i // N_SPLITS, test_idx] = scores[s]
    return oof


def patient_bootstrap_ci(y, oof, n_boot, rng):
    """CI of the mean (over CV repeats) AUC, resampling patients."""
    n = len(y)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        boot.append(np.mean([roc_auc_score(yb, oof[r][idx]) for r in range(oof.shape[0])]))
    return np.percentile(boot, [2.5, 97.5])


def optimism_bootstrap(X, y, fold_scores, n_boot, rng, progress=True):
    """Harrell optimism and out-of-bag AUC of the whole procedure; also counts the variables selected."""
    n = len(y)
    scores, _ = fold_scores(X, y, X)
    apparent = {s: roc_auc_score(y, scores[s]) for s in SCHEMES}
    optimism = {s: [] for s in SCHEMES}
    oob_auc = {s: [] for s in SCHEMES}
    counts, n_empty, done = Counter(), 0, 0
    t0 = time.time()
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        sc, selected = fold_scores(X[idx], yb, np.vstack([X[idx], X]))
        oob = np.setdiff1d(np.arange(n), idx)
        oob_ok = len(oob) > 0 and len(np.unique(y[oob])) == 2
        for s in SCHEMES:
            optimism[s].append(roc_auc_score(yb, sc[s][:n]) - roc_auc_score(y, sc[s][n:]))
            if oob_ok:
                oob_auc[s].append(roc_auc_score(y[oob], sc[s][n:][oob]))
        counts.update(selected)
        n_empty += len(selected) == 0
        done += 1
        if progress and (b + 1) % 100 == 0:
            print(f"  bootstrap {b + 1}/{n_boot} ({time.time() - t0:.0f} s)", flush=True)
    return apparent, optimism, oob_auc, counts, n_empty, done


def auc_632_plus(apparent, oob_mean, no_information=0.5):
    """.632+ estimate of the AUC (Efron & Tibshirani 1997) with error = 1 - AUC and no-information AUC = 0.5."""
    err_app, err_oob = 1.0 - apparent, min(1.0 - oob_mean, 1.0 - no_information)
    gamma = 1.0 - no_information
    rel_overfit = (err_oob - err_app) / (gamma - err_app) if (err_oob > err_app and err_app < gamma) else 0.0
    weight = 0.632 / (1.0 - 0.368 * rel_overfit)
    return 1.0 - ((1.0 - weight) * err_app + weight * err_oob)


def main():
    parser = argparse.ArgumentParser(description="Bootstrap of the whole selection procedure.")
    parser.add_argument("-n_var", type=int, default=4)
    parser.add_argument("-n_boot", type=int, default=1000, help="Bootstrap resamples (default 1000)")
    parser.add_argument("-class_weight", choices=["balanced", "none"], default="none")
    parser.add_argument("-no_ct2", action="store_true")
    parser.add_argument("-var_type", choices=["all", "binary", "continuous"], default="all")
    parser.add_argument("-exclude_days", type=int, default=None)
    parser.add_argument("-min_count", type=int, default=None)
    parser.add_argument("-max_missing", type=float, default=None)
    parser.add_argument("-no_ct_signs", action="store_true")
    args = parser.parse_args()

    suffix = run_suffix(args.class_weight, args.no_ct2, args.n_var, args.var_type, args.exclude_days,
                        args.min_count, args.max_missing, args.no_ct_signs)
    df, features = load_dataset(no_ct2=args.no_ct2, var_type=args.var_type, exclude_days=args.exclude_days,
                                min_count=args.min_count, max_missing=args.max_missing,
                                no_ct_signs=args.no_ct_signs)
    X, y = df[features].values, df[TARGET_COL].values
    fold_scores = make_fold_scores(args.n_var, to_class_weight(args.class_weight))
    rng = np.random.default_rng(RANDOM_STATE)
    t_start = time.time()

    print("\n[1/2] Repeated cross-validation (same folds as evaluate_pipeline.py)...", flush=True)
    oof = cross_validated_oof(X, y, fold_scores)
    cv = {}
    for s in SCHEMES:
        auc = float(np.mean([roc_auc_score(y, oof[s][r]) for r in range(N_REPEATS)]))
        low, high = patient_bootstrap_ci(y, oof[s], min(args.n_boot, 1000), rng)
        cv[s] = (auc, low, high)

    print(f"[2/2] Optimism bootstrap of the whole procedure ({args.n_boot} resamples)...", flush=True)
    apparent, optimism, oob_auc, counts, n_empty, done = optimism_bootstrap(X, y, fold_scores, args.n_boot, rng)

    rows = []
    for s in SCHEMES:
        opt = np.array(optimism[s])
        rows.append({
            "scoring_scheme": s, "top_n_var": args.n_var, "n_patients": len(y), "n_events": int(y.sum()),
            "cv_auc": round(cv[s][0], 3), "cv_auc_ci95_low": round(cv[s][1], 3), "cv_auc_ci95_high": round(cv[s][2], 3),
            "apparent_auc": round(apparent[s], 3), "harrell_corrected_auc": round(apparent[s] - opt.mean(), 3),
            "oob_auc": round(float(np.mean(oob_auc[s])), 3),
            "auc_632plus": round(auc_632_plus(apparent[s], float(np.mean(oob_auc[s]))), 3),
            "n_boot_used": done, "boot_with_no_variable": n_empty,
        })
    results = pd.DataFrame(rows)
    freq = pd.DataFrame({"Feature": [features[i] for i in counts], "Selected_in_resamples": list(counts.values())})
    freq["Pct_of_resamples"] = (freq["Selected_in_resamples"] / max(done, 1) * 100).round(1)
    freq = freq.sort_values("Pct_of_resamples", ascending=False)

    os.makedirs("reports", exist_ok=True)
    results.to_csv(f"reports/Bootstrap_Evaluation_{suffix}.csv", index=False)
    freq.to_csv(f"reports/Bootstrap_Selection_Frequency_{suffix}.csv", index=False)

    print("\n==================================================")
    print(f" BOOTSTRAP OF THE WHOLE PROCEDURE | {suffix}")
    print("==================================================\n")
    print(results.to_string(index=False))
    print("\n--- Variables selected across bootstrap resamples ---")
    print(freq.head(15).to_string(index=False))
    print(f"\nTotal time: {time.time() - t_start:.0f} s")
    print("[CHECK] 'cv_auc' must equal auc_mean from evaluate_pipeline.py run with the same options.")
    print("[NOTE] cv_auc CI: patients resampled, predictions fixed. auc_632plus: main bootstrap estimate of the whole "
          "procedure (selection included), a point estimate. harrell_corrected_auc is usually more optimistic when "
          "many candidate variables compete for few events.")
    print("[NOTE] Both stay conditional on this single-centre cohort: neither replaces an external validation.")


if __name__ == "__main__":
    main()
