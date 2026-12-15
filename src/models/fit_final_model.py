"""Final model on the most frequently selected variables (from evaluate_pipeline.py).

Fits a logistic regression in ORIGINAL units, so coefficients are log odds ratios and the model can be
turned into an online calculator. Reports (aggregated only, nothing per patient):
 - coefficients and odds ratios with bootstrap 95% CI,
 - optimism-corrected AUC and calibration slope (Harrell bootstrap, variables held fixed),
 - cross-validated calibration table and threshold table (sensitivity, specificity, NPV, PPV),
 - an integer-points version (coefficient / smallest coefficient, rounded).
The variables were chosen on these same patients: the honest performance estimate remains the one from
evaluate_pipeline.py, where the selection is redone inside every fold.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from common import FirthLogit, RANDOM_STATE, TARGET_COL, load_dataset, run_suffix

parser = argparse.ArgumentParser(description="Fit and describe the final logistic model.")
parser.add_argument("-n_var", type=int, default=4)
parser.add_argument("-class_weight", choices=["balanced", "none"], default="none")
parser.add_argument("-no_ct2", action="store_true")
parser.add_argument("-var_type", choices=["all", "binary", "continuous"], default="all")
parser.add_argument("-exclude_days", type=int, default=None,
                    help="Exclude patients operated within this many days of symptom onset")
parser.add_argument("-points_unit", type=float, default=None,
                    help="Coefficient worth 1 point (default: the smallest coefficient, which can be unstable)")
parser.add_argument("-min_count", type=int, default=None,
                    help="Binary variables need at least this many patients in each category")
parser.add_argument("-max_missing", type=float, default=None,
                    help="Maximum fraction of missing values allowed (default 0.90)")
parser.add_argument("-no_ct_signs", action="store_true",
                    help="Exclude direct CT signs of necrosis (pneumatosis, portomesenteric gas, wall enhancement) in every CT block")
parser.add_argument("-penalty", choices=["none", "firth"], default="none",
                    help="firth = penalised (Jeffreys) logistic regression: finite, less inflated odds ratios when "
                         "a combination of variables almost separates necroses from non-necroses")
parser.add_argument("-vars", nargs="+", default=None,
                    help="Explicit list of variables (otherwise the top n_var of the selection-frequency file)")
args = parser.parse_args()

N_BOOT, N_SPLITS, N_REPEATS = 1000, 5, 20
BASE_SUFFIX = run_suffix(args.class_weight, args.no_ct2, args.n_var, args.var_type, args.exclude_days,
                         args.min_count, args.max_missing, args.no_ct_signs)
SUFFIX = BASE_SUFFIX + ("_firth" if args.penalty == "firth" else "")  # output files get their own name
rng = np.random.default_rng(RANDOM_STATE)

df, features = load_dataset(no_ct2=args.no_ct2, var_type=args.var_type, exclude_days=args.exclude_days,
                            min_count=args.min_count, max_missing=args.max_missing,
                            no_ct_signs=args.no_ct_signs)
if args.vars:
    variables = args.vars
else:
    freq_file = f"reports/Variable_Selection_Frequency_{BASE_SUFFIX}.csv"
    if not os.path.exists(freq_file):
        raise SystemExit(f"{freq_file} not found: run evaluate_pipeline.py with the same options first.")
    variables = pd.read_csv(freq_file)["Feature"].head(args.n_var).tolist()
missing = [v for v in variables if v not in df.columns]
if missing:
    raise SystemExit(f"Variables not in the data: {missing}")
print(f"Variables in the model: {variables}")
if args.penalty == "firth":
    print("Penalty: Firth (Jeffreys prior). Coefficients are shrunk relative to plain maximum likelihood.")

X_raw = df[variables].apply(pd.to_numeric, errors="coerce")
n_missing = X_raw.isna().sum()
imputer = SimpleImputer(strategy="median")
X = imputer.fit_transform(X_raw)
y = df[TARGET_COL].values
print("Missing values per variable (imputed with the median):", dict(n_missing))


def fit(Xa, ya):
    if args.penalty == "firth":
        return FirthLogit().fit(Xa, ya)
    return LogisticRegression(penalty=None, max_iter=5000).fit(Xa, ya)


def calib_slope(logit, ya):
    return LogisticRegression(penalty=None, max_iter=5000).fit(logit.reshape(-1, 1), ya).coef_[0][0]


def logit_of(model, Xa):
    return model.decision_function(Xa)


# ---- Full-data fit and bootstrap (coefficients, optimism) ----
model = fit(X, y)
apparent_auc = roc_auc_score(y, model.predict_proba(X)[:, 1])
coefs, optimism_auc, slopes = [], [], []
for _ in range(N_BOOT):
    idx = rng.integers(0, len(y), len(y))
    if len(np.unique(y[idx])) < 2:
        continue
    m = fit(X[idx], y[idx])
    coefs.append(np.append(m.coef_[0], m.intercept_[0]))
    auc_boot = roc_auc_score(y[idx], m.predict_proba(X[idx])[:, 1])
    auc_orig = roc_auc_score(y, m.predict_proba(X)[:, 1])
    optimism_auc.append(auc_boot - auc_orig)
    slopes.append(calib_slope(logit_of(m, X), y))
coefs = np.array(coefs)
lo, hi = np.percentile(coefs, [2.5, 97.5], axis=0)
names = variables + ["Intercept"]
point = np.append(model.coef_[0], model.intercept_[0])
coef_table = pd.DataFrame({
    "Variable": names, "Coefficient": point.round(3), "Coef_CI95_low": lo.round(3), "Coef_CI95_high": hi.round(3),
    "Odds_ratio": np.exp(point).round(2), "OR_CI95_low": np.exp(lo).round(2), "OR_CI95_high": np.exp(hi).round(2),
    "N_missing_imputed": list(n_missing.values) + [0],
})
coef_table.loc[coef_table["Variable"] == "Intercept", ["Odds_ratio", "OR_CI95_low", "OR_CI95_high"]] = np.nan
os.makedirs("reports", exist_ok=True)
coef_table.to_csv(f"reports/Final_Model_Coefficients_{SUFFIX}.csv", index=False)

corrected_auc = apparent_auc - np.mean(optimism_auc)
corrected_slope = float(np.mean(slopes))
print("\n=== Coefficients (original units, bootstrap CI) ===")
print(coef_table.to_string(index=False))
print(f"\nApparent AUC {apparent_auc:.3f} | optimism-corrected AUC {corrected_auc:.3f} "
      f"| optimism-corrected calibration slope {corrected_slope:.2f} (1 = perfect; <1 = overfitting)")

# ---- Cross-validated probabilities with the variables held fixed ----
rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
oof = np.zeros((N_REPEATS, len(y)))
for i, (tr, te) in enumerate(rskf.split(X, y)):
    oof[i // N_SPLITS, te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
cv_aucs = [roc_auc_score(y, oof[r]) for r in range(N_REPEATS)]
p_cv = oof.mean(axis=0)
print(f"Cross-validated AUC with fixed variables: {np.mean(cv_aucs):.3f} "
      f"(optimistic: variables were chosen on the same patients)")

# Calibration table (quintiles of the cross-validated probability)
bins = pd.qcut(p_cv, q=5, duplicates="drop")
calib = (pd.DataFrame({"p": p_cv, "y": y, "bin": bins}).groupby("bin", observed=True)
         .agg(N=("y", "size"), Mean_predicted=("p", "mean"), Observed_rate=("y", "mean")).round(3).reset_index())
calib["bin"] = calib["bin"].astype(str)
calib.to_csv(f"reports/Final_Model_Calibration_{SUFFIX}.csv", index=False)
print("\n=== Calibration (cross-validated probabilities, quintiles) ===")
print(calib.to_string(index=False))

# Threshold table
rows = []
for t in np.arange(0.10, 0.70, 0.05).round(2):
    pred = p_cv >= t
    tp, fn = np.sum(pred & (y == 1)), np.sum(~pred & (y == 1))
    tn, fp = np.sum(~pred & (y == 0)), np.sum(pred & (y == 0))
    n = len(y)
    rows.append({"threshold": t, "flagged": int(pred.sum()), "net_benefit": tp / n - fp / n * t / (1 - t), "net_benefit_treat_all": y.mean() - (1 - y.mean()) * t / (1 - t), "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
                 "NPV": tn / (tn + fn) if (tn + fn) else np.nan, "PPV": tp / (tp + fp) if (tp + fp) else np.nan})
thr = pd.DataFrame(rows).round(3)
thr.to_csv(f"reports/Final_Model_Thresholds_{SUFFIX}.csv", index=False)
print("\n=== Thresholds on the cross-validated probability ===")
print(thr.to_string(index=False))

# ---- Integer points version ----
b = model.coef_[0]
if (b <= 0).any():
    print("\n[WARNING] Some coefficients are <= 0: a simple points version is not appropriate for those variables.")
unit = args.points_unit if args.points_unit else np.abs(b).min()
print(f"\nPoints unit: {unit:.2f} (1 point = a coefficient of {unit:.2f})")
points = np.round(b / unit).astype(int)
total = (X * points).sum(axis=1)
pts = (pd.DataFrame({"points": total, "y": y}).groupby("points")
       .agg(N=("y", "size"), Necrosis=("y", "sum"), Observed_rate=("y", "mean")).round(3).reset_index())
pts.to_csv(f"reports/Final_Model_Points_{SUFFIX}.csv", index=False)
print("\n=== Integer points (coefficient / smallest coefficient, rounded) ===")
print(pd.DataFrame({"Variable": variables, "Points": points}).to_string(index=False))
print(pts.to_string(index=False))
print(f"\n[SUCCESS] Saved reports/Final_Model_*_{SUFFIX}.csv (aggregated only)")
print("[NOTE] Variables were selected on these same patients. The honest AUC is the one from evaluate_pipeline.py.")
print("[NOTE] Missing values are imputed with the median (0 for most binary variables): an online calculator needs all inputs.")
