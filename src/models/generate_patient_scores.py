import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import RANDOM_STATE, TARGET_COL, load_dataset, make_lasso, prepare_fold, run_suffix, to_class_weight, top_n_nonzero

parser = argparse.ArgumentParser(description="Patient-level score from the top-N Lasso variables (in-sample, for inspection).")
parser.add_argument("-n_var", type=int, default=4)
parser.add_argument("-class_weight", choices=["balanced", "none"], default="none")
parser.add_argument("-cutoff", type=int, default=2, help="Points needed to predict necrosis (default: 2)")
parser.add_argument("-no_ct2", action="store_true", help="Exclude every CT2-derived variable")
args = parser.parse_args()
CLASS_WEIGHT = to_class_weight(args.class_weight)
SUFFIX = run_suffix(args.class_weight, args.no_ct2, args.n_var)

df, features = load_dataset(no_ct2=args.no_ct2)
X = df[features].values
y = df[TARGET_COL].values

X_imp, _, X_sc, _, kept = prepare_fold(X, X)
lasso = make_lasso(CLASS_WEIGHT).fit(X_sc, y)
coefs = lasso.coef_[0]
top_idx = top_n_nonzero(coefs, args.n_var)
if len(top_idx) == 0:
    raise SystemExit("Lasso selected no variable.")
top_features = [features[kept[i]] for i in top_idx]

print("==================================================")
print(f" TOP {len(top_features)} VARIABLES ({int(np.sum(coefs != 0))} non-zero in total)")
print("==================================================")
print(pd.DataFrame({"Feature": top_features, "Coefficient": coefs[top_idx].round(3)}).to_string(index=False))

non_binary = [f for f in top_features if df[f].nunique() > 2]
if non_binary:
    print(f"\n[WARNING] Non-binary variables in the points score: {non_binary}. "
          "The '> 0' rule is not a meaningful threshold for them.")

# Points score (1 point per positive criterion) and in-sample probability from a small model
df["Total_Score"] = (X_imp[:, top_idx] > 0).sum(axis=1)
small = LogisticRegression(C=1.0, class_weight=CLASS_WEIGHT, max_iter=2000, random_state=RANDOM_STATE)
small.fit(X_sc[:, top_idx], y)
df["Predicted_probability"] = small.predict_proba(X_sc[:, top_idx])[:, 1].round(3)
df["Predicted_Necrosis"] = (df["Total_Score"] >= args.cutoff).astype(int)
df["Actual_Necrosis"] = df[TARGET_COL]
df["Outcome_Classification"] = np.select(
    [df["Predicted_Necrosis"] == df["Actual_Necrosis"],
     (df["Predicted_Necrosis"] == 1) & (df["Actual_Necrosis"] == 0)],
    ["CORRECT", "FALSE POSITIVE"], default="FALSE NEGATIVE")

output_cols = ["Excel_row"] + top_features + ["Total_Score", "Predicted_probability",
                                              "Predicted_Necrosis", "Actual_Necrosis", "Outcome_Classification"]
os.makedirs("reports", exist_ok=True)
base = f"reports/Patient_Level_Scores_{SUFFIX}"
df[output_cols].to_csv(base + ".csv", index=False, encoding="utf-8-sig")
df[output_cols].to_excel(base + ".xlsx", index=False)

pred, act = df["Predicted_Necrosis"] == 1, df["Actual_Necrosis"] == 1
tp, fn, fp, tn = (pred & act).sum(), (~pred & act).sum(), (pred & ~act).sum(), (~pred & ~act).sum()
print("\n==================================================")
print(f" IN-SAMPLE SUMMARY (cutoff >= {args.cutoff}) - OPTIMISTIC, NOT A PERFORMANCE ESTIMATE")
print("==================================================")
print(f"Patients: {len(df)} | TP {tp} | FP {fp} | FN {fn} | TN {tn}")
print(f"Sensitivity {tp / (tp + fn):.3f} | Specificity {tn / (tn + fp):.3f} | "
      f"NPV {tn / (tn + fn) if (tn + fn) else float('nan'):.3f} | PPV {tp / (tp + fp) if (tp + fp) else float('nan'):.3f}")
print(f"\n[SUCCESS] Saved {base}.csv/.xlsx (git-ignored: patient-level data)")
