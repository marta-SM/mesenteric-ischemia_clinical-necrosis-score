import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut

from common import TARGET_COL, load_dataset, make_lasso, prepare_fold, run_suffix, to_class_weight

parser = argparse.ArgumentParser(description="Lasso (L1) logistic regression: LOOCV performance and selected variables.")
parser.add_argument("-class_weight", choices=["balanced", "none"], default="none")
parser.add_argument("-no_ct2", action="store_true", help="Exclude every CT2-derived variable (sensitivity analysis)")
args = parser.parse_args()
CLASS_WEIGHT = to_class_weight(args.class_weight)

df, features = load_dataset(no_ct2=args.no_ct2)
X = df[features].values
y = df[TARGET_COL].values

# --- Leave-one-out CV: the Lasso (and its variable selection) is refitted inside every fold ---
y_prob = []
for train_idx, test_idx in LeaveOneOut().split(X):
    _, _, X_train, X_test, _ = prepare_fold(X[train_idx], X[test_idx])
    model = make_lasso(CLASS_WEIGHT).fit(X_train, y[train_idx])
    y_prob.append(model.predict_proba(X_test)[0, 1])
y_prob = np.array(y_prob)

pred = y_prob >= 0.5
tp, fn = np.sum(pred & (y == 1)), np.sum(~pred & (y == 1))
tn, fp = np.sum(~pred & (y == 0)), np.sum(pred & (y == 0))

print("\n==================================================")
print(f" LOOCV (full Lasso model, class_weight={args.class_weight}, threshold 0.5)")
print("==================================================")
print(f" ROC-AUC     : {roc_auc_score(y, y_prob):.3f}")
print(f" Sensitivity : {tp / (tp + fn):.3f}")
print(f" Specificity : {tn / (tn + fp):.3f}")
print(f" NPV         : {tn / (tn + fn) if (tn + fn) else float('nan'):.3f}")
print(f" PPV         : {tp / (tp + fp) if (tp + fp) else float('nan'):.3f}")
print("==================================================\n")

# --- Final fit on all patients: which variables survive, and with what coefficient ---
_, _, X_sc, _, kept = prepare_fold(X, X)
model_full = make_lasso(CLASS_WEIGHT).fit(X_sc, y)
coefs = model_full.coef_[0]
selected = np.where(coefs != 0)[0]

selected_df = pd.DataFrame({
    "Feature": [features[kept[i]] for i in selected],
    "Coefficient": coefs[selected],
}).sort_values("Coefficient", key=np.abs, ascending=False)

print(f"--- VARIABLES SELECTED BY LASSO L1 ({len(selected_df)} non-zero) ---")
print(selected_df.to_string(index=False))

os.makedirs("reports", exist_ok=True)
selected_df.to_csv(f"reports/Lasso_Selected_Variables_{run_suffix(args.class_weight, args.no_ct2)}.csv", index=False)
