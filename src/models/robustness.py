"""How stable is the choice of variables? Repeats the Lasso + top-N selection on many random subsamples
(80% of the patients, stratified) and counts how often each variable, and each exact set, is chosen.
Aggregated output only."""
import argparse
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from common import (RANDOM_STATE, TARGET_COL, load_dataset, make_lasso, prepare_fold, run_suffix,
                    to_class_weight, top_n_nonzero)

parser = argparse.ArgumentParser(description="Stability of the selected variables across subsamples.")
parser.add_argument("-n_var", type=int, default=4)
parser.add_argument("-class_weight", choices=["balanced", "none"], default="none")
parser.add_argument("-no_ct2", action="store_true")
parser.add_argument("-var_type", choices=["all", "binary", "continuous"], default="all")
parser.add_argument("-exclude_days", type=int, default=None)
parser.add_argument("-min_count", type=int, default=None)
parser.add_argument("-max_missing", type=float, default=None)
parser.add_argument("-no_ct_signs", action="store_true")
parser.add_argument("-n_sub", type=int, default=200, help="Number of subsamples")
parser.add_argument("-frac", type=float, default=0.8, help="Fraction of patients per subsample")
args = parser.parse_args()

SUFFIX = run_suffix(args.class_weight, args.no_ct2, args.n_var, args.var_type, args.exclude_days,
                    args.min_count, args.max_missing, args.no_ct_signs)
df, features = load_dataset(no_ct2=args.no_ct2, var_type=args.var_type, exclude_days=args.exclude_days,
                            min_count=args.min_count, max_missing=args.max_missing, no_ct_signs=args.no_ct_signs)
X, y = df[features].values, df[TARGET_COL].values
cw = to_class_weight(args.class_weight)

top_count, nonzero_count, set_count = Counter(), Counter(), Counter()
sss = StratifiedShuffleSplit(n_splits=args.n_sub, train_size=args.frac, random_state=RANDOM_STATE)
for tr, _ in sss.split(X, y):
    _, _, X_sc, _, kept = prepare_fold(X[tr], X[tr])
    coef = make_lasso(cw).fit(X_sc, y[tr]).coef_[0]
    top = [features[kept[i]] for i in top_n_nonzero(coef, args.n_var)]
    top_count.update(top)
    nonzero_count.update(features[kept[i]] for i in np.where(coef != 0)[0])
    set_count[tuple(sorted(top))] += 1

n = args.n_sub
var_table = pd.DataFrame({"Feature": list(nonzero_count)})
var_table["Pct_nonzero_in_Lasso"] = [round(100 * nonzero_count[f] / n, 1) for f in var_table["Feature"]]
var_table["Pct_in_top_N"] = [round(100 * top_count.get(f, 0) / n, 1) for f in var_table["Feature"]]
var_table = var_table.sort_values(["Pct_in_top_N", "Pct_nonzero_in_Lasso"], ascending=False)
sets = pd.DataFrame([{"Set": " + ".join(s), "Pct_of_subsamples": round(100 * c / n, 1)} for s, c in set_count.most_common(10)])
var_table.to_csv(f"reports/Robustness_Variables_{SUFFIX}.csv", index=False)
sets.to_csv(f"reports/Robustness_Sets_{SUFFIX}.csv", index=False)

print(f"\n=== Stability over {n} subsamples of {int(args.frac * 100)}% of the patients | {SUFFIX} ===")
print("\n--- Variables (top 12) ---")
print(var_table.head(12).to_string(index=False))
print("\n--- Most frequent exact sets of", args.n_var, "variables ---")
print(sets.to_string(index=False))
print("\n[NOTE] Stable variables (conventionally >= 60% of subsamples) are the ones worth defending clinically.")
print("[NOTE] The exact set is rarely identical across subsamples with few events: this is expected, not a bug.")
