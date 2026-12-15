"""Univariate comparison of every candidate variable between patients with and without necrosis.

Binary variables: Fisher's exact test. Other variables: Mann-Whitney U. Because hundreds of variables are tested,
the Benjamini-Hochberg false discovery rate (q_value_BH) is reported next to the raw p-value: use q, not p, to
decide what is worth a look. Variables that are a consequence of the outcome, or that the models exclude for
other reasons, stay in the table (to compare with Paul's report) but carry a Flag.

Run from the repository root:  python src/eda/univariate_analysis.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

# Reuse the exclusion rules of the models (single source of truth)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
from common import (INPUT_CSV, OTHER_TARGETS, POST_OUTCOME_COLS, TARGET_COL, ct2_derived_cols,  # noqa: E402
                    ct_sign_cols, perforation_cols)

OUTPUT_CSV = "reports/Univariate_Analysis_Summary.csv"

# Columns that define or duplicate the outcome (resection, dates, discharge): not shown at all
HIDDEN_OUTCOME_COLS = [
    "Resection", "N_resection", "J_resection", "Date_resection", "dates_resection",
    "Realim_J5", "DouleurJ5_persist_ou_aggrav", "DouleurJ5_aggrav", "sorti_d'hospit", "DCD",
]


def benjamini_hochberg(p_values):
    """BH-adjusted p-values (q-values), returned in the original order."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def flags_for(columns):
    """Reasons why a variable is excluded from (or questionable in) the models."""
    flags = {c: [] for c in columns}
    for c in columns:
        if c in POST_OUTCOME_COLS:
            flags[c].append("post-outcome: excluded from models")
    for c in ct_sign_cols(columns):
        flags[c].append("direct CT sign of necrosis")
    for c in perforation_cols(columns):
        flags[c].append("perforation / extraluminal gas: excluded from models")
    for c in ct2_derived_cols(columns):
        flags[c].append("CT2-derived: probably the scan that triggers surgery")
    return {c: "; ".join(f) for c, f in flags.items()}


def analyze(df, target_col, candidate_cols):
    """One row per testable variable, with raw p-value and BH q-value."""
    y_all = df[target_col]
    flags = flags_for(candidate_cols)
    rows = []
    for col in candidate_cols:
        sub = pd.DataFrame({"y": y_all, "x": pd.to_numeric(df[col], errors="coerce")}).dropna()
        if len(sub) < 5:
            continue
        group_0, group_1 = sub.loc[sub["y"] == 0, "x"], sub.loc[sub["y"] == 1, "x"]
        if len(group_0) == 0 or len(group_1) == 0:
            continue
        values = np.sort(sub["x"].unique())
        if len(values) < 2:  # constant variable
            continue
        if len(values) == 2:
            # Binary: the larger of the two values is the "positive" category (0/1 or 1/2 coding)
            hi = values[1]
            a, b = (group_1 == hi).sum(), (group_1 != hi).sum()
            c, d = (group_0 == hi).sum(), (group_0 != hi).sum()
            _, p_value = stats.fisher_exact([[a, b], [c, d]])
            test_used = "Fisher"
            summary_0 = f"{int(c)}/{len(group_0)} ({c / len(group_0) * 100:.0f}%)"
            summary_1 = f"{int(a)}/{len(group_1)} ({a / len(group_1) * 100:.0f}%)"
            n_minority = int(min((sub["x"] == hi).sum(), (sub["x"] != hi).sum()))
        else:
            _, p_value = stats.mannwhitneyu(group_0, group_1, alternative="two-sided")
            test_used = "Mann-Whitney"
            summary_0 = f"{group_0.median():.1f} [{group_0.quantile(.25):.1f}-{group_0.quantile(.75):.1f}]"
            summary_1 = f"{group_1.median():.1f} [{group_1.quantile(.25):.1f}-{group_1.quantile(.75):.1f}]"
            n_minority = np.nan
        rows.append({
            "Variable": col, "Test": test_used, "N_valid": len(sub),
            "Pct_missing": round((1 - len(sub) / len(df)) * 100, 1),
            "Group_Necrose_0": summary_0, "Group_Necrose_1": summary_1,
            "N_minority_category": n_minority,  # binary only: tiny categories make a p-value fragile
            "p_raw": p_value, "Flag": flags[col],
        })
    results = pd.DataFrame(rows)
    results["q_value_BH"] = benjamini_hochberg(results["p_raw"].values)
    results = results.sort_values("p_raw").reset_index(drop=True)
    results["p_value"] = results["p_raw"].map(lambda v: float(f"{v:.3g}"))
    results["q_value_BH"] = results["q_value_BH"].map(lambda v: float(f"{v:.3g}"))
    columns = ["Variable", "Test", "N_valid", "Pct_missing", "Group_Necrose_0", "Group_Necrose_1",
               "N_minority_category", "p_value", "q_value_BH", "Flag"]
    return results[columns]


def main():
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"File '{INPUT_CSV}' not found. Please run process_dates.py first.")
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df_valid = df[df[TARGET_COL].notna()].copy()  # patients with a known outcome
    df_valid[TARGET_COL] = df_valid[TARGET_COL].astype(int)

    raw_date_cols = [c for c in df.columns if "date" in c.lower() and not c.startswith("Delta_")]
    comment_cols = [c for c in df.columns if "comment" in c.lower() or "info" in c.lower()
                    or c in ["HOS_SERVICE_L1", "SGC_def"]]
    unnamed = [c for c in df.columns if c.startswith("Unnamed")]
    ignore = set(["Patient_ID", TARGET_COL] + OTHER_TARGETS + HIDDEN_OUTCOME_COLS
                 + raw_date_cols + comment_cols + unnamed)
    candidates = [c for c in df.columns if c not in ignore]

    results = analyze(df_valid, TARGET_COL, candidates)
    results.to_csv(OUTPUT_CSV, index=False)

    n_tests = len(results)
    n_events = int(df_valid[TARGET_COL].sum())
    print("==================================================")
    print(f" UNIVARIATE ANALYSIS: {n_tests} variables tested ({len(df_valid)} patients, {n_events} with necrosis)")
    print("==================================================\n")
    print(results.head(20).to_string(index=False))
    print(f"\n[SUCCESS] Full results saved to '{OUTPUT_CSV}'")
    print(f"\n[NOTE] With {n_tests} variables tested, about {n_tests * 0.05:.0f} would reach p < 0.05 by chance alone. "
          f"Observed: {int((results['p_value'] < 0.05).sum())} with p < 0.05 and "
          f"{int((results['q_value_BH'] < 0.05).sum())} with q (Benjamini-Hochberg) < 0.05.")
    print("[NOTE] Read the Flag column: post-outcome variables (e.g. hospital stay) and direct CT signs of necrosis "
          "are shown for comparison but are not predictors. Binary variables with a tiny minority category "
          "(N_minority_category) give fragile p-values.")


if __name__ == "__main__":
    main()
