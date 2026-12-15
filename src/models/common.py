"""Shared data loading, variable filtering and model helpers for the necrosis score scripts."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

INPUT_CSV = "data/processed/Matrice_Complete_IMA_Clean.csv"
TARGET_COL = "Necrose"
RANDOM_STATE = 42
MAX_MISSING_FRACTION = 0.90

OTHER_TARGETS = ["Necrose_peritonitis", "Necrose_purs"]

# Known only after the outcome, or with unclear timing: never used as predictors
POST_OUTCOME_COLS = [
    "Resection", "N_resection", "J_resection", "Date_resection", "dates_resection",
    "Realim_J5", "DouleurJ5_persist_ou_aggrav", "DouleurJ5_aggrav", "sorti_d'hospit", "DCD",
    "durée d'hospit J",  # hospital stay: consequence of the outcome
    "Suivi", "last_news",  # follow-up information
    "Adm_REA",  # ICU admission: may be a consequence of the outcome (per Paul)
]

# Composite CT variables that combine or compare CT1 and CT2 (to confirm with Paul)
CT2_COMPOSITE_COLS = [
    "IncreasedNECT_OR_DecreasedECT", "IncreasedNECT_AND_DecreasedECT",
    "Persistent_bowel_dilatation", "Apparition_increased_NECT",
]


# Direct CT signs of established necrosis / transmural ischemia (group A, to be confirmed with Paul)
CT_SIGN_KEYS = ["pneumatosis", "portomesenteric_gas", "absent_enahncement", "decreased_enahncement",
                "decreased_enhancement", "increased_attenuation_nect"]


# Composite CT variables (no CT prefix) that also encode these signs
CT_COMPOSITE_SIGN_KEYS = ["decreasedect", "increasednect", "apparition_increased_nect"]


def ct_sign_cols(columns):
    cols = [c for c in columns if c.startswith(("CT1_", "CT2_", "CTmax_", "Ct1-2_"))
            and any(k in c.lower() for k in CT_SIGN_KEYS)]
    cols += [c for c in columns if c not in cols and any(k in c.lower() for k in CT_COMPOSITE_SIGN_KEYS)]
    return cols


def perforation_cols(columns):
    """Perforation and extraluminal gas: necrosis already established, surgery mandatory (per Paul)."""
    return [c for c in columns if "perfo" in c.lower() or "extrabowel_gas" in c.lower()]


def ct2_derived_cols(columns):
    cols = [c for c in columns if c.startswith(("CT2_", "CTmax_", "Ct1-2_"))]
    # Duplicated header names in the CT2 block are renamed "<name>.1" by pandas
    cols += [c for c in columns if c.startswith("CT1_") and c.endswith(".1")]
    cols += [c for c in CT2_COMPOSITE_COLS if c in columns]
    return cols


def to_class_weight(name):
    return None if name == "none" else "balanced"


def run_suffix(class_weight, no_ct2, n_var=None, var_type="all", exclude_days=None,
               min_count=None, max_missing=None, no_ct_signs=False):
    parts = []
    if n_var is not None:
        parts.append(f"n{n_var}")
    parts.append(class_weight)
    if no_ct2:
        parts.append("noCT2")
    if var_type != "all":
        parts.append(var_type)
    if exclude_days is not None:
        parts.append(f"T{exclude_days}d")
    if min_count:
        parts.append(f"min{min_count}")
    if max_missing is not None:
        parts.append(f"miss{int(round(max_missing * 100))}")
    if no_ct_signs:
        parts.append("noCTsigns")
    return "_".join(parts)


def load_dataset(no_ct2=False, var_type="all", exclude_days=None, min_count=None, max_missing=None,
                 no_ct_signs=False):
    """Load the cleaned matrix and return (dataframe, list of candidate predictor names)."""
    df = pd.read_csv(INPUT_CSV)
    df["Excel_row"] = df.index + 2  # row number in the source Excel (row 1 = header)

    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df[df[TARGET_COL].notna()].copy()  # drop the patient with missing outcome
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    if exclude_days is not None:
        # Scenario "score used after N days": drop patients already operated within N days of symptom onset
        days_to_resection = (pd.to_datetime(df["Date_resection"], errors="coerce")
                             - pd.to_datetime(df["Date_prem_SF"], errors="coerce")).dt.days
        early = (days_to_resection <= exclude_days).fillna(False)
        print(f"Scenario: patients operated within {exclude_days} days of symptom onset are excluded: "
              f"{int(early.sum())} patients ({int((early & (df[TARGET_COL] == 1)).sum())} with necrosis)")
        df = df[~early].copy()

    cols = list(df.columns)
    missing_names = [c for c in POST_OUTCOME_COLS if c not in cols]
    if missing_names:
        print(f"[WARNING] Listed in POST_OUTCOME_COLS but not found in the data: {missing_names}")

    raw_date_cols = [c for c in cols if "date" in c.lower() and not c.startswith("Delta_")]
    comment_cols = [c for c in cols if "comment" in c.lower() or "info" in c.lower()
                    or c in ["HOS_SERVICE_L1", "SGC_def"]]
    perfo = perforation_cols(cols)
    ct2 = ct2_derived_cols(cols) if no_ct2 else []
    signs = ct_sign_cols(cols) if no_ct_signs else []

    ignored = set(["Patient_ID", "Excel_row", "Unnamed: 165", TARGET_COL] + OTHER_TARGETS
                  + POST_OUTCOME_COLS + raw_date_cols + comment_cols + perfo + ct2 + signs)
    features = [c for c in cols if c not in ignored]

    for c in features:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    missing_frac = df[features].isna().mean()
    limit = MAX_MISSING_FRACTION if max_missing is None else max_missing
    features = [c for c in features if missing_frac[c] <= limit]  # also drops all-NaN columns
    variances = df[features].var(skipna=True)
    features = [c for c in features if variances[c] > 0]  # drops constant columns

    if min_count:  # binary variables need at least min_count patients in each category (among those recorded)
        def enough(c):
            v = df[c].dropna()
            if not set(v.unique()) <= {0, 1}:
                return True
            return min((v == 0).sum(), (v == 1).sum()) >= min_count
        dropped = [c for c in features if not enough(c)]
        features = [c for c in features if c not in dropped]
        print(f"Filter min_count={min_count}: {len(dropped)} binary variables dropped (too few patients in a category)")

    if var_type in ("binary", "continuous"):  # restrict the candidate pool by variable type
        def is_binary(c):
            return set(df[c].dropna().unique()) <= {0, 1}
        features = [c for c in features if is_binary(c) == (var_type == "binary")]

    print(f"Patients: {len(df)} ({int(df[TARGET_COL].sum())} with necrosis) | "
          f"Candidate predictors: {len(features)} (variable type: {var_type})")
    print(f"Excluded perforation / extraluminal gas variables: {perfo}")
    if no_ct2:
        print(f"Sensitivity analysis: {len(ct2)} CT2-derived variables excluded")
    if no_ct_signs:
        print(f"Sensitivity analysis: {len(signs)} direct CT signs of necrosis excluded")
    return df, features


def make_lasso(class_weight=None):
    return LogisticRegressionCV(
        solver="liblinear", cv=5, penalty="l1", scoring="neg_log_loss",
        class_weight=class_weight, random_state=RANDOM_STATE, max_iter=2000,
    )


def prepare_fold(X_train, X_test):
    """Impute (median), drop zero-variance columns and standardize, fitting on the training part only.

    Returns (train imputed, test imputed, train scaled, test scaled, original column index of each kept column).
    """
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    keep = X_train_imp.var(axis=0) > 0
    X_train_imp, X_test_imp = X_train_imp[:, keep], X_test_imp[:, keep]
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_imp)
    X_test_sc = scaler.transform(X_test_imp)
    return X_train_imp, X_test_imp, X_train_sc, X_test_sc, np.where(keep)[0]


def top_n_nonzero(coefs, n):
    """Indices of the n largest |coefficient| among the non-zero coefficients."""
    nonzero = np.where(coefs != 0)[0]
    ranked = nonzero[np.argsort(-np.abs(coefs[nonzero]))]
    return ranked[:n]


class FirthLogit:
    """Firth's penalised logistic regression (Jeffreys prior): finite estimates even with (quasi-)separation.

    Minimal sklearn-like interface (coef_, intercept_, decision_function, predict_proba) so it can replace
    LogisticRegression(penalty=None). Features are used in their ORIGINAL units; the intercept is not penalised
    separately (the Firth penalty acts on the whole model).
    """

    def __init__(self, max_iter=300, tol=1e-8, max_step=1.0):
        self.max_iter, self.tol, self.max_step = max_iter, tol, max_step

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, k = X.shape
        Xd = np.hstack([np.ones((n, 1)), X])
        beta = np.zeros(k + 1)
        for _ in range(self.max_iter):
            p = 1.0 / (1.0 + np.exp(-np.clip(Xd @ beta, -30, 30)))
            w = p * (1.0 - p)
            cov = np.linalg.pinv(Xd.T @ (Xd * w[:, None]))
            h = w * np.einsum("ij,jk,ik->i", Xd, cov, Xd)       # diagonal of the hat matrix
            score = Xd.T @ (y - p + h * (0.5 - p))               # Firth-modified score
            step = cov @ score
            largest = np.abs(step).max()
            if largest > self.max_step:
                step *= self.max_step / largest
            beta = beta + step
            if largest < self.tol:
                break
        self.intercept_ = np.array([beta[0]])
        self.coef_ = beta[1:].reshape(1, -1)
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1.0 - p, p])
