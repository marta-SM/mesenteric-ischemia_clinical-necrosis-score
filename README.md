# mesenteric-ischemia_clinical-necrosis-score

Clinical scoring pipeline (Python) to build a necrosis score specific to venous acute mesenteric ischemia (AMI),
based on clinical and radiological (CT scan) data, so that low-risk patients can be spared surgery. Part of
FHU TSUNAMI (Inserm U1148, LVTS).

Python reproduction and extension of the preliminary methodology developed by Paul Primard
(Gastroenterology/IBD, Hôpital Beaujon APHP), originally implemented in R (RMarkdown + preliminary report).

## Status

**Exploratory research code, not a validated medical device.** The cohort is small (95 patients, 25 with
necrosis), single-centre and without external validation. See [Limitations](#limitations).

**Modeling rationale:** regularized logistic regression is used on purpose instead of black-box algorithms
(random forests, gradient boosting). In a high-stakes setting like acute mesenteric ischemia, a marginal gain in
performance does not compensate for the loss of the interpretability and transparency needed at the bedside, and
a logistic model can be turned into a probability calculator or an integer score.

## Setup

```bash
conda env create -f environment.yml
conda activate ima-clinical-score
```

Run every script **from the repository root**, e.g. `python -W ignore src/models/evaluate_pipeline.py -n_var 3`.

## Data policy (read before committing anything)

- **No patient data is ever committed.** `data/` is git-ignored, and so are per-patient outputs
  (`reports/Patient_Level_Scores_*`). The scripts print and save **aggregated** results only.
- The clinical table is **pseudonymized, not anonymized**. Do not copy it to online services (cloud notebooks,
  chat tools, public or shared repositories) and follow your institution's data-protection rules.
- Before every commit run `git status` and add files explicitly (`git add src reports/<aggregated>.csv`), never
  `git add -A`.

## Layout

```
data/raw/            pseudonymized source Excel (not in git)
data/processed/      cleaned tables written by process_dates.py (not in git)
reports/             aggregated results (CSV)
src/preprocessing/   process_dates.py            raw Excel -> clean CSV; dates become delays relative to symptom onset
src/eda/             univariate_analysis.py      Fisher / Mann-Whitney + Benjamini-Hochberg
                     analyze_delta_correlations.py
src/models/          common.py                   data loading, exclusions, shared helpers
                     train_lasso.py              Lasso on all variables, leave-one-out
                     evaluate_pipeline.py        honest evaluation (selection redone in each fold)
                     baselines.py                single-variable baselines
                     robustness.py               stability of the selected variables (subsamples)
                     bootstrap_ci.py             bootstrap of the whole procedure
                     fit_final_model.py          final logistic model, odds ratios, points, thresholds
                     generate_patient_scores.py  in-sample scores (git-ignored output)
                     inspect_variables.py
```

## Method in short

- **Outcome:** `Necrose` (necrosis found at surgery). All 25 necroses were operated; 62 of the 70 patients without
  necrosis were not. The label is therefore surgery-based (verification bias, see Limitations).
- **Excluded from the candidate predictors:** the outcome and its duplicates (`Necrose_purs`,
  `Necrose_peritonitis`), anything known only after the outcome (resection, hospital stay, follow-up, ICU
  admission), perforation and extraluminal gas (necrosis already established), raw dates and free text.
- **Variable selection:** L1-penalised logistic regression (Lasso, 5-fold CV inside), median imputation and
  standardisation fitted on the training part only. The top-N variables by absolute coefficient form the score.
- **Honest evaluation:** the whole selection is redone inside every fold of a repeated stratified 5-fold CV
  (20 repeats). Models fitted afterwards with fixed variables are reported with optimism correction but are
  **not** an estimate of performance, because the variables were chosen on the same patients.
- **Bootstrap of the whole procedure** (`bootstrap_ci.py`): confidence interval of the cross-validated AUC by
  resampling patients, and the .632+ estimate, which was the closest to the true AUC in a simulation. Harrell's
  correction is also printed but is optimistic when many candidate variables compete for few events.

## Typical workflow

```bash
python src/preprocessing/process_dates.py
python src/eda/univariate_analysis.py
python -W ignore src/models/evaluate_pipeline.py -n_var 3 -no_ct2 -var_type binary -min_count 5 -max_missing 0.5 -no_ct_signs -exclude_days 2
python -W ignore src/models/bootstrap_ci.py       -n_var 3 -no_ct2 -var_type binary -min_count 5 -max_missing 0.5 -no_ct_signs -exclude_days 2
python -W ignore src/models/robustness.py         -n_var 3 -no_ct2 -var_type binary -min_count 5 -max_missing 0.5 -no_ct_signs -exclude_days 2
python -W ignore src/models/fit_final_model.py    -n_var 3 -no_ct2 -var_type binary -min_count 5 -max_missing 0.5 -no_ct_signs -exclude_days 2 -vars morphine 1_SOFA2_sup2 Leuco_H48_12 -penalty firth
```

Options shared by the model scripts:

| Option | Meaning |
|---|---|
| `-n_var N` | number of top Lasso-ranked variables in the score |
| `-no_ct2` | drop every CT2-derived variable (CT2 is probably the scan that triggers surgery) |
| `-no_ct_signs` | drop direct CT signs of necrosis (pneumatosis, portomesenteric gas, wall enhancement), so the score does not rely on imaging that already diagnoses necrosis |
| `-var_type binary\|continuous\|all` | restrict the candidate pool |
| `-exclude_days D` | exclude patients operated within D days of symptom onset (scenario: score used at about 48 h) |
| `-min_count K` | binary variables need at least K patients in each category |
| `-max_missing F` | maximum fraction of missing values per variable (default 0.90) |
| `-class_weight balanced\|none` | default `none` (`balanced` leaves some folds without any variable) |

`fit_final_model.py` also takes `-vars` (explicit variables), `-points_unit` and `-penalty firth` (Firth penalised
regression: finite, less inflated odds ratios when a combination of variables almost separates the groups).
`bootstrap_ci.py` takes `-n_boot`; `robustness.py` takes `-n_sub` and `-frac`.

## Limitations

- 25 events (21 in the 48 h scenario): wide intervals; the exact set of variables is not stable across resamples.
- Single centre, no external validation; selection optimism of about 0.1 AUC.
- Verification bias: only operated patients can be labelled as necrosis.
- Sample size is below what is recommended for even four predictors (Riley criteria).
- Timing of morphine, SOFA and the 48 h blood values relative to surgery must be confirmed.
- Cut-offs of the binary variables must be confirmed as clinically defined, not chosen on these data.
