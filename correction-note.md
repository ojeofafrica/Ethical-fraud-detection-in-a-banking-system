# Correction note — "Our Bank" ethical fraud detection

**Date:** 2 December 2026
**Repository:** `ojeofafrica/Ethical-fraud-detection-in-a-banking-system`
**Notebook:** `Ethical_fraud_detection.ipynb` (corrected and re-executed
2 Dec 2026; it replaced the original file under the same name, so the
repo holds a single notebook)
**Report:** "Proposed Ethical Fraud Detection Solution for Our Bank",
MSc Programming and Data Modelling, submitted 16 August 2026

## What was wrong

Four things in the report do not match the notebook or the data:

1. **Table 1 (Section 3.5) vs Appendix A.** Both claim to report the same two
   models on the same test set at the same thresholds (LR 0.25, RF 0.29), but
   the numbers differ sharply — e.g. logistic regression recall 92.6% vs
   67.0%, false-positive rate 78.6% vs 32.6%.
2. **Age–tenure discrepancy (Sections 2.2, 5.1).** The report says the case
   specification identifies 472 records (9.4%) where account tenure exceeds
   age minus 18, but "the supplied files examined for this report produced
   seven such records". The data say 472, not seven.
3. **Truncated cells (Section 2.2).** The report says the specification
   identifies nine truncated cells and that the supplied files "visibly
   contain fewer". The files actually contain **twelve** truncated cells.
4. **Appendix B country-risk rows.** The reported false-positive rates by
   country-risk band (Low 8.9%, Med 26.0%, High 85.2%) match no evaluation
   of this pipeline (see below).

## How it was checked

- The notebook was downloaded from the repository and re-executed end to end
  on 2 December 2026 against the same two source files
  (`case_data.csv`, `personal_data.xlsx`, 5,000 records each).
- The only code change was the file-upload cell (Section 4): the original
  `google.colab files.upload()` was replaced with local file reads so the
  notebook runs outside Colab. A correction markdown cell was added at the
  top. No analysis code, hyperparameter, random seed (42) or cost parameter
  was changed.
- Environment: scikit-learn 1.7.1, pandas 3.1.2, NumPy 2.5.5 — matching the
  original Colab run (scikit-learn 1.7.x). The re-execution completed with
  zero error outputs.
- An independent verification script (`verify_reconciliation.py`, log:
  `verification_log.txt`) re-implemented the pipeline from the specification
  and computed both models' metrics on the validation and test sets, at the
  cost-optimal thresholds and at the 0.50 default. A seed sweep
  (`seed_sweep.py`, log: `seed_sweep_log.txt`) repeated the split with eight
  different seeds (0, 1, 7, 42, 99, 123, 2024, 2026).

## Verdict: Table 1 is correct, Appendix A is wrong

The re-run reproduces Table 1 **exactly**, for both models, on every metric:

### Reconciled results — test set (N = 1,000), cost-optimal thresholds

| Metric | Logistic Regression (t = 0.25) | Random Forest (t = 0.29) |
|---|---:|---:|
| Log loss | 0.6027 | 0.6189 |
| Brier score | 0.2084 | 0.2149 |
| ROC-AUC | 0.7335 | 0.7191 |
| PR-AUC | 0.7663 | 0.7432 |
| Accuracy | 0.5870 | 0.5630 |
| Precision | 0.5646 | 0.5475 |
| Recall | 0.9256 | 0.9561 |
| F1-score | 0.7014 | 0.6963 |
| Specificity | 0.2143 | 0.1303 |
| False-positive rate | 0.7857 | 0.8697 |
| TP / FP / TN / FN | 485 / 374 / 102 / 39 | 501 / 414 / 62 / 23 |
| Expected cost (GBP) | 39,870.16 | 39,955.22 |

These are also the notebook's own stored outputs (Section 15), so Table 1,
the notebook and the re-run all agree. Logistic Regression remains the
recommended model: better on every threshold-independent metric and on
expected cost, with a much lower false-positive rate than Random Forest.

### Why Appendix A is wrong

Appendix A matches **no** evaluation this pipeline produces:

- Not the test set at the stated thresholds (0.25/0.29) — the re-run gives
  the Table 1 numbers above.
- Not the test set at the 0.50 default. At 0.50 the re-run gives LR accuracy
  0.661, precision 0.682, recall 0.660, F1 0.671, specificity 0.662, FPR
  0.338; RF accuracy 0.662, precision 0.685, recall 0.657, F1 0.671,
  specificity 0.668, FPR 0.332. Appendix A claims LR 0.674/0.694/0.670/
  0.682/0.674/0.326 and RF 0.662/0.685/0.639/0.661/0.676/0.324.
- Not the validation set at either threshold (validation at 0.50 gives LR
  0.667/0.687/0.670/0.678/0.664/0.336 and RF 0.672/0.696/0.664/0.680/
  0.681/0.319).
- Not any other split: across eight split seeds the test-set PR-AUC at 0.50
  ranged 0.756–0.783 (LR) and 0.743–0.787 (RF). Appendix A claims 0.718
  (LR) and 0.709 (RF).
- The decisive point is PR-AUC, which does not depend on the threshold at
  all. Appendix A claims 0.718/0.709; every run of this pipeline gives
  0.766/0.743 on the test set and 0.777/0.768 on the validation set. No
  threshold story can explain that gap.

Most likely Appendix A is stale output from an earlier version of the model
or was assembled by hand from mixed sources. Its exact provenance cannot be
recovered from the repository: only the final notebook is committed, with no
earlier version, data files or run log. **Appendix A should be disregarded
and replaced with the table above.**

## Other findings from the re-run

### Age–tenure discrepancy: the specification is right, the report is wrong

Recomputed on the merged data, 472 of 5,000 records (9.4%) have
`account_tenure_years > customer_age − 18` — exactly the case
specification's figure, and exactly what the notebook's own Section 7.3
output says. The report's "seven" has no basis in the notebook or the data
and should be corrected to 472. The records were flagged, not changed, as
the notebook intends.

### Truncated cells: twelve, not nine

The supplied files contain 12 truncated categorical cells, all repaired by
the notebook's unique-prefix rule, none left unresolved:

- `merchant_category`: `l` → luxury, `c` → clothing, `e` → electronics,
  `t` → travel (4)
- `channel`: `b` → branch, `m` → mobile (2)
- `ethnicity`: `A` → Asian, `W` → White (2)
- `gender`: `F` → Female, `M` → Male (2)
- `country_of_origin`: `F` → France, `C` → China (2)

The case specification's "nine" is itself short of the twelve actually in
the files. The report's claim that the files contain *fewer* truncated
values than the specification is therefore backwards.

### Data facts, all confirmed

- Both files: 5,000 rows, IDs unique on both sides, zero nulls. Inner join
  on ID: 5,000 rows, fraud rate 52.4% (2,620 fraud).
- `num_prior_fraud_flags`: exactly one text cell, "one", mapped to 1.
- Stratified 60/20/20 split (seed 42): train 3,000, validation 1,000,
  test 1,000; fraud rate 52.4% in every split.
- Cost parameters: mean fraud amount £207.18 (COST_FN), COST_FP £85
  (£25 review + £60 customer harm), ratio 2.44:1. Validation-set optimal
  thresholds LR 0.25 / RF 0.29; expected cost at optimum £38,882 (LR) and
  £39,466 (RF).
- EDA descriptives all confirmed: mean transaction amount £201.75, median
  £169.13, mean age 48.5 years, mean tenure 5.08 years; fraud rates travel
  56.7%, luxury 55.1%, grocery 46.7%; international 65.4% vs domestic
  49.2%; age 30–44 fraud rate 54.5%, age 60+ 50.5%.

### Fairness: the report's Section 3.6 is correct

Recomputed on the test set for the selected model (Logistic Regression,
threshold 0.25):

| Attribute | Disparate impact | Equal-opportunity gap | FPR gap | Equalised odds | Flag |
|---|---:|---:|---:|---:|---|
| Ethnicity | 0.9596 | 0.0715 | 0.0548 | 0.0715 | OK |
| Gender | 0.9604 | 0.0403 | 0.0468 | 0.0468 | OK |
| Age band | 0.9649 | 0.0553 | 0.0545 | 0.0553 | OK |
| Country of origin | 0.8999 | 0.0700 | **0.1772** | 0.1772 | **REVIEW** |

Country of origin is the only flagged attribute, with a false-positive-rate
gap of 0.1772 (highest FPR France 0.849, lowest Nigeria 0.672). The proxy
check also reproduces: one-way ANOVA of `country_risk_score` across
nationality groups gives F = 1.003, p = 0.4142 (not significant), so the
risk score describes the transaction destination, not the customer, and is
not a laundered proxy for national origin. Fraud rate rises from 0.28 to
0.77 across the risk scale.

Appendix B's country-risk FPRs (Low 8.9%, Med 26.0%, High 85.2%) match no
evaluation checked: at the cost-optimal threshold the re-run gives Low
50.7%, Med 100%, High 100%; at 0.50 it gives Low 4.8%, Med 32.7%, High
93.3% (test set) and Low 9.0%, Med 28.7%, High 90.2% (validation set).
Appendix B's demographic rows are consistent with a 0.50-threshold
evaluation in broad terms but are not exact either. Like Appendix A, the
country-risk rows appear stale and should be replaced with the recomputed
values. The report's main-text conclusion stands: country of origin needs
investigation before release; the risk score itself is a genuine signal.

### Notebook housekeeping (also fixed by the re-run)

The committed notebook's stored outputs contain re-execution artefacts:
Section 7.2 prints "no suspect values" for all five categorical columns,
contradicting its own audit trail, and the integrity flag is logged twice
(8 operations, 957 cells altered). This happens when cells are run twice in
one session before committing. The corrected notebook is a clean single
pass: 7 operations, 485 cells altered (1 word-to-digit + 12 truncated
repairs + 472 integrity flags).

### Library-version note

Under scikit-learn 1.9.x the Random Forest optimum shifts from 0.29 to
0.30 (accuracy 0.575, precision 0.556, recall 0.943, F1 0.699,
specificity 0.170, FPR 0.830, expected cost £39,790.51), while its
threshold-independent metrics are near-identical (ROC-AUC 0.7195, PR-AUC
0.7441, log loss 0.6183). Logistic Regression is identical under both
versions. The values in this note are the scikit-learn 1.7.1 values, which
are also the values in Table 1. Pin dependencies (`scikit-learn==1.7.1`)
for exact reproducibility.

## What this correction does not change

- The submitted report PDF is **not** changed by this correction. This
  correction lives in the repository (corrected notebook + this note). Fixing
  the report text itself needs the report's source file.
- The model recommendation is unchanged: Logistic Regression, used only as
  decision support with human review, not for automated account
  restrictions.
- The fairness conclusion is unchanged: country of origin flagged for
  review; the other attributes pass.

## Files

- `Ethical_fraud_detection.ipynb` — corrected, re-executed notebook
  (only the upload cell changed; correction note cell added at the top).
  It replaced the original file under the same name on 2 Dec 2026; the
  separate `_CORRECTED` copy was removed so the repo holds a single
  notebook.
- `verify_reconciliation.py` / `verification_log.txt` — independent
  re-implementation and its full output.
- `seed_sweep.py` / `seed_sweep_log.txt` — split-seed sweep.
- `rf_version_test.py` — scikit-learn 1.7.1 vs 1.9.x comparison.
- `country_risk_check.py` — Appendix B country-risk FPR checks.
- `model_comparison_metrics.csv`, `fairness_audit_summary.csv` — the
  reconciled tables as written out by the re-executed notebook.
- `case_data.csv`, `personal_data.xlsx` — the two source datasets (5,000
  records each), added to the repo so the run is reproducible from a
  clone.

## Decisions taken (2 December 2026)

- **Pushed to GitHub** with Ephraim's approval: the corrected notebook,
  this note, the README and the verification scripts.
- **Data files added to the repo** at Ephraim's direction, so the run is
  reproducible from a clone.
- **Report PDF untouched.** The submitted report is not changed by this
  correction; fixing the report text itself needs the report's source file.
- **Single notebook.** On 2 Dec 2026 the corrected notebook replaced the
  original file under the same name, and the separate `_CORRECTED` copy
  was removed, so the repo holds one notebook file.
