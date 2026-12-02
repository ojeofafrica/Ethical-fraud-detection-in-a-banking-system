# Ethical Fraud Detection in a Banking System

A fraud detection prototype for "Our Bank", built as MSc coursework
(Programming and Data Modelling, BPP University, 2026). It ingests
transaction and customer records, cleans and validates them, trains two
candidate classifiers, compares them on predictive performance **and**
fairness, and recommends one model for controlled use as decision support
for fraud investigators — with human review, not automated account
restrictions.

## What it does

End-to-end pipeline in a single Jupyter notebook
(`Ethical_fraud_detection.ipynb`):

1. **Ingest** — transaction records (`case_data.csv`, from IT) and customer
   records (`personal_data.xlsx`, from Customer Services), joined on `ID`.
2. **Validate and clean** — profiling, type repair (a single "one" in a
   numeric column), repair of 12 truncated categorical labels, a
   cross-field integrity check (account tenure vs age), outlier reporting
   (outliers retained: in fraud, the tail is the signal).
3. **Explore** — descriptive statistics, distributions, correlations, and
   fraud rates by category and by protected group; an independent Excel
   check recomputes the key statistics from live formulas.
4. **Model** — Logistic Regression (interpretable baseline) vs Random
   Forest, on a stratified 60/20/20 train/validation/test split.
   Protected attributes (ethnicity, gender, country of origin, age) are
   excluded from the model inputs but retained for the fairness audit.
5. **Threshold** — the operating threshold is chosen on the validation set
   by minimising expected business cost (missed fraud vs false flag),
   never on the test set.
6. **Audit** — fairness audit across protected attributes (disparate
   impact, equal-opportunity and false-positive-rate gaps), bias
   mitigation, and explainability (coefficients, permutation importance,
   per-decision reason codes).
7. **Handover** — a reusable `FraudDetectionPipeline` class with unit
   tests, plus artefact files (metrics, audit summary, cleaning trail,
   coefficients, permutation importance).

## Tech stack

- Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn, openpyxl
- Google Colab (the notebook was developed and run there)
- Git for version control

## How to run it

1. Open `Ethical_fraud_detection.ipynb` in Google Colab (or Jupyter).
2. The two source files, `case_data.csv` and `personal_data.xlsx`, are
   included in this repository, so the run is reproducible from a clone.
   In Colab, upload the two files into the session first; running locally,
   they are read from the working directory.
3. Run all cells top to bottom. The run takes a few minutes (Random Forest,
   300 trees, plus permutation importance).
4. For exact reproduction of the published numbers, use
   scikit-learn 1.7.1 (see the version note in `correction-note.md`).

## Data

5,000 merged records (inner join on `ID`), 52.4% fraud rate. The fraud rate
is far higher than in live banking traffic, so the sample is a useful
demonstration of the workflow but **not** a representative production
population — precision quoted here is an upper bound and must not be read
as a production expectation.

## Results (test set, N = 1,000)

Thresholds were optimised on the validation set by expected business cost
(mean fraud amount £207.18; false-flag cost £85 = £25 review + £60
customer harm).

| Metric | Logistic Regression (t = 0.25) | Random Forest (t = 0.29) |
|---|---:|---:|
| ROC-AUC | 0.734 | 0.719 |
| PR-AUC | 0.766 | 0.743 |
| Log loss | 0.603 | 0.619 |
| Accuracy | 0.587 | 0.563 |
| Precision | 0.565 | 0.548 |
| Recall | 0.926 | 0.956 |
| F1-score | 0.701 | 0.696 |
| Specificity | 0.214 | 0.130 |
| False-positive rate | 0.786 | 0.870 |
| Expected cost | £39,870 | £39,955 |

**Logistic Regression is the recommended model**: better on every
threshold-independent metric and on expected cost, more interpretable, and
with a substantially lower false-positive rate than Random Forest. Even so,
both models flag far too many legitimate customers to be used for automated
account restrictions — the model is suitable only as decision support, with
a trained investigator reviewing every flag.

## Fairness findings

Audited on the test set for the selected model (Logistic Regression):

| Attribute | Disparate impact | Equalised odds | Flag |
|---|---:|---:|---|
| Ethnicity | 0.960 | 0.072 | OK |
| Gender | 0.960 | 0.047 | OK |
| Age band | 0.965 | 0.055 | OK |
| Country of origin | 0.900 | 0.177 | **Review** |

Country of origin is the only flagged attribute (false-positive-rate gap
0.177). The `country_risk_score` feature itself is not a nationality
proxy (one-way ANOVA across nationality groups: F = 1.003, p = 0.414) — it
describes the transaction destination, and fraud genuinely rises with it
(from 28% to 77% across the scale). The disparity therefore calls for
proportionality and due process (faster review, clear explanation,
accessible appeal), not for removing a real signal.

## Correction note (2 December 2026)

The numbers in this README and in the report's Table 1 were re-verified by
re-running the notebook on the original data. The report's Appendix A (and
Appendix B's country-risk rows) do not match any evaluation of this
pipeline and should be disregarded — see
[`correction-note.md`](correction-note.md) for the full reconciliation,
including the age–tenure count (472 records, not seven, as the report
states) and the truncated-cell count (12, not nine). The corrected,
re-executed notebook is `Ethical_fraud_detection_CORRECTED.ipynb`.

## Repository structure

```text
Ethical-fraud-detection-in-a-banking-system/
├── Ethical_fraud_detection.ipynb            # original notebook (as submitted)
├── Ethical_fraud_detection_CORRECTED.ipynb  # re-executed 2 Dec 2026, outputs reconciled
├── README.md                                # this file
├── correction-note.md                       # what was wrong and how it was verified
├── case_data.csv                            # transaction records (5,000 rows)
├── personal_data.xlsx                       # customer records (5,000 rows)
├── verify_reconciliation.py                 # independent re-implementation + checks
├── verification_log.txt                     # its full output
├── seed_sweep.py / seed_sweep_log.txt       # split-seed sweep (Appendix A check)
├── model_comparison_metrics.csv             # reconciled results table
└── fairness_audit_summary.csv               # reconciled fairness summary
```

## Status

MSc coursework, completed August 2026. Prototype only: the evidence
supports continued controlled development with human review, not production
deployment of the current model.
