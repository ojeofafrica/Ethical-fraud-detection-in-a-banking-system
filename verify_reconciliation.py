"""
Independent verification of the "Our Bank" fraud detection reconciliation.
Re-implements the pipeline from the report/notebook specification (not by
importing notebook code) and compares the recomputed numbers with:
  - Report Table 1 (Section 3.5)
  - Report Appendix A
  - The committed notebook's stored outputs (Section 15, cells 56/59)
Run: ./venv/bin/python verify_reconciliation.py  (from the work directory)
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             log_loss, brier_score_loss, confusion_matrix)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

import sklearn
print(f"Environment: scikit-learn {sklearn.__version__}, "
      f"pandas {pd.__version__}, numpy {np.__version__}")

# ---------------------------------------------------------------- data ----
tx_raw = pd.read_csv("case_data.csv", encoding="utf-8")
cu_raw = pd.read_excel("personal_data.xlsx", sheet_name=0, engine="openpyxl")
print("=== RAW FILES ===")
print(f"case_data.csv: {tx_raw.shape[0]} rows x {tx_raw.shape[1]} cols; "
      f"columns={list(tx_raw.columns)}")
print(f"personal_data.xlsx: {cu_raw.shape[0]} rows x {cu_raw.shape[1]} cols; "
      f"columns={list(cu_raw.columns)}")
print(f"case_data ID unique: {tx_raw['ID'].is_unique} "
      f"(dups={tx_raw['ID'].duplicated().sum()})")
print(f"personal_data ID unique: {cu_raw['ID'].is_unique} "
      f"(dups={cu_raw['ID'].duplicated().sum()})")
print(f"case_data nulls total: {int(tx_raw.isna().sum().sum())}; "
      f"personal_data nulls total: {int(cu_raw.isna().sum().sum())}")

# word "one" in num_prior_fraud_flags
col = "num_prior_fraud_flags"
print(f"\nnum_prior_fraud_flags dtype on read: {tx_raw[col].dtype}")
print(f"  distinct raw values: {sorted(tx_raw[col].astype(str).unique())}")
n_one = (tx_raw[col].astype(str).str.strip().str.lower() == "one").sum()
print(f"  cells equal to 'one': {int(n_one)}")

# truncated-category suspects (freq < 5) in the raw files
print("\n=== TRUNCATED-CATEGORY SUSPECTS (freq < 5, raw files) ===")
total_suspect_cells = 0
for df, label in [(tx_raw, "transactions"), (cu_raw, "customers")]:
    for c in ["merchant_category", "channel", "ethnicity", "gender",
              "country_of_origin"]:
        if c not in df.columns:
            continue
        vc = df[c].value_counts(dropna=False)
        suspects = vc[vc < 5]
        if len(suspects):
            print(f"  {label}.{c}: suspects={dict(suspects)}")
            total_suspect_cells += int(suspects.sum())
print(f"Total suspect cells (freq < 5) across the five columns: "
      f"{total_suspect_cells}")

# ------------------------------------------------------------ cleaning ----
tx = tx_raw.copy()
cu = cu_raw.copy()
WORD_TO_DIGIT = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
                 "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
as_text = tx[col].astype(str).str.strip().str.lower()
tx[col] = pd.to_numeric(as_text.replace(WORD_TO_DIGIT), errors="coerce")
if tx[col].isna().any():
    tx[col] = tx[col].fillna(tx[col].median())
tx[col] = tx[col].astype("int64")


def repair_truncated_categories(df, column, min_freq=5):
    counts = df[column].value_counts()
    valid = counts[counts >= min_freq].index.tolist()
    suspects = counts[counts < min_freq].index.tolist()
    mapping, unresolved = {}, []
    for s in suspects:
        s_norm = str(s).strip().lower()
        matches = [v for v in valid if str(v).lower().startswith(s_norm)]
        if len(matches) == 1:
            mapping[s] = matches[0]
        else:
            unresolved.append(s)
    n_repaired = int(df[column].isin(mapping.keys()).sum())
    df[column] = df[column].replace(mapping)
    for s in unresolved:
        df.loc[df[column] == s, column] = np.nan
    return n_repaired, mapping, unresolved


print("\n=== CLEANING (same rules as the notebook) ===")
n_rep = 0
for c in ["merchant_category", "channel"]:
    r, m, u = repair_truncated_categories(tx, c)
    n_rep += r
    print(f"  transactions.{c}: repaired={r} mapping={m} unresolved={u}")
for c in ["ethnicity", "gender", "country_of_origin"]:
    r, m, u = repair_truncated_categories(cu, c)
    n_rep += r
    print(f"  customers.{c}: repaired={r} mapping={m} unresolved={u}")
print(f"Total truncated cells repaired: {n_rep}")
print(f"NaNs left in merchant_category/channel after repair: "
      f"{int(tx[['merchant_category', 'channel']].isna().sum().sum())}")
print(f"NaNs left in ethnicity/gender/country_of_origin after repair: "
      f"{int(cu[['ethnicity', 'gender', 'country_of_origin']].isna().sum().sum())}")

# --------------------------------------------------------------- merge ----
both = set(tx["ID"]) & set(cu["ID"])
data = tx.merge(cu, on="ID", how="inner", validate="one_to_one")
print("\n=== MERGE ===")
print(f"IDs in both files: {len(both)}; merged rows: {len(data)}")
print(f"Fraud rate: {data['is_fraud'].mean():.4f} "
      f"({int(data['is_fraud'].sum())} fraud / {len(data)} rows)")

# age-tenure conflict: tenure > age - 18
chk = data[["account_tenure_years", "customer_age"]].copy()
chk["impossible"] = chk["account_tenure_years"] > (chk["customer_age"] - 18)
n_bad = int(chk["impossible"].sum())
print(f"Age-tenure conflicts (tenure > age - 18): {n_bad} of {len(data)} "
      f"({100 * n_bad / len(data):.1f}%)")

# ------------------------------------------------------------- EDA facts ---
print("\n=== EDA DESCRIPTIVES (report Section 3.2) ===")
print(f"Mean transaction amount: {data['transaction_amount'].mean():.2f} "
      f"(report: 201.75)")
print(f"Median transaction amount: {data['transaction_amount'].median():.2f} "
      f"(report: 169.13)")
print(f"Mean customer age: {data['customer_age'].mean():.1f} (report: 48.5)")
print(f"Mean account tenure: {data['account_tenure_years'].mean():.2f} "
      f"(report: 5.08)")
print("Fraud rate by merchant category:")
for cat, g in data.groupby("merchant_category", observed=True)["is_fraud"]:
    print(f"  {cat}: {g.mean():.3f} (n={len(g)})")
print(f"International fraud rate: "
      f"{data.loc[data['is_international'] == 1, 'is_fraud'].mean():.3f} "
      f"(report 65.4%); domestic: "
      f"{data.loc[data['is_international'] == 0, 'is_fraud'].mean():.3f} "
      f"(report 49.2%)")
ab = pd.cut(data["customer_age"], [17, 30, 45, 60, 80])
print(f"Fraud rate age 30-44 band (30<=age<45): "
      f"{data.loc[(data['customer_age'] >= 30) & (data['customer_age'] < 45), 'is_fraud'].mean():.3f} (report 54.5%)")
print(f"Fraud rate age 60+ band (age>=60): "
      f"{data.loc[data['customer_age'] >= 60, 'is_fraud'].mean():.3f} (report 50.5%)")

# -------------------------------------------------- features and splits ---
TARGET = "is_fraud"
PROTECTED = ["ethnicity", "gender", "country_of_origin", "customer_age"]
numeric_features = ["transaction_amount", "account_tenure_years",
                    "num_prior_fraud_flags", "country_risk_score",
                    "is_international", "hour_of_day", "device_trust_score"]
categorical_features = ["merchant_category", "channel"]
feature_cols = numeric_features + categorical_features
X = data[feature_cols].copy()
y = data[TARGET].copy()
A = data[PROTECTED].copy()

X_train, X_temp, y_train, y_temp, A_train, A_temp = train_test_split(
    X, y, A, test_size=0.40, stratify=y, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test, A_val, A_test = train_test_split(
    X_temp, y_temp, A_temp, test_size=0.50, stratify=y_temp,
    random_state=RANDOM_STATE)
print("\n=== SPLITS ===")
for nm, yy in [("train", y_train), ("validation", y_val), ("test", y_test)]:
    print(f"  {nm}: {len(yy)} rows, fraud rate {yy.mean():.4f}, "
          f"fraud n={int(yy.sum())}")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore",
                              sparse_output=False), categorical_features),
    ], remainder="drop", verbose_feature_names_out=False)

logreg = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=2000,
                               C=1.0, solver="liblinear",
                               random_state=RANDOM_STATE)),
])
rf = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=20,
        min_samples_split=40, max_features="sqrt", class_weight="balanced",
        n_jobs=-1, random_state=RANDOM_STATE)),
])
logreg.fit(X_train, y_train)
rf.fit(X_train, y_train)
p_val_lr = logreg.predict_proba(X_val)[:, 1]
p_val_rf = rf.predict_proba(X_val)[:, 1]
p_test_lr = logreg.predict_proba(X_test)[:, 1]
p_test_rf = rf.predict_proba(X_test)[:, 1]

# ------------------------------------------------- threshold optimisation --
COST_FN = float(data.loc[data["is_fraud"] == 1,
                         "transaction_amount"].mean())
COST_FP = 25.0 + 60.0
print(f"\n=== COST PARAMETERS ===\nMean fraud amount (COST_FN): {COST_FN:.2f}; "
      f"COST_FP: {COST_FP:.0f}; ratio {COST_FN / COST_FP:.2f}:1")


def expected_cost(y_true, probs, threshold, c_fn=COST_FN, c_fp=COST_FP):
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return fn * c_fn + fp * c_fp


def optimise_threshold(y_true, probs):
    grid = np.arange(0.01, 1.00, 0.01)
    costs = np.array([expected_cost(y_true, probs, t) for t in grid])
    return grid[costs.argmin()]


t_lr = float(optimise_threshold(y_val, p_val_lr))
t_rf = float(optimise_threshold(y_val, p_val_rf))
print(f"Optimal threshold on VALIDATION: LR {t_lr:.2f}, RF {t_rf:.2f} "
      f"(report: 0.25 / 0.29)")


def evaluate(y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "Threshold": round(threshold, 2),
        "Log loss": log_loss(y_true, probs),
        "Brier score": brier_score_loss(y_true, probs),
        "ROC-AUC": roc_auc_score(y_true, probs),
        "PR-AUC": average_precision_score(y_true, probs),
        "Accuracy": accuracy_score(y_true, preds),
        "Precision": precision_score(y_true, preds, zero_division=0),
        "Recall": recall_score(y_true, preds, zero_division=0),
        "F1": f1_score(y_true, preds, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0,
        "FPR": fp / (fp + tn) if (fp + tn) else 0,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "Expected cost (GBP)": fn * COST_FN + fp * COST_FP,
    }


print("\n=== RECOMPUTED METRICS: TEST SET, cost-optimal thresholds ===")
test_opt = pd.DataFrame([
    evaluate(y_test, p_test_lr, t_lr),
    evaluate(y_test, p_test_rf, t_rf),
], index=["Logistic Regression", "Random Forest"])
print(test_opt.round(4).to_string())

print("\n=== RECOMPUTED METRICS: TEST SET, default threshold 0.50 ===")
test_half = pd.DataFrame([
    evaluate(y_test, p_test_lr, 0.50),
    evaluate(y_test, p_test_rf, 0.50),
], index=["Logistic Regression", "Random Forest"])
print(test_half.round(4).to_string())

print("\n=== RECOMPUTED METRICS: VALIDATION SET, cost-optimal thresholds ===")
val_opt = pd.DataFrame([
    evaluate(y_val, p_val_lr, t_lr),
    evaluate(y_val, p_val_rf, t_rf),
], index=["Logistic Regression", "Random Forest"])
print(val_opt.round(4).to_string())

print("\n=== RECOMPUTED METRICS: VALIDATION SET, default threshold 0.50 ===")
val_half = pd.DataFrame([
    evaluate(y_val, p_val_lr, 0.50),
    evaluate(y_val, p_val_rf, 0.50),
], index=["Logistic Regression", "Random Forest"])
print(val_half.round(4).to_string())

# ------------------------------------------------------------- fairness ---
print("\n=== FAIRNESS AUDIT (test set, LR at cost-optimal threshold) ===")
pred_lr = (p_test_lr >= t_lr).astype(int)
A_test_aug = A_test.copy()
A_test_aug["age_band"] = pd.cut(A_test_aug["customer_age"], [17, 30, 45, 60, 80],
                                labels=["18-30", "31-45", "46-60", "61-79"])


def fairness_audit(y_true, preds, groups, attr_name):
    rows = []
    for g in sorted(groups.unique()):
        m = (groups == g).values
        if m.sum() < 30:
            continue
        yt, yp = y_true.values[m], preds[m]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        rows.append({"group": g, "n": int(m.sum()),
                     "selection_rate": yp.mean(),
                     "TPR": tp / (tp + fn) if (tp + fn) else np.nan,
                     "FPR": fp / (fp + tn) if (fp + tn) else np.nan})
    df = pd.DataFrame(rows).set_index("group")
    di = df["selection_rate"].min() / df["selection_rate"].max()
    eo_gap = df["TPR"].max() - df["TPR"].min()
    fpr_gap = df["FPR"].max() - df["FPR"].min()
    print(f"\n{attr_name}: DI={di:.4f} EO_gap={eo_gap:.4f} FPR_gap={fpr_gap:.4f} "
          f"equalised_odds={max(eo_gap, fpr_gap):.4f}")
    print(df.round(4).to_string())
    return di, eo_gap, fpr_gap


for attr in ["ethnicity", "gender", "age_band", "country_of_origin"]:
    fairness_audit(y_test, pred_lr, A_test_aug[attr].astype(str), attr)

# country_risk_score bands (Appendix B proxy-risk table)
print("\n=== COUNTRY_RISK_SCORE BANDS (test set, LR at cost-optimal) ===")
risk_band = pd.cut(data.loc[y_test.index, "country_risk_score"],
                   [0, 3, 6, 9], labels=["Low (1-3)", "Med (4-6)", "High (7-9)"])
rb = pd.DataFrame({"band": risk_band.values, "y": y_test.values,
                   "pred": pred_lr})
for b, g in rb.groupby("band", observed=True):
    tn, fp, fn, tp = confusion_matrix(g["y"], g["pred"],
                                      labels=[0, 1]).ravel()
    print(f"  {b}: n={len(g)} fraud_rate={g['y'].mean():.3f} "
          f"TPR={tp / (tp + fn):.3f} FPR={fp / (fp + tn):.3f} "
          f"selection={g['pred'].mean():.3f}")

print("\n=== COUNTRY_RISK_SCORE BANDS (test set, LR at 0.50, for Appendix B "
      "comparison) ===")
pred_lr_half = (p_test_lr >= 0.50).astype(int)
rb2 = pd.DataFrame({"band": risk_band.values, "y": y_test.values,
                    "pred": pred_lr_half})
for b, g in rb2.groupby("band", observed=True):
    tn, fp, fn, tp = confusion_matrix(g["y"], g["pred"],
                                      labels=[0, 1]).ravel()
    print(f"  {b}: n={len(g)} fraud_rate={g['y'].mean():.3f} "
          f"TPR={tp / (tp + fn):.3f} FPR={fp / (fp + tn):.3f} "
          f"selection={g['pred'].mean():.3f}")
print("Report Appendix B country-risk FPRs: Low 8.9%, Med 26.0%, High 85.2%")

# ----------------------------------------------------------- comparison ---
print("\n=== COMPARISON WITH THE REPORT ===")
print("Report Table 1 (LR): thr 0.25 acc 0.587 prec 0.565 rec 0.926 F1 0.701 "
      "ROC-AUC 0.734 PR-AUC 0.766 spec 0.214 FPR 0.786 logloss 0.603 "
      "brier 0.208 cost 39870.16")
print("Report Table 1 (RF): thr 0.29 acc 0.563 prec 0.548 rec 0.956 F1 0.696 "
      "ROC-AUC 0.719 PR-AUC 0.743 spec 0.130 FPR 0.870 logloss 0.619 "
      "brier 0.215 cost 39955.22")
print("Report Appendix A (LR): thr 0.25 acc 0.674 prec 0.694 rec 0.670 "
      "F1 0.682 ROC-AUC 0.724 PR-AUC 0.718 spec 0.674 FPR 0.326 "
      "logloss 0.610 brier 0.211")
print("Report Appendix A (RF): thr 0.29 acc 0.662 prec 0.685 rec 0.639 "
      "F1 0.661 ROC-AUC 0.716 PR-AUC 0.709 spec 0.676 FPR 0.324 "
      "logloss 0.619 brier 0.215")
print("\nRecomputed test-set metrics at cost-optimal thresholds are printed "
      "above (TEST SET, cost-optimal thresholds).")
print("Recomputed test-set metrics at 0.50 and validation-set metrics are "
      "also printed above for comparison.")
print("\nDone.")
