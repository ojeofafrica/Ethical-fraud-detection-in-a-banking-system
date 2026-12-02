"""Sweep split seeds: does any seed reproduce Appendix A (test set, t=0.5)?"""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, log_loss,
                             brier_score_loss, confusion_matrix)

tx = pd.read_csv("case_data.csv", encoding="utf-8")
cu = pd.read_excel("personal_data.xlsx", sheet_name=0, engine="openpyxl")
WORD = {"zero":0,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9}
col = "num_prior_fraud_flags"
tx[col] = pd.to_numeric(tx[col].astype(str).str.strip().str.lower().replace(WORD), errors="coerce")
tx[col] = tx[col].fillna(tx[col].median()).astype("int64")
def repair(df, column, min_freq=5):
    counts = df[column].value_counts()
    valid = counts[counts >= min_freq].index.tolist()
    suspects = counts[counts < min_freq].index.tolist()
    mapping = {}
    for s in suspects:
        sn = str(s).strip().lower()
        m = [v for v in valid if str(v).lower().startswith(sn)]
        if len(m) == 1: mapping[s] = m[0]
    df[column] = df[column].replace(mapping)
    for s in suspects:
        if s not in mapping: df.loc[df[column] == s, column] = np.nan
for c in ["merchant_category","channel"]: repair(tx, c)
for c in ["ethnicity","gender","country_of_origin"]: repair(cu, c)
data = tx.merge(cu, on="ID", how="inner", validate="one_to_one")
num = ["transaction_amount","account_tenure_years","num_prior_fraud_flags","country_risk_score","is_international","hour_of_day","device_trust_score"]
cat = ["merchant_category","channel"]
X, y = data[num+cat].copy(), data["is_fraud"].copy()
# age-band fraud rates (fixed)
ab = pd.cut(data["customer_age"], [17,30,45,60,80])
print("Age-band fraud rates:")
for lab, mask in [("18-30", ab.astype(str)=='(17, 30]'), ("31-45", ab.astype(str)=='(30, 45]'),
                  ("46-60", ab.astype(str)=='(45, 60]'), ("61-79", ab.astype(str)=='(60, 80]')]:
    print(f"  {lab}: {y[mask].mean():.4f} (n={int(mask.sum())})")

print("\nAppendix A targets: LR acc .674 prec .694 rec .670 F1 .682 ROC .724 PR .718 spec .674 FPR .326 ll .610 br .211")
print("                    RF acc .662 prec .685 rec .639 F1 .661 ROC .716 PR .709 spec .676 FPR .324 ll .619 br .215")
def ev(y_true, probs, thr):
    p = (probs >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, p, labels=[0,1]).ravel()
    return dict(acc=accuracy_score(y_true,p), prec=precision_score(y_true,p,zero_division=0),
                rec=recall_score(y_true,p,zero_division=0), f1=f1_score(y_true,p,zero_division=0),
                roc=roc_auc_score(y_true,probs), pr=average_precision_score(y_true,probs),
                spec=tn/(tn+fp), fpr=fp/(fp+tn), ll=log_loss(y_true,probs), br=brier_score_loss(y_true,probs))
for seed in [0, 1, 7, 42, 99, 123, 2024, 2026]:
    Xtr, Xte_, ytr, yte_, = train_test_split(X, y, test_size=0.40, stratify=y, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(Xte_, yte_, test_size=0.50, stratify=yte_, random_state=seed)
    prep = ColumnTransformer([("num", StandardScaler(), num),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat)])
    lr = Pipeline([("prep", prep), ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0, solver="liblinear", random_state=seed))])
    rf = Pipeline([("prep", prep), ("clf", RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=20, min_samples_split=40, max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=seed))])
    lr.fit(Xtr, ytr); rf.fit(Xtr, ytr)
    pl, pr = lr.predict_proba(Xte)[:,1], rf.predict_proba(Xte)[:,1]
    a, b = ev(yte, pl, 0.5), ev(yte, pr, 0.5)
    print(f"seed {seed:5d} LR t=.5: acc {a['acc']:.3f} prec {a['prec']:.3f} rec {a['rec']:.3f} F1 {a['f1']:.3f} ROC {a['roc']:.3f} PR {a['pr']:.3f} spec {a['spec']:.3f} FPR {a['fpr']:.3f} ll {a['ll']:.3f} br {a['br']:.3f}")
    print(f"          RF t=.5: acc {b['acc']:.3f} prec {b['prec']:.3f} rec {b['rec']:.3f} F1 {b['f1']:.3f} ROC {b['roc']:.3f} PR {b['pr']:.3f} spec {b['spec']:.3f} FPR {b['fpr']:.3f} ll {b['ll']:.3f} br {b['br']:.3f}")
