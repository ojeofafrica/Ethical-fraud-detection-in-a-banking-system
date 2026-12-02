"""Test whether sklearn 1.7.1 reproduces the original RF (threshold 0.29)."""
import numpy as np, pandas as pd, sklearn
print("sklearn", sklearn.__version__)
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
Xtr, Xte_, ytr, yte_ = train_test_split(X, y, test_size=0.40, stratify=y, random_state=42)
Xva, Xte, yva, yte = train_test_split(Xte_, yte_, test_size=0.50, stratify=yte_, random_state=42)
prep = ColumnTransformer([("num", StandardScaler(), num),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat)])
lr = Pipeline([("prep", prep), ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0, solver="liblinear", random_state=42))])
rf = Pipeline([("prep", prep), ("clf", RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=20, min_samples_split=40, max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=42))])
lr.fit(Xtr, ytr); rf.fit(Xtr, ytr)
pva_l, pva_r = lr.predict_proba(Xva)[:,1], rf.predict_proba(Xva)[:,1]
pte_l, pte_r = lr.predict_proba(Xte)[:,1], rf.predict_proba(Xte)[:,1]
COST_FN = float(data.loc[data["is_fraud"]==1,"transaction_amount"].mean()); COST_FP = 85.0
def ec(yt, pr, t):
    p=(pr>=t).astype(int); tn,fp,fn,tp = confusion_matrix(yt,p,labels=[0,1]).ravel(); return fn*COST_FN+fp*COST_FP
def opt(yt, pr):
    g = np.arange(0.01,1.00,0.01); cs = np.array([ec(yt,pr,t) for t in g]); return g[cs.argmin()]
t_lr, t_rf = float(opt(yva,pva_l)), float(opt(yva,pva_r))
print(f"optimal thresholds: LR {t_lr:.2f} RF {t_rf:.2f} (original: 0.25 / 0.29)")
def ev(yt, pr, t):
    p=(pr>=t).astype(int); tn,fp,fn,tp = confusion_matrix(yt,p,labels=[0,1]).ravel()
    return f"thr {t:.2f} acc {accuracy_score(yt,p):.4f} prec {precision_score(yt,p,zero_division=0):.4f} rec {recall_score(yt,p,zero_division=0):.4f} F1 {f1_score(yt,p,zero_division=0):.4f} ROC {roc_auc_score(yt,pr):.4f} PR {average_precision_score(yt,pr):.4f} spec {tn/(tn+fp):.4f} FPR {fp/(fp+tn):.4f} ll {log_loss(yt,pr):.4f} br {brier_score_loss(yt,pr):.4f} TP {tp} FP {fp} TN {tn} FN {fn} cost {fn*COST_FN+fp*COST_FP:.2f}"
print("LR test:", ev(yte, pte_l, t_lr))
print("RF test:", ev(yte, pte_r, t_rf))
print("ORIGINAL stored RF test: thr 0.29 acc 0.5630 prec 0.5475 rec 0.9561 F1 0.6963 ROC 0.7191 PR 0.7432 spec 0.1303 FPR 0.8697 ll 0.6189 br 0.2149 TP 501 FP 414 TN 62 FN 23 cost 39955.22")
