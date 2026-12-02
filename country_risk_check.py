"""Check Appendix B country-risk FPRs (8.9/26.0/85.2) against other sets/models."""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
tx = pd.read_csv("case_data.csv", encoding="utf-8")
cu = pd.read_excel("personal_data.xlsx", sheet_name=0, engine="openpyxl")
WORD = {"zero":0,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9}
tx["num_prior_fraud_flags"] = pd.to_numeric(tx["num_prior_fraud_flags"].astype(str).str.strip().str.lower().replace(WORD), errors="coerce").fillna(1).astype("int64")
def repair(df, column, min_freq=5):
    counts = df[column].value_counts()
    valid = counts[counts >= min_freq].index.tolist()
    mapping = {}
    for s in counts[counts < min_freq].index.tolist():
        m = [v for v in valid if str(v).lower().startswith(str(s).strip().lower())]
        if len(m) == 1: mapping[s] = m[0]
    df[column] = df[column].replace(mapping)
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
def band_fprs(y_true, preds, crs):
    out = []
    bands = pd.cut(crs, [0,3,6,9], labels=["Low","Med","High"])
    for b in ["Low","Med","High"]:
        m = (bands == b).values
        tn, fp, fn, tp = confusion_matrix(y_true.values[m], preds[m], labels=[0,1]).ravel()
        out.append(fp/(fp+tn))
    return out
for name, probs, yy, crs in [
    ("LR test @0.50", lr.predict_proba(Xte)[:,1], yte, data.loc[y_test.index if False else Xte.index, "country_risk_score"]),
    ("RF test @0.50", rf.predict_proba(Xte)[:,1], yte, data.loc[Xte.index, "country_risk_score"]),
    ("LR val @0.50", lr.predict_proba(Xva)[:,1], yva, data.loc[Xva.index, "country_risk_score"]),
    ("RF val @0.50", rf.predict_proba(Xva)[:,1], yva, data.loc[Xva.index, "country_risk_score"]),
    ("LR test @0.25", lr.predict_proba(Xte)[:,1], yte, data.loc[Xte.index, "country_risk_score"]),
    ("RF test @0.29", rf.predict_proba(Xte)[:,1], yte, data.loc[Xte.index, "country_risk_score"]),
]:
    thr = 0.50 if "@0.50" in name else (0.25 if "@0.25" in name else 0.29)
    f = band_fprs(yy, (probs >= thr).astype(int), crs)
    print(f"{name}: Low FPR {f[0]:.3f} Med {f[1]:.3f} High {f[2]:.3f}")
print("Appendix B target: Low 0.089 Med 0.260 High 0.852")
# band shares and fraud rates on full data
bands = pd.cut(data["country_risk_score"], [0,3,6,9], labels=["Low","Med","High"])
print("Full-data band shares:", {b: round(float((bands==b).mean()),3) for b in ["Low","Med","High"]})
print("Full-data fraud rate by band:", {b: round(float(y[bands==b].mean()),3) for b in ["Low","Med","High"]})
