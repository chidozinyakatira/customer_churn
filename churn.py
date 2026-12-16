
import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

con = sqlite3.connect(":memory:")
df.to_sql("telco", con, index=False)
print(pd.read_sql("""
    SELECT Contract, COUNT(*) AS customers,
           ROUND(100.0 * AVG(Churn = 'Yes'), 1) AS churn_pct
    FROM telco GROUP BY Contract ORDER BY churn_pct DESC""", con), "\n")

y = (df.pop("Churn") == "Yes").astype(int)
X = df.drop(columns="customerID")
num = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
cat = [c for c in X.columns if c not in num]
model = make_pipeline(
    make_column_transformer((StandardScaler(), num), (OneHotEncoder(handle_unknown="ignore"), cat)),
    LogisticRegression(max_iter=2000))

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Choose the threshold on training data only: the highest one that still catches 75% of churners
p_cv = cross_val_predict(model, X_tr, y_tr, cv=5, method="predict_proba")[:, 1]
threshold = max(t for t in np.arange(0.05, 0.95, 0.01) if recall_score(y_tr, p_cv >= t) >= 0.75)

p = model.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
print(f"Test customers: {len(y_te)}  ROC-AUC: {roc_auc_score(y_te, p):.3f}")
print(f"Baseline accuracy (predict nobody leaves): {1 - y_te.mean():.1%}")
for t in (0.5, threshold):
    pred = p >= t
    print(f"threshold {t:.2f}: accuracy {accuracy_score(y_te, pred):.1%}, "
          f"recall {recall_score(y_te, pred):.1%}, precision {precision_score(y_te, pred):.1%}, "
          f"flagged {pred.sum()}")

top = np.argsort(p)[::-1][:len(p) // 5]
print(f"Riskiest 20% of customers: {y_te.iloc[top].mean():.1%} churn, "
      f"{y_te.iloc[top].sum() / y_te.sum():.1%} of all churners")
