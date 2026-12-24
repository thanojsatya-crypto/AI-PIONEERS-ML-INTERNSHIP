"""Week 4 Capstone: Train, Evaluate, and Serialize Loan Approval ML Pipeline."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

OUT = Path(__file__).parent
rng = np.random.default_rng(2026)

# Generate realistic loan approval dataset (800 applicants)
n = 800
income = rng.normal(68000, 24000, n).clip(18000, 180000)
credit_score = rng.normal(675, 75, n).clip(420, 850)
loan_amount = rng.normal(22000, 10000, n).clip(3000, 65000)
employment_years = rng.integers(0, 22, n).astype(float)
debt_ratio = rng.uniform(0.05, 0.72, n)

score = (
    0.00004 * income
    + 0.018 * (credit_score - 600)
    - 0.00007 * loan_amount
    + 0.09 * employment_years
    - 4.5 * debt_ratio
    + rng.normal(0, 0.65, n)
)
approved = (score > 1.2).astype(int)

df = pd.DataFrame({
    "annual_income": np.round(income, 0),
    "credit_score": np.round(credit_score, 0),
    "loan_amount": np.round(loan_amount, 0),
    "employment_years": employment_years,
    "debt_to_income": np.round(debt_ratio, 3),
    "approved": approved,
})
df.to_csv(OUT / "loan_applications.csv", index=False)

features = ["annual_income", "credit_score", "loan_amount", "employment_years", "debt_to_income"]
X = df[features]
y = df["approved"]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)),
])
pipeline.fit(X_tr, y_tr)

y_pred = pipeline.predict(X_te)
y_prob = pipeline.predict_proba(X_te)[:, 1]
cm = confusion_matrix(y_te, y_pred)

model_path = OUT / "model.joblib"
joblib.dump(pipeline, model_path)

# Feature importance & confusion matrix chart
importances = pipeline.named_steps["clf"].feature_importances_
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
axes[0].barh(features, importances, color="#0284c7")
axes[0].set_title("Feature Importances (Loan Approval Model)")
axes[0].set_xlabel("Importance")

axes[1].imshow(cm, cmap="Greens")
axes[1].set_title("Test Confusion Matrix")
axes[1].set_xticks([0, 1])
axes[1].set_yticks([0, 1])
axes[1].set_xticklabels(["Rejected", "Approved"])
axes[1].set_yticklabels(["Rejected", "Approved"])
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
for i in range(2):
    for j in range(2):
        axes[1].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, color="#0f172a")
plt.tight_layout()
plt.savefig(OUT / "model_metrics.png", dpi=150)
plt.close()

# Test reloading serialized model for a sample prediction
loaded = joblib.load(model_path)
sample = pd.DataFrame([{
    "annual_income": 85000,
    "credit_score": 740,
    "loan_amount": 18000,
    "employment_years": 6,
    "debt_to_income": 0.22,
}])
sample_pred = int(loaded.predict(sample)[0])
sample_prob = round(float(loaded.predict_proba(sample)[0][1]), 4)

summary = {
    "dataset_rows": int(len(df)),
    "approval_rate": round(float(y.mean()), 4),
    "features": features,
    "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
    "precision": round(float(precision_score(y_te, y_pred)), 4),
    "recall": round(float(recall_score(y_te, y_pred)), 4),
    "f1_score": round(float(f1_score(y_te, y_pred)), 4),
    "roc_auc": round(float(roc_auc_score(y_te, y_prob)), 4),
    "confusion_matrix": cm.tolist(),
    "model_file": model_path.name,
    "model_size_kb": round(model_path.stat().st_size / 1024, 1),
    "sample_input": sample.to_dict(orient="records")[0],
    "sample_prediction": "Approved" if sample_pred == 1 else "Rejected",
    "sample_approval_probability": sample_prob,
}
(OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("Week 4 complete:", json.dumps(summary, indent=2))
