"""Week 2: Supervised Machine Learning Models (Regression & Classification)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

OUT = Path(__file__).parent

# --- Part A: Regression (Diabetes dataset) ---
Xr, yr = load_diabetes(return_X_y=True)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.2, random_state=42)

reg_models = {
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Decision Tree Regressor": DecisionTreeRegressor(max_depth=5, random_state=42),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=150, random_state=42),
}
reg_results = {}
for name, model in reg_models.items():
    model.fit(Xr_tr, yr_tr)
    pred = model.predict(Xr_te)
    reg_results[name] = {
        "MAE": round(float(mean_absolute_error(yr_te, pred)), 2),
        "RMSE": round(float(root_mean_squared_error(yr_te, pred)), 2),
        "R2": round(float(r2_score(yr_te, pred)), 4),
    }

# Plot Regression Comparison
fig, ax = plt.subplots(figsize=(7, 4))
names = list(reg_results.keys())
r2s = [reg_results[k]["R2"] for k in names]
bars = ax.bar(names, r2s, color=["#0284c7", "#f59e0b", "#16a34a"])
ax.set_ylim(0, 0.7)
ax.set_ylabel("R² Score (higher is better)")
ax.set_title("Regression Model Comparison (Diabetes Dataset)")
for bar, val in zip(bars, r2s):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", fontsize=9)
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(OUT / "regression_comparison.png", dpi=150)
plt.close()

# --- Part B: Classification (Breast Cancer dataset) ---
Xc, yc = load_breast_cancer(return_X_y=True)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.2, random_state=42, stratify=yc)

clf_models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42)),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
    "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
}
clf_results = {}
for name, model in clf_models.items():
    model.fit(Xc_tr, yc_tr)
    pred = model.predict(Xc_te)
    clf_results[name] = {
        "Accuracy": round(float(accuracy_score(yc_te, pred)), 4),
        "Precision": round(float(precision_score(yc_te, pred)), 4),
        "Recall": round(float(recall_score(yc_te, pred)), 4),
        "F1": round(float(f1_score(yc_te, pred)), 4),
    }

# Plot Classification Comparison
fig, ax = plt.subplots(figsize=(8, 4.2))
cnames = list(clf_results.keys())
x = np.arange(len(cnames))
w = 0.2
for idx, metric in enumerate(["Accuracy", "Precision", "Recall", "F1"]):
    vals = [clf_results[k][metric] for k in cnames]
    ax.bar(x + (idx - 1.5) * w, vals, width=w, label=metric)
ax.set_xticks(x)
ax.set_xticklabels(cnames, rotation=15, ha="right")
ax.set_ylim(0.85, 1.02)
ax.set_ylabel("Score")
ax.set_title("Classification Model Comparison (Breast Cancer Dataset)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUT / "classification_comparison.png", dpi=150)
plt.close()

summary = {
    "regression_dataset_shape": list(Xr.shape),
    "classification_dataset_shape": list(Xc.shape),
    "regression_results": reg_results,
    "classification_results": clf_results,
    "best_regressor": max(reg_results, key=lambda k: reg_results[k]["R2"]),
    "best_classifier": max(clf_results, key=lambda k: clf_results[k]["F1"]),
}
(OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("Week 2 complete:", json.dumps(summary, indent=2))
