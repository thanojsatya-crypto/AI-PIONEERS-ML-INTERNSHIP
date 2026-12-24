"""Week 3: Unsupervised Learning & Comprehensive Model Evaluation."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine, load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier

OUT = Path(__file__).parent

# --- Part A: Clustering & PCA (Wine Dataset) ---
wine = load_wine()
Xw = StandardScaler().fit_transform(wine.data)
yw = wine.target

ks = list(range(2, 8))
inertias, silhouettes = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(Xw)
    inertias.append(round(float(km.inertia_), 2))
    silhouettes.append(round(float(silhouette_score(Xw, labels)), 4))

km3 = KMeans(n_clusters=3, n_init=10, random_state=42)
km3_labels = km3.fit_predict(Xw)
agg3 = AgglomerativeClustering(n_clusters=3, linkage="ward")
agg3_labels = agg3.fit_predict(Xw)

pca = PCA(n_components=2, random_state=42)
Xw_pca = pca.fit_transform(Xw)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
axes[0].plot(ks, inertias, marker="o", color="#0284c7", linewidth=2)
axes[0].set_title("K-Means Elbow Curve (Wine Dataset)")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia (SSE)")
axes[0].grid(True, alpha=0.3)

sc = axes[1].scatter(Xw_pca[:, 0], Xw_pca[:, 1], c=km3_labels, cmap="viridis", s=35, alpha=0.85)
axes[1].set_title("K-Means (k=3) Clusters in 2D PCA Space")
axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
plt.tight_layout()
plt.savefig(OUT / "kmeans_elbow_pca.png", dpi=150)
plt.close()

# --- Part B: Model Evaluation & Hyperparameter Tuning (Breast Cancer) ---
Xc, yc = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(Xc, yc, test_size=0.2, random_state=42, stratify=yc)

param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [4, 8, None],
}
grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
)
grid.fit(X_tr, y_tr)
best_rf = grid.best_estimator_

cv_scores = cross_val_score(best_rf, X_tr, y_tr, cv=5, scoring="accuracy")
y_pred = best_rf.predict(X_te)
y_prob = best_rf.predict_proba(X_te)[:, 1]
cm = confusion_matrix(y_te, y_pred)
fpr, tpr, _ = roc_curve(y_te, y_prob)
roc_auc = float(auc(fpr, tpr))
report = classification_report(y_te, y_pred, output_dict=True)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
axes[0].imshow(cm, cmap="Blues")
axes[0].set_title("Confusion Matrix (Tuned Random Forest)")
axes[0].set_xticks([0, 1])
axes[0].set_yticks([0, 1])
axes[0].set_xticklabels(["Malignant", "Benign"])
axes[0].set_yticklabels(["Malignant", "Benign"])
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, color="#0f172a")

axes[1].plot(fpr, tpr, color="#16a34a", linewidth=2, label=f"ROC AUC = {roc_auc:.4f}")
axes[1].plot([0, 1], [0, 1], linestyle="--", color="#94a3b8")
axes[1].set_title("ROC Curve (Tuned Random Forest)")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right")
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "confusion_roc.png", dpi=150)
plt.close()

summary = {
    "wine_shape": list(wine.data.shape),
    "pca_explained_variance_2d": round(float(sum(pca.explained_variance_ratio_)), 4),
    "kmeans_silhouettes": dict(zip([str(k) for k in ks], silhouettes)),
    "kmeans_k3_ari": round(float(adjusted_rand_score(yw, km3_labels)), 4),
    "hierarchical_k3_ari": round(float(adjusted_rand_score(yw, agg3_labels)), 4),
    "hierarchical_k3_silhouette": round(float(silhouette_score(Xw, agg3_labels)), 4),
    "best_params": grid.best_params_,
    "best_cv_roc_auc": round(float(grid.best_score_), 4),
    "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
    "cv_accuracy_std": round(float(cv_scores.std()), 4),
    "test_roc_auc": round(roc_auc, 4),
    "test_accuracy": round(float(report["accuracy"]), 4),
    "test_precision_macro": round(float(report["macro avg"]["precision"]), 4),
    "test_recall_macro": round(float(report["macro avg"]["recall"]), 4),
    "test_f1_macro": round(float(report["macro avg"]["f1-score"]), 4),
    "confusion_matrix": cm.tolist(),
}
(OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("Week 3 complete:", json.dumps(summary, indent=2))
