"""Week 1: Python for Machine Learning & Data Preprocessing."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).parent
rng = np.random.default_rng(42)

# 1. Create a realistic sample housing dataset with missing values, duplicates, and outliers
n = 300
area = rng.normal(1600, 450, n).clip(500, 3500)
bedrooms = rng.integers(1, 6, n).astype(float)
age = rng.integers(0, 40, n).astype(float)
location = rng.choice(["Urban", "Suburban", "Rural"], n, p=[0.45, 0.35, 0.20])
noise = rng.normal(0, 25000, n)
price = 50000 + area * 120 + bedrooms * 18000 - age * 1500 + np.where(location == "Urban", 45000, np.where(location == "Suburban", 15000, -10000)) + noise

df_raw = pd.DataFrame({
    "area_sqft": np.round(area, 1),
    "bedrooms": bedrooms,
    "house_age_yrs": age,
    "location": location,
    "price_usd": np.round(price, 2),
})

# Inject missing values, duplicates, and outliers for preprocessing demonstration
for col, count in [("area_sqft", 15), ("bedrooms", 10), ("house_age_yrs", 8), ("location", 12)]:
    idx = rng.choice(n, count, replace=False)
    df_raw.loc[idx, col] = np.nan

df_raw.loc[[5, 25, 100], "area_sqft"] = [8200.0, 7900.0, 9100.0]  # Outliers
df_raw = pd.concat([df_raw, df_raw.iloc[:8]], ignore_index=True)  # 8 duplicates
df_raw.to_csv(OUT / "raw_housing_data.csv", index=False)

raw_shape = df_raw.shape
raw_missing = df_raw.isnull().sum().to_dict()
raw_duplicates = int(df_raw.duplicated().sum())

# 2. Remove duplicates
df = df_raw.drop_duplicates().copy()

# 3. Handle missing values (median for numeric, mode for categorical)
for col in ["area_sqft", "bedrooms", "house_age_yrs"]:
    df[col] = df[col].fillna(df[col].median())
df["location"] = df["location"].fillna(df["location"].mode()[0])

# 4. Clip numeric outliers using the IQR method
outliers_clipped = 0
for col in ["area_sqft", "price_usd"]:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers_clipped += int(((df[col] < lo) | (df[col] > hi)).sum())
    df[col] = df[col].clip(lo, hi)

# 5. Encode categorical variables (One-Hot Encoding)
df_encoded = pd.get_dummies(df, columns=["location"], drop_first=False, dtype=int)

# 6. Normalize numeric features with StandardScaler
scaler = StandardScaler()
num_cols = ["area_sqft", "bedrooms", "house_age_yrs"]
df_scaled = df_encoded.copy()
df_scaled[num_cols] = scaler.fit_transform(df_scaled[num_cols])

# 7. Feature selection via correlation with target
corr = df_scaled.corr(numeric_only=True)["price_usd"].drop("price_usd").sort_values(ascending=False)
selected_features = corr[corr.abs() >= 0.15].index.tolist()
df_scaled.to_csv(OUT / "cleaned_housing_data.csv", index=False)

# Plot 1: EDA Distributions (before vs after outlier clipping)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(df_raw["area_sqft"].dropna(), bins=25, color="#94a3b8", edgecolor="#1e293b")
axes[0].set_title("Raw Area (sqft) — With Outliers")
axes[0].set_xlabel("area_sqft")
axes[0].set_ylabel("Count")

axes[1].hist(df["area_sqft"], bins=25, color="#0284c7", edgecolor="#0f172a")
axes[1].set_title("Cleaned Area (sqft) — Imputed & IQR Clipped")
axes[1].set_xlabel("area_sqft")
axes[1].set_ylabel("Count")
plt.tight_layout()
plt.savefig(OUT / "eda_distributions.png", dpi=150)
plt.close()

# Plot 2: Correlation heatmap
cmat = df_scaled.corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(7, 5.5))
im = ax.imshow(cmat.values, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(cmat.columns)))
ax.set_yticks(range(len(cmat.columns)))
ax.set_xticklabels(cmat.columns, rotation=35, ha="right", fontsize=8)
ax.set_yticklabels(cmat.columns, fontsize=8)
for i in range(len(cmat.columns)):
    for j in range(len(cmat.columns)):
        ax.text(j, i, f"{cmat.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="#0f172a")
fig.colorbar(im, ax=ax)
ax.set_title("Feature Correlation Matrix (Preprocessed Data)")
plt.tight_layout()
plt.savefig(OUT / "correlation_heatmap.png", dpi=150)
plt.close()

summary = {
    "raw_shape": list(raw_shape),
    "cleaned_shape": list(df_scaled.shape),
    "raw_missing": raw_missing,
    "remaining_missing": int(df_scaled.isnull().sum().sum()),
    "duplicates_removed": raw_duplicates,
    "outliers_clipped": outliers_clipped,
    "encoded_columns": list(df_scaled.columns),
    "target_correlations": {k: round(float(v), 4) for k, v in corr.items()},
    "selected_features": selected_features,
    "price_mean": round(float(df["price_usd"].mean()), 2),
    "price_std": round(float(df["price_usd"].std()), 2),
}
(OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("Week 1 complete:", json.dumps(summary, indent=2))
