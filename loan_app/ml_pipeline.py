"""
LOAN APPROVAL PREDICTION - FULL ML PIPELINE
============================================
Stage 1: Data Collection      -> CSV ingestion
Stage 2: Data Cleaning         -> nulls, dtypes, duplicates
Stage 3: EDA                   -> histograms, heatmap, box plots
Stage 4: Feature Engineering   -> label encoding, normalization
Stage 5: Model Building        -> Logistic Regression, Decision Tree, Random Forest
Stage 6: Evaluation            -> Accuracy, Precision, Recall, F1, Confusion Matrix
Stage 7: Visualization         -> charts + Power BI-ready export

Run: python ml_pipeline.py
Outputs land in reports/
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

sns.set_theme(style="whitegrid", palette="deep")
REPORTS = "reports"
os.makedirs(REPORTS, exist_ok=True)

# ----------------------------------------------------------------------
# STAGE 1: DATA COLLECTION
# ----------------------------------------------------------------------
print("STAGE 1: Data Collection")
df = pd.read_csv("data.csv")
print(f"  Raw dataset shape: {df.shape}")

# ----------------------------------------------------------------------
# STAGE 2: DATA CLEANING
# ----------------------------------------------------------------------
print("STAGE 2: Data Cleaning")
before = len(df)

df = df.drop_duplicates()                       # remove duplicates
df = df.dropna()                                # drop nulls (none present, kept for robustness)

# fix types
int_cols = ["age", "annual_income", "credit_score", "savings_assets", "current_debt",
            "defaults_on_file", "delinquencies_last_2yrs", "derogatory_marks", "loan_amount"]
float_cols = ["years_employed", "credit_history_years", "interest_rate",
              "debt_to_income_ratio", "loan_to_income_ratio", "payment_to_income_ratio"]
for c in int_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
for c in float_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
df = df.dropna()  # drop any coercion failures

print(f"  Rows before: {before}, after cleaning: {len(df)}")
df.to_csv(os.path.join(REPORTS, "clean_data.csv"), index=False)
print(f"  -> saved {REPORTS}/clean_data.csv")

# ----------------------------------------------------------------------
# STAGE 3: EDA
# ----------------------------------------------------------------------
print("STAGE 3: EDA")

# 3a. Target distribution
plt.figure(figsize=(5, 4))
sns.countplot(x="loan_status", data=df)
plt.title("Loan Status Distribution (0=Rejected, 1=Approved)")
plt.xlabel("Loan Status"); plt.ylabel("Count")
plt.tight_layout(); plt.savefig(f"{REPORTS}/eda_target_distribution.png", dpi=120); plt.close()

# 3b. Histograms of key numeric features
num_features = ["age", "annual_income", "credit_score", "debt_to_income_ratio",
                 "loan_amount", "interest_rate"]
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, col in zip(axes.flat, num_features):
    sns.histplot(df[col], kde=True, ax=ax, color="#2c3e5c")
    ax.set_title(col)
plt.tight_layout(); plt.savefig(f"{REPORTS}/eda_histograms.png", dpi=120); plt.close()

# 3c. Correlation heatmap
plt.figure(figsize=(10, 8))
corr = df[num_features + ["loan_status"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Correlation Heatmap")
plt.tight_layout(); plt.savefig(f"{REPORTS}/eda_heatmap.png", dpi=120); plt.close()

# 3d. Box plots vs target
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ["credit_score", "debt_to_income_ratio", "annual_income"]):
    sns.boxplot(x="loan_status", y=col, data=df, ax=ax)
    ax.set_title(f"{col} by Loan Status")
plt.tight_layout(); plt.savefig(f"{REPORTS}/eda_boxplots.png", dpi=120); plt.close()

print(f"  -> saved 4 EDA charts to {REPORTS}/")

# ----------------------------------------------------------------------
# STAGE 4: FEATURE ENGINEERING
# ----------------------------------------------------------------------
print("STAGE 4: Feature Engineering")

CAT_COLS = ["occupation_status", "product_type", "loan_intent"]
NUM_COLS = ["age", "years_employed", "annual_income", "credit_score", "credit_history_years",
            "savings_assets", "current_debt", "defaults_on_file", "delinquencies_last_2yrs",
            "derogatory_marks", "loan_amount", "interest_rate", "debt_to_income_ratio",
            "loan_to_income_ratio", "payment_to_income_ratio"]

df_fe = df.drop(columns=["customer_id"]).copy()

# Label encode categoricals
encoders = {}
for col in CAT_COLS:
    le = LabelEncoder()
    df_fe[col] = le.fit_transform(df_fe[col])
    encoders[col] = le

X = df_fe[NUM_COLS + CAT_COLS]
y = df_fe["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normalize numeric features
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[NUM_COLS] = scaler.fit_transform(X_train[NUM_COLS])
X_test_scaled[NUM_COLS] = scaler.transform(X_test[NUM_COLS])

print(f"  Encoded categoricals: {CAT_COLS}")
print(f"  Normalized numeric features: {len(NUM_COLS)} columns")
print(f"  Train/Test split: {X_train.shape[0]} / {X_test.shape[0]}")

# ----------------------------------------------------------------------
# STAGE 5: MODEL BUILDING
# ----------------------------------------------------------------------
print("STAGE 5: Model Building")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42),
}

trained = {}
for name, m in models.items():
    m.fit(X_train_scaled, y_train)
    trained[name] = m
    print(f"  Trained: {name}")

# ----------------------------------------------------------------------
# STAGE 6: EVALUATION
# ----------------------------------------------------------------------
print("STAGE 6: Evaluation")

results = []
for name, m in trained.items():
    preds = m.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    results.append({"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1})

    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Rejected", "Approved"], yticklabels=["Rejected", "Approved"])
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel("Actual"); plt.xlabel("Predicted")
    fname = name.lower().replace(" ", "_")
    plt.tight_layout(); plt.savefig(f"{REPORTS}/confusion_matrix_{fname}.png", dpi=120); plt.close()

    print(f"\n  --- {name} ---")
    print(f"  Accuracy: {acc:.3f} | Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1:.3f}")

results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False)
results_df.to_csv(f"{REPORTS}/model_comparison_metrics.csv", index=False)
print(f"\n  -> saved {REPORTS}/model_comparison_metrics.csv")
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]
best_model = trained[best_model_name]
print(f"\n  Best model: {best_model_name}")

# ----------------------------------------------------------------------
# STAGE 7: VISUALIZATION (presentation-ready)
# ----------------------------------------------------------------------
print("STAGE 7: Visualization")

# 7a. Model comparison bar chart
plt.figure(figsize=(8, 5))
melted = results_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
                          var_name="Metric", value_name="Score")
sns.barplot(x="Model", y="Score", hue="Metric", data=melted)
plt.title("Model Comparison: Accuracy / Precision / Recall / F1")
plt.ylim(0, 1); plt.legend(loc="lower right")
plt.tight_layout(); plt.savefig(f"{REPORTS}/model_comparison_chart.png", dpi=120); plt.close()

# 7b. Feature importance (Random Forest, if it's a tree model available)
rf_model = trained["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=NUM_COLS + CAT_COLS)
importances = importances.sort_values(ascending=False).head(10)
plt.figure(figsize=(8, 5))
sns.barplot(x=importances.values, y=importances.index, color="#b8863b")
plt.title("Top 10 Feature Importances (Random Forest)")
plt.xlabel("Importance"); plt.ylabel("")
plt.tight_layout(); plt.savefig(f"{REPORTS}/feature_importance.png", dpi=120); plt.close()

# 7c. Power BI-ready export: predictions + probabilities on test set, plain columns only
export = X_test.copy()
export["actual_status"] = y_test.values
export["predicted_status"] = best_model.predict(X_test_scaled)
export["approval_probability"] = best_model.predict_proba(X_test_scaled)[:, 1]
for col in CAT_COLS:
    export[col] = encoders[col].inverse_transform(export[col])
export.to_csv(f"{REPORTS}/powerbi_export.csv", index=False)

print(f"  -> saved model_comparison_chart.png, feature_importance.png, powerbi_export.csv")

# ----------------------------------------------------------------------
# Save best model + encoders/scaler for the Flask app
# ----------------------------------------------------------------------
os.makedirs("model", exist_ok=True)
joblib.dump(
    {"model": best_model, "scaler": scaler, "encoders": encoders,
     "num_cols": NUM_COLS, "cat_cols": CAT_COLS, "model_name": best_model_name},
    "model/loan_model_v2.pkl"
)
print(f"\nSaved best model ({best_model_name}) -> model/loan_model_v2.pkl")
print("\nPIPELINE COMPLETE. See reports/ for all charts, metrics, and Power BI export.")
