import json, warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score, f1_score
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier, AdaBoostClassifier
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# 1. Load data
df = pd.read_csv("data/my_satellite_features_snapshot.csv")
print("=== DATASET AUDIT ===")
print("Shape:", df.shape)
print("Overall class counts:\n", df["has_landslide"].value_counts(dropna=False))
print(f"Overall positive rate: {df['has_landslide'].mean():.4f}")

if "region" in df.columns:
    reg_stats = df.groupby("region")["has_landslide"].agg(["count", "sum", "mean"])
    reg_stats.columns = ["n_samples", "n_pos", "pos_rate"]
    print("\n=== PER-REGION COUNTS & PREVALENCE ===")
    print(reg_stats.to_string())
    reg_stats.to_csv("results/audit_region_prevalence.csv")
else:
    raise ValueError("No 'region' column found—check column names: " + str(list(df.columns)))

# Load feature list (and drop pct_cloud to avoid acquisition-artifact leakage)
with open("models/best_model_feature_columns.json") as f:
    feat_cols = json.load(f)
feat_cols_clean = [c for c in feat_cols if c in df.columns and c != "pct_cloud"]
print(f"\nUsing {len(feat_cols_clean)} features (dropped pct_cloud): {feat_cols_clean}")

X = df[feat_cols_clean].fillna(df[feat_cols_clean].median(numeric_only=True)).values
y = df["has_landslide"].astype(int).values
groups = df["region"].values

# Slope-only feature subset
slope_cols = [c for c in ["avg_slope", "max_slope", "std_slope"] if c in df.columns]
X_slope = df[slope_cols].fillna(df[slope_cols].median(numeric_only=True)).values

def make_models():
    return {
        "Majority Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        "Naive Bayes": Pipeline([("sc", StandardScaler()), ("clf", GaussianNB())]),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier())]),
        "SVM (RBF)": Pipeline([("sc", StandardScaler()), ("clf", SVC(probability=True, random_state=42))]),
        "MLP Neural Net": Pipeline([("sc", StandardScaler()), ("clf", MLPClassifier(max_iter=500, random_state=42))]),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
    }

def eval_split(model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    yp = model.predict(X_te)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X_te)[:, 1]
        auc = roc_auc_score(y_te, prob) if len(np.unique(y_te)) > 1 else np.nan
    else:
        auc = np.nan
    return {
        "acc": accuracy_score(y_te, yp),
        "bacc": balanced_accuracy_score(y_te, yp),
        "mcc": matthews_corrcoef(y_te, yp),
        "f1": f1_score(y_te, yp, zero_division=0),
        "auc": auc,
        "pred_pos_rate": yp.mean(),
    }

# 2. Repeated 5x5 Stratified CV (all 12 models + baselines)
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
cv_rows = []
for name, model in make_models().items():
    scores = [eval_split(model, X[tr], y[tr], X[te], y[te]) for tr, te in rskf.split(X, y)]
    sdf = pd.DataFrame(scores)
    cv_rows.append({
        "Model": name,
        "CV_Acc": f"{sdf['acc'].mean():.3f} ± {sdf['acc'].std():.3f}",
        "CV_BAcc": f"{sdf['bacc'].mean():.3f} ± {sdf['bacc'].std():.3f}",
        "CV_MCC": f"{sdf['mcc'].mean():.3f} ± {sdf['mcc'].std():.3f}",
        "CV_AUC": f"{sdf['auc'].mean():.3f} ± {sdf['auc'].std():.3f}",
        "PredPosRate": f"{sdf['pred_pos_rate'].mean():.3f}",
    })

# Add Slope-only baseline (RF on slope features only)
slope_scores = [eval_split(RandomForestClassifier(n_estimators=200, random_state=42), X_slope[tr], y[tr], X_slope[te], y[te]) for tr, te in rskf.split(X_slope, y)]
sdf = pd.DataFrame(slope_scores)
cv_rows.append({
    "Model": f"Slope-Only RF ({','.join(slope_cols)})",
    "CV_Acc": f"{sdf['acc'].mean():.3f} ± {sdf['acc'].std():.3f}",
    "CV_BAcc": f"{sdf['bacc'].mean():.3f} ± {sdf['bacc'].std():.3f}",
    "CV_MCC": f"{sdf['mcc'].mean():.3f} ± {sdf['mcc'].std():.3f}",
    "CV_AUC": f"{sdf['auc'].mean():.3f} ± {sdf['auc'].std():.3f}",
    "PredPosRate": f"{sdf['pred_pos_rate'].mean():.3f}",
})

cv_df = pd.DataFrame(cv_rows)
cv_df.to_csv("results/paper_repeated_cv_all12.csv", index=False)
print("\n=== 5x5 REPEATED STRATIFIED CV ===")
print(cv_df.to_string(index=False))

# 3. Full 6-Region Leave-One-Region-Out (all 12 models + baselines)
logo = LeaveOneGroupOut()
loro_detail = []
for name, model in make_models().items():
    for tr, te in logo.split(X, y, groups):
        reg = groups[te][0]
        res = eval_split(model, X[tr], y[tr], X[te], y[te])
        res.update({"Model": name, "Region": reg, "Region_PosRate": y[te].mean()})
        loro_detail.append(res)

# Slope-only LORO
for tr, te in logo.split(X_slope, y, groups):
    reg = groups[te][0]
    res = eval_split(RandomForestClassifier(n_estimators=200, random_state=42), X_slope[tr], y[tr], X_slope[te], y[te])
    res.update({"Model": f"Slope-Only RF ({','.join(slope_cols)})", "Region": reg, "Region_PosRate": y[te].mean()})
    loro_detail.append(res)

loro_df = pd.DataFrame(loro_detail)
loro_df.to_csv("results/paper_loro_per_region_all12.csv", index=False)

loro_summary = loro_df.groupby("Model").agg(
    LORO_Acc_Mean=("acc", "mean"), LORO_Acc_Std=("acc", "std"),
    LORO_BAcc_Mean=("bacc", "mean"), LORO_BAcc_Std=("bacc", "std"),
    LORO_MCC_Mean=("mcc", "mean"), LORO_MCC_Std=("mcc", "std"),
    LORO_AUC_Mean=("auc", "mean"), LORO_AUC_Std=("auc", "std"),
    PredPosRate=("pred_pos_rate", "mean"),
).reset_index().sort_values("LORO_BAcc_Mean", ascending=False)

loro_summary.to_csv("results/paper_loro_summary_all12.csv", index=False)
print("\n=== 6-REGION LORO SUMMARY (SORTED BY BALANCED ACCURACY) ===")
print(loro_summary.round(3).to_string(index=False))