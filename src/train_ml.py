#!/usr/bin/env python3
"""Clinical/lifestyle ML for Lung Cancer Detection System.
Dataset: ungated HF mirror edcelbogs/lung-cancer-classification (1000 rows).
No raw data is written to deliverables (license unstated). Script re-downloads.
"""
import json, hashlib, io, urllib.request, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold, GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"; OUT.mkdir(exist_ok=True)
MODELS = BASE / "models"; MODELS.mkdir(exist_ok=True)
SEED = 42
URL = "https://huggingface.co/datasets/edcelbogs/lung-cancer-classification/resolve/main/data/train-00000-of-00001.parquet"
LABELS = ["Low", "Medium", "High"]  # 0,1,2

def savefig(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)

def clean(obj):
    if isinstance(obj, dict): return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, (np.bool_,)): return bool(obj)
    return obj

# ---------- Load ----------
print("Downloading", URL)
raw = urllib.request.urlopen(URL, timeout=60).read()
sha = hashlib.sha256(raw).hexdigest()
df = pd.read_parquet(io.BytesIO(raw))
print(df.shape); print(df.head(3).to_string()); print(df["Level"].value_counts().sort_index())
features = [c for c in df.columns if c != "Level"]
assert len(features) == 23, features
assert set(df["Level"].unique()) <= {0, 1, 2}
y = df["Level"].astype(int); X = df[features].copy()
target_dist = {LABELS[k]: int(v) for k, v in y.value_counts().sort_index().items()}
dup_rows = int(df.duplicated().sum())
dup_feat = int(X.duplicated().sum())
# feature-identical rows with conflicting labels
conflict = int((df.groupby(features)["Level"].nunique() > 1).sum())

# ---------- EDA ----------
eda = {
    "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1]), "features": 23},
    "features": features, "target": "Level", "target_labels": {"0": "Low", "1": "Medium", "2": "High"},
    "target_distribution": target_dist,
    "target_distribution_pct": {k: round(v/len(df)*100, 2) for k, v in target_dist.items()},
    "missing_values_total": int(df.isna().sum().sum()),
    "missing_by_column": {c: int(df[c].isna().sum()) for c in df.columns},
    "duplicate_full_rows": dup_rows, "duplicate_feature_rows": dup_feat, "unique_rows": int(len(df)-dup_rows),
    "feature_identical_groups_with_conflicting_labels": conflict,
    "dtypes": {c: str(df[c].dtype) for c in df.columns},
    "describe": df[features].describe().round(4).to_dict(),
    "value_counts_gender": {str(k): int(v) for k, v in df["Gender"].value_counts().sort_index().items()},
    "gender_by_level": pd.crosstab(df["Gender"], df["Level"].map(lambda i: LABELS[i])).to_dict(),
    "mean_by_level": {}, "median_by_level": {}, "std_by_level": {},
    "correlation_with_level_ordinal": {},
}
for lvl, name in enumerate(LABELS):
    sub = df[y == lvl][features]
    eda["mean_by_level"][name] = sub.mean().round(4).to_dict()
    eda["median_by_level"][name] = sub.median().round(4).to_dict()
    eda["std_by_level"][name] = sub.std().round(4).to_dict()
corr = df[features + ["Level"]].corr(numeric_only=True)
eda["correlation_with_level_ordinal"] = corr["Level"].drop("Level").sort_values(key=abs, ascending=False).round(4).to_dict()
# feature-vs-target summary CSV (summary stats only)
rows = []
for f in features:
    r = {"feature": f, "min": df[f].min(), "max": df[f].max(), "mean": round(df[f].mean(),4),
         "median": df[f].median(), "std": round(df[f].std(),4),
         "corr_with_level": round(corr.loc[f, "Level"], 4)}
    for lvl, name in enumerate(LABELS):
        r[f"mean_{name}"] = round(df.loc[y==lvl, f].mean(), 4)
        r[f"median_{name}"] = df.loc[y==lvl, f].median()
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT/"feature_vs_target_summary.csv", index=False)
corr.round(4).to_csv(OUT/"correlation_matrix.csv")

# charts: target distribution
fig, ax = plt.subplots(figsize=(6,4))
vals = [target_dist[l] for l in LABELS]
bars = ax.bar(LABELS, vals, color=["#4C9F70","#E8A838","#C0392B"])
for b,v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+8, f"{v}\n({v/len(df)*100:.1f}%)", ha="center")
ax.set_ylim(0, max(vals)*1.18); ax.set_ylabel("Records"); ax.set_xlabel("Level")
ax.set_title("Target distribution (n=1,000)"); fig.tight_layout(); savefig(fig, "target_distribution")

# correlation heatmap
fig, ax = plt.subplots(figsize=(13,11))
sns.heatmap(corr, annot=False, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax,
            cbar_kws={"label":"Pearson r"})
ax.set_title("Correlation heatmap — 23 features + Level (ordinal Low=0, Medium=1, High=2)")
fig.tight_layout(); savefig(fig, "correlation_heatmap")

# correlation with target bar
s = corr["Level"].drop("Level").sort_values()
fig, ax = plt.subplots(figsize=(8,7))
ax.barh(s.index, s.values, color=np.where(s.values>=0, "#C0392B", "#2471A3"))
ax.axvline(0, color="black", lw=0.8); ax.set_xlabel("Pearson r with Level (ordinal)")
ax.set_title("Feature correlation with Level"); fig.tight_layout(); savefig(fig, "correlation_with_target")

# ---------- Split + pipelines ----------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)
print("train", X_train.shape, y_train.value_counts().sort_index().to_dict())
print("test", X_test.shape, y_test.value_counts().sort_index().to_dict())

def make_pipeline(model):
    # Gender is the only binary/categorical code (values in data: check schema); rest ordinal/continuous.
    pre = ColumnTransformer([
        ("gender", OneHotEncoder(handle_unknown="ignore"), ["Gender"]),
        ("num", StandardScaler(), [c for c in features if c != "Gender"]),
    ])
    return Pipeline([("preprocess", pre), ("model", model)])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
searches = {
    "logistic_regression": GridSearchCV(
        make_pipeline(LogisticRegression(max_iter=1000, solver="lbfgs", random_state=SEED)),
        {"model__C": [0.01,0.1,1,10,100], "model__class_weight": [None,"balanced"]},
        cv=cv, scoring="f1_macro", n_jobs=-1),
    "svm": GridSearchCV(
        make_pipeline(SVC(kernel="rbf", probability=True, random_state=SEED)),
        {"model__C": [0.1,1,10,100], "model__gamma": ["scale",0.01,0.1,1],
         "model__class_weight": [None,"balanced"]},
        cv=cv, scoring="f1_macro", n_jobs=-1),
    "random_forest": RandomizedSearchCV(
        make_pipeline(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
        {"model__max_depth": [None,5,10,20], "model__min_samples_split": [2,5,10],
         "model__min_samples_leaf": [1,2,4], "model__max_features": ["sqrt","log2",None],
         "model__class_weight": [None,"balanced","balanced_subsample"]},
        n_iter=40, cv=cv, scoring="f1_macro", random_state=SEED, n_jobs=-1),
}

results = {}
for name, search in searches.items():
    print(f"\n=== {name} ===")
    search.fit(X_train, y_train)
    best = search.best_estimator_
    pred = best.predict(X_test)
    p_mac, r_mac, f_mac, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
    rep = classification_report(y_test, pred, target_names=LABELS, output_dict=True, zero_division=0)
    pd.DataFrame(rep).transpose().round(4).to_csv(OUT/f"classification_report_{name}.csv")
    cm = confusion_matrix(y_test, pred, labels=[0,1,2])
    fig, ax = plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix — {name} (held-out test, n={len(y_test)})")
    fig.tight_layout(); savefig(fig, f"confusion_matrix_{name}")
    joblib.dump(best, MODELS/f"{name}.joblib")
    results[name] = {
        "best_params": {k.replace("model__",""): str(v) for k,v in search.best_params_.items()},
        "cv_best_f1_macro": float(search.best_score_),
        "cv_folds_f1_macro": [float(search.cv_results_[f"split{i}_test_score"][search.best_index_]) for i in range(5)],
        "test": {"accuracy": float(accuracy_score(y_test,pred)),
                 "precision_macro": float(p_mac), "recall_macro": float(r_mac), "f1_macro": float(f_mac),
                 "precision_weighted": float(p_w), "recall_weighted": float(r_w), "f1_weighted": float(f_w),
                 "per_class": {LABELS[i]: {k: float(rep[LABELS[i]][k]) for k in ("precision","recall","f1-score","support")} for i in range(3)},
                 "confusion_matrix_labels": LABELS, "confusion_matrix": cm.tolist()},
        "model_file": f"{name}.joblib",
    }
    print(name, "best", search.best_params_, "CV f1_macro", round(search.best_score_,4),
          "test acc", round(results[name]["test"]["accuracy"],4), "f1_macro", round(f_mac,4))
    print(classification_report(y_test, pred, target_names=LABELS, zero_division=0))

# ---------- Feature importance / coefficients ----------
# Transformed feature names
rf = joblib.load(OUT/"random_forest.joblib"); lr = joblib.load(OUT/"logistic_regression.joblib"); svm = joblib.load(OUT/"svm.joblib")
ohe_names = list(rf.named_steps["preprocess"].named_transformers_["gender"].get_feature_names_out(["Gender"]))
trans_names = ohe_names + [c for c in features if c != "Gender"]
rf_imp = pd.Series(rf.named_steps["model"].feature_importances_, index=trans_names).sort_values(ascending=False)
lr_coef = pd.DataFrame(lr.named_steps["model"].coef_, index=LABELS, columns=trans_names)
lr_mean_abs = lr_coef.abs().mean().sort_values(ascending=False)
perm = permutation_importance(svm, X_test, y_test, n_repeats=10, random_state=SEED, scoring="f1_macro", n_jobs=-1)
perm_s = pd.Series(perm.importances_mean, index=features).sort_values(ascending=False)
imp_df = pd.DataFrame({"random_forest_impurity": rf_imp, "logreg_mean_abs_coef": lr_mean_abs})
imp_df.to_csv(OUT/"feature_importance.csv")
perm_s.rename("svm_permutation_f1macro_drop_test").to_csv(OUT/"svm_permutation_importance.csv")

fig, axes = plt.subplots(1, 3, figsize=(18,7))
rf_imp.head(15)[::-1].plot.barh(ax=axes[0], color="#2471A3"); axes[0].set_title("Random Forest\nimpurity importance (top 15)")
lr_mean_abs.head(15)[::-1].plot.barh(ax=axes[1], color="#4C9F70"); axes[1].set_title("Logistic Regression\nmean |coefficient| (top 15)")
perm_s.head(15)[::-1].plot.barh(ax=axes[2], color="#C0392B"); axes[2].set_title("SVM permutation importance\n(test F1-macro drop, top 15)")
fig.tight_layout(); savefig(fig, "feature_importance")

# LR coefficients per class heatmap-ish bar for High vs Low
fig, ax = plt.subplots(figsize=(9,7))
diff = (lr_coef.loc["High"] - lr_coef.loc["Low"]).sort_values()
ax.barh(diff.index, diff.values, color=np.where(diff.values>=0,"#C0392B","#2471A3"))
ax.axvline(0,color="black",lw=0.8); ax.set_xlabel("LR coefficient difference (High − Low), scaled features")
ax.set_title("Logistic Regression coefficients: High vs Low"); fig.tight_layout(); savefig(fig, "logreg_coefficients")

# ---------- Leakage / ablation (CV on TRAIN only) ----------
symptoms = ["Chest_Pain","Coughing_of_Blood","Fatigue","Weight_Loss","Shortness_of_Breath",
            "Wheezing","Swallowing_Difficulty","Clubbing_of_Finger_Nails","Frequent_Cold","Dry_Cough","Snoring"]
risk = [c for c in features if c not in symptoms]
def ablation(cols):
    pre = ColumnTransformer([
        ("gender", OneHotEncoder(handle_unknown="ignore"), ["Gender"] if "Gender" in cols else []),
        ("num", StandardScaler(), [c for c in cols if c != "Gender"])], remainder="drop")
    pipe = Pipeline([("preprocess", pre), ("model", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))])
    sc = cross_val_score(pipe, X_train[cols], y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
    return {"features": cols, "cv_f1_macro_mean": float(sc.mean()), "cv_f1_macro_std": float(sc.std())}
abl = {"all_23": ablation(features), "risk_lifestyle_only": ablation(risk), "symptoms_only": ablation(symptoms)}
print("ablation", json.dumps(abl, indent=1)[:1200])

# ---------- Honest evaluation: duplicates ----------
# Only 152 unique patterns among 1000 rows; random split leaks exact twins.
train_patterns = set(map(tuple, X_train.values))
overlap = int(sum(tuple(r) in train_patterns for r in X_test.values))
uniq = df.drop_duplicates().reset_index(drop=True)
Xu, yu = uniq[features], uniq["Level"].astype(int)
Xu_tr, Xu_te, yu_tr, yu_te = train_test_split(Xu, yu, test_size=0.20, random_state=SEED, stratify=yu)
groups = df.groupby(features, sort=False).ngroup()
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
dedup_eval = {
  "unique_rows": int(len(uniq)),
  "unique_by_level": {LABELS[k]: int(v) for k, v in yu.value_counts().sort_index().items()},
  "test_rows_with_exact_twin_in_train_specified_split": overlap,
  "test_rows_total_specified_split": int(len(X_test)),
  "deduplicated_split": {"train_rows": int(len(Xu_tr)), "test_rows": int(len(Xu_te)),
    "test_distribution": {LABELS[k]: int(v) for k, v in yu_te.value_counts().sort_index().items()},
    "note": "Same best hyperparameters (tuned on specified split), refit on deduplicated train only. Small test n - treat as indicative."},
  "models": {},
}
for name, search in searches.items():
    est = clone(search.best_estimator_); est.fit(Xu_tr, yu_tr); pred = est.predict(Xu_te)
    p_mac, r_mac, f_mac, _ = precision_recall_fscore_support(yu_te, pred, average="macro", zero_division=0)
    gcv = cross_val_score(clone(search.best_estimator_), X, y, cv=sgkf, groups=groups, scoring="f1_macro", n_jobs=-1)
    gcv_acc = cross_val_score(clone(search.best_estimator_), X, y, cv=sgkf, groups=groups, scoring="accuracy", n_jobs=-1)
    dedup_eval["models"][name] = {
      "deduplicated_test": {"accuracy": float(accuracy_score(yu_te, pred)),
        "precision_macro": float(p_mac), "recall_macro": float(r_mac), "f1_macro": float(f_mac),
        "confusion_matrix": confusion_matrix(yu_te, pred, labels=[0,1,2]).tolist()},
      "stratified_group_kfold_by_pattern_full_data": {
        "f1_macro_mean": float(gcv.mean()), "f1_macro_std": float(gcv.std()), "f1_macro_folds": [float(v) for v in gcv],
        "accuracy_mean": float(gcv_acc.mean()), "accuracy_std": float(gcv_acc.std())}}
    print("DEDUP", name, dedup_eval["models"][name])

# ---------- Schema ----------
pretty = {c: c.replace("_"," ") for c in features}
schema = {"target": {"name":"Level","labels":{"0":"Low","1":"Medium","2":"High"}},
          "feature_order": features, "features": []}
for c in features:
    vals = sorted(df[c].unique().tolist())
    if c == "Gender":
        schema["features"].append({"name":c,"label":"Gender","type":"categorical",
            "categories":vals,"category_labels":{str(v): ("Male" if v==1 else "Female" if v==2 else str(v)) for v in vals},
            "note":"HF card says 0/1 but data values are as listed; original Kaggle coding 1=Male, 2=Female. Verify before labelling in UI if values differ.",
            "default": int(df[c].mode()[0])})
    elif c == "Age":
        schema["features"].append({"name":c,"label":"Age (years)","type":"integer",
            "min":int(df[c].min()),"max":int(df[c].max()),"default":int(df[c].median())})
    else:
        schema["features"].append({"name":c,"label":pretty[c],"type":"ordinal_integer",
            "min":int(df[c].min()),"max":int(df[c].max()),"values":vals,
            "default":int(df[c].median()),
            "note":"Ordinal severity/exposure score as in source data (higher = more severe/exposed; Balanced_Diet higher = better diet)."})
(OUT/"feature_schema.json").write_text(json.dumps(clean(schema), indent=2))

# ---------- Metrics JSON ----------
metrics = {
    "dataset": {
        "source": "Hugging Face ungated mirror: edcelbogs/lung-cancer-classification",
        "url": "https://huggingface.co/datasets/edcelbogs/lung-cancer-classification",
        "file_used": "data/train-00000-of-00001.parquet",
        "parquet_sha256": sha,
        "note_on_splits": "HF train and test parquet files are byte-identical (same LFS oid 0f90e605...); only one copy (1,000 rows) was used and re-split locally. Using both would leak.",
        "provenance": "Mirror of the widely circulated Kaggle 'Cancer Patient Data Sets' (1,000 records, Patient Id dropped, spaces->underscores in column names). Original collection method/author not documented on HF card.",
        "license": "No license stated on HF dataset card (no license tag/front-matter). Treat as license-unclear: do NOT redistribute raw data; ship only summary stats, charts and trained models, and credit source. Educational/research use stated on card.",
        "shape": {"rows": int(len(df)), "features": 23, "target": "Level"},
        "feature_list": features,
        "target_distribution": target_dist,
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_full_rows": dup_rows, "duplicate_feature_rows": dup_feat, "unique_rows": int(len(df)-dup_rows),
    },
    "split": {"method":"stratified train_test_split","test_size":0.20,"random_state":SEED,
              "train_rows":int(len(X_train)),"test_rows":int(len(X_test)),
              "train_distribution":{LABELS[k]:int(v) for k,v in y_train.value_counts().sort_index().items()},
              "test_distribution":{LABELS[k]:int(v) for k,v in y_test.value_counts().sort_index().items()}},
    "preprocessing": "sklearn Pipeline: Gender one-hot (handle_unknown=ignore), other 22 numeric/ordinal features StandardScaler. Fitted inside CV folds / on train only — no leakage.",
    "tuning": "5-fold StratifiedKFold (shuffle, seed 42) on train only, scoring=f1_macro. LR & SVM GridSearchCV; RF RandomizedSearchCV (40 iters).",
    "models": results,
    "ablation_cv_train_only_random_forest": abl,
    "honest_deduplicated_evaluation": dedup_eval,
    "leakage_notes": [
        "No single feature is a near-perfect proxy for Level (max |r| with ordinal Level in eda_summary.json); check correlation_with_level_ordinal.",
        "Symptom features (coughing blood, chest pain, weight loss, breathlessness...) are consequences/manifestations, so the model classifies current severity level rather than predicting future risk from lifestyle alone — see ablation: symptoms-only vs risk/lifestyle-only CV.",
        "CRITICAL duplicate leakage: only 152 unique rows among 1,000 (848 duplicates); 184/200 specified-split test rows have an exact feature twin in train, so 100% test/CV scores are inflated and must not be presented as generalization. See honest_deduplicated_evaluation (deduplicated split + StratifiedGroupKFold by pattern).",
        "Dataset appears synthetic/ordinal-scored (e.g. Balanced_Diet positively correlates with Level, r=0.71 - clinically counterintuitive); no external/clinical validation. Not for medical use.",
        "HF train/test files identical — avoided double-counting/leakage by using one copy.",
    ],
}
(OUT/"ml_metrics.json").write_text(json.dumps(clean(metrics), indent=2))
(OUT/"eda_summary.json").write_text(json.dumps(clean(eda), indent=2))

# ---------- Verify reload ----------
print("\n=== VERIFY reload ===")
for name in results:
    m = joblib.load(OUT/f"{name}.joblib")
    pred = m.predict(X_test)
    acc = accuracy_score(y_test, pred)
    assert abs(acc - results[name]["test"]["accuracy"]) < 1e-9, (name, acc)
    proba = m.predict_proba(X_test[:3]) if hasattr(m, "predict_proba") else None
    print(name, "reloaded test acc", round(acc,4), "classes", list(m.classes_),
          "proba row0", None if proba is None else np.round(proba[0],3).tolist(),
          "size_kb", round((OUT/f"{name}.joblib").stat().st_size/1024,1))
print("DONE")
