"""Step 2: preprocess, train, tune, and evaluate Logistic Regression and Random Forest."""
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import DATA_PATH, RESULTS, SEED, TEST_SIZE

QUICK = "--quick" in sys.argv  # smaller grids, same pipeline
RESULTS.mkdir(exist_ok=True)

# ---- Load and clean ----
df = pd.read_csv(DATA_PATH)
y = (df["Attrition"] == "Yes").astype(int)
# Drop the target, constant columns, and the ID column (no predictive meaning)
X = df.drop(columns=["Attrition", "EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"])

cat_cols = X.select_dtypes(exclude="number").columns.tolist()
num_cols = X.select_dtypes(include="number").columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)

# Preprocessing is fit on the training set only (inside the pipeline) to avoid leakage
prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        {"clf__C": [0.01, 0.1, 1]} if QUICK else {"clf__C": [0.001, 0.01, 0.1, 1, 10]},
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1),
        {"clf__n_estimators": [200], "clf__max_depth": [5, 10]} if QUICK else
        {"clf__n_estimators": [200, 500], "clf__max_depth": [5, 10, None],
         "clf__min_samples_leaf": [1, 5]},
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows, fitted = [], {}
for name, (clf, grid) in models.items():
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=1).fit(X_train, y_train)
    best = search.best_estimator_
    proba = best.predict_proba(X_test)[:, 1]
    pred = best.predict(X_test)  # default 0.5 threshold; class_weight handles imbalance
    rows.append({
        "model": name,
        "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
        "cv_roc_auc": round(float(search.best_score_), 3),
        "test_roc_auc": round(roc_auc_score(y_test, proba), 3),
        "precision": round(precision_score(y_test, pred), 3),
        "recall": round(recall_score(y_test, pred), 3),
        "f1": round(f1_score(y_test, pred), 3),
    })
    fitted[name] = (best, pred)
    print(rows[-1])

metrics = pd.DataFrame(rows)
metrics.to_csv(RESULTS / "model_metrics.csv", index=False)
print(metrics.to_string(index=False))

# ---- Figures ----
fig, ax = plt.subplots(figsize=(6, 5))
for name, (best, _) in fitted.items():
    RocCurveDisplay.from_estimator(best, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_title("ROC curves (test set)")
plt.tight_layout(); plt.savefig(RESULTS / "roc_curves.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, (_, pred)) in zip(axes, fitted.items()):
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Stay", "Leave"],
                                            ax=ax, colorbar=False)
    ax.set_title(name)
plt.tight_layout(); plt.savefig(RESULTS / "confusion_matrices.png", dpi=150); plt.close()

# ---- Strongest predictors: permutation importance on the test set (Random Forest) ----
rf, _ = fitted["Random Forest"]
perm = permutation_importance(rf, X_test, y_test, scoring="roc_auc",
                              n_repeats=10 if not QUICK else 5, random_state=SEED, n_jobs=1)
imp = (pd.Series(perm.importances_mean, index=X_test.columns)
       .sort_values(ascending=False).head(10))
imp.round(4).to_csv(RESULTS / "top_predictors.csv", header=["importance"])
fig, ax = plt.subplots(figsize=(7, 5))
imp[::-1].plot.barh(ax=ax, color="#1f7a63")
ax.set_xlabel("Drop in ROC-AUC when shuffled")
ax.set_title("Top 10 predictors of attrition (Random Forest)")
plt.tight_layout(); plt.savefig(RESULTS / "top_predictors.png", dpi=150); plt.close()
print("Top predictors:\n", imp.round(4).to_string())
