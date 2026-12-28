"""DS540 Term Project - Bank Marketing
Algorithm: Logistic Regression (4 configurations)
Target: y = did the client subscribe to a term deposit (yes/no)?
Run:  python logistic-regression/main.py dataset/bank-additional-full.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save figures to files
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1) Load the data
path = sys.argv[1] if len(sys.argv) > 1 else "dataset/bank-additional-full.csv"
df = pd.read_csv(path, sep=None, engine="python")   # detects ; or ,
print("Shape:", df.shape)
print(df.dtypes)

# 2) Explore
print("Missing values:", int(df.isna().sum().sum()))
print("Duplicated rows:", int(df.duplicated().sum()))
print(df["y"].value_counts(normalize=True))
print(df.describe())

# 3) Visualization
HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=150)
    plt.close()

df["y"].value_counts().plot(kind="bar", title="Target distribution")
save("fig_target.png")
df["age"].plot(kind="hist", bins=30, title="Age distribution")
save("fig_age.png")
for col in ["job", "month", "poutcome", "loan", "default"]:
    if col in df.columns:
        rate = df.groupby(col)["y"].apply(lambda s: (s == "yes").mean()).sort_values()
        rate.plot(kind="barh", title=f"Subscription rate by {col}")
        save(f"fig_rate_{col}.png")

# 4) Pre-processing
df = df.drop_duplicates()
# 'duration' is known only after the call ends, so using it would leak the answer
df = df.drop(columns=["duration"], errors="ignore")
# pdays = 999 means the client was never contacted before
if "pdays" in df.columns and (df["pdays"] == 999).any():
    df["contacted_before"] = (df["pdays"] != 999).astype(int)
    df = df.drop(columns=["pdays"])

X = df.drop(columns=["y"])
y = (df["y"] == "yes").astype(int)          # yes = 1, no = 0

num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]
prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)

# 5) Models: one baseline and four Logistic Regression configurations
#    name: (model, decision threshold; None = choose it from the training data)
models = {
    "Baseline": (DummyClassifier(strategy="most_frequent"), 0.5),
    "LR default": (LogisticRegression(max_iter=3000), 0.5),
    "LR balanced": (LogisticRegression(max_iter=3000, class_weight="balanced"), 0.5),
    "LR balanced C=0.01": (LogisticRegression(max_iter=3000, class_weight="balanced",
                                              C=0.01), 0.5),
    "LR tuned threshold": (LogisticRegression(max_iter=3000), None),
}

# 6) Train and evaluate
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = np.arange(0.05, 0.71, 0.01)
results, fitted, thresholds = [], {}, {}
for name, (model, threshold) in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    # out-of-fold probabilities: every training row is scored by a model that did not see it
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    if threshold is None:
        threshold = max(grid, key=lambda t: f1_score(y_train, oof >= t))
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    fitted[name], thresholds[name] = pipe, threshold
    results.append({
        "Model": name,
        "Threshold": threshold,
        "CV F1": f1_score(y_train, oof >= threshold, zero_division=0),
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "AUC": roc_auc_score(y_test, proba),
    })

table = pd.DataFrame(results).round(3)
print(table.to_string(index=False))
table.to_csv(HERE / "results.csv", index=False)

# 7) Compare: the best configuration is chosen by cross-validation F1, not by the test set
best = table.sort_values("CV F1", ascending=False).iloc[0]["Model"]
print("Best model:", best)

pred = (fitted[best].predict_proba(X_test)[:, 1] >= thresholds[best]).astype(int)
print(pd.crosstab(y_test, pred, rownames=["actual"], colnames=["predicted"]))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["no", "yes"])
plt.title(f"Confusion matrix - {best}")
save("fig_confusion.png")

ax = plt.gca()
RocCurveDisplay.from_estimator(fitted[best], X_test, y_test, ax=ax, name="Logistic Regression")
ax.plot([0, 1], [0, 1], "--", color="gray")
plt.title("ROC curve")
save("fig_roc.png")

coef = pd.Series(fitted[best]["model"].coef_[0],
                 index=fitted[best]["prep"].get_feature_names_out())
top = coef.loc[coef.abs().sort_values().tail(12).index].sort_values()
print(top)
top.plot(kind="barh", title="Strongest coefficients")
save("fig_coefficients.png")
