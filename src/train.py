"""
Phishing Website Detection using Logistic Regression.

This script trains and evaluates a Logistic Regression classifier on the
Hannousse & Yahiouche (2021) web page phishing detection dataset.

The goal of this project is not to propose a new algorithm, but to demonstrate
a transparent and rigorous evaluation process:
    1. Check the class balance of the data.
    2. Check for possible data leakage before training.
    3. Report precision, recall and F1-score alongside accuracy, because
       accuracy alone can be misleading in security classification tasks.

Author: Mashael Yusuf AlShuail
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
RANDOM_STATE = 42          # fixed seed so results are reproducible
TEST_SIZE = 0.20           # 80% train / 20% test
LEAKAGE_CORR_THRESHOLD = 0.95   # flag a feature if |corr with label| is above this

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_hannousse.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"


def load_data(path: Path):
    """Load the dataset and separate features (X) from the label (y)."""
    df = pd.read_csv(path)

    # The 'url' column is an identifier, not a feature, so it is removed.
    if "url" in df.columns:
        df = df.drop(columns=["url"])

    # Encode the target: legitimate -> 0, phishing -> 1
    df["status"] = df["status"].map({"legitimate": 0, "phishing": 1})

    X = df.drop(columns=["status"])
    y = df["status"]
    return df, X, y


def check_class_balance(y):
    """Report how many samples belong to each class."""
    counts = y.value_counts().sort_index()
    total = len(y)
    print("\n[1] CLASS BALANCE CHECK")
    print(f"    Legitimate (0): {counts.get(0, 0)} ({counts.get(0, 0) / total:.1%})")
    print(f"    Phishing   (1): {counts.get(1, 0)} ({counts.get(1, 0) / total:.1%})")
    balanced = abs(counts.get(0, 0) - counts.get(1, 0)) / total < 0.05
    print(f"    Verdict: {'Balanced' if balanced else 'Imbalanced'}")
    return {
        "legitimate": int(counts.get(0, 0)),
        "phishing": int(counts.get(1, 0)),
        "balanced": bool(balanced),
    }


def check_data_leakage(df, X, y):
    """
    Simple, transparent leakage checks:
      (a) exact duplicate rows that could appear in both train and test sets,
      (b) any single feature almost perfectly correlated with the label,
          which would let the model 'cheat' instead of learning.
    """
    print("\n[2] DATA LEAKAGE CHECK")

    n_duplicates = int(df.duplicated().sum())
    print(f"    Exact duplicate rows: {n_duplicates}")

    # Constant (zero-variance) features carry no information and cannot be
    # correlated with the label, so they are reported and skipped here.
    constant_features = [c for c in X.columns if X[c].nunique() <= 1]
    if constant_features:
        print(f"    Constant (zero-variance) features: {constant_features}")

    # Correlate every informative feature with the label; flag high values.
    informative = [c for c in X.columns if c not in constant_features]
    corr = X[informative].corrwith(y).abs().sort_values(ascending=False)
    suspicious = corr[corr >= LEAKAGE_CORR_THRESHOLD]
    if len(suspicious) == 0:
        print(f"    No feature exceeds |corr| >= {LEAKAGE_CORR_THRESHOLD} with the label.")
    else:
        print(f"    WARNING - features highly correlated with the label:")
        for name, value in suspicious.items():
            print(f"        {name}: {value:.3f}")

    print("    Top 5 features by absolute correlation with the label:")
    for name, value in corr.head(5).items():
        print(f"        {name}: {value:.3f}")

    return {
        "duplicate_rows": n_duplicates,
        "constant_features": constant_features,
        "suspicious_features": {k: round(float(v), 4) for k, v in suspicious.items()},
        "top5_correlations": {k: round(float(v), 4) for k, v in corr.head(5).items()},
    }


def build_model():
    """Logistic Regression inside a pipeline that scales features first."""
    return Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def evaluate(model, X_test, y_test):
    """Compute the full set of metrics on the held-out test set."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }
    cm = confusion_matrix(y_test, y_pred)

    print("\n[4] TEST-SET PERFORMANCE")
    for name, value in metrics.items():
        print(f"    {name:10s}: {value}")
    print("\n    Confusion matrix [rows=true, cols=pred]:")
    print(f"        TN={cm[0,0]:5d}  FP={cm[0,1]:5d}")
    print(f"        FN={cm[1,0]:5d}  TP={cm[1,1]:5d}")
    print("\n    Classification report:")
    print(classification_report(y_test, y_pred,
                                target_names=["legitimate", "phishing"]))

    return metrics, cm, y_pred


def plot_confusion_matrix(cm, path: Path):
    """Save a labelled confusion-matrix figure for the report."""
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    labels = ["Legitimate", "Phishing"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix - Logistic Regression")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"    Saved figure: {path.name}")


def plot_feature_weights(model, feature_names, path: Path, top_n=15):
    """Save a bar chart of the most influential Logistic Regression weights."""
    coefs = model.named_steps["clf"].coef_[0]
    order = np.argsort(np.abs(coefs))[::-1][:top_n]
    names = [feature_names[i] for i in order][::-1]
    values = [coefs[i] for i in order][::-1]

    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ["#c0392b" if v > 0 else "#2471a3" for v in values]
    ax.barh(names, values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Coefficient (positive -> pushes toward 'phishing')")
    ax.set_title(f"Top {top_n} Logistic Regression Feature Weights")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"    Saved figure: {path.name}")


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHISHING WEBSITE DETECTION - LOGISTIC REGRESSION")
    print("Dataset: Hannousse & Yahiouche (2021)")
    print("=" * 70)

    df, X, y = load_data(DATA_PATH)
    print(f"\nLoaded {X.shape[0]} samples and {X.shape[1]} features.")

    balance = check_class_balance(y)
    leakage = check_data_leakage(df, X, y)

    # Remove exact duplicate rows found above. If the same row appears in both
    # the training and test sets, the model is tested on data it has already
    # seen, which inflates the scores. Removing duplicates prevents this.
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    X = df.drop(columns=["status"])
    y = df["status"]
    n_removed = n_before - len(df)
    print(f"\n[2b] DEDUPLICATION")
    print(f"    Removed {n_removed} duplicate rows. Remaining samples: {len(df)}")

    # Stratified split keeps the 50/50 balance in both train and test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\n[3] TRAIN/TEST SPLIT")
    print(f"    Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

    model = build_model()

    # 5-fold cross-validation on the training set as a robustness check.
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")
    print(f"    5-fold CV F1 on training set: "
          f"{cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    model.fit(X_train, y_train)

    metrics, cm, _ = evaluate(model, X_test, y_test)

    print("\n[5] SAVING FIGURES")
    plot_confusion_matrix(cm, FIG_DIR / "confusion_matrix.png")
    plot_feature_weights(model, list(X.columns), FIG_DIR / "feature_weights.png")

    # Persist all results so the report can quote exact numbers.
    summary = {
        "dataset": "Hannousse & Yahiouche (2021)",
        "n_samples_original": int(n_before),
        "n_samples_after_dedup": int(X.shape[0]),
        "duplicates_removed": int(n_removed),
        "n_features": int(X.shape[1]),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "class_balance": balance,
        "leakage_check": leakage,
        "cv_f1_mean": round(float(cv_scores.mean()), 4),
        "cv_f1_std": round(float(cv_scores.std()), 4),
        "test_metrics": metrics,
        "confusion_matrix": {
            "TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
        },
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved all metrics to results/metrics.json")
    print("=" * 70)


if __name__ == "__main__":
    main()
