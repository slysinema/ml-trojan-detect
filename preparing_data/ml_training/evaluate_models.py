"""
Evaluation of the trained models on the test set.

Produces everything needed for the "Results" chapter:
  - metrics table (CSV) for thresholds 0.5 and 0.9:
    Accuracy, Precision, Recall, F1, FPR, TP/FP/FN/TN, ROC-AUC, PR-AUC
  - joint ROC curves of all models     -> graphics/evaluation/roc_curves.png
  - joint Precision-Recall curves      -> graphics/evaluation/pr_curves.png
  - per-model ROC and PR curves
  - metrics of the client decision rule "any model" (max probability of 5 models)

Run from the project root (after test_train_z_score):
    python -m preparing_data.ml_training.evaluate_models
"""

import json

import joblib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from preparing_data.paths import PROCESSED_DIR, MODELS_DIR, GRAPHICS_DIR

MODELS = {
    "Logistic Regression": "logistic_regression",
    "MLP": "mlp",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost",
    "LightGBM": "lightgbm",
}
THRESHOLDS = (0.5, 0.9)
OUT_DIR = GRAPHICS_DIR / "evaluation"


def metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def load_train_time(key: str):
    path = MODELS_DIR / f"{key}_train_summary.json"
    if path.exists():
        return json.loads(path.read_text())["train_time_s"]
    return None


def main():
    X_test = pd.read_parquet(PROCESSED_DIR / "z_score" / "X_test.parquet")
    y_test = pd.read_parquet(PROCESSED_DIR / "labels" / "y_test.parquet").values.ravel()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Test set: {len(y_test)} flows, {int(y_test.sum())} Trojan "
          f"({y_test.mean():.4%}), {int((y_test == 0).sum())} Benign")

    probs, rows = {}, []
    for display, key in MODELS.items():
        model = joblib.load(MODELS_DIR / f"{key}.joblib")
        y_prob = model.predict_proba(X_test)[:, 1]
        probs[display] = y_prob
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        for t in THRESHOLDS:
            row = {"model": display, **metrics_at_threshold(y_test, y_prob, t),
                   "roc_auc": roc_auc, "pr_auc": pr_auc, "train_time_s": load_train_time(key)}
            rows.append(row)

    # System-level decision rule "any model": Trojan if at least one model >= threshold
    any_prob = np.max(np.column_stack(list(probs.values())), axis=1)
    for t in THRESHOLDS:
        rows.append({"model": "Rule: any model (max)", **metrics_at_threshold(y_test, any_prob, t),
                     "roc_auc": roc_auc_score(y_test, any_prob),
                     "pr_auc": average_precision_score(y_test, any_prob), "train_time_s": None})

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(4).to_string(index=False))

    # Joint ROC curves
    plt.figure(figsize=(8, 7))
    for name, y_prob in probs.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, y_prob):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC curves")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(OUT_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Joint Precision-Recall curves
    baseline = y_test.mean()
    plt.figure(figsize=(8, 7))
    for name, y_prob in probs.items():
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        plt.plot(recall, precision,
                 label=f"{name} (AP = {average_precision_score(y_test, y_prob):.3f})")
    plt.axhline(baseline, color="k", ls="--", lw=1, label=f"Random classifier ({baseline:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curves")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.savefig(OUT_DIR / "pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Per-model curves with the 0.9 operating point marked
    for name, y_prob in probs.items():
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        axes[0].plot(fpr, tpr)
        axes[0].plot([0, 1], [0, 1], "k--", lw=1)
        axes[0].set(title=f"ROC: {name} (AUC = {roc_auc_score(y_test, y_prob):.3f})",
                    xlabel="False Positive Rate", ylabel="True Positive Rate")
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        axes[1].plot(recall, precision)
        m = metrics_at_threshold(y_test, y_prob, 0.9)
        axes[1].scatter([m["recall"]], [m["precision"]], color="red", zorder=3,
                        label=f"threshold 0.9 (P={m['precision']:.3f}, R={m['recall']:.3f})")
        axes[1].set(title=f"Precision-Recall: {name} (AP = {average_precision_score(y_test, y_prob):.3f})",
                    xlabel="Recall", ylabel="Precision")
        axes[1].legend(loc="upper right")
        for ax in axes:
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"curves_{MODELS[name]}.png", dpi=150)
        plt.close(fig)

    print(f"[SUCCESS] Metrics and curves saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
