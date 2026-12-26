import json
import time
from pathlib import Path

import joblib
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix


def clean_name(model_name: str) -> str:
    return model_name.lower().replace(" ", "_")


def save_confusion_matrix(cm, model_name: str, threshold: float, save_dir: Path) -> Path:
    """Saves a confusion-matrix heatmap and returns the file path."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Benign (0)", "Trojan (1)"],
                yticklabels=["Benign (0)", "Trojan (1)"])
    plt.title(f"Confusion Matrix: {model_name}\n(Threshold: {threshold})", fontsize=14)
    plt.ylabel("Actual Class", fontsize=12)
    plt.xlabel("Predicted Class", fontsize=12)

    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / f"cm_{clean_name(model_name)}_{str(threshold).replace('.', '_')}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path


def train_and_evaluate_model(model_name: str, model, X_train: pd.DataFrame, X_test: pd.DataFrame,
                             y_train: pd.DataFrame, y_test: pd.DataFrame,
                             thresholds: tuple[float, ...] = (0.5, 0.9),
                             save_dir: Path | None = None, model_save_dir: Path | None = None) -> dict:
    """
    Trains a model ONCE, then evaluates it at several classification thresholds.

    Training time is measured for model.fit() only (prediction is not included).
    For every threshold a classification report is printed and a confusion
    matrix is saved. The trained model is saved with joblib if model_save_dir is set.

    Returns:
        dict with training time and confusion-matrix values per threshold.
    """
    print(f"[START] - Training model {model_name}...")
    y_train = y_train.values.ravel()
    y_test = y_test.values.ravel()

    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start_time
    print(f"[STOP] - Training time for {model_name}: {train_time:.2f} seconds")

    if model_save_dir:
        model_save_dir = Path(model_save_dir)
        model_save_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_save_dir / f"{clean_name(model_name)}.joblib"
        joblib.dump(model, model_path)
        print(f"[MODEL] - Trained model saved to: {model_path}")

    y_probs = model.predict_proba(X_test)[:, 1]
    summary = {"model": model_name, "train_time_s": round(train_time, 2), "thresholds": {}}

    for threshold in thresholds:
        y_pred = (y_probs >= threshold).astype(int)
        print(f"\n[REPORT] {model_name} (Threshold: {threshold}):\n"
              f"{classification_report(y_test, y_pred, digits=4)}")
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        summary["thresholds"][str(threshold)] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
        if save_dir:
            path = save_confusion_matrix(cm, model_name, threshold, Path(save_dir))
            print(f"[GRAPH] - Graph successfully saved to: {path}")

    if model_save_dir:
        with open(Path(model_save_dir) / f"{clean_name(model_name)}_train_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    return summary
