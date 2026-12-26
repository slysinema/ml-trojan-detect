"""
Model Training Script (Z-Score Normalization).

Trains the five models used by the server:
  1. Random Forest
  2. LightGBM
  3. XGBoost
  4. Logistic Regression
  5. MLP (Multi-Layer Perceptron)

Data: Z-score normalized, training set balanced with SMOTE.
Every model is trained once and evaluated at two thresholds (0.5 and 0.9).

Run from the project root:
    python -m preparing_data.ml_training.test_train_z_score
"""

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from preparing_data.paths import PROCESSED_DIR, GRAPHICS_DIR, MODELS_DIR
from preparing_data.ml_training.train_and_evaluate_model import train_and_evaluate_model

THRESHOLDS = (0.5, 0.9)


def build_models() -> dict:
    """Returns the five classifiers with the hyperparameters used in the thesis."""
    return {
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
        "LightGBM": LGBMClassifier(n_estimators=100, n_jobs=-1, random_state=42, verbosity=-1),
        "XGBoost": XGBClassifier(n_estimators=100, eval_metric="logloss", n_jobs=-1, random_state=42),
        # Strong L2 regularization (C = 0.001) gives better-calibrated probabilities
        # after SMOTE and fewer false positives at the 0.9 threshold.
        "Logistic Regression": LogisticRegression(C=0.001, max_iter=1000, solver="lbfgs", random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
                             max_iter=300, random_state=42),
    }


def main():
    print("[INFO] Loading Z-score prepared datasets into memory...")
    X_train = pd.read_parquet(PROCESSED_DIR / "z_score" / "X_train.parquet")
    X_test = pd.read_parquet(PROCESSED_DIR / "z_score" / "X_test.parquet")
    y_train = pd.read_parquet(PROCESSED_DIR / "z_score" / "y_train.parquet")
    y_test = pd.read_parquet(PROCESSED_DIR / "labels" / "y_test.parquet")

    graphics_save_dir = GRAPHICS_DIR / "train" / "z_score"
    print(f"[INFO] Data loaded. Graphs -> {graphics_save_dir}, models -> {MODELS_DIR}\n")

    summaries = []
    for name, model in build_models().items():
        print("=" * 60)
        summaries.append(train_and_evaluate_model(
            name, model, X_train, X_test, y_train, y_test,
            thresholds=THRESHOLDS, save_dir=graphics_save_dir, model_save_dir=MODELS_DIR,
        ))

    print("=" * 60)
    for s in summaries:
        print(f"{s['model']:<22} training time: {s['train_time_s']:>8.2f} s")
    print("[SUCCESS] All 5 models trained and saved. "
          "Run `python -m preparing_data.ml_training.evaluate_models` for metrics and curves.")


if __name__ == "__main__":
    main()
