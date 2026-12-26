"""
Model Training Script (Min-Max Normalization) - comparison experiment.

Trains Random Forest, LightGBM, XGBoost, Extra Trees and KNN on Min-Max
normalized data to compare the effect of the normalization method.
Models from this script are NOT used by the server.

Run from the project root:
    python -m preparing_data.ml_training.test_train_min_max
"""

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

from preparing_data.paths import PROCESSED_DIR, GRAPHICS_DIR
from preparing_data.ml_training.train_and_evaluate_model import train_and_evaluate_model


def main():
    print("[INFO] Loading Min-Max prepared datasets into memory...")
    X_train = pd.read_parquet(PROCESSED_DIR / "min_max" / "X_train.parquet")
    X_test = pd.read_parquet(PROCESSED_DIR / "min_max" / "X_test.parquet")
    y_train = pd.read_parquet(PROCESSED_DIR / "min_max" / "y_train.parquet")
    y_test = pd.read_parquet(PROCESSED_DIR / "labels" / "y_test.parquet")

    graphics_save_dir = GRAPHICS_DIR / "train" / "min_max"

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
        "LightGBM": LGBMClassifier(n_estimators=100, n_jobs=-1, random_state=42, verbosity=-1),
        "XGBoost": XGBClassifier(n_estimators=100, n_jobs=-1, random_state=42, eval_metric="logloss"),
        "Extra Trees": ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    }

    for name, model in models.items():
        print("=" * 60)
        train_and_evaluate_model(name, model, X_train, X_test, y_train, y_test,
                                 thresholds=(0.5, 0.9), save_dir=graphics_save_dir)

    print("=" * 60)
    print("[SUCCESS] All 5 models trained and evaluated successfully!")


if __name__ == "__main__":
    main()
