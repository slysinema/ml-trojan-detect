"""
Full data-preparation pipeline.

Run from the project root:
    python -m preparing_data.scripts.preparing_dataset

Steps: load + clean -> stratified 80/20 split -> scaling (fit on train only)
-> SMOTE on the training set only -> save datasets and fitted scalers.
"""

import joblib

from preparing_data.paths import PROCESSED_DIR, RESULT_DIR, MODELS_DIR
from preparing_data.preparing_datasets.concat_datasets import concat_datasets
from preparing_data.preparing_datasets.train_test_split import preparing_train_test_split
from preparing_data.preparing_datasets.normalization_scalers import standard_scaler, min_max_scaler
from preparing_data.preparing_datasets.smote_data import apply_smote


def main():
    # Step 1: Load, concat and clean datasets
    result = concat_datasets()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_parquet(RESULT_DIR / "full_dataset_after_clean.parquet")
    print(f"[INFO] Clean dataset: {len(result)} flows, "
          f"{int(result['y'].sum())} attack flows ({result['y'].mean():.4%})")

    # Step 2: Split into train/test
    X_train, X_test, y_train, y_test = preparing_train_test_split(result)

    # Step 3: Normalize (both scalers are fitted on the training set only)
    X_train_minmax, X_test_minmax, minmax = min_max_scaler(X_train, X_test)
    X_train_zscore, X_test_zscore, zscore = standard_scaler(X_train, X_test)

    # Step 4: Balance classes with SMOTE (training set only)
    X_train_minmax, y_train_minmax = apply_smote(X_train_minmax, y_train)
    X_train_zscore, y_train_zscore = apply_smote(X_train_zscore, y_train)
    print(f"[INFO] Train after SMOTE: {len(X_train_zscore)} rows, test: {len(X_test_zscore)} rows")

    # Step 5: Save datasets
    for sub in ("min_max", "z_score", "labels"):
        (PROCESSED_DIR / sub).mkdir(parents=True, exist_ok=True)

    X_train_minmax.to_parquet(PROCESSED_DIR / "min_max" / "X_train.parquet")
    X_test_minmax.to_parquet(PROCESSED_DIR / "min_max" / "X_test.parquet")
    X_train_zscore.to_parquet(PROCESSED_DIR / "z_score" / "X_train.parquet")
    X_test_zscore.to_parquet(PROCESSED_DIR / "z_score" / "X_test.parquet")

    y_train_minmax.to_frame().to_parquet(PROCESSED_DIR / "min_max" / "y_train.parquet")
    y_train_zscore.to_frame().to_parquet(PROCESSED_DIR / "z_score" / "y_train.parquet")
    y_test.to_frame().to_parquet(PROCESSED_DIR / "labels" / "y_test.parquet")

    # Raw (unscaled) test features: used for the demo CSV and server tests
    X_test.reset_index(drop=True).to_parquet(PROCESSED_DIR / "labels" / "X_test_raw.parquet")

    # Step 6: Save fitted scalers - the server must apply the same transformation
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(zscore, MODELS_DIR / "scaler_z_score.joblib")
    joblib.dump(minmax, MODELS_DIR / "scaler_min_max.joblib")

    print("[SUCCESS] Datasets and scalers saved.")


if __name__ == "__main__":
    main()
