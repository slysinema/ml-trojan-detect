"""
Creates test_samples.csv for the Streamlit demo.

The CSV contains RAW (unscaled) feature values of flows from the test set,
exactly as a flow exporter would produce them, plus the true label for
checking the result. The server applies the saved scaler itself.

Run from the project root (after preparing_dataset):
    python -m preparing_data.scripts.make_test_samples --benign 40 --trojan 10
"""

import argparse

import pandas as pd

from preparing_data.paths import PROCESSED_DIR, PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benign", type=int, default=40)
    parser.add_argument("--trojan", type=int, default=10)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "test_samples.csv"))
    args = parser.parse_args()

    X = pd.read_parquet(PROCESSED_DIR / "labels" / "X_test_raw.parquet")
    y = pd.read_parquet(PROCESSED_DIR / "labels" / "y_test.parquet").iloc[:, 0].reset_index(drop=True)

    benign = X[y == 0].sample(args.benign, random_state=args.seed)
    trojan = X[y == 1].sample(min(args.trojan, int((y == 1).sum())), random_state=args.seed)
    sample = pd.concat([benign, trojan]).sample(frac=1, random_state=args.seed)
    sample["true_label"] = y.loc[sample.index].map({0: "Benign", 1: "Trojan"})

    sample.to_csv(args.out, index=False)
    print(f"[SUCCESS] {len(sample)} flows saved to {args.out}")


if __name__ == "__main__":
    main()
