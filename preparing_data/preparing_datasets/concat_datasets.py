import numpy as np
import pandas as pd

from preparing_data.paths import RAW_DIR, FEATURE_NAMES
from preparing_data.preparing_datasets.read_dataset import ReadDataset

RAW_FILES = [
    "Benign-Monday-no-metadata.parquet",
    "Botnet-Friday-no-metadata.parquet",
    "Infiltration-Thursday-no-metadata.parquet",
]


def concat_datasets() -> pd.DataFrame:
    """
    Loads the three CIC-IDS2017 files, keeps the 15 selected features,
    creates the binary target and cleans the data.

    Target: y = 0 for "Benign", y = 1 for every attack flow (Botnet, Infiltration).
    Cleaning: rows with inf / NaN values and rows with negative values are removed.
    """
    frames = [ReadDataset(RAW_DIR / name).read_data() for name in RAW_FILES]
    df = pd.concat(frames, ignore_index=True)

    df = df[FEATURE_NAMES + ["Label"]].copy()
    df["y"] = (df["Label"] != "Benign").astype(int)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df = df[(df[numeric_cols] >= 0).all(axis=1)]

    return df.reset_index(drop=True)
