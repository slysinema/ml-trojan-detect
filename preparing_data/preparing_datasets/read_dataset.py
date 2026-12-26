from pathlib import Path

import pandas as pd


class ReadDataset:
    """
    Class for reading parquet datasets.
    Args:
        path - path to parquet dataset
    """
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read_data(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.path}")
        return pd.read_parquet(self.path)
