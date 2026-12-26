"""
Central place for all filesystem paths used by the project.

Paths are built relative to this file, so every script works the same way
regardless of the directory it is started from.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPARING_DIR = PROJECT_ROOT / "preparing_data"

DATASETS_DIR = PREPARING_DIR / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
PROCESSED_DIR = DATASETS_DIR / "processed"
RESULT_DIR = DATASETS_DIR / "result" / "full"

ML_DIR = PREPARING_DIR / "ml_training"
MODELS_DIR = ML_DIR / "trained_models"

GRAPHICS_DIR = PREPARING_DIR / "graphics"

# The 15 network-flow features used by every model (order matters).
FEATURE_NAMES = [
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Total Fwd Packets", "Total Backward Packets",
    "Fwd Packets Length Total", "Bwd Packets Length Total",
    "Packet Length Min", "Packet Length Max", "Packet Length Mean",
    "Packet Length Std", "Packet Length Variance",
    "Flow Bytes/s", "Flow Packets/s",
]
