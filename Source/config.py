"""MIKT configuration module for data pipeline, KT models, and memory modules."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_ASSIST2017_PATH = DATA_DIR / "ASSIST2017.csv"


@dataclass
class DataConfig:
    """Configuration for preprocessing ASSIST2017 and building PyTorch datasets."""
    raw_csv_path: Path = RAW_ASSIST2017_PATH
    processed_dir: Path = PROCESSED_DATA_DIR
    max_seq_len: int = 200
    min_seq_len: int = 3
    lag_buffer_size: int = 10  # Number of recent practice lags per skill for ACT-R
    split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)  # Train, Val, Test
    num_folds: int = 5
    seed: int = 42
    batch_size: int = 32
    num_workers: int = 0
    # Behavioral depth columns extracted for Craik-Lockhart / Baddeley memory hooks
    depth_feature_cols: Tuple[str, ...] = (
        "timeTaken",
        "attemptCount",
        "hintCount",
        "scaffold",
    )
    # Normalization unit for elapsed time delta_t (e.g., 3600.0 converts seconds to hours)
    time_scale_seconds: float = 3600.0
