"""MIKT configuration module for data pipeline, KT models, memory modules, and training."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "Checkpoints"
RESULTS_DIR = PROJECT_ROOT / "Results"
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


@dataclass
class ModelConfig:
    """Configuration for KT architectures and pluggable MemoryModule."""
    model_name: str = "dkt"          # "dkt" | "dkvmn" | "gkt"
    memory_name: str = "no_memory"   # "no_memory" | "ebbinghaus" | ...
    emb_dim: int = 64
    hidden_dim: int = 128
    dropout: float = 0.2

    # DKT-specific
    dkt_rnn_type: str = "lstm"       # "lstm" | "gru"

    # DKVMN-specific
    dkvmn_num_slots: int = 20        # Latent concept memory slots N
    dkvmn_key_dim: int = 64          # Key memory dimension d_k
    dkvmn_value_dim: int = 128       # Value memory dimension d_v
    dkvmn_summary_dim: int = 64      # Summary vector f_t dimension

    # GKT-specific
    gkt_graph_threshold: float = 0.05
    gkt_read_mode: str = "target"    # "target" (one-hot c_t) | "neighborhood" (A[c_t])


@dataclass
class TrainConfig:
    """Configuration for training, early stopping, and evaluation."""
    epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    patience: int = 10
    device: str = "auto"             # "auto" | "cuda" | "cpu"
    seed: int = 42
    checkpoint_dir: Path = CHECKPOINT_DIR
    results_dir: Path = RESULTS_DIR
