"""
ASSIST2017 Data Preprocessing and PyTorch Dataset for Memory-Integrated Knowledge Tracing (MIKT).

Extracts student interaction sequences (skills, responses) along with the rich temporal and
behavioral metadata (`history_meta`) required by the Three-Hook Cognitive Memory lifecycle:
  - Hook 1 (on_pre_step): `delta_t_global`, `delta_t_skill`, `rep_count`
  - Hook 2 (on_read):     `lag_buffer` (recent practice lags on target skill for ACT-R),
                          `rep_count`, `delta_t_skill`
  - Hook 3 (on_write):    `depth_signals` (normalized timeTaken, attemptCount, hintCount, scaffold),
                          `rep_count`, `delta_t_global`
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from Source.config import DataConfig


class ASSIST2017Preprocessor:
    """
    Preprocesses Data/ASSIST2017.csv into fixed-length student interaction sequences
    with skill indices, correctness responses, and cognitive memory metadata.
    """

    def __init__(self, config: Optional[DataConfig] = None) -> None:
        """
        :param config: takes in an existing config, otherwise initializes a new one
        """
        self.config = config or DataConfig()
        self.skill_to_id: Dict[str, int] = {}
        self.id_to_skill: Dict[int, str] = {}
        self.num_skills: int = 0

    def fit_transform(self, force_reprocess: bool = False) -> Dict[str, Any]:
        """
        Loads cached processed data if available, otherwise runs preprocessing on ASSIST2017.csv
        and saves artifacts to `Data/processed/`.
        """
        processed_dir = Path(self.config.processed_dir)
        processed_dir.mkdir(parents=True, exist_ok=True) # If the file doesn't exist, create it
        cache_file = processed_dir / f"assist2017_L{self.config.max_seq_len}_K{self.config.lag_buffer_size}.pt"
        meta_file = processed_dir / "metadata.json"

        if cache_file.exists() and meta_file.exists() and not force_reprocess:
            payload = torch.load(cache_file, weights_only=False)
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.skill_to_id = meta["skill_to_id"]
            self.id_to_skill = {int(k): v for k, v in meta["id_to_skill"].items()}
            self.num_skills = meta["num_skills"]
            return payload

        df = pd.read_csv(self.config.raw_csv_path, low_memory=False)

        # 1. Clean missing skills or responses
        df = df.dropna(subset=["studentId", "skill", "correct", "startTime"]).copy()
        df["skill"] = df["skill"].astype(str).str.strip()
        df = df[(df["skill"] != "") & (df["skill"].str.lower() != "nan") & (df["skill"].str.lower() != "noskill")]
        df["correct"] = (df["correct"].astype(float) > 0.5).astype(np.int64)

        # Ensure behavioral depth columns are numeric and finite
        for col in self.config.depth_feature_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0.0)
            else:
                df[col] = 0.0

        # 2. Chronological sorting per student
        sort_cols = ["studentId", "startTime"]
        if "action_num" in df.columns:
            sort_cols.append("action_num")
        df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

        # 3. Build contiguous skill vocabulary (0 .. C-1)
        unique_skills = sorted(df["skill"].unique().tolist())
        self.skill_to_id = {s: idx for idx, s in enumerate(unique_skills)}
        self.id_to_skill = {idx: s for s, idx in self.skill_to_id.items()}
        self.num_skills = len(unique_skills)
        df["skill_id"] = df["skill"].map(self.skill_to_id).astype(np.int64)

        # Compute z-score / log1p statistics for depth features across dataset
        depth_stats: Dict[str, Dict[str, float]] = {}
        for col in self.config.depth_feature_cols:
            vals = np.log1p(df[col].to_numpy(dtype=np.float32, copy=True))
            mean = float(np.mean(vals))
            std = float(np.std(vals))
            depth_stats[col] = {"mean": mean, "std": max(std, 1e-6)}

        # 4. Extract student sequences and chunk to max_seq_len
        student_chunks: List[Dict[str, np.ndarray]] = []
        student_ids: List[int] = []

        for student_id, group in df.groupby("studentId", sort=False):
            if len(group) < self.config.min_seq_len:
                continue
            seq_records = self._extract_student_sequence(group, depth_stats)
            # Chunk long student trajectories into non-overlapping segments of max_seq_len
            seq_len = len(seq_records["skills"])
            for start_idx in range(0, seq_len, self.config.max_seq_len):
                end_idx = min(start_idx + self.config.max_seq_len, seq_len)
                if end_idx - start_idx < self.config.min_seq_len:
                    continue
                chunk = {k: v[start_idx:end_idx].copy() for k, v in seq_records.items()}
                chunk["student_id"] = int(student_id)
                student_chunks.append(chunk)
                student_ids.append(int(student_id))

        # 5. Deterministic student-level train/val/test split (and 5-fold assignment)
        unique_students = sorted(list(set(student_ids)))
        rng = np.random.default_rng(self.config.seed)
        shuffled_students = rng.permutation(unique_students)

        n_students = len(shuffled_students)
        n_train = int(round(n_students * self.config.split_ratios[0]))
        n_val = int(round(n_students * self.config.split_ratios[1]))

        train_student_set = set(shuffled_students[:n_train].tolist())
        val_student_set = set(shuffled_students[n_train : n_train + n_val].tolist())
        test_student_set = set(shuffled_students[n_train + n_val :].tolist())

        # Assign each student a fold in 0 .. num_folds - 1 for cross-validation
        student_to_fold = {
            int(stu): int(idx % self.config.num_folds)
            for idx, stu in enumerate(shuffled_students)
        }

        for chunk in student_chunks:
            stu = chunk["student_id"]
            chunk["fold"] = student_to_fold[stu]
            if stu in train_student_set:
                chunk["split"] = "train"
            elif stu in val_student_set:
                chunk["split"] = "val"
            else:
                chunk["split"] = "test"

        payload = {
            "chunks": student_chunks,
            "num_skills": self.num_skills,
            "skill_to_id": self.skill_to_id,
            "id_to_skill": self.id_to_skill,
            "depth_stats": depth_stats,
        }
        torch.save(payload, cache_file)

        metadata = {
            "num_skills": self.num_skills,
            "num_students": len(unique_students),
            "num_chunks": len(student_chunks),
            "train_chunks": sum(1 for c in student_chunks if c["split"] == "train"),
            "val_chunks": sum(1 for c in student_chunks if c["split"] == "val"),
            "test_chunks": sum(1 for c in student_chunks if c["split"] == "test"),
            "max_seq_len": self.config.max_seq_len,
            "lag_buffer_size": self.config.lag_buffer_size,
            "depth_feature_cols": list(self.config.depth_feature_cols),
            "skill_to_id": self.skill_to_id,
            "id_to_skill": {str(k): v for k, v in self.id_to_skill.items()},
        }
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        return payload

    def _extract_student_sequence(
        self,
        group: pd.DataFrame,
        depth_stats: Dict[str, Dict[str, float]],
    ) -> Dict[str, np.ndarray]:
        """
        Computes step-by-step cognitive memory features across a single student's full trajectory
        before chunking, so repetition counts and skill lags are accurate across chunk boundaries.
        """
        skills = group["skill_id"].to_numpy(dtype=np.int64, copy=True)
        responses = group["correct"].to_numpy(dtype=np.int64, copy=True)
        start_times = group["startTime"].to_numpy(dtype=np.float64, copy=True)

        T = len(skills)
        K_lag = self.config.lag_buffer_size
        time_scale = self.config.time_scale_seconds

        delta_t_global = np.zeros(T, dtype=np.float32)
        delta_t_skill = np.zeros(T, dtype=np.float32)
        rep_count = np.zeros(T, dtype=np.float32)
        lag_buffer = np.zeros((T, K_lag), dtype=np.float32)
        lag_mask = np.zeros((T, K_lag), dtype=np.float32)

        # Track per-skill encounter timestamps for exact lag calculation
        skill_history_times: Dict[int, List[float]] = {}
        prev_time: Optional[float] = None

        for t in range(T):
            c = int(skills[t])
            now = float(start_times[t])

            # 1. Global elapsed time since step t-1 (in scaled time units, e.g. hours, non-negative)
            if prev_time is not None:
                dt_glob = max(0.0, now - prev_time) / time_scale
            else:
                dt_glob = 0.0
            delta_t_global[t] = dt_glob
            prev_time = now

            # 2. Skill-specific elapsed time, repetition count, and ACT-R lag buffer
            past_times = skill_history_times.get(c, [])
            n_prior = len(past_times)
            rep_count[t] = float(n_prior)

            if n_prior > 0:
                dt_sk = max(0.0, now - past_times[-1]) / time_scale
                delta_t_skill[t] = dt_sk

                # Most recent up to K_lag encounter lags: t_{c, j} = (now - t_j) / time_scale
                recent_times = past_times[-K_lag:]
                for j, past_t in enumerate(reversed(recent_times)):
                    # Clamp minimum lag to 1 second (in scaled units) to avoid log(0) in ACT-R t^{-d}
                    lag_val = max(1.0 / time_scale, (now - past_t) / time_scale)
                    lag_buffer[t, j] = lag_val
                    lag_mask[t, j] = 1.0
            else:
                delta_t_skill[t] = 0.0

            if c not in skill_history_times:
                skill_history_times[c] = []
            skill_history_times[c].append(now)

        # 3. Behavioral depth signals (normalized log1p features + raw timeTaken)
        depth_cols = list(self.config.depth_feature_cols)
        depth_signals = np.zeros((T, len(depth_cols)), dtype=np.float32)
        for idx, col in enumerate(depth_cols):
            raw_vals = group[col].to_numpy(dtype=np.float32, copy=True)
            log_vals = np.log1p(np.maximum(0.0, raw_vals))
            mean = depth_stats[col]["mean"]
            std = depth_stats[col]["std"]
            depth_signals[:, idx] = (log_vals - mean) / std

        return {
            "skills": skills,
            "responses": responses,
            "delta_t_global": delta_t_global,
            "delta_t_skill": delta_t_skill,
            "rep_count": rep_count,
            "lag_buffer": lag_buffer,
            "lag_mask": lag_mask,
            "depth_signals": depth_signals,
        }


class ASSIST2017Dataset(Dataset):
    """
    PyTorch Dataset yielding padded sequences and step-level `history_meta` tensors
    compatible with DKT, DKVMN, and GKT and all 3 cognitive memory hooks.
    """

    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        max_seq_len: int = 200,
    ) -> None:
        self.chunks = chunks
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        chunk = self.chunks[index]
        seq_len = min(len(chunk["skills"]), self.max_seq_len)
        L = self.max_seq_len
        K_lag = chunk["lag_buffer"].shape[1]
        D_depth = chunk["depth_signals"].shape[1]

        skills = torch.zeros(L, dtype=torch.long)
        responses = torch.zeros(L, dtype=torch.long)
        mask = torch.zeros(L, dtype=torch.bool)

        delta_t_global = torch.zeros(L, dtype=torch.float32)
        delta_t_skill = torch.zeros(L, dtype=torch.float32)
        rep_count = torch.zeros(L, dtype=torch.float32)
        lag_buffer = torch.zeros((L, K_lag), dtype=torch.float32)
        lag_mask = torch.zeros((L, K_lag), dtype=torch.float32)
        depth_signals = torch.zeros((L, D_depth), dtype=torch.float32)

        skills[:seq_len] = torch.as_tensor(chunk["skills"][:seq_len], dtype=torch.long)
        responses[:seq_len] = torch.as_tensor(chunk["responses"][:seq_len], dtype=torch.long)
        mask[:seq_len] = True

        delta_t_global[:seq_len] = torch.as_tensor(chunk["delta_t_global"][:seq_len], dtype=torch.float32)
        delta_t_skill[:seq_len] = torch.as_tensor(chunk["delta_t_skill"][:seq_len], dtype=torch.float32)
        rep_count[:seq_len] = torch.as_tensor(chunk["rep_count"][:seq_len], dtype=torch.float32)
        lag_buffer[:seq_len] = torch.as_tensor(chunk["lag_buffer"][:seq_len], dtype=torch.float32)
        lag_mask[:seq_len] = torch.as_tensor(chunk["lag_mask"][:seq_len], dtype=torch.float32)
        depth_signals[:seq_len] = torch.as_tensor(chunk["depth_signals"][:seq_len], dtype=torch.float32)

        return {
            "student_id": chunk["student_id"],
            "seq_len": seq_len,
            "skills": skills,
            "responses": responses,
            "mask": mask,
            "delta_t": delta_t_global,  # Primary step elapsed time [L]
            "history_meta": {
                "delta_t_global": delta_t_global,  # [L]
                "delta_t_skill": delta_t_skill,    # [L]
                "rep_count": rep_count,            # [L]
                "lag_buffer": lag_buffer,          # [L, K_lag]
                "lag_mask": lag_mask,              # [L, K_lag]
                "depth_signals": depth_signals,    # [L, D_depth]
            },
        }


def collate_kt_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collates a list of sequence items into a batch dictionary, dynamically trimming
    to the maximum sequence length present in the batch for faster step-wise recurrence.
    """
    max_len_in_batch = max(item["seq_len"] for item in batch)

    skills = torch.stack([item["skills"][:max_len_in_batch] for item in batch], dim=0)
    responses = torch.stack([item["responses"][:max_len_in_batch] for item in batch], dim=0)
    mask = torch.stack([item["mask"][:max_len_in_batch] for item in batch], dim=0)
    delta_t = torch.stack([item["delta_t"][:max_len_in_batch] for item in batch], dim=0)

    history_meta = {
        key: torch.stack([item["history_meta"][key][:max_len_in_batch] for item in batch], dim=0)
        for key in batch[0]["history_meta"]
    }

    return {
        "student_ids": torch.tensor([item["student_id"] for item in batch], dtype=torch.long),
        "seq_lens": torch.tensor([item["seq_len"] for item in batch], dtype=torch.long),
        "skills": skills,            # [B, L_batch]
        "responses": responses,      # [B, L_batch]
        "mask": mask,                # [B, L_batch]
        "delta_t": delta_t,          # [B, L_batch]
        "history_meta": history_meta,
    }


def get_dataloaders(
    config: Optional[DataConfig] = None,
    fold: Optional[int] = None,
    force_reprocess: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Builds train, validation, and test DataLoaders for ASSIST2017.
    If `fold` is specified (0 .. num_folds-1), uses 5-fold cross-validation split;
    otherwise uses the standard 80/10/10 student-level split.
    """
    cfg = config or DataConfig()
    preprocessor = ASSIST2017Preprocessor(cfg)
    payload = preprocessor.fit_transform(force_reprocess=force_reprocess)
    chunks = payload["chunks"]

    if fold is not None:
        val_fold = fold % cfg.num_folds
        test_fold = (fold + 1) % cfg.num_folds
        train_chunks = [c for c in chunks if c["fold"] not in (val_fold, test_fold)]
        val_chunks = [c for c in chunks if c["fold"] == val_fold]
        test_chunks = [c for c in chunks if c["fold"] == test_fold]
    else:
        train_chunks = [c for c in chunks if c["split"] == "train"]
        val_chunks = [c for c in chunks if c["split"] == "val"]
        test_chunks = [c for c in chunks if c["split"] == "test"]

    train_ds = ASSIST2017Dataset(train_chunks, max_seq_len=cfg.max_seq_len)
    val_ds = ASSIST2017Dataset(val_chunks, max_seq_len=cfg.max_seq_len)
    test_ds = ASSIST2017Dataset(test_chunks, max_seq_len=cfg.max_seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_kt_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_kt_batch,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_kt_batch,
    )

    info = {
        "num_skills": payload["num_skills"],
        "skill_to_id": payload["skill_to_id"],
        "id_to_skill": payload["id_to_skill"],
        "train_chunks": train_chunks,
        "val_chunks": val_chunks,
        "test_chunks": test_chunks,
    }
    return train_loader, val_loader, test_loader, info
