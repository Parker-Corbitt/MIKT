"""
Concept Dependency / Transition Graph Builder for Graph-based Knowledge Tracing (GKT).

Implements the transition probability graph construction from Nakagawa et al. (2019),
Section 3.4:
    A_{i, j} = n_{i, j} / sum_k n_{i, k}
where n_{i, j} counts how many times concept j is answered immediately after concept i
in the training set.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch


def build_transition_graph(
    train_chunks: List[Dict[str, Any]],
    num_skills: int,
    threshold: float = 0.0,
    add_self_loops: bool = True,
    normalize: bool = True,
    save_path: Optional[Path] = None,
) -> torch.Tensor:
    """
    Constructs the directed transition probability matrix A in R^{C x C} from training sequences.

    Args:
        train_chunks: List of training sequence dicts containing 'skills' arrays.
        num_skills: Total number of unique skills C.
        threshold: Optional pruning threshold; edges with probability < threshold are zeroed.
        add_self_loops: Whether to ensure A_{i, i} = 1.0 (or include self-transitions).
        normalize: Row-normalize A after thresholding / self-loop adjustment.
        save_path: Optional path to save the computed adjacency matrix tensor.

    Returns:
        adj_matrix: FloatTensor of shape [C, C] where A[i, j] represents directed influence i -> j.
    """
    counts = np.zeros((num_skills, num_skills), dtype=np.float64)

    for chunk in train_chunks:
        skills = chunk["skills"]
        if len(skills) < 2:
            continue
        src = skills[:-1]
        dst = skills[1:]
        np.add.at(counts, (src, dst), 1.0)

    row_sums = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        adj = np.where(row_sums > 0, counts / row_sums, 0.0)

    if threshold > 0.0:
        adj = np.where(adj >= threshold, adj, 0.0)

    if add_self_loops:
        np.fill_diagonal(adj, np.maximum(np.diag(adj), 1.0))

    if normalize:
        norm_sums = adj.sum(axis=1, keepdims=True)
        adj = np.where(norm_sums > 0, adj / norm_sums, 0.0)

    adj_tensor = torch.from_numpy(adj.astype(np.float32))
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(adj_tensor, save_path)

    return adj_tensor


def build_dense_graph(num_skills: int, add_self_loops: bool = True) -> torch.Tensor:
    """
    Constructs a uniform dense concept graph A in R^{C x C} as a fallback or ablation baseline.
    """
    adj = torch.ones((num_skills, num_skills), dtype=torch.float32)
    if not add_self_loops:
        adj.fill_diagonal_(0.0)
    row_sums = adj.sum(dim=1, keepdim=True).clamp(min=1e-6)
    return adj / row_sums
