"""
Abstract Base Class for Knowledge Tracing Architectures in MIKT.

Provides shared utilities for slicing step-level `history_meta` and constructing
the evaluation mask (`t >= 1` and non-padded interactions) so DKT, DKVMN, and GKT
are evaluated identically across all memory modules.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import torch
import torch.nn as nn

from Source.memory.base import MemoryModule
from Source.memory.no_memory import NoMemory


class BaseKTModel(nn.Module, ABC):
    """
    Common base class for step-wise Knowledge Tracing models integrated with
    the Three-Hook Cognitive Memory interface.
    """

    def __init__(
        self,
        num_skills: int,
        memory_module: MemoryModule | None = None,
    ) -> None:
        super().__init__()
        self.num_skills = num_skills
        self.memory = memory_module  # Subclasses initialize default NoMemory if None

    @staticmethod
    def slice_step_meta(
        history_meta: Dict[str, torch.Tensor],
        t: int,
    ) -> Dict[str, torch.Tensor]:
        """Extracts timestep `t` from each tensor in `history_meta` -> [B, ...]."""
        return {k: v[:, t] for k, v in history_meta.items()}

    @staticmethod
    def build_eval_mask(mask: torch.Tensor) -> torch.Tensor:
        """
        Builds the standard KT evaluation mask [B, L]:
        Excludes t = 0 (no prior interaction observed yet) and padded timesteps.
        """
        eval_mask = mask.clone()
        if eval_mask.shape[1] > 0:
            eval_mask[:, 0] = False
        return eval_mask

    @abstractmethod
    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Runs the step-wise cognitive loop over a collated batch.

        Returns a dict containing:
            - `preds`:     Predicted probabilities [B, L] in (0, 1)
            - `logits`:    Raw logits [B, L]
            - `targets`:   Ground-truth binary correctness [B, L] (float32)
            - `eval_mask`: Boolean mask [B, L] for valid evaluation steps (t >= 1)
        """
        raise NotImplementedError
