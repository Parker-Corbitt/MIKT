"""
Ebbinghaus Forgetting Curve Memory Module (Phase 2b — Hook 1: on_pre_step).

Applies passive exponential temporal decay between step t-1 and step t before
the student observes the next question:

    S_t^- = S_{t-1} * exp(-delta_t / S_k)

where slot-level memory stability S_k > 0 is learned from the current memory state:

    S_k = Softplus(W_s * S_{t-1} + b_s) + min_stability

Optionally scales stability by prior skill repetition count `rep_count` via
S_k_eff = S_k * (1 + Softplus(alpha) * log1p(rep_count)) when `use_rep_scaling=True`.
Hook 2 (on_read) and Hook 3 (on_write) remain exact identity pass-throughs.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from Source.memory.base import MemoryModule


class EbbinghausMemory(MemoryModule):
    """
    Ebbinghaus exponential decay module acting on Hook 1 (`on_pre_step`).
    Compatible with DKT (K=1), DKVMN (K=N), and GKT (K=C).
    """

    def __init__(
        self,
        state_dim: int,
        query_dim: int,
        num_slots: int = 1,
        interaction_dim: Optional[int] = None,
        init_bias: float = 1.0,
        min_stability: float = 1e-3,
        use_rep_scaling: bool = False,
    ) -> None:
        super().__init__(
            state_dim=state_dim,
            query_dim=query_dim,
            num_slots=num_slots,
            interaction_dim=interaction_dim,
        )
        self.min_stability = min_stability
        self.use_rep_scaling = use_rep_scaling

        # Learned per-slot stability projection: S_{t-1} [B, K, D] -> [B, K, 1]
        self.stability_proj = nn.Linear(state_dim, 1)
        nn.init.zeros_(self.stability_proj.weight)
        nn.init.constant_(self.stability_proj.bias, init_bias)

        if self.use_rep_scaling:
            self.rep_alpha_raw = nn.Parameter(torch.tensor(0.0))

    def compute_stability(
        self,
        state: torch.Tensor,
        history_meta: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Computes positive per-slot stability S_k in R^{B x K x 1}.
        """
        stability = F.softplus(self.stability_proj(state)) + self.min_stability  # [B, K, 1]
        if self.use_rep_scaling and "rep_count" in history_meta:
            rep = history_meta["rep_count"].clamp(min=0.0).view(-1, 1, 1)  # [B, 1, 1]
            alpha = F.softplus(self.rep_alpha_raw)
            stability = stability * (1.0 + alpha * torch.log1p(rep))
        return stability

    def on_pre_step(
        self,
        state: torch.Tensor,
        delta_t: torch.Tensor,
        history_meta: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Hook 1: Applies Ebbinghaus exponential decay S_t^- = S_{t-1} * exp(-delta_t / S_k).
        """
        B = state.shape[0]
        dt = delta_t.clamp(min=0.0).view(B, 1, 1)  # [B, 1, 1]
        stability = self.compute_stability(state, history_meta)  # [B, K, 1]
        decay = torch.exp(-dt / stability)  # [B, K, 1] in (0, 1]
        return state * decay
