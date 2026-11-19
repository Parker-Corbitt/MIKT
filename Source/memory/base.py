"""
Abstract Base Class for Pluggable Cognitive Memory Modules in MIKT.

Implements the Three-Hook Cognitive Lifecycle per Knowledge Tracing step t:
    Time Elapses (Hook 1: on_pre_step)
        -> Probe / Retrieve (Hook 2: on_read)
        -> Predict
        -> Encode / Consolidate (Hook 3: on_write)

Every memory module operates on a unified latent state tensor S in R^{B x K x D}:
  - DKT:   K = 1, D = hidden_dim
  - DKVMN: K = N (latent memory slots), D = value_dim
  - GKT:   K = C (concept graph nodes), D = hidden_dim

Unused hooks default to exact identity pass-throughs.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn


class MemoryModule(nn.Module):
    """
    Base class for all cognitive memory models in MIKT.
    """

    def __init__(
        self,
        state_dim: int,
        query_dim: int,
        num_slots: int = 1,
        interaction_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.query_dim = query_dim
        self.num_slots = num_slots
        self.interaction_dim = interaction_dim if interaction_dim is not None else query_dim

    def reset_memory(self, batch_size: int, device: torch.device) -> None:
        """
        Optional hook called at the beginning of each sequence forward pass to reset
        any internal auxiliary buffers (e.g., STS/LTS split, temporal context vector c_t).
        """
        return None

    def on_pre_step(
        self,
        state: torch.Tensor,
        delta_t: torch.Tensor,
        history_meta: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Hook 1: Applies passive temporal decay between t-1 and t before observing question q_t.

        Args:
            state:        Tensor of shape [B, K, D] (or [B, K, D] cell/hidden state).
            delta_t:      Tensor of shape [B] containing elapsed time since step t-1.
            history_meta: Step-level metadata dict with keys such as:
                          `delta_t_global` [B], `delta_t_skill` [B], `rep_count` [B],
                          `lag_buffer` [B, K_lag], `lag_mask` [B, K_lag], `depth_signals` [B, D_depth].

        Returns:
            state_pre:    Decayed state tensor of shape [B, K, D].
        """
        return state

    def on_read(
        self,
        query: torch.Tensor,
        state: torch.Tensor,
        weights: torch.Tensor,
        history_meta: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Hook 2: Replaces or modulates retrieval with cognitive cue-probing, echo aggregation,
        or base-level activation bias.

        Args:
            query:        Target question/skill probe embedding of shape [B, D_q].
            state:        Pre-step decayed state tensor of shape [B, K, D].
            weights:      Addressing/attention weights of shape [B, K] summing to 1.
            history_meta: Step-level metadata dict.

        Returns:
            read_vector:  Retrieved memory summary of shape [B, D].
            logit_bias:   Optional scalar activation bias of shape [B, 1] added to logits, or None.
        """
        read_vector = torch.bmm(weights.unsqueeze(1), state).squeeze(1)
        return read_vector, None

    def on_write(
        self,
        state_pre: torch.Tensor,
        interaction_emb: torch.Tensor,
        weights: torch.Tensor,
        delta_t: torch.Tensor,
        history_meta: Dict[str, torch.Tensor],
        default_write_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """
        Hook 3: Governs memory encoding, interference, and short-to-long-term consolidation
        after observing the student's response x_t = (q_t, r_t).

        Args:
            state_pre:        Pre-step state tensor of shape [B, K, D].
            interaction_emb:  Interaction embedding of shape [B, D_x].
            weights:          Addressing weights of shape [B, K].
            delta_t:          Elapsed time tensor of shape [B].
            history_meta:     Step-level metadata dict.
            default_write_fn: Callable(state_pre, interaction_emb, weights) -> state_post
                              implementing the host KT architecture's native state update.

        Returns:
            state_post:       Updated state tensor of shape [B, K, D].
        """
        return default_write_fn(state_pre, interaction_emb, weights)
