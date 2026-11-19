"""
Search of Associative Memory (SAM) Module (Hook 2: on_read + Context Tracking in on_write).

Reference: Raaijmakers & Shiffrin (1981), "Search of Associative Memory".

In SAM, retrieval from memory slots/traces S_t(i) is driven by the multiplicative
product of context-to-trace, item(query)-to-trace, and inter-item associative strengths:

    S(Context_t, q_t, S_t(i)) =
        s_ctx(Context_t, S_t(i))^{gamma_c}
        * s_item(q_t, S_t(i))^{gamma_q}
        * s_inter(S_t(i))^{gamma_r}

During Hook 2 (`on_read`):
  1. Modulates the base addressing weights w_t(i) with the SAM cue product S_i:
       w_sam(i) = normalize((w_t(i) + eps_mix) * S_i)   (for K > 1)
     so multi-slot architectures (DKVMN, GKT) re-weight slot sampling by joint
     context-item-inter-item associative strength.
  2. Computes SAM recovery activation from the sampled cue product:
       R_SAM = sum_i w_sam(i) * S_i  in (0, 1)
     which provides a learned recovery gate/logit modulation across all architectures
     (including single-slot DKT where K = 1).

During Hook 3 (`on_write`):
  Delegates state encoding to `default_write_fn`, while updating the drifting
  episodic retrieval context vector `Context_t` using the observed interaction
  embedding and elapsed time delta_t.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from Source.memory.base import MemoryModule


class SAMMemory(MemoryModule):
    """
    Search of Associative Memory (SAM) cognitive module.
    Compatible with DKT (K=1), DKVMN (K=N), and GKT (K=C).
    """

    def __init__(
        self,
        state_dim: int,
        query_dim: int,
        num_slots: int = 1,
        interaction_dim: Optional[int] = None,
        assoc_dim: int = 64,
        context_dim: int = 64,
    ) -> None:
        super().__init__(
            state_dim=state_dim,
            query_dim=query_dim,
            num_slots=num_slots,
            interaction_dim=interaction_dim,
        )
        self.assoc_dim = assoc_dim
        self.context_dim = context_dim

        # Associative cue projections into shared SAM associative space
        self.ctx_proj = nn.Linear(context_dim, assoc_dim)
        self.item_proj = nn.Linear(query_dim, assoc_dim)
        self.state_proj = nn.Linear(state_dim, assoc_dim)

        # Inter-item / trace associative salience
        self.inter_proj = nn.Linear(state_dim, 1)

        # Learnable positive cue weights (gamma_c, gamma_q, gamma_r) in SAM multiplicative rule
        self.cue_weights_raw = nn.Parameter(torch.zeros(3))

        # Mixing floor allowing non-zero associative spillover when base weights w_t are sparse (e.g. GKT one-hot)
        self.mix_logit = nn.Parameter(torch.tensor(-2.0))

        # Recovery modulation projecting SAM recovery strength to residual read gate & logit bias
        self.recovery_logit_scale = nn.Parameter(torch.tensor(0.0))
        self.recovery_gate_scale = nn.Parameter(torch.tensor(0.0))

        # Context drift parameters updated in on_write
        self.ctx_encoder = nn.Linear(self.interaction_dim, context_dim)
        self.ctx_decay_raw = nn.Parameter(torch.tensor(0.0))  # decay rate per unit delta_t

        self._context: Optional[torch.Tensor] = None

    def reset_memory(self, batch_size: int, device: torch.device) -> None:
        self._context = torch.zeros(batch_size, self.context_dim, device=device)

    def compute_associative_strength(
        self,
        query: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes S(Context_t, q_t, S_t(i)) in R^{B x K} in (0, 1).
        """
        B, K, _ = state.shape
        if self._context is None or self._context.shape[0] != B:
            self._context = torch.zeros(B, self.context_dim, device=state.device, dtype=state.dtype)

        scale = math.sqrt(self.assoc_dim)
        u_ctx = self.ctx_proj(self._context).unsqueeze(1)    # [B, 1, d_a]
        u_item = self.item_proj(query).unsqueeze(1)          # [B, 1, d_a]
        v_state = self.state_proj(state)                     # [B, K, d_a]

        s_ctx = torch.sigmoid((u_ctx * v_state).sum(dim=-1) / scale)      # [B, K]
        s_item = torch.sigmoid((u_item * v_state).sum(dim=-1) / scale)    # [B, K]
        s_inter = torch.sigmoid(self.inter_proj(state).squeeze(-1))       # [B, K]

        # Multiplicative SAM cue combination in log-space:
        # S_i = s_ctx^{gamma_c} * s_item^{gamma_q} * s_inter^{gamma_r}
        gammas = F.softplus(self.cue_weights_raw)  # [3], strictly > 0
        eps = 1e-6
        log_s = (
            gammas[0] * torch.log(s_ctx.clamp(min=eps))
            + gammas[1] * torch.log(s_item.clamp(min=eps))
            + gammas[2] * torch.log(s_inter.clamp(min=eps))
        )
        return torch.exp(log_s).clamp(min=eps, max=1.0)  # [B, K]

    def on_read(
        self,
        query: torch.Tensor,
        state: torch.Tensor,
        weights: torch.Tensor,
        history_meta: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Hook 2: Re-weights addressing distribution `weights` with SAM cue product
        S(Context_t, q_t, S_t(i)) and applies SAM recovery modulation.
        """
        B, K, _ = state.shape
        assoc_strength = self.compute_associative_strength(query, state)  # [B, K]

        if K > 1:
            eps_mix = torch.sigmoid(self.mix_logit) * (1.0 / K)
            raw_w = (weights + eps_mix) * assoc_strength
            w_sam = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        else:
            w_sam = weights

        read_vec = torch.bmm(w_sam.unsqueeze(1), state).squeeze(1)  # [B, D]

        # SAM recovery activation across sampled traces
        recovery = (w_sam * assoc_strength).sum(dim=-1, keepdim=True)  # [B, 1] in (0, 1]
        gate = 1.0 + torch.tanh(self.recovery_gate_scale) * (recovery - 0.5)
        read_vec = read_vec * gate

        logit_bias = self.recovery_logit_scale * (recovery - 0.5)  # [B, 1]
        return read_vec, logit_bias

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
        Hook 3: Delegates state update to host KT architecture and updates SAM retrieval context.
        """
        state_post = default_write_fn(state_pre, interaction_emb, weights)

        # Update drifting episodic context with temporal retention rho = exp(-rate * delta_t)
        B = state_pre.shape[0]
        if self._context is None or self._context.shape[0] != B:
            self._context = torch.zeros(B, self.context_dim, device=state_pre.device, dtype=state_pre.dtype)

        decay_rate = F.softplus(self.ctx_decay_raw)
        rho = torch.exp(-decay_rate * delta_t.clamp(min=0.0)).unsqueeze(-1)  # [B, 1]
        ctx_in = torch.tanh(self.ctx_encoder(interaction_emb))               # [B, context_dim]
        self._context = rho * self._context + (1.0 - rho) * ctx_in

        return state_post
