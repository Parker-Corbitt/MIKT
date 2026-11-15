"""
Graph-based Knowledge Tracing (GKT) with Three-Hook Cognitive Memory Integration.

Reference: Nakagawa et al. (2019), "Graph-based Knowledge Tracing: Modeling Student Proficiency
Using Graph Neural Network" (WI 2019).

Step-wise Cognitive Lifecycle (for t = 0 .. L-1):
  1. Hook 1 (`on_pre_step`): Attenuates concept node hidden states H_{t-1} in R^{B x C x d_h}.
  2. Hook 2 (`on_read`): Retrieves target concept (or neighborhood) representation from H_t^-
     via `memory.on_read(q_t, H_t^-, w_t, meta_t)`.
  3. Predict: Projects read_vec -> logit_t + optional logit_bias.
  4. Hook 3 (`on_write`): Wraps GKT's self-update (f_self), directed neighbor message-passing
     (f_out, f_in over transition graph A), and concept-level GRU gate via `memory.on_write`.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from Source.memory.base import MemoryModule
from Source.memory.no_memory import NoMemory
from Source.models.base_kt import BaseKTModel


class GKT(BaseKTModel):
    """Graph-based Knowledge Tracing wired with the 3-hook MemoryModule."""

    def __init__(
        self,
        num_skills: int,
        adj_matrix: torch.Tensor,
        emb_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        read_mode: str = "target",
        memory_module: Optional[MemoryModule] = None,
    ) -> None:
        if memory_module is None:
            memory_module = NoMemory(state_dim=hidden_dim, query_dim=emb_dim, num_slots=num_skills)
        super().__init__(num_skills=num_skills, memory_module=memory_module)

        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.read_mode = read_mode.lower()
        if self.read_mode not in ("target", "neighborhood"):
            raise ValueError(f"Unsupported read_mode '{read_mode}'. Expected 'target' or 'neighborhood'.")

        # Register transition adjacency matrix A [C, C]
        if adj_matrix.shape != (num_skills, num_skills):
            raise ValueError(
                f"Expected adj_matrix shape {(num_skills, num_skills)}, got {tuple(adj_matrix.shape)}"
            )
        self.register_buffer("adj_matrix", adj_matrix.float())

        # Concept and interaction embeddings
        self.concept_emb = nn.Embedding(num_skills, emb_dim)
        self.interaction_emb = nn.Embedding(2 * num_skills, emb_dim)

        # Self-transition and directed neighbor message-passing MLPs
        node_in_dim = hidden_dim + emb_dim
        self.f_self = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.f_out = nn.Sequential(
            nn.Linear(2 * node_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.f_in = nn.Sequential(
            nn.Linear(2 * node_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Node-level GRU update gate and prediction readout
        self.gru_cell = nn.GRUCell(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.pred_layer = nn.Linear(hidden_dim, 1)

    def _compute_read_weights(self, c_t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Computes addressing weights w_t in R^{B x C} for Hook 2 (on_read)."""
        if self.read_mode == "target":
            return F.one_hot(c_t, num_classes=self.num_skills).to(dtype)
        # "neighborhood": normalized row of A[c_t, :]
        w = self.adj_matrix[c_t].to(dtype)
        row_sum = w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return w / row_sum

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        skills: torch.Tensor = batch["skills"]          # [B, L]
        responses: torch.Tensor = batch["responses"]    # [B, L]
        mask: torch.Tensor = batch["mask"]              # [B, L]
        delta_t: torch.Tensor = batch["delta_t"]        # [B, L]
        history_meta: Dict[str, torch.Tensor] = batch["history_meta"]

        B, L = skills.shape
        C = self.num_skills
        D = self.hidden_dim
        device = skills.device

        self.memory.reset_memory(batch_size=B, device=device)

        # Initial concept states H_0 in R^{B x C x D}
        H = torch.zeros(B, C, D, device=device)
        E_all_concepts = self.concept_emb.weight  # [C, emb_dim]
        batch_idx = torch.arange(B, device=device)

        logits_list = []

        for t in range(L):
            step_meta = self.slice_step_meta(history_meta, t)
            dt_t = delta_t[:, t]
            valid_t = mask[:, t].view(B, 1, 1)

            # Hook 1: Passive temporal decay on all concept node states
            H_pre = self.memory.on_pre_step(H, dt_t, step_meta)  # [B, C, D]

            # Hook 2: Retrieve mastery summary for target concept c_t
            c_t = skills[:, t]
            q_t = self.concept_emb(c_t)  # [B, emb_dim]
            w_t = self._compute_read_weights(c_t, H_pre.dtype)  # [B, C]
            read_vec, logit_bias = self.memory.on_read(q_t, H_pre, w_t, step_meta)

            # Predict
            logit_t = self.pred_layer(self.dropout(read_vec))  # [B, 1]
            if logit_bias is not None:
                logit_t = logit_t + logit_bias
            logits_list.append(logit_t.squeeze(-1))

            # Hook 3: Encode interaction x_t = (c_t, r_t) and propagate to graph neighbors
            x_idx = c_t + responses[:, t] * C
            x_t = self.interaction_emb(x_idx)  # [B, emb_dim]

            def default_write_fn(
                state_pre: torch.Tensor,
                interaction_emb: torch.Tensor,
                _weights: torch.Tensor,
            ) -> torch.Tensor:
                # Answered concept state & input: [B, D + emb_dim]
                h_i = state_pre[batch_idx, c_t]  # [B, D]
                z_i = torch.cat([h_i, interaction_emb], dim=-1)  # [B, D + emb_dim]

                # All concepts state & input: [B, C, D + emb_dim]
                e_all = E_all_concepts.unsqueeze(0).expand(B, C, -1)
                z_all = torch.cat([state_pre, e_all], dim=-1)

                # Directed neighbor weights excluding self-loop
                self_mask = F.one_hot(c_t, num_classes=C).bool()  # [B, C]
                a_out = self.adj_matrix[c_t].masked_fill(self_mask, 0.0)      # c_t -> j
                a_in = self.adj_matrix[:, c_t].t().masked_fill(self_mask, 0.0)  # j -> c_t

                # Self transition message for c_t
                m_self = self.f_self(z_i)  # [B, D]

                # Neighbor messages for j != c_t
                z_i_exp = z_i.unsqueeze(1).expand(B, C, -1)
                msg_out = self.f_out(torch.cat([z_i_exp, z_all], dim=-1))
                msg_in = self.f_in(torch.cat([z_all, z_i_exp], dim=-1))
                m_nbr = a_out.unsqueeze(-1) * msg_out + a_in.unsqueeze(-1) * msg_in  # [B, C, D]

                # Combine self & neighbor messages
                m_total = torch.where(self_mask.unsqueeze(-1), m_self.unsqueeze(1), m_nbr)

                # Apply GRU update to active nodes (answered concept + connected neighbors)
                h_gru = self.gru_cell(
                    m_total.reshape(B * C, D),
                    state_pre.reshape(B * C, D),
                ).reshape(B, C, D)

                active_mask = (self_mask | (a_out > 0) | (a_in > 0)).unsqueeze(-1)  # [B, C, 1]
                return torch.where(active_mask, h_gru, state_pre)

            H_next = self.memory.on_write(
                state_pre=H_pre,
                interaction_emb=x_t,
                weights=w_t,
                delta_t=dt_t,
                history_meta=step_meta,
                default_write_fn=default_write_fn,
            )
            H = torch.where(valid_t, H_next, H)

        logits = torch.stack(logits_list, dim=1)  # [B, L]
        preds = torch.sigmoid(logits)
        eval_mask = self.build_eval_mask(mask)

        return {
            "preds": preds,
            "logits": logits,
            "targets": responses.float(),
            "eval_mask": eval_mask,
        }
