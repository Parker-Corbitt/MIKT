"""
Deep Knowledge Tracing (DKT) with Three-Hook Cognitive Memory Integration.

Reference: Piech et al. (2015), "Deep Knowledge Tracing" (NeurIPS 2015).

Step-wise Cognitive Lifecycle (for t = 0 .. L-1):
  1. Hook 1 (`on_pre_step`): Applies temporal decay to hidden state h_{t-1} (and c_{t-1})
     using elapsed time delta_t_t.
  2. Hook 2 (`on_read`): Queries decayed state h_t^- with target skill embedding q_t
     to retrieve read_vector r_t and optional logit_bias.
  3. Predict: Projects r_t -> C skill logits, gathers target skill q_t, adds logit_bias.
  4. Hook 3 (`on_write`): Updates state via LSTMCell/GRUCell wrapped by `memory.on_write`
     after observing interaction x_t = q_t + r_t * C.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from Source.memory.base import MemoryModule
from Source.memory.no_memory import NoMemory
from Source.models.base_kt import BaseKTModel


class DKT(BaseKTModel):
    """Deep Knowledge Tracing model wired with the 3-hook MemoryModule."""

    def __init__(
        self,
        num_skills: int,
        emb_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        rnn_type: str = "lstm",
        memory_module: Optional[MemoryModule] = None,
    ) -> None:
        if memory_module is None:
            memory_module = NoMemory(state_dim=hidden_dim, query_dim=emb_dim, num_slots=1)
        super().__init__(num_skills=num_skills, memory_module=memory_module)

        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.rnn_type = rnn_type.lower()

        # Interaction embedding: x_t = skill_t + response_t * C
        self.x_embed = nn.Embedding(2 * num_skills, emb_dim)
        # Target skill query embedding for Hook 2 (on_read)
        self.q_embed = nn.Embedding(num_skills, emb_dim)

        if self.rnn_type == "lstm":
            self.rnn_cell = nn.LSTMCell(emb_dim, hidden_dim)
        elif self.rnn_type == "gru":
            self.rnn_cell = nn.GRUCell(emb_dim, hidden_dim)
        else:
            raise ValueError(f"Unsupported rnn_type '{rnn_type}'. Expected 'lstm' or 'gru'.")

        self.dropout = nn.Dropout(dropout)
        self.out_layer = nn.Linear(hidden_dim, num_skills)

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        skills: torch.Tensor = batch["skills"]          # [B, L]
        responses: torch.Tensor = batch["responses"]    # [B, L]
        mask: torch.Tensor = batch["mask"]              # [B, L]
        delta_t: torch.Tensor = batch["delta_t"]        # [B, L]
        history_meta: Dict[str, torch.Tensor] = batch["history_meta"]

        B, L = skills.shape
        device = skills.device

        self.memory.reset_memory(batch_size=B, device=device)

        h = torch.zeros(B, self.hidden_dim, device=device)
        c = torch.zeros(B, self.hidden_dim, device=device) if self.rnn_type == "lstm" else None
        weights = torch.ones(B, 1, device=device)

        logits_list = []

        for t in range(L):
            step_meta = self.slice_step_meta(history_meta, t)
            dt_t = delta_t[:, t]
            valid_t = mask[:, t].unsqueeze(-1)  # [B, 1]

            # Hook 1: Passive temporal decay between t-1 and t
            h_pre = self.memory.on_pre_step(h.unsqueeze(1), dt_t, step_meta)  # [B, 1, D]
            c_pre = (
                self.memory.on_pre_step(c.unsqueeze(1), dt_t, step_meta).squeeze(1)
                if c is not None
                else None
            )

            # Hook 2: Probe decayed state with target skill embedding q_t
            c_t = skills[:, t]
            q_t = self.q_embed(c_t)  # [B, emb_dim]
            read_vec, logit_bias = self.memory.on_read(q_t, h_pre, weights, step_meta)

            # Predict mastery for target skill c_t
            all_logits = self.out_layer(self.dropout(read_vec))  # [B, C]
            logit_t = all_logits.gather(1, c_t.unsqueeze(1))     # [B, 1]
            if logit_bias is not None:
                logit_t = logit_t + logit_bias
            logits_list.append(logit_t.squeeze(-1))

            # Hook 3: Encode observed interaction (c_t, r_t)
            x_idx = c_t + responses[:, t] * self.num_skills
            x_t = self.x_embed(x_idx)  # [B, emb_dim]

            cell_box = [c_pre]

            def default_write_fn(
                state_pre: torch.Tensor,
                interaction_emb: torch.Tensor,
                _w: torch.Tensor,
            ) -> torch.Tensor:
                h_s = state_pre.squeeze(1)
                if self.rnn_type == "lstm":
                    h_next, c_next = self.rnn_cell(interaction_emb, (h_s, cell_box[0]))
                    cell_box[0] = c_next
                else:
                    h_next = self.rnn_cell(interaction_emb, h_s)
                return h_next.unsqueeze(1)

            h_post = self.memory.on_write(
                state_pre=h_pre,
                interaction_emb=x_t,
                weights=weights,
                delta_t=dt_t,
                history_meta=step_meta,
                default_write_fn=default_write_fn,
            )

            h_next_step = h_post.squeeze(1)
            h = torch.where(valid_t, h_next_step, h)
            if c is not None and cell_box[0] is not None:
                c = torch.where(valid_t, cell_box[0], c)

        logits = torch.stack(logits_list, dim=1)  # [B, L]
        preds = torch.sigmoid(logits)
        eval_mask = self.build_eval_mask(mask)

        return {
            "preds": preds,
            "logits": logits,
            "targets": responses.float(),
            "eval_mask": eval_mask,
        }
