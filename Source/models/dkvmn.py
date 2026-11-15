"""
Dynamic Key-Value Memory Networks (DKVMN) with Three-Hook Cognitive Memory Integration.

Reference: Zhang et al. (2017), "Dynamic Key-Value Memory Networks for Knowledge Tracing" (WWW 2017).

Step-wise Cognitive Lifecycle (for t = 0 .. L-1):
  1. Hook 1 (`on_pre_step`): Attenuates dynamic value matrix M_{t-1}^v toward baseline prior M_0^v
     via M_t^{v,-} = M_0^v + on_pre_step(M_{t-1}^v - M_0^v, delta_t_t, meta_t).
  2. Hook 2 (`on_read`): Computes correlation weights w_t = Softmax(q_t^T M^k) and retrieves
     read vector r_t, logit_bias = on_read(q_t, M_t^{v,-}, w_t, meta_t).
  3. Predict: Summary f_t = tanh(W_1 [r_t ; q_t] + b_1), logit_t = W_2 dropout(f_t) + b_2 + logit_bias.
  4. Hook 3 (`on_write`): Wraps the Erase-Add update equation with `memory.on_write`.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from Source.memory.base import MemoryModule
from Source.memory.no_memory import NoMemory
from Source.models.base_kt import BaseKTModel


class DKVMN(BaseKTModel):
    """Dynamic Key-Value Memory Networks wired with the 3-hook MemoryModule."""

    def __init__(
        self,
        num_skills: int,
        num_slots: int = 20,
        key_dim: int = 64,
        value_dim: int = 128,
        summary_dim: int = 64,
        dropout: float = 0.2,
        memory_module: Optional[MemoryModule] = None,
    ) -> None:
        if memory_module is None:
            memory_module = NoMemory(state_dim=value_dim, query_dim=key_dim, num_slots=num_slots)
        super().__init__(num_skills=num_skills, memory_module=memory_module)

        self.num_slots = num_slots
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.summary_dim = summary_dim

        # Static key memory M^k [N, d_k] and learnable initial value memory M_0^v [1, N, d_v]
        self.M_k = nn.Parameter(torch.empty(num_slots, key_dim))
        self.M_v0 = nn.Parameter(torch.empty(1, num_slots, value_dim))
        nn.init.kaiming_normal_(self.M_k)
        nn.init.kaiming_normal_(self.M_v0)

        # Embeddings for target skill query and interaction value
        self.q_embed = nn.Embedding(num_skills, key_dim)
        self.x_embed = nn.Embedding(2 * num_skills, value_dim)

        # Readout / summary network
        self.f_layer = nn.Linear(value_dim + key_dim, summary_dim)
        self.dropout = nn.Dropout(dropout)
        self.p_layer = nn.Linear(summary_dim, 1)

        # Write (Erase & Add) projections
        self.erase_layer = nn.Linear(value_dim, value_dim)
        self.add_layer = nn.Linear(value_dim, value_dim)

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        skills: torch.Tensor = batch["skills"]          # [B, L]
        responses: torch.Tensor = batch["responses"]    # [B, L]
        mask: torch.Tensor = batch["mask"]              # [B, L]
        delta_t: torch.Tensor = batch["delta_t"]        # [B, L]
        history_meta: Dict[str, torch.Tensor] = batch["history_meta"]

        B, L = skills.shape
        device = skills.device

        self.memory.reset_memory(batch_size=B, device=device)

        M_v0_batch = self.M_v0.expand(B, -1, -1)  # [B, N, d_v]
        M_v = M_v0_batch.clone()

        logits_list = []

        for t in range(L):
            step_meta = self.slice_step_meta(history_meta, t)
            dt_t = delta_t[:, t]
            valid_t = mask[:, t].view(B, 1, 1)

            # Hook 1: Attenuate M_{t-1}^v toward baseline prior M_0^v
            M_v_pre = M_v0_batch + self.memory.on_pre_step(M_v - M_v0_batch, dt_t, step_meta)

            # Addressing weights w_t = Softmax(q_t^T M^k)
            c_t = skills[:, t]
            q_t = self.q_embed(c_t)  # [B, d_k]
            w_t = F.softmax(torch.matmul(q_t, self.M_k.t()), dim=-1)  # [B, N]

            # Hook 2: Cognitive retrieval / modulation
            read_vec, logit_bias = self.memory.on_read(q_t, M_v_pre, w_t, step_meta)

            # Predict
            f_t = torch.tanh(self.f_layer(torch.cat([read_vec, q_t], dim=-1)))
            logit_t = self.p_layer(self.dropout(f_t))  # [B, 1]
            if logit_bias is not None:
                logit_t = logit_t + logit_bias
            logits_list.append(logit_t.squeeze(-1))

            # Hook 3: Erase-Add update wrapped by MemoryModule
            x_idx = c_t + responses[:, t] * self.num_skills
            v_t = self.x_embed(x_idx)  # [B, d_v]

            def default_write_fn(
                state_pre: torch.Tensor,
                interaction_emb: torch.Tensor,
                weights: torch.Tensor,
            ) -> torch.Tensor:
                erase_t = torch.sigmoid(self.erase_layer(interaction_emb)).unsqueeze(1)  # [B, 1, d_v]
                add_t = torch.tanh(self.add_layer(interaction_emb)).unsqueeze(1)         # [B, 1, d_v]
                w_exp = weights.unsqueeze(-1)                                            # [B, N, 1]
                M_erased = state_pre * (1.0 - w_exp * erase_t)
                return M_erased + w_exp * add_t

            M_v_next = self.memory.on_write(
                state_pre=M_v_pre,
                interaction_emb=v_t,
                weights=w_t,
                delta_t=dt_t,
                history_meta=step_meta,
                default_write_fn=default_write_fn,
            )
            M_v = torch.where(valid_t, M_v_next, M_v)

        logits = torch.stack(logits_list, dim=1)  # [B, L]
        preds = torch.sigmoid(logits)
        eval_mask = self.build_eval_mask(mask)

        return {
            "preds": preds,
            "logits": logits,
            "targets": responses.float(),
            "eval_mask": eval_mask,
        }
