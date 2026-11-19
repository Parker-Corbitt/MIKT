"""Knowledge Tracing Models package for MIKT."""
from __future__ import annotations

from typing import Optional

import torch

from Source.config import ModelConfig
from Source.memory import build_memory_module
from Source.models.base_kt import BaseKTModel
from Source.models.dkt import DKT
from Source.models.dkvmn import DKVMN
from Source.models.gkt import GKT


def build_kt_model(
    model_cfg: ModelConfig,
    num_skills: int,
    adj_matrix: Optional[torch.Tensor] = None,
) -> BaseKTModel:
    """
    Instantiates a KT architecture (DKT, DKVMN, or GKT) paired with the specified MemoryModule.
    """
    name = model_cfg.model_name.strip().lower()

    if name == "dkt":
        memory = build_memory_module(
            name=model_cfg.memory_name,
            state_dim=model_cfg.hidden_dim,
            query_dim=model_cfg.emb_dim,
            num_slots=1,
            interaction_dim=model_cfg.emb_dim,
        )
        return DKT(
            num_skills=num_skills,
            emb_dim=model_cfg.emb_dim,
            hidden_dim=model_cfg.hidden_dim,
            dropout=model_cfg.dropout,
            rnn_type=model_cfg.dkt_rnn_type,
            memory_module=memory,
        )

    if name == "dkvmn":
        memory = build_memory_module(
            name=model_cfg.memory_name,
            state_dim=model_cfg.dkvmn_value_dim,
            query_dim=model_cfg.dkvmn_key_dim,
            num_slots=model_cfg.dkvmn_num_slots,
            interaction_dim=model_cfg.dkvmn_value_dim,
        )
        return DKVMN(
            num_skills=num_skills,
            num_slots=model_cfg.dkvmn_num_slots,
            key_dim=model_cfg.dkvmn_key_dim,
            value_dim=model_cfg.dkvmn_value_dim,
            summary_dim=model_cfg.dkvmn_summary_dim,
            dropout=model_cfg.dropout,
            memory_module=memory,
        )

    if name == "gkt":
        if adj_matrix is None:
            raise ValueError("GKT requires `adj_matrix` to be provided.")
        memory = build_memory_module(
            name=model_cfg.memory_name,
            state_dim=model_cfg.hidden_dim,
            query_dim=model_cfg.emb_dim,
            num_slots=num_skills,
            interaction_dim=model_cfg.emb_dim,
        )
        return GKT(
            num_skills=num_skills,
            adj_matrix=adj_matrix,
            emb_dim=model_cfg.emb_dim,
            hidden_dim=model_cfg.hidden_dim,
            dropout=model_cfg.dropout,
            read_mode=model_cfg.gkt_read_mode,
            memory_module=memory,
        )

    raise ValueError(f"Unknown KT model '{model_cfg.model_name}'. Expected 'dkt', 'dkvmn', or 'gkt'.")


__all__ = ["BaseKTModel", "DKT", "DKVMN", "GKT", "build_kt_model"]
