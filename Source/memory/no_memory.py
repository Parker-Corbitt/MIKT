"""
NoMemory Module (Phase 1 / 2a Baseline).

Implements pure identity pass-throughs on all three cognitive hooks (`on_pre_step`,
`on_read`, `on_write`), guaranteeing mathematical equivalence with the original
DKT, DKVMN, and GKT architectures.
"""
from __future__ import annotations

from typing import Optional

from Source.memory.base import MemoryModule


class NoMemory(MemoryModule):
    """
    Baseline no-op memory module. All three hooks inherit default identity behavior.
    """

    def __init__(
        self,
        state_dim: int,
        query_dim: int,
        num_slots: int = 1,
        interaction_dim: Optional[int] = None,
    ) -> None:
        super().__init__(
            state_dim=state_dim,
            query_dim=query_dim,
            num_slots=num_slots,
            interaction_dim=interaction_dim,
        )
