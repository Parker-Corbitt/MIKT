"""Cognitive Memory Modules package for MIKT."""
from __future__ import annotations

from Source.memory.base import MemoryModule
from Source.memory.ebbinghaus import EbbinghausMemory
from Source.memory.no_memory import NoMemory
from Source.memory.sam import SAMMemory

MEMORY_REGISTRY = {
    "no_memory": NoMemory,
    "none": NoMemory,
    "ebbinghaus": EbbinghausMemory,
    "sam": SAMMemory,
}


def build_memory_module(
    name: str,
    state_dim: int,
    query_dim: int,
    num_slots: int = 1,
    **kwargs,
) -> MemoryModule:
    """Factory function to instantiate a registered MemoryModule by name."""
    key = name.strip().lower()
    if key not in MEMORY_REGISTRY:
        available = ", ".join(sorted(MEMORY_REGISTRY.keys()))
        raise ValueError(f"Unknown memory module '{name}'. Available: {available}")
    return MEMORY_REGISTRY[key](
        state_dim=state_dim,
        query_dim=query_dim,
        num_slots=num_slots,
        **kwargs,
    )


__all__ = [
    "MemoryModule",
    "NoMemory",
    "EbbinghausMemory",
    "SAMMemory",
    "MEMORY_REGISTRY",
    "build_memory_module",
]
