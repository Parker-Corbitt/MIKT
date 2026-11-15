"""
Verification and inspection script for the MIKT ASSIST2017 data pipeline.
Runs preprocessing, builds train/val/test DataLoaders, constructs the GKT transition
graph, and prints dataset summary statistics and tensor shapes.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Source.config import DataConfig
from Source.data import build_transition_graph, get_dataloaders


def main() -> None:
    cfg = DataConfig()
    print(f"Loading and preprocessing {cfg.raw_csv_path} ...")
    train_loader, val_loader, test_loader, info = get_dataloaders(cfg, force_reprocess=True)

    num_skills = info["num_skills"]
    train_chunks = info["train_chunks"]
    val_chunks = info["val_chunks"]
    test_chunks = info["test_chunks"]

    total_interactions = sum(len(c["skills"]) for c in train_chunks + val_chunks + test_chunks)
    print("\n=== ASSIST2017 Dataset Summary ===")
    print(f"Unique Skills (C):         {num_skills}")
    print(f"Total Valid Interactions:  {total_interactions}")
    print(f"Total Sequence Chunks:     {len(train_chunks) + len(val_chunks) + len(test_chunks)} (max_seq_len={cfg.max_seq_len})")
    print(f"  - Train Chunks:          {len(train_chunks)}")
    print(f"  - Val Chunks:            {len(val_chunks)}")
    print(f"  - Test Chunks:           {len(test_chunks)}")

    # Inspect a single batch
    batch = next(iter(train_loader))
    print("\n=== Sample Batch Shapes ===")
    print(f"skills:                    {tuple(batch['skills'].shape)} (dtype={batch['skills'].dtype})")
    print(f"responses:                 {tuple(batch['responses'].shape)} (dtype={batch['responses'].dtype})")
    print(f"mask:                      {tuple(batch['mask'].shape)} (dtype={batch['mask'].dtype})")
    print(f"delta_t (hours):           {tuple(batch['delta_t'].shape)} (min={batch['delta_t'].min():.4f}, max={batch['delta_t'].max():.4f})")
    for k, v in batch["history_meta"].items():
        print(f"history_meta['{k}']: {tuple(v.shape)} (dtype={v.dtype})")

    # Build GKT transition graph
    graph_path = cfg.processed_dir / "gkt_transition_graph.pt"
    adj = build_transition_graph(
        train_chunks=train_chunks,
        num_skills=num_skills,
        threshold=0.05,
        add_self_loops=True,
        normalize=True,
        save_path=graph_path,
    )
    non_zero_edges = int((adj > 0).sum().item())
    print("\n=== GKT Concept Transition Graph ===")
    print(f"Adjacency Matrix Shape:    {tuple(adj.shape)}")
    print(f"Active Directed Edges:     {non_zero_edges} / {num_skills * num_skills}")
    print(f"Saved Graph To:            {graph_path}")


if __name__ == "__main__":
    main()
