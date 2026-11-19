"""
CLI Experiment Runner for Memory-Integrated Knowledge Tracing (MIKT).

Usage examples:
    # Run a single model + memory pair
    python Source/run_experiment.py --model dkt --memory ebbinghaus --epochs 30

    # Run all KT architectures with Ebbinghaus memory
    python Source/run_experiment.py --model all --memory ebbinghaus --epochs 30

    # Compare multiple memory modules across all architectures
    python Source/run_experiment.py --model all --memory no_memory,ebbinghaus --epochs 30

    # Quick 1-batch forward/backward sanity check
    python Source/run_experiment.py --model all --memory ebbinghaus --smoke_test
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from Source.config import DataConfig, ModelConfig, TrainConfig
from Source.data import build_transition_graph, get_dataloaders
from Source.memory import MEMORY_REGISTRY
from Source.models import build_kt_model
from Source.trainers import KTTrainer, move_batch_to_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_memory_arg(memory_arg: str) -> List[str]:
    arg = memory_arg.strip().lower()
    if arg == "all":
        # Deduplicate aliases like "none" -> "no_memory"
        return [k for k in MEMORY_REGISTRY.keys() if k != "none"]
    return [m.strip().lower() for m in arg.split(",") if m.strip()]


def run_smoke_test(
    models: List[str],
    memories: List[str],
    batch_size: int = 8,
) -> None:
    """Runs a 1-batch forward + backward pass check across all requested (KT x Memory) pairs."""
    data_cfg = DataConfig(batch_size=batch_size)
    train_loader, _, _, info = get_dataloaders(data_cfg)
    adj_matrix = build_transition_graph(
        train_chunks=info["train_chunks"],
        num_skills=info["num_skills"],
        threshold=0.05,
    )
    batch = next(iter(train_loader))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_dev = move_batch_to_device(batch, device)

    print(f"Running 1-batch smoke test on device={device} (batch_size={batch['skills'].shape[0]}, seq_len={batch['skills'].shape[1]})...")
    for memory_name in memories:
        for model_name in models:
            model_cfg = ModelConfig(model_name=model_name, memory_name=memory_name)
            model = build_kt_model(model_cfg, num_skills=info["num_skills"], adj_matrix=adj_matrix).to(device)
            model.train()

            outputs = model(batch_dev)
            loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
            eval_mask = outputs["eval_mask"].float()
            loss = (loss_fn(outputs["logits"], outputs["targets"]) * eval_mask).sum() / eval_mask.sum().clamp(min=1.0)
            loss.backward()

            grad_norm = sum(
                p.grad.detach().norm().item()
                for p in model.parameters()
                if p.grad is not None
            )
            n_params = sum(p.numel() for p in model.parameters())
            print(
                f"  [OK] {model_name.upper():5s} + {memory_name:12s} | "
                f"params={n_params:,} | preds={tuple(outputs['preds'].shape)} | "
                f"loss={loss.item():.4f} | grad_norm_sum={grad_norm:.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="MIKT Experiment Runner")
    parser.add_argument("--model", type=str, default="all", choices=["dkt", "dkvmn", "gkt", "all"])
    parser.add_argument("--memory", type=str, default="no_memory", help="Memory module name, comma-separated list, or 'all'")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--fold", type=int, default=None, help="Optional 5-fold CV index (0..4)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke_test", action="store_true", help="Run 1-batch forward/backward sanity check")
    args = parser.parse_args()

    set_seed(args.seed)
    models = ["dkt", "dkvmn", "gkt"] if args.model == "all" else [args.model]
    memories = parse_memory_arg(args.memory)

    if args.smoke_test:
        run_smoke_test(models=models, memories=memories, batch_size=min(args.batch_size, 16))
        return

    data_cfg = DataConfig(batch_size=args.batch_size, seed=args.seed)
    train_loader, val_loader, test_loader, info = get_dataloaders(data_cfg, fold=args.fold)
    adj_matrix = build_transition_graph(
        train_chunks=info["train_chunks"],
        num_skills=info["num_skills"],
        threshold=0.05,
    )

    summary = []
    for memory_name in memories:
        for model_name in models:
            set_seed(args.seed)
            model_cfg = ModelConfig(model_name=model_name, memory_name=memory_name)
            train_cfg = TrainConfig(
                epochs=args.epochs,
                learning_rate=args.lr,
                patience=args.patience,
                seed=args.seed,
            )
            model = build_kt_model(model_cfg, num_skills=info["num_skills"], adj_matrix=adj_matrix)
            fold_suffix = f"_fold{args.fold}" if args.fold is not None else ""
            run_name = f"{model_name}_{memory_name}{fold_suffix}"

            trainer = KTTrainer(model=model, train_cfg=train_cfg, run_name=run_name)
            res = trainer.fit(train_loader, val_loader, test_loader)
            summary.append((run_name, res["val_metrics"], res["test_metrics"]))

    print("\n=== Experiment Summary ===")
    header = (
        f"{'Run':25s} | {'Val Loss':8s} | {'Val AUC':8s} | {'Val ACC':8s} | {'Val RMSE':8s} | "
        f"{'Test Loss':9s} | {'Test AUC':8s} | {'Test ACC':8s} | {'Test RMSE':9s}"
    )
    print(header)
    print("-" * len(header))
    for run_name, val_m, test_m in summary:
        print(
            f"{run_name:25s} | {val_m['loss']:8.4f} | {val_m['auc']:8.4f} | {val_m['acc']:8.4f} | {val_m['rmse']:8.4f} | "
            f"{test_m['loss']:9.4f} | {test_m['auc']:8.4f} | {test_m['acc']:8.4f} | {test_m['rmse']:9.4f}"
        )


if __name__ == "__main__":
    main()
