"""Unified Training, Validation, and Test Evaluation Harness for MIKT."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from Source.config import TrainConfig
from Source.models.base_kt import BaseKTModel
from Source.trainers.metrics import compute_kt_metrics


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Moves all batch tensors and nested `history_meta` tensors to `device`."""
    moved: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            moved[k] = v.to(device, non_blocking=True)
        elif isinstance(v, dict):
            moved[k] = {
                sub_k: sub_v.to(device, non_blocking=True)
                if isinstance(sub_v, torch.Tensor)
                else sub_v
                for sub_k, sub_v in v.items()
            }
        else:
            moved[k] = v
    return moved


class KTTrainer:
    """
    Trains and evaluates any BaseKTModel (DKT, DKVMN, GKT) paired with any MemoryModule
    using identical masked BCEWithLogitsLoss, early stopping on Validation AUC, and
    standardized test reporting.
    """

    def __init__(
        self,
        model: BaseKTModel,
        train_cfg: Optional[TrainConfig] = None,
        run_name: str = "experiment",
    ) -> None:
        self.cfg = train_cfg or TrainConfig()
        self.run_name = run_name

        if self.cfg.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.cfg.device)

        self.model = model.to(self.device)
        self.criterion = nn.BCEWithLogitsLoss(reduction="none")
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
        )

        self.cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.results_dir.mkdir(parents=True, exist_ok=True)
        self.best_ckpt_path = self.cfg.checkpoint_dir / f"{self.run_name}_best.pt"

    def _compute_masked_loss(self, outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        logits = outputs["logits"]
        targets = outputs["targets"]
        eval_mask = outputs["eval_mask"].float()
        raw_loss = self.criterion(logits, targets)
        denom = eval_mask.sum().clamp(min=1.0)
        return (raw_loss * eval_mask).sum() / denom

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_steps = 0
        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []

        for batch in train_loader:
            batch = move_batch_to_device(batch, self.device)
            self.optimizer.zero_grad()

            outputs = self.model(batch)
            loss = self._compute_masked_loss(outputs)
            loss.backward()

            if self.cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()

            eval_mask = outputs["eval_mask"]
            valid_count = int(eval_mask.sum().item())
            total_loss += float(loss.item()) * max(valid_count, 1)
            total_steps += max(valid_count, 1)

            with torch.no_grad():
                masked_preds = outputs["preds"][eval_mask].detach().cpu().numpy()
                masked_targets = outputs["targets"][eval_mask].detach().cpu().numpy()
                all_preds.append(masked_preds)
                all_targets.append(masked_targets)

        preds_np = np.concatenate(all_preds) if all_preds else np.array([])
        targets_np = np.concatenate(all_targets) if all_targets else np.array([])
        metrics = compute_kt_metrics(preds_np, targets_np)
        metrics["loss"] = total_loss / max(total_steps, 1)
        return metrics

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_steps = 0
        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []

        for batch in loader:
            batch = move_batch_to_device(batch, self.device)
            outputs = self.model(batch)
            loss = self._compute_masked_loss(outputs)

            eval_mask = outputs["eval_mask"]
            valid_count = int(eval_mask.sum().item())
            total_loss += float(loss.item()) * max(valid_count, 1)
            total_steps += max(valid_count, 1)

            all_preds.append(outputs["preds"][eval_mask].cpu().numpy())
            all_targets.append(outputs["targets"][eval_mask].cpu().numpy())

        preds_np = np.concatenate(all_preds) if all_preds else np.array([])
        targets_np = np.concatenate(all_targets) if all_targets else np.array([])
        metrics = compute_kt_metrics(preds_np, targets_np)
        metrics["loss"] = total_loss / max(total_steps, 1)
        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        best_val_auc = -1.0
        best_epoch = 0
        epochs_no_improve = 0
        history: List[Dict[str, Any]] = []

        if verbose:
            n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"\n[{self.run_name}] Device={self.device}, Trainable Params={n_params:,}")

        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            elapsed = time.perf_counter() - t0

            epoch_record = {
                "epoch": epoch,
                "elapsed_sec": round(elapsed, 2),
                "train": train_metrics,
                "val": val_metrics,
            }
            history.append(epoch_record)

            improved = val_metrics["auc"] > best_val_auc
            if improved:
                best_val_auc = val_metrics["auc"]
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(self.model.state_dict(), self.best_ckpt_path)
            else:
                epochs_no_improve += 1

            if verbose:
                mark = " *" if improved else ""
                print(
                    f"Epoch {epoch:02d}/{self.cfg.epochs:02d} ({elapsed:.1f}s) | "
                    f"Train Loss={train_metrics['loss']:.4f} AUC={train_metrics['auc']:.4f} | "
                    f"Val Loss={val_metrics['loss']:.4f} AUC={val_metrics['auc']:.4f} "
                    f"ACC={val_metrics['acc']:.4f} RMSE={val_metrics['rmse']:.4f}{mark}"
                )

            if epochs_no_improve >= self.cfg.patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (best epoch={best_epoch}, val AUC={best_val_auc:.4f}).")
                break

        # Load best checkpoint for test evaluation
        if self.best_ckpt_path.exists():
            self.model.load_state_dict(torch.load(self.best_ckpt_path, map_location=self.device, weights_only=True))

        best_val_metrics = self.evaluate(val_loader)
        test_metrics = self.evaluate(test_loader) if test_loader is not None else {}

        result = {
            "run_name": self.run_name,
            "best_epoch": best_epoch,
            "val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "history": history,
        }

        if verbose and test_metrics:
            print(
                f"[{self.run_name}] Test Results (from Epoch {best_epoch}): "
                f"AUC={test_metrics['auc']:.4f} | ACC={test_metrics['acc']:.4f} | "
                f"RMSE={test_metrics['rmse']:.4f} | MAE={test_metrics['mae']:.4f}"
            )

        out_path = self.cfg.results_dir / f"{self.run_name}_results.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        return result
