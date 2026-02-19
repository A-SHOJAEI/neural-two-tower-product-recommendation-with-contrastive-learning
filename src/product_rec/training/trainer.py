"""Training loop with mixed precision, gradient clipping, and checkpointing."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
import torch.amp
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from product_rec.evaluation.metrics import RetrievalMetrics
from product_rec.models.model import TwoTowerModel

logger = logging.getLogger(__name__)


class Trainer:
    """Handles training, validation, checkpointing, and early stopping."""

    def __init__(
        self,
        model: TwoTowerModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict[str, Any],
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device

        train_cfg = config["training"]
        self.epochs = train_cfg["epochs"]
        self.log_interval = train_cfg["log_interval"]
        self.grad_clip_norm = train_cfg["gradient_clip_norm"]
        self.use_amp = train_cfg["mixed_precision"] and device.type == "cuda"

        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"],
        )

        # Learning rate scheduler with warmup
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=train_cfg["warmup_steps"],
        )
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.epochs * len(train_loader) - train_cfg["warmup_steps"],
            eta_min=1e-6,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[train_cfg["warmup_steps"]],
        )

        # Mixed precision
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Checkpointing
        self.checkpoint_dir = Path(train_cfg["checkpoint_dir"])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Early stopping
        self.patience = train_cfg["early_stopping_patience"]
        self.best_metric = -float("inf")
        self.epochs_without_improvement = 0

        # Logging
        log_dir = Path(config["logging"]["log_dir"])
        self.writer = SummaryWriter(log_dir=str(log_dir)) if config["logging"]["tensorboard"] else None

        self.global_step = 0

    def train(self) -> dict[str, float]:
        """Run the full training loop.

        Returns:
            Dictionary of best validation metrics.
        """
        logger.info("Starting training for %d epochs on %s", self.epochs, self.device)
        best_metrics: dict[str, float] = {}

        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(epoch)
            val_metrics = self._validate(epoch)

            logger.info(
                "Epoch %d/%d - Train Loss: %.4f - Val NDCG@10: %.4f - Val HR@10: %.4f - Temp: %.4f",
                epoch,
                self.epochs,
                train_loss,
                val_metrics.get("ndcg@10", 0.0),
                val_metrics.get("hr@10", 0.0),
                self.model.temperature.item(),
            )

            # Early stopping check
            primary = self.config["evaluation"]["primary_metric"]
            current_metric = val_metrics.get(primary, 0.0)

            if current_metric > self.best_metric:
                self.best_metric = current_metric
                self.epochs_without_improvement = 0
                best_metrics = val_metrics.copy()
                self._save_checkpoint(epoch, is_best=True)
                logger.info("New best %s: %.4f", primary, current_metric)
            else:
                self.epochs_without_improvement += 1
                if self.epochs_without_improvement >= self.patience:
                    logger.info(
                        "Early stopping triggered after %d epochs without improvement",
                        self.patience,
                    )
                    break

            self._save_checkpoint(epoch, is_best=False)

        if self.writer:
            self.writer.close()

        return best_metrics

    def _train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        start = time.time()

        for batch_idx, batch in enumerate(self.train_loader):
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(batch)
                loss = outputs["loss"]

            self.scaler.scale(loss).backward()

            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1

            if self.writer:
                self.writer.add_scalar("train/loss", loss.item(), self.global_step)
                self.writer.add_scalar(
                    "train/lr", self.scheduler.get_last_lr()[0], self.global_step
                )
                self.writer.add_scalar(
                    "train/temperature", self.model.temperature.item(), self.global_step
                )

            if batch_idx % self.log_interval == 0:
                elapsed = time.time() - start
                logger.info(
                    "  Epoch %d [%d/%d] Loss: %.4f  LR: %.2e  (%.1fs)",
                    epoch,
                    batch_idx,
                    len(self.train_loader),
                    loss.item(),
                    self.scheduler.get_last_lr()[0],
                    elapsed,
                )

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def _validate(self, epoch: int) -> dict[str, float]:
        """Run validation and compute retrieval metrics."""
        self.model.eval()
        all_user_embs: list[torch.Tensor] = []
        all_pos_item_embs: list[torch.Tensor] = []
        total_loss = 0.0
        num_batches = 0

        for batch in self.val_loader:
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(batch)

            total_loss += outputs["loss"].item()
            num_batches += 1

            all_user_embs.append(outputs["user_emb"].cpu())
            all_pos_item_embs.append(outputs["pos_item_emb"].cpu())

        user_embs = torch.cat(all_user_embs, dim=0)
        item_embs = torch.cat(all_pos_item_embs, dim=0)

        # Compute ranking metrics using all val items as candidates
        ks = self.config["evaluation"]["ks"]
        metrics = RetrievalMetrics.compute_all_metrics(
            user_embeddings=user_embs,
            item_embeddings=item_embs,
            ks=ks,
        )

        avg_loss = total_loss / max(num_batches, 1)
        metrics["val_loss"] = avg_loss

        if self.writer:
            for name, value in metrics.items():
                self.writer.add_scalar(f"val/{name}", value, epoch)

        return metrics

    def _save_checkpoint(self, epoch: int, is_best: bool) -> None:
        """Save model checkpoint."""
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_metric": self.best_metric,
            "global_step": self.global_step,
            "config": self.config,
        }

        path = self.checkpoint_dir / "last.pt"
        torch.save(state, path)

        if is_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(state, best_path)
            logger.info("Saved best checkpoint to %s", best_path)

    def load_checkpoint(self, path: str | Path) -> int:
        """Load model from checkpoint.

        Returns:
            The epoch number from the loaded checkpoint.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.best_metric = checkpoint["best_metric"]
        self.global_step = checkpoint["global_step"]
        epoch = checkpoint["epoch"]
        logger.info("Loaded checkpoint from epoch %d", epoch)
        return epoch
