"""Two-tower model with InfoNCE contrastive loss."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from product_rec.models.components import ItemTower, UserTower

logger = logging.getLogger(__name__)


class TwoTowerModel(nn.Module):
    """Neural two-tower model for product recommendation.

    Uses separate user and item towers to produce embeddings in a shared
    128-dimensional space, trained with InfoNCE contrastive loss using
    in-batch negatives and optional hard negatives.
    """

    def __init__(self, config: dict[str, Any], num_users: int, num_items: int, num_categories: int) -> None:
        super().__init__()
        model_cfg = config["model"]

        self.user_tower = UserTower(
            num_users=num_users,
            num_items=num_items,
            user_id_embed_dim=model_cfg["user_id_embed_dim"],
            item_id_embed_dim=model_cfg["item_id_embed_dim"],
            hidden_dim=model_cfg["hidden_dim"],
            output_dim=model_cfg["embedding_dim"],
            num_hidden_layers=model_cfg["num_hidden_layers"],
            dropout=model_cfg["dropout"],
        )

        self.item_tower = ItemTower(
            num_items=num_items,
            num_categories=num_categories,
            item_id_embed_dim=model_cfg["item_id_embed_dim"],
            text_embed_dim=model_cfg["text_embed_dim"],
            category_embed_dim=model_cfg["category_embed_dim"],
            hidden_dim=model_cfg["hidden_dim"],
            output_dim=model_cfg["embedding_dim"],
            num_hidden_layers=model_cfg["num_hidden_layers"],
            dropout=model_cfg["dropout"],
        )

        # Learnable temperature for InfoNCE
        init_temp = model_cfg["temperature_init"]
        if model_cfg["learnable_temperature"]:
            self.log_temperature = nn.Parameter(
                torch.tensor(init_temp).log()
            )
        else:
            self.register_buffer(
                "log_temperature", torch.tensor(init_temp).log()
            )

    @property
    def temperature(self) -> torch.Tensor:
        """Current temperature value (always positive via exp)."""
        return self.log_temperature.exp().clamp(min=0.01, max=1.0)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Forward pass computing user and item embeddings.

        Args:
            batch: Dictionary from InteractionDataset.__getitem__.

        Returns:
            Dictionary with 'user_emb', 'pos_item_emb', and optionally
            'hard_neg_emb' tensors, plus computed 'loss'.
        """
        # User tower
        user_emb = self.user_tower(
            user_idx=batch["user_idx"],
            history=batch["history"],
            history_len=batch["history_len"],
        )  # (B, D)

        # Positive item tower
        pos_item_emb = self.item_tower(
            item_idx=batch["item_idx"],
            item_text_emb=batch["item_text_emb"],
            item_category=batch["item_category"],
            item_price=batch["item_price"],
        )  # (B, D)

        result = {"user_emb": user_emb, "pos_item_emb": pos_item_emb}

        # Hard negatives
        if "hard_neg_items" in batch:
            hard_neg_emb = self.item_tower(
                item_idx=batch["hard_neg_items"],
                item_text_emb=batch["hard_neg_text_embs"],
                item_category=batch["hard_neg_categories"],
                item_price=batch["hard_neg_prices"],
            )  # (B, K, D)
            result["hard_neg_emb"] = hard_neg_emb

        # Compute loss
        loss = self.compute_infonce_loss(
            user_emb=user_emb,
            pos_item_emb=pos_item_emb,
            hard_neg_emb=result.get("hard_neg_emb"),
        )
        result["loss"] = loss

        return result

    def compute_infonce_loss(
        self,
        user_emb: torch.Tensor,
        pos_item_emb: torch.Tensor,
        hard_neg_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute InfoNCE loss with in-batch negatives and optional hard negatives.

        Args:
            user_emb: (B, D) normalized user embeddings.
            pos_item_emb: (B, D) normalized positive item embeddings.
            hard_neg_emb: (B, K, D) normalized hard negative item embeddings.

        Returns:
            Scalar InfoNCE loss.
        """
        temperature = self.temperature
        B = user_emb.shape[0]

        # In-batch negative similarity: (B, B)
        logits_in_batch = torch.mm(user_emb, pos_item_emb.t()) / temperature

        if hard_neg_emb is not None:
            # Hard negative similarity: (B, K)
            logits_hard_neg = torch.bmm(
                hard_neg_emb, user_emb.unsqueeze(-1)
            ).squeeze(-1) / temperature  # (B, K)

            # Combine: positive is at index 0 for each row
            # logits = [pos_score, in_batch_neg_scores, hard_neg_scores]
            pos_scores = logits_in_batch.diag().unsqueeze(1)  # (B, 1)

            # Remove diagonal (self) from in-batch logits
            mask = ~torch.eye(B, dtype=torch.bool, device=user_emb.device)
            in_batch_neg_scores = logits_in_batch.masked_select(mask).reshape(B, B - 1)

            all_logits = torch.cat(
                [pos_scores, in_batch_neg_scores, logits_hard_neg], dim=1
            )  # (B, 1 + (B-1) + K)

            labels = torch.zeros(B, dtype=torch.long, device=user_emb.device)
            loss = F.cross_entropy(all_logits, labels)
        else:
            # Standard in-batch negatives only
            labels = torch.arange(B, device=user_emb.device)
            loss = F.cross_entropy(logits_in_batch, labels)

        return loss

    def get_user_embeddings(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute only user embeddings (for inference)."""
        return self.user_tower(
            user_idx=batch["user_idx"],
            history=batch["history"],
            history_len=batch["history_len"],
        )

    def get_item_embeddings(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute only item embeddings (for index building)."""
        return self.item_tower(
            item_idx=batch["item_idx"],
            item_text_emb=batch["item_text_emb"],
            item_category=batch["item_category"],
            item_price=batch["item_price"],
        )
