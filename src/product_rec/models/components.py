"""Tower components for the two-tower recommendation model."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Multi-layer perceptron with ReLU activations and dropout."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UserTower(nn.Module):
    """User representation tower.

    Produces a 128-dim user embedding from:
      - User ID embedding (user_id_embed_dim)
      - Mean-pooled interaction history item embeddings
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        user_id_embed_dim: int = 64,
        item_id_embed_dim: int = 64,
        hidden_dim: int = 256,
        output_dim: int = 128,
        num_hidden_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, user_id_embed_dim, padding_idx=0)
        self.history_item_embedding = nn.Embedding(num_items, item_id_embed_dim, padding_idx=0)

        mlp_input_dim = user_id_embed_dim + item_id_embed_dim
        self.mlp = MLP(
            input_dim=mlp_input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_hidden_layers,
            dropout=dropout,
        )

    def forward(
        self,
        user_idx: torch.Tensor,
        history: torch.Tensor,
        history_len: torch.Tensor,
    ) -> torch.Tensor:
        """Compute user tower output.

        Args:
            user_idx: (B,) user indices.
            history: (B, max_history_len) padded item indices.
            history_len: (B,) actual history lengths.

        Returns:
            (B, output_dim) L2-normalized user embeddings.
        """
        user_emb = self.user_embedding(user_idx)  # (B, user_id_embed_dim)

        history_emb = self.history_item_embedding(history)  # (B, L, item_id_embed_dim)

        # Mean pooling with masking
        mask = (history != 0).unsqueeze(-1).float()  # (B, L, 1)
        lengths = history_len.clamp(min=1).unsqueeze(-1).float()  # (B, 1)
        pooled = (history_emb * mask).sum(dim=1) / lengths  # (B, item_id_embed_dim)

        combined = torch.cat([user_emb, pooled], dim=-1)  # (B, user_id + item_id)
        output = self.mlp(combined)  # (B, output_dim)

        return nn.functional.normalize(output, p=2, dim=-1)


class ItemTower(nn.Module):
    """Item representation tower.

    Produces a 128-dim item embedding from:
      - Item ID embedding (item_id_embed_dim)
      - Pre-computed MiniLM text embedding (384-dim)
      - Category embedding (category_embed_dim)
      - Normalized price scalar
    """

    def __init__(
        self,
        num_items: int,
        num_categories: int,
        item_id_embed_dim: int = 64,
        text_embed_dim: int = 384,
        category_embed_dim: int = 32,
        hidden_dim: int = 256,
        output_dim: int = 128,
        num_hidden_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.item_embedding = nn.Embedding(num_items, item_id_embed_dim, padding_idx=0)
        self.category_embedding = nn.Embedding(num_categories, category_embed_dim, padding_idx=0)

        self.text_projection = nn.Linear(text_embed_dim, item_id_embed_dim)
        self.price_projection = nn.Linear(1, 16)

        mlp_input_dim = item_id_embed_dim + item_id_embed_dim + category_embed_dim + 16
        self.mlp = MLP(
            input_dim=mlp_input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_hidden_layers,
            dropout=dropout,
        )

    def forward(
        self,
        item_idx: torch.Tensor,
        item_text_emb: torch.Tensor,
        item_category: torch.Tensor,
        item_price: torch.Tensor,
    ) -> torch.Tensor:
        """Compute item tower output.

        Args:
            item_idx: (B,) or (B, K) item indices.
            item_text_emb: (B, 384) or (B, K, 384) precomputed text embeddings.
            item_category: (B,) or (B, K) category indices.
            item_price: (B,) or (B, K) raw price values.

        Returns:
            (B, output_dim) or (B, K, output_dim) L2-normalized item embeddings.
        """
        has_neg_dim = item_idx.dim() == 2

        if has_neg_dim:
            B, K = item_idx.shape
            item_idx = item_idx.reshape(B * K)
            item_text_emb = item_text_emb.reshape(B * K, -1)
            item_category = item_category.reshape(B * K)
            item_price = item_price.reshape(B * K)

        item_emb = self.item_embedding(item_idx)
        text_proj = self.text_projection(item_text_emb)
        cat_emb = self.category_embedding(item_category)
        price_feat = self.price_projection(item_price.unsqueeze(-1))

        combined = torch.cat([item_emb, text_proj, cat_emb, price_feat], dim=-1)
        output = self.mlp(combined)
        output = nn.functional.normalize(output, p=2, dim=-1)

        if has_neg_dim:
            output = output.reshape(B, K, -1)

        return output
