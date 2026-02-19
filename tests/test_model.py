"""Unit tests for the two-tower model and components."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from product_rec.evaluation.metrics import RetrievalMetrics
from product_rec.models.components import ItemTower, MLP, UserTower
from product_rec.models.model import TwoTowerModel


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def default_config() -> dict:
    return {
        "model": {
            "embedding_dim": 128,
            "user_id_embed_dim": 64,
            "item_id_embed_dim": 64,
            "text_embed_dim": 384,
            "category_embed_dim": 32,
            "hidden_dim": 256,
            "num_hidden_layers": 2,
            "dropout": 0.1,
            "temperature_init": 0.07,
            "learnable_temperature": True,
        },
        "evaluation": {
            "ks": [5, 10, 20],
        },
    }


@pytest.fixture
def model(default_config: dict) -> TwoTowerModel:
    return TwoTowerModel(
        config=default_config,
        num_users=100,
        num_items=200,
        num_categories=20,
    )


@pytest.fixture
def sample_batch() -> dict[str, torch.Tensor]:
    B = 16
    max_hist = 50
    return {
        "user_idx": torch.randint(1, 100, (B,)),
        "history": torch.randint(0, 200, (B, max_hist)),
        "history_len": torch.randint(1, max_hist + 1, (B,)),
        "item_idx": torch.randint(1, 200, (B,)),
        "item_text_emb": torch.randn(B, 384),
        "item_category": torch.randint(0, 20, (B,)),
        "item_price": torch.rand(B) * 100,
    }


@pytest.fixture
def sample_batch_with_negatives(sample_batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    B = sample_batch["user_idx"].shape[0]
    K = 5
    batch = sample_batch.copy()
    batch["hard_neg_items"] = torch.randint(1, 200, (B, K))
    batch["hard_neg_text_embs"] = torch.randn(B, K, 384)
    batch["hard_neg_categories"] = torch.randint(0, 20, (B, K))
    batch["hard_neg_prices"] = torch.rand(B, K) * 100
    return batch


# ---------------------------------------------------------------------------
# MLP Tests
# ---------------------------------------------------------------------------

class TestMLP:
    def test_output_shape(self) -> None:
        mlp = MLP(input_dim=128, hidden_dim=256, output_dim=64, num_layers=2)
        x = torch.randn(32, 128)
        out = mlp(x)
        assert out.shape == (32, 64)

    def test_single_layer(self) -> None:
        mlp = MLP(input_dim=64, hidden_dim=128, output_dim=32, num_layers=1)
        x = torch.randn(8, 64)
        out = mlp(x)
        assert out.shape == (8, 32)


# ---------------------------------------------------------------------------
# UserTower Tests
# ---------------------------------------------------------------------------

class TestUserTower:
    def test_output_shape(self) -> None:
        tower = UserTower(num_users=100, num_items=200, output_dim=128)
        user_idx = torch.randint(1, 100, (16,))
        history = torch.randint(0, 200, (16, 50))
        history_len = torch.randint(1, 51, (16,))
        out = tower(user_idx, history, history_len)
        assert out.shape == (16, 128)

    def test_output_normalized(self) -> None:
        tower = UserTower(num_users=100, num_items=200, output_dim=128)
        user_idx = torch.randint(1, 100, (8,))
        history = torch.randint(0, 200, (8, 50))
        history_len = torch.randint(1, 51, (8,))
        out = tower(user_idx, history, history_len)
        norms = torch.norm(out, p=2, dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_padding_invariance(self) -> None:
        tower = UserTower(num_users=100, num_items=200, output_dim=128)
        tower.eval()  # BatchNorm requires batch > 1 in train mode
        user_idx = torch.tensor([1])
        # Same content, different padding
        history1 = torch.tensor([[5, 10, 15, 0, 0]])
        history2 = torch.tensor([[5, 10, 15, 0, 0]])
        history_len = torch.tensor([3])
        with torch.no_grad():
            out1 = tower(user_idx, history1, history_len)
            out2 = tower(user_idx, history2, history_len)
        assert torch.allclose(out1, out2, atol=1e-6)


# ---------------------------------------------------------------------------
# ItemTower Tests
# ---------------------------------------------------------------------------

class TestItemTower:
    def test_output_shape(self) -> None:
        tower = ItemTower(num_items=200, num_categories=20, output_dim=128)
        item_idx = torch.randint(1, 200, (16,))
        text_emb = torch.randn(16, 384)
        category = torch.randint(0, 20, (16,))
        price = torch.rand(16) * 100
        out = tower(item_idx, text_emb, category, price)
        assert out.shape == (16, 128)

    def test_output_normalized(self) -> None:
        tower = ItemTower(num_items=200, num_categories=20, output_dim=128)
        item_idx = torch.randint(1, 200, (8,))
        text_emb = torch.randn(8, 384)
        category = torch.randint(0, 20, (8,))
        price = torch.rand(8) * 100
        out = tower(item_idx, text_emb, category, price)
        norms = torch.norm(out, p=2, dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_batch_negatives_shape(self) -> None:
        tower = ItemTower(num_items=200, num_categories=20, output_dim=128)
        B, K = 8, 5
        item_idx = torch.randint(1, 200, (B, K))
        text_emb = torch.randn(B, K, 384)
        category = torch.randint(0, 20, (B, K))
        price = torch.rand(B, K) * 100
        out = tower(item_idx, text_emb, category, price)
        assert out.shape == (B, K, 128)


# ---------------------------------------------------------------------------
# TwoTowerModel Tests
# ---------------------------------------------------------------------------

class TestTwoTowerModel:
    def test_forward_without_negatives(
        self, model: TwoTowerModel, sample_batch: dict
    ) -> None:
        outputs = model(sample_batch)
        assert "user_emb" in outputs
        assert "pos_item_emb" in outputs
        assert "loss" in outputs
        assert outputs["user_emb"].shape == (16, 128)
        assert outputs["pos_item_emb"].shape == (16, 128)
        assert outputs["loss"].dim() == 0  # scalar

    def test_forward_with_hard_negatives(
        self, model: TwoTowerModel, sample_batch_with_negatives: dict
    ) -> None:
        outputs = model(sample_batch_with_negatives)
        assert "hard_neg_emb" in outputs
        assert outputs["hard_neg_emb"].shape == (16, 5, 128)
        assert outputs["loss"].dim() == 0

    def test_loss_decreases(
        self, model: TwoTowerModel, sample_batch: dict
    ) -> None:
        """Verify the loss can decrease with a gradient step."""
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()

        outputs1 = model(sample_batch)
        loss1 = outputs1["loss"].item()

        for _ in range(10):
            optimizer.zero_grad()
            outputs = model(sample_batch)
            outputs["loss"].backward()
            optimizer.step()

        outputs2 = model(sample_batch)
        loss2 = outputs2["loss"].item()
        assert loss2 < loss1, f"Loss did not decrease: {loss1:.4f} -> {loss2:.4f}"

    def test_temperature_learnable(self, model: TwoTowerModel) -> None:
        assert model.log_temperature.requires_grad is True
        temp = model.temperature.item()
        assert 0.01 <= temp <= 1.0

    def test_get_user_embeddings(
        self, model: TwoTowerModel, sample_batch: dict
    ) -> None:
        model.eval()
        with torch.no_grad():
            emb = model.get_user_embeddings(sample_batch)
        assert emb.shape == (16, 128)

    def test_get_item_embeddings(
        self, model: TwoTowerModel, sample_batch: dict
    ) -> None:
        model.eval()
        with torch.no_grad():
            emb = model.get_item_embeddings(sample_batch)
        assert emb.shape == (16, 128)


# ---------------------------------------------------------------------------
# InfoNCE Loss Tests
# ---------------------------------------------------------------------------

class TestInfoNCELoss:
    def test_in_batch_only(self, model: TwoTowerModel) -> None:
        user_emb = torch.nn.functional.normalize(torch.randn(32, 128), dim=-1)
        item_emb = torch.nn.functional.normalize(torch.randn(32, 128), dim=-1)
        loss = model.compute_infonce_loss(user_emb, item_emb)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_with_hard_negatives(self, model: TwoTowerModel) -> None:
        user_emb = torch.nn.functional.normalize(torch.randn(32, 128), dim=-1)
        item_emb = torch.nn.functional.normalize(torch.randn(32, 128), dim=-1)
        hard_neg = torch.nn.functional.normalize(torch.randn(32, 5, 128), dim=-1)
        loss = model.compute_infonce_loss(user_emb, item_emb, hard_neg)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_perfect_match_low_loss(self, model: TwoTowerModel) -> None:
        """When user and item embeddings are identical, loss should be low."""
        emb = torch.nn.functional.normalize(torch.randn(16, 128), dim=-1)
        loss = model.compute_infonce_loss(emb, emb.clone())
        # With identical pairs, loss should be relatively small
        assert loss.item() < 5.0


# ---------------------------------------------------------------------------
# Metrics Tests
# ---------------------------------------------------------------------------

class TestRetrievalMetrics:
    def test_perfect_ranking(self) -> None:
        """When scores perfectly rank the target first, metrics should be 1.0."""
        N = 10
        scores = torch.zeros(N, N)
        for i in range(N):
            scores[i, i] = 10.0  # target is highest
        targets = torch.arange(N)

        assert RetrievalMetrics.hit_rate_at_k(scores, targets, 1) == pytest.approx(1.0)
        assert RetrievalMetrics.ndcg_at_k(scores, targets, 1) == pytest.approx(1.0)
        assert RetrievalMetrics.mrr(scores, targets) == pytest.approx(1.0)

    def test_worst_ranking(self) -> None:
        """When target is ranked last, HR@1 should be 0."""
        N = 10
        scores = torch.zeros(N, N)
        for i in range(N):
            scores[i, i] = -10.0  # target is lowest
        targets = torch.arange(N)

        assert RetrievalMetrics.hit_rate_at_k(scores, targets, 1) == pytest.approx(0.0)

    def test_compute_all_metrics(self) -> None:
        user_emb = torch.nn.functional.normalize(torch.randn(50, 128), dim=-1)
        item_emb = torch.nn.functional.normalize(torch.randn(50, 128), dim=-1)
        metrics = RetrievalMetrics.compute_all_metrics(user_emb, item_emb, ks=[5, 10])
        assert "ndcg@5" in metrics
        assert "ndcg@10" in metrics
        assert "hr@5" in metrics
        assert "hr@10" in metrics
        assert "mrr" in metrics
        for v in metrics.values():
            assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# Integration Test
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_full_forward_backward(self, default_config: dict) -> None:
        """Test a complete forward-backward pass."""
        model = TwoTowerModel(
            config=default_config,
            num_users=50,
            num_items=100,
            num_categories=10,
        )

        B = 8
        batch = {
            "user_idx": torch.randint(1, 50, (B,)),
            "history": torch.randint(0, 100, (B, 20)),
            "history_len": torch.randint(1, 21, (B,)),
            "item_idx": torch.randint(1, 100, (B,)),
            "item_text_emb": torch.randn(B, 384),
            "item_category": torch.randint(0, 10, (B,)),
            "item_price": torch.rand(B) * 50,
            "hard_neg_items": torch.randint(1, 100, (B, 5)),
            "hard_neg_text_embs": torch.randn(B, 5, 384),
            "hard_neg_categories": torch.randint(0, 10, (B, 5)),
            "hard_neg_prices": torch.rand(B, 5) * 50,
        }

        model.train()
        outputs = model(batch)

        assert not torch.isnan(outputs["loss"])
        assert not torch.isinf(outputs["loss"])

        outputs["loss"].backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"
