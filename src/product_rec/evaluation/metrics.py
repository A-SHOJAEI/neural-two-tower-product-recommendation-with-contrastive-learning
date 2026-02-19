"""Retrieval metrics: NDCG, Hit Rate, MRR."""

from __future__ import annotations

import torch
import numpy as np


class RetrievalMetrics:
    """Compute standard retrieval/ranking metrics for recommendation evaluation."""

    @staticmethod
    def ndcg_at_k(scores: torch.Tensor, targets: torch.Tensor, k: int) -> float:
        """Compute NDCG@k.

        Args:
            scores: (N, num_items) similarity scores.
            targets: (N,) ground-truth item indices (0-indexed into score columns).
            k: Cutoff rank.

        Returns:
            Mean NDCG@k across all queries.
        """
        _, topk_indices = scores.topk(k, dim=1)  # (N, k)
        # Check if target is in top-k
        target_expanded = targets.unsqueeze(1)  # (N, 1)
        hits = (topk_indices == target_expanded).float()  # (N, k)
        # Position of hit (1-indexed)
        positions = torch.arange(1, k + 1, dtype=torch.float32, device=scores.device)
        dcg = (hits / torch.log2(positions + 1)).sum(dim=1)  # (N,)
        # Ideal DCG is 1/log2(2) = 1.0 since there is exactly one relevant item
        idcg = 1.0
        return (dcg / idcg).mean().item()

    @staticmethod
    def hit_rate_at_k(scores: torch.Tensor, targets: torch.Tensor, k: int) -> float:
        """Compute Hit Rate@k (Recall@k with single positive).

        Args:
            scores: (N, num_items) similarity scores.
            targets: (N,) ground-truth item indices.
            k: Cutoff rank.

        Returns:
            Mean HR@k across all queries.
        """
        _, topk_indices = scores.topk(k, dim=1)
        target_expanded = targets.unsqueeze(1)
        hits = (topk_indices == target_expanded).any(dim=1).float()
        return hits.mean().item()

    @staticmethod
    def mrr(scores: torch.Tensor, targets: torch.Tensor) -> float:
        """Compute Mean Reciprocal Rank.

        Args:
            scores: (N, num_items) similarity scores.
            targets: (N,) ground-truth item indices.

        Returns:
            MRR across all queries.
        """
        sorted_indices = scores.argsort(dim=1, descending=True)
        target_expanded = targets.unsqueeze(1)
        ranks = (sorted_indices == target_expanded).float().argmax(dim=1) + 1
        return (1.0 / ranks.float()).mean().item()

    @staticmethod
    def compute_all_metrics(
        user_embeddings: torch.Tensor,
        item_embeddings: torch.Tensor,
        ks: list[int] | None = None,
        eval_batch_size: int = 8192,
    ) -> dict[str, float]:
        """Compute all metrics using batched in-batch evaluation.

        For large datasets, computing a full N×N similarity matrix is
        infeasible. Instead, we split into batches and compute in-batch
        ranking metrics, then average. Each user's ground-truth positive
        is at the same index position within its batch.

        Args:
            user_embeddings: (N, D) user embeddings.
            item_embeddings: (N, D) corresponding positive item embeddings.
            ks: List of cutoff values for NDCG@k and HR@k.
            eval_batch_size: Number of samples per evaluation batch.

        Returns:
            Dictionary of metric_name -> value.
        """
        if ks is None:
            ks = [5, 10, 20, 50, 100]

        N = user_embeddings.shape[0]
        accum: dict[str, float] = {}
        for k in ks:
            accum[f"ndcg@{k}"] = 0.0
            accum[f"hr@{k}"] = 0.0
        accum["mrr"] = 0.0
        n_batches = 0

        for start in range(0, N, eval_batch_size):
            end = min(start + eval_batch_size, N)
            batch_user = user_embeddings[start:end]
            batch_item = item_embeddings[start:end]
            batch_n = batch_user.shape[0]

            scores = torch.mm(batch_user, batch_item.t())  # (batch, batch)
            targets = torch.arange(batch_n)

            for k in ks:
                if k > batch_n:
                    continue
                accum[f"ndcg@{k}"] += RetrievalMetrics.ndcg_at_k(scores, targets, k)
                accum[f"hr@{k}"] += RetrievalMetrics.hit_rate_at_k(scores, targets, k)
            accum["mrr"] += RetrievalMetrics.mrr(scores, targets)
            n_batches += 1

        metrics: dict[str, float] = {}
        for key, val in accum.items():
            metrics[key] = val / max(n_batches, 1)

        return metrics
