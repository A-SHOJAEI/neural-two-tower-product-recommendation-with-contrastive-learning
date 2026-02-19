"""FAISS ANN index and recommendation analysis utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from product_rec.models.model import TwoTowerModel

logger = logging.getLogger(__name__)


class FAISSIndex:
    """FAISS IVFFlat index for approximate nearest neighbor retrieval."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config["faiss"]
        self.embedding_dim = config["model"]["embedding_dim"]
        self.index: faiss.Index | None = None

    def build_index(self, item_embeddings: np.ndarray) -> None:
        """Build IVFFlat index from item embeddings.

        Args:
            item_embeddings: (num_items, D) float32 array of L2-normalized embeddings.
        """
        n_items, dim = item_embeddings.shape
        assert dim == self.embedding_dim, (
            f"Embedding dim mismatch: expected {self.embedding_dim}, got {dim}"
        )

        nlist = min(self.config["nlist"], n_items // 10)
        nlist = max(nlist, 1)

        quantizer = faiss.IndexFlatIP(dim)
        self.index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)

        logger.info("Training FAISS IVFFlat index with nlist=%d on %d items", nlist, n_items)
        self.index.train(item_embeddings)
        self.index.add(item_embeddings)
        self.index.nprobe = self.config["nprobe"]

        logger.info("FAISS index built: %d vectors indexed", self.index.ntotal)

    def search(self, query_embeddings: np.ndarray, k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Search the index for nearest neighbors.

        Args:
            query_embeddings: (N, D) float32 query vectors.
            k: Number of neighbors to retrieve.

        Returns:
            Tuple of (distances, indices) each of shape (N, k).
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index first.")
        distances, indices = self.index.search(query_embeddings, k)
        return distances, indices

    def save(self, path: str | Path) -> None:
        """Save index to disk."""
        if self.index is None:
            raise RuntimeError("No index to save.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))
        logger.info("Saved FAISS index to %s", path)

    def load(self, path: str | Path) -> None:
        """Load index from disk."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Index file not found: {path}")
        self.index = faiss.read_index(str(path))
        self.index.nprobe = self.config["nprobe"]
        logger.info("Loaded FAISS index from %s (%d vectors)", path, self.index.ntotal)

    def compute_recall(
        self,
        query_embeddings: np.ndarray,
        ground_truth_indices: np.ndarray,
        k: int = 100,
    ) -> float:
        """Compute recall@k of ANN search vs brute-force ground truth.

        Args:
            query_embeddings: (N, D) query vectors.
            ground_truth_indices: (N,) true nearest neighbor indices.
            k: Number of neighbors to retrieve.

        Returns:
            Recall@k as a float in [0, 1].
        """
        _, ann_indices = self.search(query_embeddings, k)
        hits = 0
        for i, gt_idx in enumerate(ground_truth_indices):
            if gt_idx in ann_indices[i]:
                hits += 1
        return hits / len(ground_truth_indices)


class RecommendationAnalyzer:
    """End-to-end analysis: builds FAISS index and generates recommendations."""

    def __init__(
        self,
        model: TwoTowerModel,
        config: dict[str, Any],
        device: torch.device,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device
        self.faiss_index = FAISSIndex(config)

    @torch.no_grad()
    def build_item_index(
        self,
        item_text_embeddings: np.ndarray,
        item_meta: dict[int, dict[str, Any]],
        num_items: int,
    ) -> np.ndarray:
        """Compute all item embeddings and build FAISS index.

        Args:
            item_text_embeddings: (num_items, text_dim) precomputed text embeddings.
            item_meta: Mapping from item_idx to metadata features.
            num_items: Total number of items (including padding).

        Returns:
            (num_items-1, D) array of item embeddings (excluding padding index 0).
        """
        self.model.eval()
        all_embeddings: list[np.ndarray] = []
        batch_size = self.config["evaluation"]["batch_size"]

        # Process items in batches (skip index 0 = padding)
        item_indices = list(range(1, num_items))

        for start in tqdm(range(0, len(item_indices), batch_size), desc="Building item index"):
            end = min(start + batch_size, len(item_indices))
            batch_indices = item_indices[start:end]

            item_idx = torch.tensor(batch_indices, dtype=torch.long, device=self.device)
            text_emb = torch.from_numpy(
                item_text_embeddings[batch_indices]
            ).to(self.device)
            categories = torch.tensor(
                [item_meta.get(i, {"category_idx": 1})["category_idx"] for i in batch_indices],
                dtype=torch.long,
                device=self.device,
            )
            prices = torch.tensor(
                [item_meta.get(i, {"price": 0.0})["price"] for i in batch_indices],
                dtype=torch.float32,
                device=self.device,
            )

            batch = {
                "item_idx": item_idx,
                "item_text_emb": text_emb,
                "item_category": categories,
                "item_price": prices,
            }

            embs = self.model.get_item_embeddings(batch).cpu().numpy()
            all_embeddings.append(embs)

        item_embeddings = np.concatenate(all_embeddings, axis=0).astype(np.float32)
        self.faiss_index.build_index(item_embeddings)

        # Store for mapping back: FAISS index i -> item_idx i+1
        self._item_index_offset = 1

        return item_embeddings

    @torch.no_grad()
    def recommend_for_users(
        self,
        data_loader: DataLoader,
        k: int = 10,
    ) -> list[dict[str, Any]]:
        """Generate top-k recommendations for each user in the loader.

        Returns:
            List of dicts with 'user_idx', 'recommendations' (list of item_idx),
            'scores', and 'target_item'.
        """
        self.model.eval()
        results: list[dict[str, Any]] = []

        for batch in tqdm(data_loader, desc="Generating recommendations"):
            batch_device = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            user_embs = self.model.get_user_embeddings(batch_device).cpu().numpy()

            distances, indices = self.faiss_index.search(user_embs.astype(np.float32), k)

            for i in range(len(user_embs)):
                rec_item_indices = [int(idx) + self._item_index_offset for idx in indices[i]]
                results.append({
                    "user_idx": int(batch["user_idx"][i]),
                    "recommendations": rec_item_indices,
                    "scores": distances[i].tolist(),
                    "target_item": int(batch["item_idx"][i]),
                })

        return results

    def evaluate_faiss_recall(
        self,
        data_loader: DataLoader,
        item_embeddings: np.ndarray,
        k: int = 100,
    ) -> float:
        """Evaluate FAISS recall@k by comparing ANN results to brute force.

        Args:
            data_loader: DataLoader yielding user batches.
            item_embeddings: All item embeddings used to build the index.
            k: Number of neighbors.

        Returns:
            FAISS recall@k value.
        """
        self.model.eval()
        all_user_embs: list[np.ndarray] = []
        all_targets: list[int] = []

        with torch.no_grad():
            for batch in data_loader:
                batch_device = {
                    key: v.to(self.device, non_blocking=True) for key, v in batch.items()
                }
                user_embs = self.model.get_user_embeddings(batch_device).cpu().numpy()
                all_user_embs.append(user_embs)
                # Target item indices, adjusted for FAISS offset
                targets = (batch["item_idx"] - self._item_index_offset).tolist()
                all_targets.extend(targets)

        user_embs_all = np.concatenate(all_user_embs, axis=0).astype(np.float32)
        gt_indices = np.array(all_targets)

        recall = self.faiss_index.compute_recall(user_embs_all, gt_indices, k=k)
        logger.info("FAISS Recall@%d: %.4f", k, recall)
        return recall
