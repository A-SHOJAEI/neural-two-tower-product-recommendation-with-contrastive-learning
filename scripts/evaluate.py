"""Evaluate a trained model: compute metrics and build FAISS index."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from product_rec.data.loader import build_dataloaders
from product_rec.data.preprocessing import DataPreprocessor
from product_rec.evaluation.analysis import RecommendationAnalyzer
from product_rec.evaluation.metrics import RetrievalMetrics
from product_rec.models.model import TwoTowerModel
from product_rec.utils.config import get_device, load_config, set_seed, setup_logging

logger = logging.getLogger(__name__)


@torch.no_grad()
def evaluate_ranking_metrics(
    model: TwoTowerModel,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
    ks: list[int],
    use_amp: bool = False,
) -> dict[str, float]:
    """Compute ranking metrics on the given data split."""
    model.eval()
    all_user_embs: list[torch.Tensor] = []
    all_item_embs: list[torch.Tensor] = []

    for batch in data_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(batch)
        all_user_embs.append(outputs["user_emb"].cpu())
        all_item_embs.append(outputs["pos_item_emb"].cpu())

    user_embs = torch.cat(all_user_embs, dim=0)
    item_embs = torch.cat(all_item_embs, dim=0)

    metrics = RetrievalMetrics.compute_all_metrics(user_embs, item_embs, ks)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained two-tower model")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/evaluation_results.json",
        help="Path to save evaluation results",
    )
    parser.add_argument(
        "--build-index",
        action="store_true",
        help="Build and save FAISS index",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config)
    set_seed(config["training"]["seed"])
    device = get_device()

    # Load data
    preprocessor = DataPreprocessor(config)
    processed_data = preprocessor.preprocess()
    loaders = build_dataloaders(processed_data, config)

    # Load model
    model = TwoTowerModel(
        config=config,
        num_users=processed_data["num_users"] + 1,
        num_items=processed_data["num_items"] + 1,
        num_categories=processed_data["num_categories"],
    )

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    logger.info("Loaded checkpoint from %s (epoch %d)", args.checkpoint, checkpoint["epoch"])

    use_amp = config["training"]["mixed_precision"] and device.type == "cuda"

    # Ranking metrics on test set
    logger.info("Computing test set ranking metrics...")
    ks = config["evaluation"]["ks"]
    test_metrics = evaluate_ranking_metrics(model, loaders["test"], device, ks, use_amp)

    logger.info("Test Set Metrics:")
    for name, value in sorted(test_metrics.items()):
        logger.info("  %s: %.4f", name, value)

    results = {"test_metrics": test_metrics}

    # FAISS index
    if args.build_index:
        logger.info("Building FAISS index...")
        analyzer = RecommendationAnalyzer(model, config, device)
        item_embeddings = analyzer.build_item_index(
            item_text_embeddings=processed_data["item_text_embeddings"],
            item_meta=processed_data["item_meta"],
            num_items=processed_data["num_items"] + 1,
        )

        # Save index
        index_path = config["faiss"]["index_path"]
        analyzer.faiss_index.save(index_path)

        # Evaluate FAISS recall
        faiss_recall = analyzer.evaluate_faiss_recall(
            data_loader=loaders["test"],
            item_embeddings=item_embeddings,
            k=100,
        )
        results["faiss_recall@100"] = faiss_recall
        logger.info("FAISS Recall@100: %.4f", faiss_recall)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", output_path)


if __name__ == "__main__":
    main()
