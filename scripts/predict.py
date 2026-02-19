"""Generate recommendations for users using a trained model and FAISS index."""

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
from product_rec.evaluation.analysis import FAISSIndex, RecommendationAnalyzer
from product_rec.models.model import TwoTowerModel
from product_rec.utils.config import get_device, load_config, set_seed, setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate product recommendations")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument(
        "--index-path",
        type=str,
        default=None,
        help="Path to pre-built FAISS index (builds new if not provided)",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations")
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/recommendations.json",
        help="Path to save recommendations",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Data split to generate recommendations for",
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
    logger.info("Loaded model from %s", args.checkpoint)

    # Build or load FAISS index
    analyzer = RecommendationAnalyzer(model, config, device)

    index_path = args.index_path or config["faiss"]["index_path"]
    if Path(index_path).exists():
        logger.info("Loading pre-built FAISS index from %s", index_path)
        analyzer.faiss_index.load(index_path)
        analyzer._item_index_offset = 1
    else:
        logger.info("Building FAISS index from scratch...")
        analyzer.build_item_index(
            item_text_embeddings=processed_data["item_text_embeddings"],
            item_meta=processed_data["item_meta"],
            num_items=processed_data["num_items"] + 1,
        )

    # Generate recommendations
    logger.info("Generating top-%d recommendations for %s set...", args.top_k, args.split)
    recommendations = analyzer.recommend_for_users(
        data_loader=loaders[args.split],
        k=args.top_k,
    )

    # Map indices back to original IDs
    idx2user = processed_data["idx2user"]
    idx2item = processed_data["idx2item"]

    output_records: list[dict] = []
    hits = 0

    for rec in recommendations:
        user_id = idx2user.get(rec["user_idx"], f"user_{rec['user_idx']}")
        target_id = idx2item.get(rec["target_item"], f"item_{rec['target_item']}")
        rec_ids = [
            idx2item.get(idx, f"item_{idx}") for idx in rec["recommendations"]
        ]

        is_hit = target_id in rec_ids
        if is_hit:
            hits += 1

        output_records.append({
            "user_id": user_id,
            "target_item": target_id,
            "recommendations": rec_ids,
            "scores": rec["scores"],
            "hit": is_hit,
        })

    hit_rate = hits / max(len(recommendations), 1)
    logger.info("Hit Rate@%d: %.4f (%d/%d)", args.top_k, hit_rate, hits, len(recommendations))

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "config": {
            "top_k": args.top_k,
            "split": args.split,
            "total_users": len(recommendations),
            "hit_rate": hit_rate,
        },
        "recommendations": output_records,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Recommendations saved to %s", output_path)


if __name__ == "__main__":
    main()
