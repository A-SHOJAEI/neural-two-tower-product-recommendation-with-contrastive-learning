"""Train the two-tower recommendation model."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add src to path for direct script execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from product_rec.data.loader import build_dataloaders
from product_rec.data.preprocessing import DataPreprocessor
from product_rec.models.model import TwoTowerModel
from product_rec.training.trainer import Trainer
from product_rec.utils.config import get_device, load_config, set_seed, setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train two-tower recommendation model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config)
    set_seed(config["training"]["seed"])
    device = get_device()

    logger.info("=" * 60)
    logger.info("Neural Two-Tower Product Recommendation")
    logger.info("=" * 60)

    # Data preprocessing
    logger.info("Preprocessing data...")
    preprocessor = DataPreprocessor(config)
    processed_data = preprocessor.preprocess()

    logger.info(
        "Data stats - Users: %d, Items: %d, Categories: %d",
        processed_data["num_users"],
        processed_data["num_items"],
        processed_data["num_categories"],
    )

    # Build dataloaders
    logger.info("Building dataloaders...")
    loaders = build_dataloaders(processed_data, config)

    # Initialize model
    model = TwoTowerModel(
        config=config,
        num_users=processed_data["num_users"] + 1,  # +1 for padding
        num_items=processed_data["num_items"] + 1,
        num_categories=processed_data["num_categories"],
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model parameters - Total: %d, Trainable: %d", total_params, trainable_params)

    # Initialize trainer
    trainer = Trainer(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        config=config,
        device=device,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    best_metrics = trainer.train()

    logger.info("=" * 60)
    logger.info("Training complete. Best validation metrics:")
    for name, value in sorted(best_metrics.items()):
        logger.info("  %s: %.4f", name, value)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
