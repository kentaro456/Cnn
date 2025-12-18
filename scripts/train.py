#!/usr/bin/env python3
"""Training script for Cat vs Dog classifier with advanced features."""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.core.config import Config
from src.core.data import DataModule
from src.core.model import build_model
from src.core.trainer import Trainer
from src.utils.gpu import GPUManager
from src.utils.logger import setup_logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Cat vs Dog CNN Classifier with PyTorch",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Configuration
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file"
    )

    # Training parameters
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--learning-rate", "--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Weight decay (L2 regularization)")

    # Model parameters
    parser.add_argument("--dropout", type=float, default=0.25, help="Dropout rate")

    # Data parameters
    parser.add_argument("--image-size", type=int, default=224, help="Image size (square)")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of data loading workers")

    # GPU parameters
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device to use")
    parser.add_argument("--gpu-id", type=int, default=0, help="GPU ID to use")
    parser.add_argument("--no-cuda", action="store_true", help="Disable CUDA")
    parser.add_argument("--mixed-precision", action="store_true", default=True, help="Use mixed precision training")

    # Training options
    parser.add_argument("--no-augmentation", action="store_true", help="Disable data augmentation")
    parser.add_argument("--early-stopping", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--reduce-lr-patience", type=int, default=5, help="ReduceLROnPlateau patience")

    # Paths
    parser.add_argument("--output", type=str, default=None, help="Output model path")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")

    # Logging
    parser.add_argument("--log-interval", type=int, default=10, help="Logging interval")
    parser.add_argument("--save-interval", type=int, default=5, help="Checkpoint save interval")

    # Miscellaneous
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--gpu-info", action="store_true", help="Print GPU info and exit")

    return parser.parse_args()


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def main():
    """Main training function."""
    args = parse_args()

    # Setup logger
    logger = setup_logger("Main", console=True)

    # GPU info
    gpu_manager = GPUManager()
    if args.gpu_info:
        gpu_manager.print_gpu_info()
        return

    # Load or create config
    if args.config:
        config = Config.from_yaml(args.config)
        logger.info(f"Loaded configuration from {args.config}")
    else:
        config = Config()

    # Override config with CLI arguments
    config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    config.weight_decay = args.weight_decay
    config.dropout_rate = args.dropout
    config.image_size = (args.image_size, args.image_size)
    config.validation_split = args.val_split
    config.num_workers = args.num_workers
    config.use_cuda = not args.no_cuda
    config.mixed_precision = args.mixed_precision
    config.use_augmentation = not args.no_augmentation
    config.early_stopping_patience = args.early_stopping
    config.reduce_lr_patience = args.reduce_lr_patience
    config.seed = args.seed

    # Set seed
    set_seed(config.seed)

    # Device setup
    if args.no_cuda:
        device = torch.device("cpu")
    else:
        device = gpu_manager.get_device(args.gpu_id)

    # Print GPU info if CUDA
    if device.type == "cuda":
        gpu_manager.print_gpu_info()

    # Print configuration
    logger.info("\n" + "="*60)
    logger.info("Training Configuration")
    logger.info("="*60)
    logger.info(f"Device: {device}")
    logger.info(f"Epochs: {config.epochs}")
    logger.info(f"Batch size: {config.batch_size}")
    logger.info(f"Learning rate: {config.learning_rate}")
    logger.info(f"Image size: {config.image_size}")
    logger.info(f"Mixed precision: {config.mixed_precision}")
    logger.info(f"Data augmentation: {config.use_augmentation}")
    logger.info("="*60 + "\n")

    # Data loading
    logger.info("Loading data...")
    data_module = DataModule(config)
    train_loader, val_loader = data_module.get_dataloaders()
    logger.info(f"Train samples: {len(data_module.train_dataset)}")
    logger.info(f"Val samples: {len(data_module.val_dataset)}")

    # Build model
    logger.info("Building model...")
    model = build_model(config)
    logger.info(f"Model parameters: {model.get_num_parameters():,}")

    # Resume from checkpoint
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    # Loss function
    criterion = nn.BCEWithLogitsLoss()

    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.reduce_lr_factor,
        patience=config.reduce_lr_patience
    )

    # Trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        config=config,
        device=device,
        scheduler=scheduler
    )

    # Resume trainer state if checkpoint
    if args.resume:
        trainer.load_checkpoint(Path(args.resume))

    # Train
    try:
        trainer.fit(train_loader, val_loader)
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
        trainer.save_checkpoint(config.checkpoint_dir / "interrupted.pth")

    # Training history
    history = trainer.get_training_history()
    logger.info(f"\nFinal best validation accuracy: {history['best_val_acc']:.4f}")

    # Save final model
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = config.model_path

    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config,
        "history": history
    }, output_path)
    logger.info(f"Model saved to {output_path}")


if __name__ == "__main__":
    main()
