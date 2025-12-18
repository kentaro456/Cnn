"""Training logic with TensorBoard logging and checkpointing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .config import Config
from ..utils.logger import setup_logger


class Trainer:
    """Professional trainer with logging, checkpointing, and mixed precision."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        config: Config,
        device: torch.device,
        scheduler: Optional[ReduceLROnPlateau] = None
    ):
        """
        Initialize the trainer.

        Args:
            model: PyTorch model
            optimizer: Optimizer
            criterion: Loss function
            config: Configuration object
            device: Device to train on
            scheduler: Optional learning rate scheduler
        """
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.config = config
        self.device = device
        self.scheduler = scheduler

        # Mixed precision training
        self.scaler = GradScaler() if config.mixed_precision and device.type == "cuda" else None

        # Logging
        self.logger = setup_logger("Trainer", log_file=config.log_dir / "training.log")
        self.writer = SummaryWriter(log_dir=str(config.log_dir))

        # Tracking
        self.current_epoch = 0
        self.best_val_acc = 0.0
        self.epochs_without_improvement = 0
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []

    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch.

        Args:
            train_loader: Training data loader

        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1} [Train]")
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.float().to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Mixed precision forward pass
            if self.scaler:
                with autocast():
                    outputs = self.model(images).squeeze()
                    loss = self.criterion(outputs, labels)

                # Backward pass
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images).squeeze()
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

            # Statistics
            total_loss += loss.item()
            predictions = (torch.sigmoid(outputs) > 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{100.0 * correct / total:.2f}%"
            })

        avg_loss = total_loss / len(train_loader)
        accuracy = correct / total
        return avg_loss, accuracy

    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """
        Validate the model.

        Args:
            val_loader: Validation data loader

        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {self.current_epoch + 1} [Val]")
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.float().to(self.device)

                # Forward pass
                if self.scaler:
                    with autocast():
                        outputs = self.model(images).squeeze()
                        loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(images).squeeze()
                    loss = self.criterion(outputs, labels)

                # Statistics
                total_loss += loss.item()
                predictions = (torch.sigmoid(outputs) > 0.5).float()
                correct += (predictions == labels).sum().item()
                total += labels.size(0)

                # Update progress bar
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "acc": f"{100.0 * correct / total:.2f}%"
                })

        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total
        return avg_loss, accuracy

    def save_checkpoint(self, filepath: Path, is_best: bool = False):
        """
        Save model checkpoint.

        Args:
            filepath: Path to save checkpoint
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_acc": self.best_val_acc,
            "config": self.config,
        }

        if self.scheduler:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(checkpoint, filepath)
        self.logger.info(f"Checkpoint saved: {filepath}")

        if is_best:
            best_path = self.config.model_path
            torch.save(checkpoint, best_path)
            self.logger.info(f"Best model saved: {best_path}")

    def load_checkpoint(self, filepath: Path):
        """
        Load model checkpoint.

        Args:
            filepath: Path to checkpoint file
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.best_val_acc = checkpoint["best_val_acc"]

        if self.scheduler and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.logger.info(f"Checkpoint loaded: {filepath}")

    def fit(self, train_loader: DataLoader, val_loader: DataLoader):
        """
        Train the model.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
        """
        self.logger.info("Starting training...")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Model parameters: {self.model.get_num_parameters():,}")
        self.logger.info(f"Epochs: {self.config.epochs}")
        self.logger.info(f"Batch size: {self.config.batch_size}")
        self.logger.info(f"Learning rate: {self.config.learning_rate}")

        start_time = time.time()

        for epoch in range(self.config.epochs):
            self.current_epoch = epoch

            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)

            # Validate
            val_loss, val_acc = self.validate(val_loader)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)

            # Learning rate scheduling
            if self.scheduler:
                self.scheduler.step(val_loss)
                current_lr = self.optimizer.param_groups[0]["lr"]
            else:
                current_lr = self.config.learning_rate

            # Log to TensorBoard
            self.writer.add_scalar("Loss/train", train_loss, epoch)
            self.writer.add_scalar("Loss/val", val_loss, epoch)
            self.writer.add_scalar("Accuracy/train", train_acc, epoch)
            self.writer.add_scalar("Accuracy/val", val_acc, epoch)
            self.writer.add_scalar("Learning_Rate", current_lr, epoch)

            # Log to console
            self.logger.info(
                f"Epoch {epoch + 1}/{self.config.epochs} - "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} - "
                f"LR: {current_lr:.6f}"
            )

            # Save checkpoint
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.epochs_without_improvement = 0
                self.logger.info(f"New best validation accuracy: {val_acc:.4f}")
            else:
                self.epochs_without_improvement += 1

            # Save checkpoint every 5 epochs and best model
            if (epoch + 1) % 5 == 0 or is_best:
                checkpoint_path = self.config.checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pth"
                self.save_checkpoint(checkpoint_path, is_best=is_best)

            # Early stopping
            if self.epochs_without_improvement >= self.config.early_stopping_patience:
                self.logger.info(
                    f"Early stopping triggered after {epoch + 1} epochs "
                    f"(no improvement for {self.config.early_stopping_patience} epochs)"
                )
                break

        # Training complete
        elapsed_time = time.time() - start_time
        self.logger.info(f"Training completed in {elapsed_time / 60:.2f} minutes")
        self.logger.info(f"Best validation accuracy: {self.best_val_acc:.4f}")

        self.writer.close()

    def get_training_history(self) -> Dict:
        """Get training history."""
        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_accuracies": self.val_accuracies,
            "best_val_acc": self.best_val_acc
        }
