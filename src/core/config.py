"""Centralized configuration for the CNN Cat vs Dog classifier."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import yaml


@dataclass
class Config:
    """Configuration class for the project."""

    # Directories
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent.parent)
    data_dir: Path = field(init=False)
    model_dir: Path = field(init=False)
    log_dir: Path = field(init=False)
    checkpoint_dir: Path = field(init=False)

    # Data configuration
    image_size: Tuple[int, int] = (224, 224)
    batch_size: int = 64
    validation_split: float = 0.2
    num_workers: int = 4
    seed: int = 1337

    # Model configuration
    num_classes: int = 2
    dropout_rate: float = 0.25

    # Training configuration
    epochs: int = 50
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    early_stopping_patience: int = 10
    reduce_lr_patience: int = 5
    reduce_lr_factor: float = 0.5

    # GPU configuration
    use_cuda: bool = True
    device: str = field(init=False)
    mixed_precision: bool = True

    # Augmentation
    use_augmentation: bool = True
    horizontal_flip: bool = True
    rotation_range: float = 0.1
    zoom_range: float = 0.1

    def __post_init__(self):
        """Initialize derived paths and device configuration."""
        self.data_dir = self.base_dir / "data" / "raw" / "PetImages"
        self.model_dir = self.base_dir / "models"
        self.log_dir = self.base_dir / "logs"
        self.checkpoint_dir = self.model_dir / "checkpoints"

        # Create directories if they don't exist
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Set device
        if self.use_cuda:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = "cpu"

    @property
    def model_path(self) -> Path:
        """Path to the final trained model."""
        return self.model_dir / "cats_vs_dogs_best.pth"

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> Config:
        """Load configuration from a YAML file."""
        with open(yaml_path, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)

    def to_yaml(self, yaml_path: str | Path) -> None:
        """Save configuration to a YAML file."""
        config_dict = {
            "image_size": list(self.image_size),
            "batch_size": self.batch_size,
            "validation_split": self.validation_split,
            "num_workers": self.num_workers,
            "seed": self.seed,
            "num_classes": self.num_classes,
            "dropout_rate": self.dropout_rate,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "early_stopping_patience": self.early_stopping_patience,
            "reduce_lr_patience": self.reduce_lr_patience,
            "reduce_lr_factor": self.reduce_lr_factor,
            "use_cuda": self.use_cuda,
            "mixed_precision": self.mixed_precision,
            "use_augmentation": self.use_augmentation,
            "horizontal_flip": self.horizontal_flip,
            "rotation_range": self.rotation_range,
            "zoom_range": self.zoom_range,
        }
        with open(yaml_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)

    def __repr__(self) -> str:
        """Pretty print configuration."""
        lines = ["Configuration:"]
        lines.append(f"  Device: {self.device}")
        lines.append(f"  Data dir: {self.data_dir}")
        lines.append(f"  Model dir: {self.model_dir}")
        lines.append(f"  Image size: {self.image_size}")
        lines.append(f"  Batch size: {self.batch_size}")
        lines.append(f"  Epochs: {self.epochs}")
        lines.append(f"  Learning rate: {self.learning_rate}")
        return "\n".join(lines)


# Default configuration instance
default_config = Config()
