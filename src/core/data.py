"""Data loading and preprocessing for Cat vs Dog classification."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

from .config import Config


class CatDogDataset(Dataset):
    """Custom Dataset for Cat vs Dog images."""

    def __init__(self, data_dir: Path, transform=None):
        """
        Initialize the dataset.

        Args:
            data_dir: Path to PetImages directory containing Cat/ and Dog/ folders
            transform: Optional transforms to apply to images
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples = []
        self.class_to_idx = {"Cat": 0, "Dog": 1}

        # Load all image paths
        for class_name in ["Cat", "Dog"]:
            class_dir = self.data_dir / class_name
            if not class_dir.exists():
                continue

            for img_path in class_dir.glob("*.jpg"):
                # Skip corrupted images
                try:
                    with Image.open(img_path) as img:
                        img.verify()
                    self.samples.append((img_path, self.class_to_idx[class_name]))
                except Exception:
                    continue

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample from the dataset.

        Args:
            idx: Index of the sample

        Returns:
            Tuple of (image_tensor, label)
        """
        img_path, label = self.samples[idx]

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        return image, label


class DataModule:
    """Data module for handling train/val splits and dataloaders."""

    def __init__(self, config: Config):
        """
        Initialize the data module.

        Args:
            config: Configuration object
        """
        self.config = config
        self.train_dataset = None
        self.val_dataset = None
        self.train_loader = None
        self.val_loader = None

    def get_transforms(self, train: bool = True) -> transforms.Compose:
        """
        Get image transforms for training or validation.

        Args:
            train: If True, return training transforms with augmentation

        Returns:
            Composed transforms
        """
        if train and self.config.use_augmentation:
            return transforms.Compose([
                transforms.Resize(self.config.image_size),
                transforms.RandomHorizontalFlip() if self.config.horizontal_flip else transforms.Lambda(lambda x: x),
                transforms.RandomRotation(degrees=self.config.rotation_range * 180),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize(self.config.image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def setup(self):
        """Prepare datasets and dataloaders."""
        # Create full dataset
        full_dataset = CatDogDataset(
            data_dir=self.config.data_dir,
            transform=None  # We'll apply transforms in dataloaders
        )

        # Calculate split sizes
        total_size = len(full_dataset)
        val_size = int(total_size * self.config.validation_split)
        train_size = total_size - val_size

        # Split dataset
        generator = torch.Generator().manual_seed(self.config.seed)
        train_dataset, val_dataset = random_split(
            full_dataset, [train_size, val_size], generator=generator
        )

        # Apply transforms
        train_dataset.dataset.transform = self.get_transforms(train=True)
        val_dataset.dataset.transform = self.get_transforms(train=False)

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        # Create dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True if self.config.device == "cuda" else False
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True if self.config.device == "cuda" else False
        )

        return self.train_loader, self.val_loader

    def get_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        """
        Get train and validation dataloaders.

        Returns:
            Tuple of (train_loader, val_loader)
        """
        if self.train_loader is None or self.val_loader is None:
            self.setup()
        return self.train_loader, self.val_loader
