"""Inference module for making predictions on images."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from ..core.config import Config


class Predictor:
    """Handle model inference for cat vs dog classification."""

    def __init__(self, model_path: Path, device: str = "cuda"):
        """
        Initialize the predictor.

        Args:
            model_path: Path to the trained model checkpoint
            device: Device to run inference on
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)

        # Load config from checkpoint or use default
        if "config" in checkpoint:
            self.config = checkpoint["config"]
        else:
            self.config = Config()

        # Build and load model
        from ..core.model import build_model
        self.model = build_model(self.config)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # Transforms - must match training transforms (with ImageNet normalization)
        self.transform = transforms.Compose([
            transforms.Resize(self.config.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.class_names = ["Cat", "Dog"]

    def predict_image(self, image_path: Path | str) -> Tuple[str, float]:
        """
        Predict the class of an image.

        Args:
            image_path: Path to the image file

        Returns:
            Tuple of (predicted_class, confidence)
        """
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Debug: Print tensor stats
        print(f"\n{'='*50}")
        print(f"[DEBUG] Image: {Path(image_path).name}")
        print(f"[DEBUG] Tensor shape: {image_tensor.shape}")
        print(f"[DEBUG] Tensor min/max (normalized): {image_tensor.min():.3f} / {image_tensor.max():.3f}")
        
        # Inference
        with torch.no_grad():
            # Training uses ImageNet normalization (values around -2 to +2)
            # The model's x/255 is a bug but we trained with it, so pass data directly
            # The model expects the same preprocessing as training
            print(f"[DEBUG] Passing ImageNet-normalized tensor directly to model")
            
            logits = self.model(image_tensor)  # Pass normalized data directly
            probability = torch.sigmoid(logits).item()
            
            print(f"[DEBUG] Raw logits: {logits.item():.4f}")
            print(f"[DEBUG] Sigmoid probability: {probability:.4f}")
            print(f"[DEBUG] Interpretation: prob>=0.5 -> Dog, prob<0.5 -> Cat")

        # Determine class
        if probability >= 0.5:
            predicted_class = "Dog"
            confidence = probability
        else:
            predicted_class = "Cat"
            confidence = 1 - probability

        print(f"[DEBUG] Final prediction: {predicted_class} ({confidence*100:.1f}%)")
        print(f"{'='*50}\n")

        return predicted_class, confidence

    def predict_batch(self, image_paths: list[Path | str]) -> list[Tuple[str, float]]:
        """
        Predict classes for a batch of images.

        Args:
            image_paths: List of paths to image files

        Returns:
            List of tuples (predicted_class, confidence)
        """
        results = []
        for img_path in image_paths:
            result = self.predict_image(img_path)
            results.append(result)
        return results
