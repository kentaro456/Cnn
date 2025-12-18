#!/usr/bin/env python3
"""Inference script for making predictions on images."""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.inference.predictor import Predictor
from src.core.config import Config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Make predictions on cat/dog images")

    parser.add_argument(
        "image",
        type=str,
        help="Path to image file or directory"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to model checkpoint (default: models/cats_vs_dogs_best.pth)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use for inference"
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process directory of images"
    )

    return parser.parse_args()


def main():
    """Main inference function."""
    args = parse_args()

    # Model path
    if args.model:
        model_path = Path(args.model)
    else:
        config = Config()
        model_path = config.model_path

    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first using: python scripts/train.py")
        sys.exit(1)

    # Initialize predictor
    print(f"Loading model from {model_path}...")
    predictor = Predictor(model_path, device=args.device)
    print(f"Model loaded successfully on {predictor.device}")

    # Single image prediction
    if not args.batch:
        image_path = Path(args.image)
        if not image_path.exists():
            print(f"Error: Image not found at {image_path}")
            sys.exit(1)

        print(f"\nPredicting: {image_path.name}")
        predicted_class, confidence = predictor.predict_image(image_path)
        print(f"Prediction: {predicted_class}")
        print(f"Confidence: {confidence * 100:.2f}%")

    # Batch prediction
    else:
        image_dir = Path(args.image)
        if not image_dir.is_dir():
            print(f"Error: Directory not found at {image_dir}")
            sys.exit(1)

        # Find all images
        image_paths = []
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
            image_paths.extend(image_dir.glob(ext))

        if not image_paths:
            print(f"No images found in {image_dir}")
            sys.exit(1)

        print(f"\nProcessing {len(image_paths)} images...")
        results = predictor.predict_batch(image_paths)

        # Print results
        print("\nResults:")
        print("-" * 60)
        for img_path, (pred_class, conf) in zip(image_paths, results):
            print(f"{img_path.name:40} -> {pred_class:4} ({conf * 100:.1f}%)")


if __name__ == "__main__":
    main()
