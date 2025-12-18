#!/usr/bin/env python3
"""Tkinter GUI for Cat vs Dog classification."""

import sys
import random
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
  
from PIL import Image, ImageTk

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.core.config import Config
from src.inference.predictor import Predictor


class CatDogApp:
    """GUI Application for Cat vs Dog classification."""

    def __init__(self, root: tk.Tk):
        """
        Initialize the GUI application.

        Args:
            root: Tkinter root window
        """
        self.root = root
        self.root.title("Cat vs Dog Classifier - Professional Edition")
        self.root.geometry("800x680")
        self.root.resizable(False, False)

        # Configure colors
        self.bg_color = "#f0f0f0"
        self.root.configure(bg=self.bg_color)

        # Model and predictor
        self.config = Config()
        self.predictor = None
        self.current_image_path = None

        # Build UI
        self._build_ui()

        # Load model
        self._load_model()

    def _build_ui(self):
        """Build the user interface."""
        # Title
        title_frame = tk.Frame(self.root, bg=self.bg_color)
        title_frame.pack(pady=10)

        title_label = tk.Label(
            title_frame,
            text="🐱 Cat vs Dog Classifier 🐶",
            font=("Arial", 24, "bold"),
            bg=self.bg_color
        )
        title_label.pack()

        subtitle_label = tk.Label(
            title_frame,
            text="Powered by PyTorch & CUDA",
            font=("Arial", 10),
            bg=self.bg_color,
            fg="gray"
        )
        subtitle_label.pack()

        # Image display area
        self.image_frame = tk.Frame(self.root, bg="white", width=400, height=400)
        self.image_frame.pack(pady=10)
        self.image_frame.pack_propagate(False)

        self.image_label = tk.Label(
            self.image_frame,
            text="No image loaded\n\nClick 'Choose Image' to start",
            font=("Arial", 12),
            bg="white",
            fg="gray"
        )
        self.image_label.pack(expand=True)

        # Buttons
        button_frame = tk.Frame(self.root, bg=self.bg_color)
        button_frame.pack(pady=10)

        self.load_btn = tk.Button(
            button_frame,
            text="Choose Image",
            command=self.load_image,
            font=("Arial", 12),
            width=15,
            height=2,
            bg="#4CAF50",
            fg="white",
            cursor="hand2"
        )
        self.load_btn.pack(side=tk.LEFT, padx=10)

        self.predict_btn = tk.Button(
            button_frame,
            text="Predict",
            command=self.predict,
            font=("Arial", 12),
            width=15,
            height=2,
            bg="#2196F3",
            fg="white",
            cursor="hand2"
        )
        self.predict_btn.pack(side=tk.LEFT, padx=10)

        # Second row for sample buttons
        sample_frame = tk.Frame(self.root, bg=self.bg_color)
        sample_frame.pack(pady=5)

        self.sample_cat_btn = tk.Button(
            sample_frame,
            text="🐱 Sample Cat",
            command=lambda: self.load_sample_image("Cat"),
            font=("Arial", 11),
            width=12,
            height=1,
            bg="#9C27B0",
            fg="white",
            cursor="hand2"
        )
        self.sample_cat_btn.pack(side=tk.LEFT, padx=5)

        self.sample_dog_btn = tk.Button(
            sample_frame,
            text="🐶 Sample Dog",
            command=lambda: self.load_sample_image("Dog"),
            font=("Arial", 11),
            width=12,
            height=1,
            bg="#FF5722",
            fg="white",
            cursor="hand2"
        )
        self.sample_dog_btn.pack(side=tk.LEFT, padx=5)

        self.sample_random_btn = tk.Button(
            sample_frame,
            text="🎲 Random",
            command=lambda: self.load_sample_image(random.choice(["Cat", "Dog"])),
            font=("Arial", 11),
            width=10,
            height=1,
            bg="#607D8B",
            fg="white",
            cursor="hand2"
        )
        self.sample_random_btn.pack(side=tk.LEFT, padx=5)

        # Result display
        result_frame = tk.Frame(self.root, bg=self.bg_color)
        result_frame.pack(pady=10)

        self.result_var = tk.StringVar(value="Ready to analyze")
        self.result_label = tk.Label(
            result_frame,
            textvariable=self.result_var,
            font=("Arial", 16, "bold"),
            bg=self.bg_color
        )
        self.result_label.pack()

        # Status bar
        status_frame = tk.Frame(self.root, bg="#333")
        status_frame.pack(side=tk.BOTTOM, fill=tk.X)

        self.status_var = tk.StringVar(value="Initializing...")
        self.status_label = tk.Label(
            status_frame,
            textvariable=self.status_var,
            font=("Arial", 9),
            bg="#333",
            fg="white",
            anchor=tk.W
        )
        self.status_label.pack(fill=tk.X, padx=5, pady=2)

    def _load_model(self):
        """Load the trained model."""
        model_path = self.config.model_path

        if not model_path.exists():
            self.status_var.set(
                f"⚠ Model not found. Please train the model first: python scripts/train.py"
            )
            messagebox.showwarning(
                "Model Not Found",
                f"Model not found at {model_path}\n\n"
                "Please train the model first using:\n"
                "python scripts/train.py"
            )
            return

        try:
            self.predictor = Predictor(model_path, device="cuda")
            self.status_var.set(
                f"✓ Model loaded successfully | Device: {self.predictor.device}"
            )
        except Exception as e:
            self.status_var.set(f"✗ Error loading model: {str(e)}")
            messagebox.showerror(
                "Model Load Error",
                f"Failed to load model:\n{str(e)}"
            )

    def load_image(self):
        """Load an image from file."""
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*")
            ]
        )

        if not file_path:
            return

        try:
            self.current_image_path = Path(file_path)

            # Load and display image
            pil_image = Image.open(self.current_image_path).convert("RGB")

            # Resize for display (maintain aspect ratio)
            display_size = 350
            pil_image.thumbnail((display_size, display_size), Image.Resampling.LANCZOS)

            # Convert to PhotoImage
            self.current_photo = ImageTk.PhotoImage(pil_image)

            # Update label
            self.image_label.configure(image=self.current_photo, text="")
            self.image_label.image = self.current_photo

            # Update result
            self.result_var.set("Image loaded - Click 'Predict'")
            self.status_var.set(f"✓ Loaded: {self.current_image_path.name}")

        except Exception as e:
            messagebox.showerror(
                "Image Load Error",
                f"Failed to load image:\n{str(e)}"
            )
            self.status_var.set(f"✗ Error loading image: {str(e)}")

    def load_sample_image(self, category: str):
        """Load a random sample image from the dataset.
        
        Args:
            category: Either 'Cat' or 'Dog'
        """
        print(f"\n[GUI] Loading sample image - Expected category: {category}")
        
        # Path to dataset
        dataset_path = project_root / "data" / "raw" / "PetImages" / category
        print(f"[GUI] Dataset path: {dataset_path}")
        
        if not dataset_path.exists():
            messagebox.showerror(
                "Dataset Not Found",
                f"Dataset folder not found at:\n{dataset_path}\n\n"
                "Please download the dataset first."
            )
            return
        
        # Get all image files
        image_files = list(dataset_path.glob("*.jpg")) + list(dataset_path.glob("*.jpeg")) + list(dataset_path.glob("*.png"))
        
        if not image_files:
            messagebox.showwarning(
                "No Images",
                f"No images found in {dataset_path}"
            )
            return
        
        # Pick a random image
        random_image = random.choice(image_files)
        print(f"[GUI] Selected random image: {random_image}")
        print(f"[GUI] From folder: {random_image.parent.name} (should be {category})")
        
        try:
            self.current_image_path = random_image

            # Load and display image
            pil_image = Image.open(self.current_image_path).convert("RGB")

            # Resize for display (maintain aspect ratio)
            display_size = 350
            pil_image.thumbnail((display_size, display_size), Image.Resampling.LANCZOS)

            # Convert to PhotoImage
            self.current_photo = ImageTk.PhotoImage(pil_image)

            # Update label
            self.image_label.configure(image=self.current_photo, text="")
            self.image_label.image = self.current_photo

            # Update result with expected class
            self.result_var.set(f"Sample {category} loaded - Click 'Predict'")
            self.status_var.set(f"✓ Loaded sample: {self.current_image_path.name} (Expected: {category})")

        except Exception as e:
            # Some images might be corrupted, try another one
            self.status_var.set(f"⚠ Image corrupted, trying another...")
            self.load_sample_image(category)

    def predict(self):
        """Make a prediction on the loaded image."""
        # Check if model is loaded
        if self.predictor is None:
            messagebox.showerror(
                "Model Not Loaded",
                "No model loaded. Please train the model first."
            )
            return

        # Check if image is loaded
        if self.current_image_path is None:
            messagebox.showwarning(
                "No Image",
                "Please select an image first."
            )
            return

        try:
            # Make prediction
            self.status_var.set("⏳ Predicting...")
            self.root.update()

            predicted_class, confidence = self.predictor.predict_image(
                self.current_image_path
            )

            # Update result
            emoji = "🐱" if predicted_class == "Cat" else "🐶"
            self.result_var.set(
                f"{emoji} Prediction: {predicted_class} ({confidence * 100:.1f}% confidence)"
            )

            # Color code result
            if confidence > 0.9:
                color = "#4CAF50"  # Green - very confident
            elif confidence > 0.7:
                color = "#2196F3"  # Blue - confident
            else:
                color = "#FF9800"  # Orange - uncertain

            self.result_label.configure(fg=color)
            self.status_var.set(f"✓ Prediction complete")

        except Exception as e:
            messagebox.showerror(
                "Prediction Error",
                f"Failed to make prediction:\n{str(e)}"
            )
            self.status_var.set(f"✗ Prediction error: {str(e)}")


def main():
    """Main entry point for the GUI application."""
    root = tk.Tk()
    app = CatDogApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
