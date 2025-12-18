"""GPU detection and management utilities."""

import logging
from typing import Dict, List, Optional

import torch


class GPUManager:
    """Manage GPU detection and configuration."""

    def __init__(self):
        self.logger = logging.getLogger("CNN.GPU")

    def get_device(self, device_id: Optional[int] = None) -> torch.device:
        """
        Get the appropriate device (CPU or CUDA).

        Args:
            device_id: Optional specific GPU ID to use

        Returns:
            torch.device object
        """
        if not torch.cuda.is_available():
            self.logger.warning("CUDA not available. Using CPU.")
            return torch.device("cpu")

        if device_id is not None:
            if device_id >= torch.cuda.device_count():
                self.logger.warning(
                    f"GPU {device_id} not available. Using GPU 0 instead."
                )
                device_id = 0
            device = torch.device(f"cuda:{device_id}")
        else:
            device = torch.device("cuda")

        self.logger.info(f"Using device: {device}")
        return device

    def print_gpu_info(self):
        """Print detailed GPU information."""
        if not torch.cuda.is_available():
            print("CUDA is not available.")
            return

        print(f"\n{'='*60}")
        print("GPU Information:")
        print(f"{'='*60}")
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"cuDNN version: {torch.backends.cudnn.version()}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")

        for i in range(torch.cuda.device_count()):
            print(f"\nGPU {i}:")
            print(f"  Name: {torch.cuda.get_device_name(i)}")
            print(f"  Capability: {torch.cuda.get_device_capability(i)}")
            print(f"  Total memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
            print(f"  Allocated: {torch.cuda.memory_allocated(i) / 1024**3:.2f} GB")
            print(f"  Cached: {torch.cuda.memory_reserved(i) / 1024**3:.2f} GB")

        print(f"{'='*60}\n")

    def get_memory_info(self, device_id: int = 0) -> Dict[str, float]:
        """
        Get GPU memory information.

        Args:
            device_id: GPU device ID

        Returns:
            Dictionary with memory info in GB
        """
        if not torch.cuda.is_available():
            return {}

        return {
            "total": torch.cuda.get_device_properties(device_id).total_memory / 1024**3,
            "allocated": torch.cuda.memory_allocated(device_id) / 1024**3,
            "cached": torch.cuda.memory_reserved(device_id) / 1024**3,
            "free": (torch.cuda.get_device_properties(device_id).total_memory -
                    torch.cuda.memory_allocated(device_id)) / 1024**3
        }

    def clear_cache(self):
        """Clear GPU cache."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            self.logger.info("GPU cache cleared.")

    def set_device(self, device_id: int = 0):
        """
        Set the current CUDA device.

        Args:
            device_id: GPU device ID
        """
        if torch.cuda.is_available():
            torch.cuda.set_device(device_id)
            self.logger.info(f"Set current device to GPU {device_id}")

    def get_optimal_batch_size(
        self,
        model: torch.nn.Module,
        input_shape: tuple,
        max_batch_size: int = 256
    ) -> int:
        """
        Find optimal batch size for training (experimental).

        Args:
            model: PyTorch model
            input_shape: Input tensor shape (C, H, W)
            max_batch_size: Maximum batch size to test

        Returns:
            Recommended batch size
        """
        if not torch.cuda.is_available():
            return 16  # Conservative for CPU

        device = torch.device("cuda")
        model = model.to(device)
        model.train()

        batch_size = 2
        while batch_size <= max_batch_size:
            try:
                # Try forward pass
                dummy_input = torch.randn(batch_size, *input_shape).to(device)
                _ = model(dummy_input)

                # Clear cache
                del dummy_input
                torch.cuda.empty_cache()

                batch_size *= 2
            except RuntimeError as e:
                if "out of memory" in str(e):
                    torch.cuda.empty_cache()
                    break
                else:
                    raise e

        optimal = max(batch_size // 4, 1)  # Use 25% of max to be safe
        self.logger.info(f"Optimal batch size: {optimal}")
        return optimal
