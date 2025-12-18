"""CNN Model architecture for Cat vs Dog classification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config


class SeparableConv2d(nn.Module):
    """Depthwise separable convolution (like Xception)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class XceptionBlock(nn.Module):
    """Xception-style residual block with separable convolutions."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 2):
        super().__init__()

        # Main path
        self.conv1 = SeparableConv2d(in_channels, out_channels)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = SeparableConv2d(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.pool = nn.MaxPool2d(kernel_size=3, stride=stride, padding=1)

        # Residual path
        self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        # Main path
        out = F.relu(x)
        out = self.conv1(out)
        out = self.bn1(out)

        out = F.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        out = self.pool(out)

        # Residual path
        residual = self.residual_conv(x)

        # Add residual
        out = out + residual
        return out


class CNNModel(nn.Module):
    """
    Xception-inspired CNN for binary classification (Cat vs Dog).

    Architecture:
    - Entry flow: Initial convolution
    - Middle flow: Xception blocks with increasing channels
    - Exit flow: Global pooling + classifier
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        # Entry flow
        self.entry = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        # Middle flow - Xception blocks
        self.block1 = XceptionBlock(128, 256, stride=2)
        self.block2 = XceptionBlock(256, 512, stride=2)
        self.block3 = XceptionBlock(512, 728, stride=2)

        # Exit flow
        self.exit_conv = SeparableConv2d(728, 1024, kernel_size=3, padding=1)
        self.exit_bn = nn.BatchNorm2d(1024)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(config.dropout_rate)

        # Classifier
        self.fc = nn.Linear(1024, 1)  # Binary classification

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, 3, H, W)

        Returns:
            Logits of shape (batch_size, 1)
        """
        # Normalize input [0, 255] -> [0, 1]
        x = x / 255.0

        # Entry
        x = self.entry(x)

        # Middle flow
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        # Exit
        x = self.exit_conv(x)
        x = self.exit_bn(x)
        x = F.relu(x)

        # Global pooling
        x = self.global_pool(x)
        x = torch.flatten(x, 1)

        # Classifier
        x = self.dropout(x)
        x = self.fc(x)

        return x

    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(config: Config) -> CNNModel:
    """
    Build and return a CNN model.

    Args:
        config: Configuration object

    Returns:
        CNNModel instance
    """
    model = CNNModel(config)
    return model
