"""Small CNN model and device selection helper for Fashion-MNIST."""

import torch
from torch import nn


def get_device():
    """Return GPU device (cuda or Apple mps) if available, otherwise cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SmallCNN(nn.Module):
    """Compact 2-block CNN for 28x28 grayscale Fashion-MNIST images."""

    def __init__(self, num_filters=16, dropout=0.0, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, num_filters, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(num_filters, num_filters * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        flat_size = (num_filters * 2) * 7 * 7
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(flat_size, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
