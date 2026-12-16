"""Self-contained mutable training script for Stage 2 LLM evolution."""

import torch
from torch import nn
from torch import optim

BATCH_SIZE = 128
NUM_FILTERS = 64
DROPOUT = 0.0


def get_batch_size():
    """Return training DataLoader batch size."""
    return BATCH_SIZE


class SmallCNN(nn.Module):
    """Baseline 2-layer CNN seeded from Stage 1 best configuration."""

    def __init__(self, num_filters=NUM_FILTERS, dropout=DROPOUT, num_classes=10):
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


def build_model():
    """Construct and return the PyTorch model."""
    return SmallCNN()


def run_training(model, train_loader, seed, epochs, device):
    """Train model using only train_loader for the requested number of epochs."""
    optimizer = optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    steps = 0
    epochs_completed = 0

    for epoch_idx in range(epochs):
        model.train()
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            steps += 1
        epochs_completed = epoch_idx + 1

    return {"epochs_completed": epochs_completed, "steps_completed": steps}
