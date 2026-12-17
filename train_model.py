import torch
from torch import nn
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR

BATCH_SIZE = 128
NUM_FILTERS = 64
DROPOUT = 0.15


def get_batch_size():
    return BATCH_SIZE


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class ResNetCNN(nn.Module):
    def __init__(self, num_filters=NUM_FILTERS, dropout=DROPOUT, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, num_filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters),
            nn.ReLU()
        )
        self.res1 = ResidualBlock(num_filters)
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        
        self.conv2_block = nn.Sequential(
            nn.Conv2d(num_filters, num_filters * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters * 2),
            nn.ReLU()
        )
        self.res2 = ResidualBlock(num_filters * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2)
        
        flat_size = (num_filters * 2) * 7 * 7
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(flat_size, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.res1(x)
        x = self.pool1(x)
        x = self.conv2_block(x)
        x = self.res2(x)
        x = self.pool2(x)
        return self.classifier(x)


def build_model():
    return ResNetCNN()


def run_training(model, train_loader, seed, epochs, device):
    torch.manual_seed(seed)
    optimizer = optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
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
        scheduler.step()
        epochs_completed = epoch_idx + 1

    return {"epochs_completed": epochs_completed, "steps_completed": steps}
