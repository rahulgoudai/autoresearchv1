"""Dataset loading and fixed non-overlapping train/validation splits."""

import json
import random

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import settings

# Standard Fashion-MNIST single-channel normalization transform
FASHION_MNIST_TRANSFORM = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ]
)


def _validate_splits(train_indices, val_indices, total_train_size):
    """Ensure train and val splits have exact sizes, valid range, and zero overlap."""
    if len(train_indices) != settings.TRAIN_SIZE:
        raise ValueError(
            f"Expected {settings.TRAIN_SIZE} train indices, got {len(train_indices)}"
        )
    if len(val_indices) != settings.VAL_SIZE:
        raise ValueError(
            f"Expected {settings.VAL_SIZE} val indices, got {len(val_indices)}"
        )

    train_set = set(train_indices)
    val_set = set(val_indices)
    if len(train_set) != len(train_indices) or len(val_set) != len(val_indices):
        raise ValueError("Duplicate indices found inside train or validation split.")

    if not train_set.isdisjoint(val_set):
        overlap_count = len(train_set & val_set)
        raise ValueError(f"Train and validation splits overlap by {overlap_count} items.")

    all_indices = train_set | val_set
    if min(all_indices) < 0 or max(all_indices) >= total_train_size:
        raise ValueError("Split indices fall outside the official training set range.")


def create_or_load_splits(total_train_size=60_000):
    """Create fixed train/val index splits once and reuse them on every run."""
    if settings.SPLITS_PATH.exists():
        with open(settings.SPLITS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        train_indices = data["train_indices"]
        val_indices = data["val_indices"]
        _validate_splits(train_indices, val_indices, total_train_size)
        return train_indices, val_indices

    required = settings.TRAIN_SIZE + settings.VAL_SIZE
    if required > total_train_size:
        raise ValueError("Requested split sizes exceed the official training set size.")

    rng = random.Random(settings.SPLIT_SEED)
    chosen = rng.sample(range(total_train_size), required)
    train_indices = chosen[: settings.TRAIN_SIZE]
    val_indices = chosen[settings.TRAIN_SIZE :]
    _validate_splits(train_indices, val_indices, total_train_size)

    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "split_seed": settings.SPLIT_SEED,
        "train_size": settings.TRAIN_SIZE,
        "val_size": settings.VAL_SIZE,
        "train_indices": train_indices,
        "val_indices": val_indices,
    }
    with open(settings.SPLITS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    return train_indices, val_indices


def get_train_val_loaders(batch_size, seed, download=True):
    """Return DataLoaders for the fixed 10,000 train and 10,000 validation images."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

    full_train = datasets.FashionMNIST(
        root=settings.DATA_DIR,
        train=True,
        download=download,
        transform=FASHION_MNIST_TRANSFORM,
    )
    train_indices, val_indices = create_or_load_splits(len(full_train))

    train_subset = Subset(full_train, train_indices)
    val_subset = Subset(full_train, val_indices)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=settings.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val_loader


def get_test_loader(download=True):
    """Load the official 10,000-image test set.

    Only call this once in Phase 6 after all experiments are finished.
    """
    test_dataset = datasets.FashionMNIST(
        root=settings.DATA_DIR,
        train=False,
        download=download,
        transform=FASHION_MNIST_TRANSFORM,
    )
    return DataLoader(
        test_dataset,
        batch_size=settings.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )


def verify_data_setup():
    """Download Fashion-MNIST if needed and print split verification details."""
    train_loader, val_loader = get_train_val_loaders(
        batch_size=settings.BASELINE_CONFIG["batch_size"],
        seed=settings.SEEDS[0],
        download=True,
    )
    train_indices, val_indices = create_or_load_splits()
    overlap = len(set(train_indices) & set(val_indices))

    # Download/check official test set size only; no model evaluation happens here.
    test_dataset = datasets.FashionMNIST(
        root=settings.DATA_DIR,
        train=False,
        download=True,
        transform=FASHION_MNIST_TRANSFORM,
    )

    images, labels = next(iter(train_loader))

    print(f"Splits file: {settings.SPLITS_PATH}")
    print(f"Train images: {len(train_loader.dataset)}")
    print(f"Validation images: {len(val_loader.dataset)}")
    print(f"Overlap between train and validation: {overlap}")
    print(f"Official test images available (held out): {len(test_dataset)}")
    print(f"First 5 train indices: {train_indices[:5]}")
    print(f"First 5 validation indices: {val_indices[:5]}")
    print(f"Sample batch shape: {tuple(images.shape)}, labels shape: {tuple(labels.shape)}")


if __name__ == "__main__":
    verify_data_setup()
