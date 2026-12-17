"""Config validation, seeded reproducible training, and fixed-epoch runs."""

import argparse
import json
import random
import time

import torch
from torch import nn

import data
import model as cnn_model
import settings


def validate_config(config):
    """Check that config has exact allowed keys and values; raise ValueError otherwise."""
    if not isinstance(config, dict):
        raise ValueError("Config must be a JSON object (dictionary).")

    expected_keys = set(settings.ALLOWED_CONFIG_VALUES.keys())
    actual_keys = set(config.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Config keys mismatch. Missing: {missing}, Extra: {extra}"
        )

    for key, allowed in settings.ALLOWED_CONFIG_VALUES.items():
        value = config[key]
        if isinstance(value, bool):
            raise ValueError(f"Config '{key}' cannot be a boolean ({value!r}).")

        if key in ("batch_size", "num_filters"):
            if not isinstance(value, int) or value not in allowed:
                raise ValueError(
                    f"Config '{key}' value {value!r} is not in allowed values {allowed}."
                )
        elif key == "optimizer":
            if not isinstance(value, str) or value not in allowed:
                raise ValueError(
                    f"Config '{key}' value {value!r} is not in allowed values {allowed}."
                )
        else:
            if not isinstance(value, (int, float)) or float(value) not in allowed:
                raise ValueError(
                    f"Config '{key}' value {value!r} is not in allowed values {allowed}."
                )

    return {
        "learning_rate": float(config["learning_rate"]),
        "batch_size": int(config["batch_size"]),
        "optimizer": str(config["optimizer"]),
        "num_filters": int(config["num_filters"]),
        "dropout": float(config["dropout"]),
    }


def load_config(path=settings.CONFIG_PATH):
    """Load and validate config.json."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return validate_config(raw)


def save_config(config, path=settings.CONFIG_PATH):
    """Validate and save config.json cleanly."""
    clean = validate_config(config)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2)
        f.write("\n")


def set_seed(seed):
    """Set RNG seeds for Python, PyTorch CPU, and GPU (CUDA/MPS) reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def synchronize_device(device):
    """Wait for queued GPU kernels to finish before reading the clock."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def build_optimizer(model, optimizer_name, learning_rate):
    """Create the requested PyTorch optimizer."""
    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate)
    if optimizer_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=learning_rate)
    if optimizer_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    raise ValueError(f"Unsupported optimizer: {optimizer_name!r}")


def count_parameters(model):
    """Return total trainable/model parameter count."""
    return sum(p.numel() for p in model.parameters())


def evaluate_accuracy(model, data_loader, device):
    """Compute classification accuracy in percentage points (0.0 to 100.0)."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    if total == 0:
        return 0.0
    return 100.0 * correct / total


def train_one_seed(
    config,
    seed,
    epochs=settings.EPOCHS,
    device=None,
    download=False,
    epoch_callback=None,
):
    """Train one model for a fixed number of epochs and return diagnostics."""
    clean = validate_config(config)
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError(f"epochs must be a positive integer, got {epochs!r}")
    if device is None:
        device = cnn_model.get_device()

    # Seed before model creation and pass the same seed to DataLoader shuffling.
    set_seed(seed)
    train_loader, val_loader = data.get_train_val_loaders(
        batch_size=clean["batch_size"],
        seed=seed,
        download=download,
    )

    model = cnn_model.SmallCNN(
        num_filters=clean["num_filters"],
        dropout=clean["dropout"],
    ).to(device)
    optimizer = build_optimizer(model, clean["optimizer"], clean["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()

    steps = 0
    epochs_completed = 0
    synchronize_device(device)
    start_time = time.monotonic()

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
        if epoch_callback is not None:
            synchronize_device(device)
            epoch_val_acc = evaluate_accuracy(model, val_loader, device)
            epoch_callback(epoch_idx, epoch_val_acc)

    synchronize_device(device)
    train_time_sec = time.monotonic() - start_time

    train_acc = evaluate_accuracy(model, train_loader, device)
    val_acc = evaluate_accuracy(model, val_loader, device)
    train_val_gap = train_acc - val_acc
    param_count = count_parameters(model)
    cpu_state_dict = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }

    return {
        "seed": seed,
        "train_acc": train_acc,
        "val_acc": val_acc,
        "train_val_gap": train_val_gap,
        "param_count": param_count,
        "train_time_sec": train_time_sec,
        "epochs_completed": epochs_completed,
        "steps": steps,
        "steps_completed": steps,
        "device": device.type,
        "state_dict": cpu_state_dict,
    }


def run_experiment(
    config,
    seeds=None,
    epochs=settings.EPOCHS,
    device=None,
    download=False,
):
    """Train and evaluate config across all fixed seeds and return summary diagnostics."""
    clean = validate_config(config)
    if seeds is None:
        seeds = settings.SEEDS
    if device is None:
        device = cnn_model.get_device()

    run_start = time.monotonic()
    seed_results = []
    checkpoints = {}

    for seed in seeds:
        result = train_one_seed(
            clean,
            seed=seed,
            epochs=epochs,
            device=device,
            download=download,
        )
        seed_results.append(result)
        checkpoints[seed] = result["state_dict"]

    run_time_sec = time.monotonic() - run_start
    seed_accuracies = [r["val_acc"] for r in seed_results]
    seed_train_accuracies = [r["train_acc"] for r in seed_results]
    avg_acc = sum(seed_accuracies) / len(seed_accuracies)
    avg_train_acc = sum(seed_train_accuracies) / len(seed_train_accuracies)
    avg_train_val_gap = avg_train_acc - avg_acc

    return {
        "seed_accuracies": seed_accuracies,
        "seed_train_accuracies": seed_train_accuracies,
        "avg_train_acc": avg_train_acc,
        "avg_acc": avg_acc,
        "avg_train_val_gap": avg_train_val_gap,
        "param_count": seed_results[0]["param_count"],
        "run_time_sec": run_time_sec,
        "device": device.type,
        "checkpoints": checkpoints,
    }


def run_validation_self_tests():
    """Verify invalid config values and extra/missing keys are rejected cleanly."""
    base = dict(settings.BASELINE_CONFIG)
    bad_cases = [
        ("invalid learning_rate", {**base, "learning_rate": 0.5}),
        ("invalid batch_size", {**base, "batch_size": 100}),
        ("invalid optimizer", {**base, "optimizer": "rmsprop"}),
        ("invalid num_filters", {**base, "num_filters": 24}),
        ("invalid dropout", {**base, "dropout": 0.8}),
        ("boolean disguised as int", {**base, "num_filters": True}),
        ("boolean disguised as float", {**base, "dropout": False}),
        ("extra key", {**base, "epochs": 5}),
        ("missing key", {k: v for k, v in base.items() if k != "dropout"}),
    ]

    for label, bad_config in bad_cases:
        try:
            validate_config(bad_config)
        except ValueError as exc:
            print(f"PASS rejected {label}: {exc}")
        else:
            raise AssertionError(f"Expected ValueError for {label}, but it passed!")

    valid = load_config()
    print(f"PASS valid config loaded from {settings.CONFIG_PATH}: {valid}")


def main():
    parser = argparse.ArgumentParser(description="Run CNN training or config checks.")
    parser.add_argument(
        "--single-run",
        action="store_true",
        help=f"Run one {settings.EPOCHS}-epoch training pass with the first seed and report wall-clock time.",
    )
    parser.add_argument(
        "--test-validation",
        action="store_true",
        help="Verify that invalid config.json values are rejected.",
    )
    args = parser.parse_args()

    if args.test_validation:
        run_validation_self_tests()
        return

    config = load_config()
    seed = settings.SEEDS[0]
    device = cnn_model.get_device()
    print(f"Using device: {device.type}")
    print(f"Running 1 training pass (seed={seed}, epochs={settings.EPOCHS})...")
    result = train_one_seed(config, seed=seed, device=device, download=True)
    print(
        f"Finished in {result['train_time_sec']:.2f}s | "
        f"epochs={result['epochs_completed']} | steps={result['steps_completed']} | "
        f"params={result['param_count']} | train_acc={result['train_acc']:.2f}% | "
        f"val_acc={result['val_acc']:.2f}% | gap={result['train_val_gap']:+.2f} pp"
    )


if __name__ == "__main__":
    main()
