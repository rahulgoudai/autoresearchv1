"""Immutable subprocess evaluator for Stage 2 train_model.py candidates."""

import argparse
import importlib.util
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

import data
import model as cnn_model
import settings
import train


def _load_train_model_module(train_model_path):
    train_model_path = Path(train_model_path).resolve()
    spec = importlib.util.spec_from_file_location("candidate_train_model", str(train_model_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {train_model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate_train_model(
    seed,
    epochs,
    train_model_path,
    metrics_out_path,
    checkpoint_out_path=None,
    download=False,
):
    """Run train_model.py with only train_loader, compute clean accuracies, and write metrics JSON."""
    # Seed deterministically before loading data or building the model.
    train.set_seed(seed)
    mod = _load_train_model_module(train_model_path)

    for fn_name in ("get_batch_size", "build_model", "run_training"):
        if not hasattr(mod, fn_name) or not callable(getattr(mod, fn_name)):
            raise AttributeError(f"train_model.py must define callable '{fn_name}'.")

    batch_size = mod.get_batch_size()
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"get_batch_size() must return a positive integer, got {batch_size!r}")

    train_loader, val_loader = data.get_train_val_loaders(
        batch_size=batch_size,
        seed=seed,
        download=download,
    )
    # Build a clean, non-shuffled evaluation loader on the fixed training subset.
    clean_train_loader = DataLoader(
        train_loader.dataset,
        batch_size=settings.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    device = cnn_model.get_device()
    train.set_seed(seed)
    net = mod.build_model()
    if not isinstance(net, nn.Module):
        raise TypeError(f"build_model() must return torch.nn.Module, got {type(net).__name__}")
    net = net.to(device)

    train.synchronize_device(device)
    start_time = time.monotonic()
    # Pass ONLY train_loader (never val_loader) to train_model.py.
    run_info = mod.run_training(net, train_loader, seed, epochs, device)
    train.synchronize_device(device)
    run_time_sec = time.monotonic() - start_time

    # Reload fresh dataset loaders so clean accuracy evaluation cannot be affected by train_model.py.
    fresh_train_loader, fresh_val_loader = data.get_train_val_loaders(
        batch_size=settings.EVAL_BATCH_SIZE,
        seed=seed,
        download=False,
    )
    clean_train_loader = DataLoader(
        fresh_train_loader.dataset,
        batch_size=settings.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    train_acc = train.evaluate_accuracy(net, clean_train_loader, device)
    val_acc = train.evaluate_accuracy(net, fresh_val_loader, device)
    train_val_gap = train_acc - val_acc
    param_count = train.count_parameters(net)

    epochs_completed = epochs
    steps_completed = 0
    if isinstance(run_info, dict):
        epochs_completed = int(run_info.get("epochs_completed", epochs))
        steps_completed = int(run_info.get("steps_completed", 0))
    elif isinstance(run_info, int) and not isinstance(run_info, bool):
        steps_completed = int(run_info)

    if checkpoint_out_path is not None:
        checkpoint_out_path = Path(checkpoint_out_path)
        checkpoint_out_path.parent.mkdir(parents=True, exist_ok=True)
        cpu_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        torch.save(cpu_state, checkpoint_out_path)

    metrics = {
        "seed": int(seed),
        "batch_size": int(batch_size),
        "train_acc": float(train_acc),
        "val_acc": float(val_acc),
        "train_val_gap": float(train_val_gap),
        "param_count": int(param_count),
        "epochs_completed": int(epochs_completed),
        "steps_completed": int(steps_completed),
        "run_time_sec": float(run_time_sec),
        "device": device.type,
    }

    metrics_out_path = Path(metrics_out_path)
    metrics_out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Immutable Stage 2 candidate evaluator.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=settings.EPOCHS)
    parser.add_argument("--train-model-path", type=str, default=str(settings.TRAIN_MODEL_PATH))
    parser.add_argument("--metrics-out", type=str, required=True)
    parser.add_argument("--checkpoint-out", type=str, default=None)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    evaluate_train_model(
        seed=args.seed,
        epochs=args.epochs,
        train_model_path=args.train_model_path,
        metrics_out_path=args.metrics_out,
        checkpoint_out_path=args.checkpoint_out,
        download=args.download,
    )


if __name__ == "__main__":
    main()
