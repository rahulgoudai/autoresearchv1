"""Stage 1 Classical Hyperparameter Optimization using Optuna TPE and median pruning."""

import argparse
import csv
import json
from pathlib import Path
import time

import optuna
import torch

import settings
import train

optuna.logging.set_verbosity(optuna.logging.WARNING)

HPO_CSV_FIELDNAMES = [
    "trial_number",
    "learning_rate",
    "batch_size",
    "optimizer",
    "num_filters",
    "dropout",
    "train_acc",
    "val_acc",
    "train_val_gap",
    "param_count",
    "epochs_completed",
    "status",
    "run_time_sec",
]


def _init_hpo_csv(results_path):
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HPO_CSV_FIELDNAMES)
        writer.writeheader()


def _append_hpo_row(results_path, row):
    with open(results_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HPO_CSV_FIELDNAMES)
        writer.writerow(row)


def _save_stage_checkpoints(checkpoints_dir, prefix, checkpoints):
    checkpoints_dir = Path(checkpoints_dir)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    for seed, state_dict in checkpoints.items():
        torch.save(state_dict, checkpoints_dir / f"{prefix}_seed_{seed}.pt")


def compute_param_importances_safe(study):
    """Compute Optuna parameter importances, falling back gracefully on small studies."""
    completed = [
        t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
    ]
    if len(completed) < 2:
        return {}, (
            f"Too few completed trials ({len(completed)} < 2) to compute parameter importances."
        )

    try:
        importances = optuna.importance.get_param_importances(study=study)
    except (ValueError, RuntimeError, ZeroDivisionError) as exc:
        return {}, f"Parameter importance fallback: {exc}"

    cleaned = {k: round(float(v), 4) for k, v in importances.items()}
    return cleaned, "computed"


def _trial_summary_entry(trial):
    return {
        "trial_number": trial.number,
        "params": dict(trial.params),
        "val_acc": round(float(trial.value), 4) if trial.value is not None else None,
        "train_acc": trial.user_attrs.get("train_acc"),
        "train_val_gap": trial.user_attrs.get("train_val_gap"),
        "param_count": trial.user_attrs.get("param_count"),
        "run_time_sec": trial.user_attrs.get("run_time_sec"),
    }


def _fmt_float(val):
    return "" if val is None else f"{val:.2f}"


def run_hpo(
    trials=settings.HPO_TRIALS,
    epochs=settings.EPOCHS,
    target_val_acc=settings.TARGET_VAL_ACC,
    seeds=None,
    config_path=settings.CONFIG_PATH,
    hpo_results_path=settings.HPO_RESULTS_PATH,
    hpo_summary_path=settings.HPO_SUMMARY_PATH,
    checkpoints_dir=settings.CHECKPOINTS_DIR,
    single_seed_fn=None,
    multi_seed_fn=None,
    download=False,
    sampler_seed=42,
):
    """Run Initial Baseline evaluation plus Stage 1 Optuna TPE sweep and 3-seed check."""
    if trials <= 0:
        raise ValueError(f"trials must be a positive integer, got {trials!r}")
    if epochs <= 0:
        raise ValueError(f"epochs must be a positive integer, got {epochs!r}")
    if seeds is None:
        seeds = list(settings.SEEDS)

    config_path = Path(config_path)
    hpo_results_path = Path(hpo_results_path)
    hpo_summary_path = Path(hpo_summary_path)
    checkpoints_dir = Path(checkpoints_dir)

    if single_seed_fn is None:
        single_seed_fn = lambda cfg, seed, ep, epoch_callback: train.train_one_seed(
            cfg,
            seed=seed,
            epochs=ep,
            download=download,
            epoch_callback=epoch_callback,
        )
    if multi_seed_fn is None:
        multi_seed_fn = lambda cfg, s, ep: train.run_experiment(
            cfg,
            seeds=s,
            epochs=ep,
            download=download,
        )

    # Always evaluate settings.BASELINE_CONFIG as the Initial Baseline, regardless of config.json.
    baseline_config = train.validate_config(settings.BASELINE_CONFIG)
    print(
        f"[Stage 1] Evaluating Initial Baseline across {len(seeds)} seeds ({epochs} epochs/seed)...",
        flush=True,
    )
    baseline_eval = multi_seed_fn(baseline_config, seeds, epochs)
    _save_stage_checkpoints(checkpoints_dir, "baseline", baseline_eval["checkpoints"])
    baseline_val_avg = float(baseline_eval["avg_acc"])
    baseline_train_avg = float(baseline_eval["avg_train_acc"])
    baseline_gap = float(baseline_eval["avg_train_val_gap"])
    print(
        f"[Stage 1] Initial Baseline: train={baseline_train_avg:.2f}% | "
        f"val={baseline_val_avg:.2f}% | gap={baseline_gap:+.2f} pp | "
        f"time={baseline_eval['run_time_sec']:.2f}s",
        flush=True,
    )

    _init_hpo_csv(hpo_results_path)

    warmup_steps = min(3, max(0, epochs - 1))
    sampler = optuna.samplers.TPESampler(seed=sampler_seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=warmup_steps,
        interval_steps=1,
    )
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        study_name="fashion_mnist_stage1_hpo",
    )
    # Seed Trial 0 with the baseline configuration as a clean reference point.
    study.enqueue_trial(params=dict(baseline_config))

    def objective(trial):
        candidate = {
            param: trial.suggest_categorical(name=param, choices=list(choices))
            for param, choices in settings.ALLOWED_CONFIG_VALUES.items()
        }
        candidate = train.validate_config(candidate)
        last_epoch_info = {"epoch": 0, "val_acc": None}
        trial_start = time.monotonic()

        def epoch_callback(epoch_idx, epoch_val_acc):
            last_epoch_info["epoch"] = epoch_idx + 1
            last_epoch_info["val_acc"] = float(epoch_val_acc)
            trial.report(value=float(epoch_val_acc), step=epoch_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        try:
            result = single_seed_fn(candidate, seeds[0], epochs, epoch_callback)
        except optuna.TrialPruned:
            elapsed = time.monotonic() - trial_start
            row = {
                "trial_number": trial.number,
                "learning_rate": candidate["learning_rate"],
                "batch_size": candidate["batch_size"],
                "optimizer": candidate["optimizer"],
                "num_filters": candidate["num_filters"],
                "dropout": candidate["dropout"],
                "train_acc": "",
                "val_acc": _fmt_float(last_epoch_info["val_acc"]),
                "train_val_gap": "",
                "param_count": "",
                "epochs_completed": last_epoch_info["epoch"],
                "status": "pruned",
                "run_time_sec": f"{elapsed:.2f}",
            }
            _append_hpo_row(hpo_results_path, row)
            print(
                f"[HPO Trial {trial.number + 1}/{trials}] "
                f"lr={candidate['learning_rate']} bs={candidate['batch_size']} "
                f"opt={candidate['optimizer']} filters={candidate['num_filters']} "
                f"drop={candidate['dropout']} | pruned at epoch {last_epoch_info['epoch']} "
                f"(val={_fmt_float(last_epoch_info['val_acc'])}%, {elapsed:.2f}s)",
                flush=True,
            )
            raise

        train_acc = float(result["train_acc"])
        val_acc = float(result["val_acc"])
        gap = float(result["train_val_gap"])
        param_count = int(result["param_count"])
        epochs_done = int(result["epochs_completed"])
        run_time_sec = float(result["train_time_sec"])

        trial.set_user_attr("train_acc", round(train_acc, 4))
        trial.set_user_attr("train_val_gap", round(gap, 4))
        trial.set_user_attr("param_count", param_count)
        trial.set_user_attr("run_time_sec", round(run_time_sec, 4))

        row = {
            "trial_number": trial.number,
            "learning_rate": candidate["learning_rate"],
            "batch_size": candidate["batch_size"],
            "optimizer": candidate["optimizer"],
            "num_filters": candidate["num_filters"],
            "dropout": candidate["dropout"],
            "train_acc": f"{train_acc:.2f}",
            "val_acc": f"{val_acc:.2f}",
            "train_val_gap": f"{gap:+.2f}",
            "param_count": param_count,
            "epochs_completed": epochs_done,
            "status": "completed",
            "run_time_sec": f"{run_time_sec:.2f}",
        }
        _append_hpo_row(hpo_results_path, row)
        print(
            f"[HPO Trial {trial.number + 1}/{trials}] "
            f"lr={candidate['learning_rate']} bs={candidate['batch_size']} "
            f"opt={candidate['optimizer']} filters={candidate['num_filters']} "
            f"drop={candidate['dropout']} | train={train_acc:.2f}% val={val_acc:.2f}% "
            f"gap={gap:+.2f} pp ({run_time_sec:.2f}s)",
            flush=True,
        )
        return val_acc

    print(
        f"[Stage 1] Running {trials} Optuna TPE trials (Seed {seeds[0]}, {epochs} epochs)...",
        flush=True,
    )
    study.optimize(objective, n_trials=trials)

    completed_trials = [
        t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
    ]
    pruned_trials = [
        t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED
    ]

    if completed_trials:
        best_trial = study.best_trial
        stage1_config = train.validate_config(best_trial.params)
        best_trial_number = best_trial.number
        best_single_val = float(best_trial.value)
    else:
        stage1_config = dict(baseline_config)
        best_trial_number = None
        best_single_val = None

    config_path.parent.mkdir(parents=True, exist_ok=True)
    train.save_config(stage1_config, config_path)

    print(
        f"[Stage 1] Evaluating top Stage 1 candidate across {len(seeds)} seeds: {stage1_config}",
        flush=True,
    )
    stage1_eval = multi_seed_fn(stage1_config, seeds, epochs)
    _save_stage_checkpoints(checkpoints_dir, "stage1", stage1_eval["checkpoints"])
    stage1_val_avg = float(stage1_eval["avg_acc"])
    stage1_train_avg = float(stage1_eval["avg_train_acc"])
    stage1_gap = float(stage1_eval["avg_train_val_gap"])
    reached_target = stage1_val_avg >= float(target_val_acc)

    importances, importances_note = compute_param_importances_safe(study)
    sorted_desc = sorted(completed_trials, key=lambda t: float(t.value), reverse=True)
    sorted_asc = sorted(completed_trials, key=lambda t: float(t.value))
    top_3 = [_trial_summary_entry(t) for t in sorted_desc[:3]]
    bottom_3 = [_trial_summary_entry(t) for t in sorted_asc[:3]]

    summary = {
        "baseline": {
            "config": baseline_config,
            "seed_val_accs": [round(float(x), 4) for x in baseline_eval["seed_accuracies"]],
            "avg_val_acc": round(baseline_val_avg, 4),
            "seed_train_accs": [round(float(x), 4) for x in baseline_eval["seed_train_accuracies"]],
            "avg_train_acc": round(baseline_train_avg, 4),
            "avg_train_val_gap": round(baseline_gap, 4),
            "param_count": int(baseline_eval["param_count"]),
            "run_time_sec": round(float(baseline_eval["run_time_sec"]), 2),
        },
        "stage1_best": {
            "config": stage1_config,
            "best_trial_number": best_trial_number,
            "single_seed_val_acc": round(best_single_val, 4) if best_single_val is not None else None,
            "seed_val_accs": [round(float(x), 4) for x in stage1_eval["seed_accuracies"]],
            "avg_val_acc": round(stage1_val_avg, 4),
            "seed_train_accs": [round(float(x), 4) for x in stage1_eval["seed_train_accuracies"]],
            "avg_train_acc": round(stage1_train_avg, 4),
            "avg_train_val_gap": round(stage1_gap, 4),
            "param_count": int(stage1_eval["param_count"]),
            "run_time_sec": round(float(stage1_eval["run_time_sec"]), 2),
        },
        "target_val_acc": float(target_val_acc),
        "reached_target": reached_target,
        "beat_baseline": stage1_val_avg > baseline_val_avg,
        "total_trials": len(study.trials),
        "completed_trials": len(completed_trials),
        "pruned_trials": len(pruned_trials),
        "param_importances": importances,
        "param_importances_note": importances_note,
        "top_3_trials": top_3,
        "bottom_3_trials": bottom_3,
    }

    hpo_summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hpo_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    status_msg = (
        f"REACHED TARGET (>= {target_val_acc:.2f}%): Stage 2 LLM fallback can be skipped."
        if reached_target
        else f"Below target ({stage1_val_avg:.2f}% < {target_val_acc:.2f}%): Stage 2 LLM fallback needed."
    )
    print(
        f"\n[Stage 1 Complete]\n"
        f"  Initial Baseline 3-seed avg val: {baseline_val_avg:.2f}% (gap={baseline_gap:+.2f} pp)\n"
        f"  Stage 1 Optuna Best 3-seed avg val: {stage1_val_avg:.2f}% (gap={stage1_gap:+.2f} pp)\n"
        f"  {status_msg}\n"
        f"  Trials: {len(completed_trials)} completed, {len(pruned_trials)} pruned\n"
        f"  Param importances ({importances_note}): {importances}\n"
        f"  HPO results CSV: {hpo_results_path}\n"
        f"  HPO summary JSON: {hpo_summary_path}",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run Stage 1 Classical Optuna HPO sweep.")
    parser.add_argument(
        "--trials",
        type=int,
        default=settings.HPO_TRIALS,
        help=f"Number of Optuna trials to run (default: {settings.HPO_TRIALS}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=settings.EPOCHS,
        help=f"Epochs per seed (default: {settings.EPOCHS}).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional directory for isolated smoke runs (keeps root workspace clean).",
    )
    args = parser.parse_args()

    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        run_hpo(
            trials=args.trials,
            epochs=args.epochs,
            config_path=out / "config.json",
            hpo_results_path=out / "hpo_results.csv",
            hpo_summary_path=out / "hpo_summary.json",
            checkpoints_dir=out / "checkpoints",
            download=False,
        )
    else:
        run_hpo(trials=args.trials, epochs=args.epochs, download=False)


if __name__ == "__main__":
    main()
