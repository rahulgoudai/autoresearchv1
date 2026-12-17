"""Phase 6 Hybrid Reporting: 3-stage official test evaluation, progress.png, and report.md."""

import csv
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import data
import model as cnn_model
import settings
import train


def _load_json(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _parse_float(value):
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def _load_train_model_builder(train_model_path):
    train_model_path = Path(train_model_path).resolve()
    spec = importlib.util.spec_from_file_location("final_train_model", str(train_model_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load train_model.py from {train_model_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_model


def _evaluate_checkpoints(model_factory, prefix, checkpoints_dir, seeds, test_loader, device):
    checkpoints_dir = Path(checkpoints_dir)
    accs = []
    for seed in seeds:
        ckpt_path = checkpoints_dir / f"{prefix}_seed_{seed}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Expected checkpoint not found: {ckpt_path}")
        net = model_factory().to(device)
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
        net.load_state_dict(state_dict)
        accs.append(train.evaluate_accuracy(net, test_loader, device))
    return accs, sum(accs) / len(accs)


def _summarize_stage2_architecture(train_model_path, accepted_rows):
    """Inspect winning train_model.py and accepted hypotheses for factual architectural summary."""
    if not accepted_rows:
        return ["No Stage 2 code edits beat Stage 1; `train_model.py` remains at the Stage 1 architecture."]

    path = Path(train_model_path)
    bullets = []
    if path.exists():
        code = path.read_text(encoding="utf-8")
        features = []
        if "BatchNorm" in code:
            features.append("BatchNorm layers")
        if "AdaptiveAvgPool" in code or "AvgPool" in code:
            features.append("average pooling")
        if "transforms" in code or "RandomHorizontalFlip" in code or "RandomCrop" in code:
            features.append("training-time data augmentation")
        if "lr_scheduler" in code or "CosineAnnealingLR" in code or "OneCycleLR" in code or "StepLR" in code:
            features.append("learning-rate scheduling")
        if "weight_decay" in code:
            features.append("weight decay")
        if "+" in code and "forward" in code:
            features.append("residual/skip-style tensor addition (check code)")
        if features:
            bullets.append(f"Observed code features in winning `train_model.py`: {', '.join(features)}.")

    for row in accepted_rows:
        bullets.append(
            f"Run {row['run_id']} (`{row['strategy']}`, val={row['avg_val_acc']}%): {row['hypothesis']}"
        )
    return bullets


def create_hybrid_progress_plot(
    hpo_summary,
    hpo_rows,
    stage2_rows,
    plot_path=settings.PROGRESS_PLOT_PATH,
):
    """Save a 2-panel chart showing Stage 1 Optuna trials and Stage 2 code-evolution ratchet."""
    plot_path = Path(plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    baseline_val = float(hpo_summary["baseline"]["avg_val_acc"])
    stage1_val = float(hpo_summary["stage1_best"]["avg_val_acc"])
    target_val = float(hpo_summary.get("target_val_acc", settings.TARGET_VAL_ACC))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # --- Left Panel: Stage 1 Classical Optuna HPO ---
    completed_x, completed_y = [], []
    pruned_x, pruned_y = [], []
    for row in hpo_rows:
        t_num = int(row["trial_number"])
        val = _parse_float(row.get("val_acc"))
        status = row.get("status", "")
        if val is None:
            continue
        if status == "completed":
            completed_x.append(t_num)
            completed_y.append(val)
        elif status == "pruned":
            pruned_x.append(t_num)
            pruned_y.append(val)

    if completed_x:
        ax1.scatter(completed_x, completed_y, color="#1f77b4", s=45, label="Completed trial (Seed 1)", zorder=3)
        running_s1 = []
        cur = completed_y[0]
        for y in completed_y:
            cur = max(cur, y)
            running_s1.append(cur)
        ax1.plot(completed_x, running_s1, color="#1f77b4", linewidth=1.8, alpha=0.8, label="Stage 1 Seed-1 best")
    if pruned_x:
        ax1.scatter(pruned_x, pruned_y, color="#ff7f0e", marker="v", s=40, label="Pruned trial", zorder=3)

    ax1.axhline(baseline_val, color="#7f7f7f", linestyle="--", linewidth=1.4, label=f"Initial Baseline (3-seed: {baseline_val:.2f}%)")
    ax1.axhline(stage1_val, color="#2ca02c", linestyle="-.", linewidth=1.6, label=f"Stage 1 Best (3-seed: {stage1_val:.2f}%)")
    ax1.axhline(target_val, color="#9467bd", linestyle=":", linewidth=1.4, label=f"Target ({target_val:.1f}%)")
    ax1.set_title("Stage 1: Optuna TPE Hyperparameter Sweep")
    ax1.set_xlabel("Optuna Trial Number")
    ax1.set_ylabel("Validation Accuracy (%)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="best", fontsize=8)

    # --- Right Panel: Stage 2 Diagnostic Code Evolution ---
    start_best = max(baseline_val, stage1_val)
    if hpo_summary.get("reached_target", False) and not stage2_rows:
        ax2.axhline(stage1_val, color="#2ca02c", linewidth=2.0)
        ax2.text(
            0.5,
            0.5,
            f"Stage 2 Skipped\nStage 1 reached {stage1_val:.2f}% >= {target_val:.1f}%",
            ha="center",
            va="center",
            transform=ax2.transAxes,
            fontsize=11,
        )
        ax2.set_title("Stage 2: Diagnostic Code Evolution")
    else:
        run_ids = [0]
        ratchet = [start_best]
        cur_best = start_best

        acc_pts = []
        rej_pts = []
        crash_ids = []

        for row in stage2_rows:
            rid = int(row["run_id"])
            status = row.get("status", "")
            avg_val = _parse_float(row.get("avg_val_acc"))
            s1_val = _parse_float(row.get("seed_1_val_acc"))
            plot_val = avg_val if avg_val is not None else s1_val

            if status == "accepted" and avg_val is not None:
                cur_best = avg_val
                acc_pts.append((rid, avg_val))
            elif status in ("rejected", "rejected_screen") and plot_val is not None:
                rej_pts.append((rid, plot_val))
            elif status in ("crashed", "rejected_invalid"):
                crash_ids.append(rid)

            run_ids.append(rid)
            ratchet.append(cur_best)

        ax2.plot(run_ids, ratchet, color="#1f77b4", linewidth=2.2, marker="o", label="Best validation accuracy so far", zorder=3)
        if acc_pts:
            ax2.scatter([p[0] for p in acc_pts], [p[1] for p in acc_pts], color="#2ca02c", s=75, zorder=4, label="Accepted (3-seed)")
        if rej_pts:
            ax2.scatter([p[0] for p in rej_pts], [p[1] for p in rej_pts], color="#d62728", marker="x", s=60, zorder=4, label="Rejected / screen-rejected")
        if crash_ids:
            ymin, ymax = ax2.get_ylim()
            crash_y = ymin + 0.04 * (ymax - ymin)
            ax2.scatter(crash_ids, [crash_y] * len(crash_ids), color="#9467bd", marker="^", s=65, zorder=4, label="Crashed / invalid proposal")

        ax2.set_xticks(run_ids)
        ax2.set_title("Stage 2: Diagnostic Code Evolution (LLM)")
        ax2.set_xlabel("Stage 2 Experiment (0 = Stage 1 Start)")
        ax2.set_ylabel("Validation Accuracy (%)")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def _fmt_seeds(accs):
    return ", ".join(f"{a:.2f}%" for a in accs)


def _load_usage(usage_path):
    usage_path = Path(usage_path)
    if not usage_path.exists():
        return None
    raw = json.loads(usage_path.read_text(encoding="utf-8"))
    return {
        "date": raw.get("date", "unknown"),
        "requests": raw.get("requests", 0),
        "retries": raw.get("retries", 0),
        "tokens": raw.get("tokens", 0),
    }


def generate_hybrid_report(
    hpo_summary_path=settings.HPO_SUMMARY_PATH,
    hpo_results_path=settings.HPO_RESULTS_PATH,
    results_path=settings.RESULTS_PATH,
    train_model_path=settings.TRAIN_MODEL_PATH,
    checkpoints_dir=settings.CHECKPOINTS_DIR,
    plot_path=settings.PROGRESS_PLOT_PATH,
    report_path=settings.REPORT_PATH,
    usage_path=settings.API_USAGE_PATH,
    seeds=None,
    test_loader=None,
):
    """Evaluate Baseline, Stage 1 Best, and Stage 2 Best once on test set, plot, and write report.md."""
    if seeds is None:
        seeds = list(settings.SEEDS)

    hpo_summary = _load_json(hpo_summary_path)
    hpo_rows = _load_csv_rows(hpo_results_path)
    stage2_rows = _load_csv_rows(results_path)

    baseline_info = hpo_summary["baseline"]
    stage1_info = hpo_summary["stage1_best"]
    baseline_cfg = baseline_info["config"]
    stage1_cfg = stage1_info["config"]

    baseline_val_accs = [float(x) for x in baseline_info["seed_val_accs"]]
    baseline_val_avg = float(baseline_info["avg_val_acc"])
    stage1_val_accs = [float(x) for x in stage1_info["seed_val_accs"]]
    stage1_val_avg = float(stage1_info["avg_val_acc"])

    accepted_stage2 = [r for r in stage2_rows if r.get("status") == "accepted"]
    stage2_improved = len(accepted_stage2) > 0
    stage2_skipped = bool(hpo_summary.get("reached_target", False)) and not stage2_rows

    if stage2_improved:
        best_s2_row = accepted_stage2[-1]
        stage2_val_accs = [
            float(best_s2_row["seed_1_val_acc"]),
            float(best_s2_row["seed_2_val_acc"]),
            float(best_s2_row["seed_3_val_acc"]),
        ]
        stage2_val_avg = float(best_s2_row["avg_val_acc"])
        stage2_train_avg = float(best_s2_row["avg_train_acc"])
        stage2_gap = float(best_s2_row["avg_gap"])
        stage2_params = int(best_s2_row["param_count"])
    elif stage1_val_avg >= baseline_val_avg:
        stage2_val_accs = list(stage1_val_accs)
        stage2_val_avg = stage1_val_avg
        stage2_train_avg = float(stage1_info["avg_train_acc"])
        stage2_gap = float(stage1_info["avg_train_val_gap"])
        stage2_params = int(stage1_info["param_count"])
    else:
        stage2_val_accs = list(baseline_val_accs)
        stage2_val_avg = baseline_val_avg
        stage2_train_avg = float(baseline_info["avg_train_acc"])
        stage2_gap = float(baseline_info["avg_train_val_gap"])
        stage2_params = int(baseline_info["param_count"])

    device = cnn_model.get_device()
    if test_loader is None:
        test_loader = data.get_test_loader(download=False)

    print(f"[Report] Evaluating Initial Baseline checkpoints on official test set ({device.type})...", flush=True)
    baseline_test_accs, baseline_test_avg = _evaluate_checkpoints(
        lambda: cnn_model.SmallCNN(
            num_filters=baseline_cfg["num_filters"],
            dropout=baseline_cfg["dropout"],
        ),
        "baseline",
        checkpoints_dir,
        seeds,
        test_loader,
        device,
    )

    if stage1_cfg == baseline_cfg:
        print("[Report] Stage 1 config matches Baseline; reusing baseline official test score.", flush=True)
        stage1_test_accs = list(baseline_test_accs)
        stage1_test_avg = baseline_test_avg
    else:
        print(f"[Report] Evaluating Stage 1 Optuna Best checkpoints on official test set ({device.type})...", flush=True)
        stage1_test_accs, stage1_test_avg = _evaluate_checkpoints(
            lambda: cnn_model.SmallCNN(
                num_filters=stage1_cfg["num_filters"],
                dropout=stage1_cfg["dropout"],
            ),
            "stage1",
            checkpoints_dir,
            seeds,
            test_loader,
            device,
        )

    if stage2_improved:
        print(f"[Report] Evaluating Stage 2 LLM Best checkpoints using train_model.build_model() ({device.type})...", flush=True)
        build_stage2_model = _load_train_model_builder(train_model_path)
        stage2_test_accs, stage2_test_avg = _evaluate_checkpoints(
            build_stage2_model,
            "stage2",
            checkpoints_dir,
            seeds,
            test_loader,
            device,
        )
    elif stage1_val_avg >= baseline_val_avg:
        print("[Report] Stage 2 did not beat Stage 1; reusing Stage 1 official test score.", flush=True)
        stage2_test_accs = list(stage1_test_accs)
        stage2_test_avg = stage1_test_avg
    else:
        print("[Report] Neither Stage 1 nor Stage 2 beat Baseline; reusing Baseline official test score.", flush=True)
        stage2_test_accs = list(baseline_test_accs)
        stage2_test_avg = baseline_test_avg

    create_hybrid_progress_plot(hpo_summary, hpo_rows, stage2_rows, plot_path=plot_path)

    s1_vs_base_val = stage1_val_avg - baseline_val_avg
    s2_vs_s1_val = stage2_val_avg - stage1_val_avg
    final_vs_base_val = stage2_val_avg - baseline_val_avg
    final_vs_base_test = stage2_test_avg - baseline_test_avg

    if stage2_skipped:
        headline = (
            f"**Stage 1 reached target (`{stage1_val_avg:.2f}% >= {hpo_summary['target_val_acc']:.1f}%`):** "
            f"Stage 2 LLM fallback was skipped without API calls. Validation improved by **{s1_vs_base_val:+.2f} pp**, "
            f"and official test moved from **{baseline_test_avg:.2f}%** to **{stage1_test_avg:.2f}%** "
            f"({stage1_test_avg - baseline_test_avg:+.2f} pp)."
        )
    elif stage2_improved:
        headline = (
            f"**Two-stage improvement found:** Stage 1 Optuna moved validation from **{baseline_val_avg:.2f}%** "
            f"to **{stage1_val_avg:.2f}%** ({s1_vs_base_val:+.2f} pp), and Stage 2 Diagnostic LLM ({len(accepted_stage2)}/{len(stage2_rows)} accepted) "
            f"pushed validation to **{stage2_val_avg:.2f}%** ({s2_vs_s1_val:+.2f} pp over Stage 1; **{final_vs_base_val:+.2f} pp** total). "
            f"Official test accuracy moved from **{baseline_test_avg:.2f}%** (Baseline) → **{stage1_test_avg:.2f}%** (Stage 1) → "
            f"**{stage2_test_avg:.2f}%** (Stage 2, **{final_vs_base_test:+.2f} pp** total)."
        )
        if final_vs_base_test <= 0.0:
            headline += " Note: validation improved, but official test accuracy did not beat baseline."
    else:
        if stage1_val_avg > baseline_val_avg:
            headline = (
                f"**Stage 1 improved, Stage 2 found no further gain:** Stage 1 moved validation from **{baseline_val_avg:.2f}%** "
                f"to **{stage1_val_avg:.2f}%** ({s1_vs_base_val:+.2f} pp), and 0/{len(stage2_rows)} Stage 2 edits beat Stage 1. "
                f"Reused Stage 1 official test score (**{stage1_test_avg:.2f}%**, {stage1_test_avg - baseline_test_avg:+.2f} pp vs. baseline)."
            )
        else:
            headline = (
                f"**No overall improvement:** Neither Stage 1 ({stage1_val_avg:.2f}%) nor Stage 2 (0/{len(stage2_rows)} accepted) "
                f"beat the Initial Baseline (**{baseline_val_avg:.2f}%** val / **{baseline_test_avg:.2f}%** test)."
            )

    arch_bullets = _summarize_stage2_architecture(train_model_path, accepted_stage2)
    usage = _load_usage(usage_path)
    usage_line = (
        f"- **API usage ({usage['date']}):** {usage['requests']} requests, "
        f"{usage['retries']} retries, {usage['tokens']} total tokens logged in `{Path(usage_path).name}`."
        if usage is not None
        else "- **API usage:** `api_usage.json` not found."
    )

    lines = [
        "# Fashion-MNIST Hybrid Autoresearch Report",
        "",
        "## Executive Summary",
        headline,
        "",
        "## Three-Stage Comparison (3 Seeds)",
        "",
        "| Metric | Initial Baseline | Stage 1 Optuna Best | Stage 2 LLM Best |",
        "| --- | --- | --- | --- |",
        f"| Validation Avg | {baseline_val_avg:.2f}% | {stage1_val_avg:.2f}% ({s1_vs_base_val:+.2f} pp) | {stage2_val_avg:.2f}% ({final_vs_base_val:+.2f} pp) |",
        f"| Validation Seeds ({seeds}) | {_fmt_seeds(baseline_val_accs)} | {_fmt_seeds(stage1_val_accs)} | {_fmt_seeds(stage2_val_accs)} |",
        f"| Train Avg / Gap | {baseline_info['avg_train_acc']:.2f}% ({baseline_info['avg_train_val_gap']:+.2f} pp) | {stage1_info['avg_train_acc']:.2f}% ({stage1_info['avg_train_val_gap']:+.2f} pp) | {stage2_train_avg:.2f}% ({stage2_gap:+.2f} pp) |",
        f"| Official Test Avg | {baseline_test_avg:.2f}% | {stage1_test_avg:.2f}% ({stage1_test_avg - baseline_test_avg:+.2f} pp) | {stage2_test_avg:.2f}% ({final_vs_base_test:+.2f} pp) |",
        f"| Official Test Seeds ({seeds}) | {_fmt_seeds(baseline_test_accs)} | {_fmt_seeds(stage1_test_accs)} | {_fmt_seeds(stage2_test_accs)} |",
        f"| Parameter Count | {baseline_info['param_count']} | {stage1_info['param_count']} | {stage2_params} |",
        "",
        "## Stage 1 Optuna Insights",
        f"- **Trials:** {hpo_summary.get('completed_trials', 0)} completed, {hpo_summary.get('pruned_trials', 0)} pruned (total {hpo_summary.get('total_trials', 0)}).",
        f"- **Winning Stage 1 config:** `{json.dumps(stage1_cfg)}`",
        f"- **Parameter importances ({hpo_summary.get('param_importances_note', '')}):** `{json.dumps(hpo_summary.get('param_importances', {}))}`",
        "",
        "### Stage 2 Winning Architectural Changes",
    ]
    for b in arch_bullets:
        lines.append(f"- {b}")

    lines.extend(["", "## Stage 2 Experiment Log (`results.csv`)", ""])
    if not stage2_rows:
        lines.append("*(No Stage 2 experiments executed.)*")
    else:
        lines.extend(
            [
                "| Run | Strategy | Status | Seed 1 Val | 3-Seed Avg Val | Avg Gap | Params | Time (s) | Hypothesis |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for r in stage2_rows:
            s1_str = f"{r['seed_1_val_acc']}%" if r.get("seed_1_val_acc") else "—"
            avg_str = f"{r['avg_val_acc']}%" if r.get("avg_val_acc") else "—"
            gap_str = f"{r['avg_gap']} pp" if r.get("avg_gap") else (f"{r['seed_1_gap']} pp" if r.get("seed_1_gap") else "—")
            p_str = str(r.get("param_count") or "—")
            hyp = (r.get("hypothesis") or "").replace("|", "\\|")
            lines.append(
                f"| {r['run_id']} | `{r['strategy']}` | {r['status']} | {s1_str} | {avg_str} | "
                f"{gap_str} | {p_str} | {r['run_time_sec']} | {hyp} |"
            )

    lines.extend(
        [
            "",
            "## Artifacts & Usage",
            f"- **Progress plot:** [{Path(plot_path).name}]({Path(plot_path).name})",
            usage_line,
            "",
            f"![Hybrid Autoresearch Progress]({Path(plot_path).name})",
            "",
        ]
    )

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "baseline_val_avg": baseline_val_avg,
        "stage1_val_avg": stage1_val_avg,
        "stage2_val_avg": stage2_val_avg,
        "baseline_test_avg": baseline_test_avg,
        "stage1_test_avg": stage1_test_avg,
        "stage2_test_avg": stage2_test_avg,
        "stage2_improved": stage2_improved,
        "stage2_skipped": stage2_skipped,
        "plot_path": plot_path,
        "report_path": report_path,
    }


def main():
    summary = generate_hybrid_report()
    print(
        f"\nHybrid report generated: {summary['report_path']}\n"
        f"Plot saved: {summary['plot_path']}\n"
        f"Validation: Baseline={summary['baseline_val_avg']:.2f}% -> "
        f"Stage1={summary['stage1_val_avg']:.2f}% -> Stage2={summary['stage2_val_avg']:.2f}%\n"
        f"Official Test: Baseline={summary['baseline_test_avg']:.2f}% -> "
        f"Stage1={summary['stage1_test_avg']:.2f}% -> Stage2={summary['stage2_test_avg']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
