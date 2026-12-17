"""Two-stage hybrid autoresearch loop (Stage 1 Optuna HPO -> Stage 2 Code-Evolving LLM)."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import tempfile

import hpo
import proposer
import sandbox
import settings
import train

CSV_FIELDNAMES = [
    "run_id",
    "strategy",
    "diagnosis",
    "hypothesis",
    "seed_1_train_acc",
    "seed_1_val_acc",
    "seed_1_gap",
    "seed_2_val_acc",
    "seed_3_val_acc",
    "avg_train_acc",
    "avg_val_acc",
    "avg_gap",
    "param_count",
    "epochs_completed",
    "steps_completed",
    "status",
    "error_summary",
    "run_time_sec",
]

FAKE_OUTPUT_DIR = settings.PROJECT_DIR / "fake_run"


def _fmt_acc(value):
    return "" if value is None else f"{value:.2f}"


def _fmt_gap(value):
    return "" if value is None else f"{value:+.2f}"


def _one_line_error(text, max_len=280):
    if not text:
        return ""
    collapsed = " | ".join(line.strip() for line in str(text).splitlines() if line.strip())
    if len(collapsed) > max_len:
        return "..." + collapsed[-(max_len - 3) :]
    return collapsed


def _init_results_csv(results_path):
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()


def _append_result_row(results_path, row):
    with open(results_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writerow(row)


def _load_existing_results(results_path):
    results_path = Path(results_path)
    if not results_path.exists():
        _init_results_csv(results_path)
        return []
    with open(results_path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _clear_stage2_checkpoints(checkpoints_dir):
    checkpoints_dir = Path(checkpoints_dir)
    if not checkpoints_dir.exists():
        return
    for path in checkpoints_dir.glob("stage2_seed_*.pt"):
        path.unlink()


def _meets_strict_improvement(new_val, best_val, min_improvement):
    return (new_val - best_val) > (min_improvement + 1e-9)


def run_hybrid_loop(
    repo_dir=settings.PROJECT_DIR,
    config_path=settings.CONFIG_PATH,
    hpo_results_path=settings.HPO_RESULTS_PATH,
    hpo_summary_path=settings.HPO_SUMMARY_PATH,
    train_model_path=settings.TRAIN_MODEL_PATH,
    results_path=settings.RESULTS_PATH,
    checkpoints_dir=settings.CHECKPOINTS_DIR,
    hpo_fn=None,
    proposer_fn=None,
    seed_runner_fn=None,
    use_git=True,
    hpo_trials=settings.HPO_TRIALS,
    num_llm_experiments=settings.NUM_LLM_EXPERIMENTS,
    epochs=settings.EPOCHS,
    target_val_acc=settings.TARGET_VAL_ACC,
    seeds=None,
    min_improvement=settings.MIN_IMPROVEMENT,
    max_proposal_attempts=settings.MAX_PROPOSAL_ATTEMPTS,
    resume_stage2=False,
):
    """Run Stage 1 Optuna HPO and conditionally run Stage 2 Diagnostic Code-Evolving LLM."""
    if seeds is None:
        seeds = list(settings.SEEDS)
    if len(seeds) != 3:
        raise ValueError(f"Expected exactly 3 seeds, got {len(seeds)}")

    repo_dir = Path(repo_dir)
    config_path = Path(config_path)
    hpo_summary_path = Path(hpo_summary_path)
    train_model_path = Path(train_model_path)
    results_path = Path(results_path)
    checkpoints_dir = Path(checkpoints_dir)

    if resume_stage2:
        if not hpo_summary_path.exists():
            raise FileNotFoundError(
                f"Cannot resume Stage 2 because {hpo_summary_path} does not exist. Run Stage 1 first."
            )
        hpo_summary = json.loads(hpo_summary_path.read_text(encoding="utf-8"))
    else:
        _clear_stage2_checkpoints(checkpoints_dir)
        _init_results_csv(results_path)

        if hpo_fn is None:
            hpo_fn = lambda: hpo.run_hpo(
                trials=hpo_trials,
                epochs=epochs,
                target_val_acc=target_val_acc,
                seeds=seeds,
                config_path=config_path,
                hpo_results_path=hpo_results_path,
                hpo_summary_path=hpo_summary_path,
                checkpoints_dir=checkpoints_dir,
                download=False,
            )

        hpo_summary = hpo_fn()

    baseline_info = hpo_summary["baseline"]
    stage1_info = hpo_summary["stage1_best"]

    # Pick whichever of Initial Baseline or Stage 1 Best achieved the higher 3-seed avg.
    if float(stage1_info["avg_val_acc"]) >= float(baseline_info["avg_val_acc"]):
        starting_best = stage1_info
    else:
        starting_best = baseline_info

    best_avg_val = float(starting_best["avg_val_acc"])
    best_seed1_val = float(starting_best["seed_val_accs"][0])
    starting_config = train.validate_config(starting_best["config"])

    if not resume_stage2 or not train_model_path.exists():
        # Render initial train_model.py from the winning Stage 1 / baseline config.
        initial_code = sandbox.render_train_model_from_config(starting_config)
        train_model_path.parent.mkdir(parents=True, exist_ok=True)
        train_model_path.write_text(initial_code, encoding="utf-8")

    if hpo_summary.get("reached_target", False):
        print(
            f"[Hybrid Loop] Stage 1 reached TARGET_VAL_ACC ({best_avg_val:.2f}% >= {target_val_acc:.2f}%). "
            "Skipping Stage 2 LLM fallback.",
            flush=True,
        )
        return {
            "stage1_summary": hpo_summary,
            "stage2_triggered": False,
            "accepted_count": 0,
            "best_avg_val": best_avg_val,
            "stopped_reason": None,
            "results_path": results_path,
            "checkpoints_dir": checkpoints_dir,
        }

    print(
        f"[Hybrid Loop] Stage 1 plateaued at {best_avg_val:.2f}% (< {target_val_acc:.2f}%). "
        f"Starting Stage 2 Diagnostic Code Evolution ({num_llm_experiments} experiments)...",
        flush=True,
    )

    train_model_rel = str(train_model_path.relative_to(repo_dir)) if use_git else "train_model.py"
    if use_git:
        sandbox.ensure_autoresearch_branch(
            repo_dir=repo_dir,
            branch_name=settings.AUTORESEARCH_BRANCH,
            train_model_rel=train_model_rel,
        )

    if seed_runner_fn is None:
        seed_runner_fn = lambda seed, ep, path, ckpt_out: sandbox.run_train_model_seed(
            seed=seed,
            epochs=ep,
            train_model_path=path,
            checkpoint_out=ckpt_out,
        )
    if proposer_fn is None:
        fake = proposer.FakeCodeProposer()
        proposer_fn = lambda cur_code, hpo_sum, hist, strat: proposer.propose_code_change(
            cur_code,
            hpo_sum,
            hist,
            expected_strategy=strat,
            mode="fake",
            fake_proposer=fake,
        )

    stage2_history = []
    accepted_count = 0
    stopped_reason = None
    start_exp_id = 1

    if resume_stage2:
        existing_rows = _load_existing_results(results_path)
        for row in existing_rows:
            hist_entry = dict(row)
            if row.get("status") in ("crashed", "rejected_invalid") and row.get("error_summary"):
                hist_entry["stderr"] = row["error_summary"]
            stage2_history.append(hist_entry)
            if row.get("status") == "accepted":
                accepted_count += 1
                if row.get("avg_val_acc"):
                    best_avg_val = float(row["avg_val_acc"])
                if row.get("seed_1_val_acc"):
                    best_seed1_val = float(row["seed_1_val_acc"])
        start_exp_id = max((int(r["run_id"]) for r in existing_rows if r.get("run_id")), default=0) + 1
        print(
            f"[Hybrid Loop] Resuming Stage 2 from experiment {start_exp_id}/{num_llm_experiments} "
            f"(current best={best_avg_val:.2f}%, accepted={accepted_count}).",
            flush=True,
        )

    for exp_id in range(start_exp_id, num_llm_experiments + 1):
        expected_strategy = "explore" if exp_id % 2 == 1 else "exploit"
        current_code = train_model_path.read_text(encoding="utf-8")

        proposal = None
        last_error = None
        for _ in range(max_proposal_attempts):
            try:
                proposal = proposer_fn(
                    current_code,
                    hpo_summary,
                    list(stage2_history),
                    expected_strategy,
                )
                break
            except (proposer.DailyLimitReachedError, RuntimeError) as exc:
                stopped_reason = str(exc)
                break
            except ValueError as exc:
                last_error = str(exc)

        if stopped_reason is not None:
            print(
                f"[Stage 2] Stopping safely before experiment {exp_id}: {stopped_reason}\n"
                "[Stage 2] Stage 1 artifacts and completed Stage 2 rows are preserved. "
                "Resume later with: .venv/bin/python loop.py --resume-stage2",
                flush=True,
            )
            break

        if proposal is None:
            row = {
                "run_id": exp_id,
                "strategy": expected_strategy,
                "diagnosis": "Invalid or unsafe code proposal",
                "hypothesis": "Proposal rejected before execution",
                "seed_1_train_acc": "",
                "seed_1_val_acc": "",
                "seed_1_gap": "",
                "seed_2_val_acc": "",
                "seed_3_val_acc": "",
                "avg_train_acc": "",
                "avg_val_acc": "",
                "avg_gap": "",
                "param_count": "",
                "epochs_completed": "",
                "steps_completed": "",
                "status": "rejected_invalid",
                "error_summary": _one_line_error(last_error),
                "run_time_sec": "0.00",
            }
            _append_result_row(results_path, row)
            stage2_history.append({**row, "stderr": last_error or "Proposal validation failed"})
            print(
                f"[Stage 2 Exp {exp_id}/{num_llm_experiments}] ({expected_strategy}) "
                f"rejected_invalid: {row['error_summary']}",
                flush=True,
            )
            continue

        train_model_path.write_text(proposal["updated_code"], encoding="utf-8")
        committed = False
        if use_git:
            committed = sandbox.commit_candidate(
                repo_dir=repo_dir,
                message=f"Stage 2 exp {exp_id} ({proposal['strategy']}): {proposal['hypothesis'][:60]}",
                train_model_rel=train_model_rel,
            )

        with tempfile.TemporaryDirectory() as tmp_ckpt_dir:
            tmp_ckpt_dir = Path(tmp_ckpt_dir)
            ckpt_1 = tmp_ckpt_dir / f"stage2_seed_{seeds[0]}.pt"
            res_1 = seed_runner_fn(seeds[0], epochs, train_model_path, ckpt_1)

            if not res_1.get("ok", False):
                if use_git and committed:
                    sandbox.rollback_candidate(repo_dir=repo_dir, train_model_rel=train_model_rel)
                else:
                    train_model_path.write_text(current_code, encoding="utf-8")

                err_full = res_1.get("stderr", "Subprocess failed on Seed 1")
                row = {
                    "run_id": exp_id,
                    "strategy": proposal["strategy"],
                    "diagnosis": proposal["diagnosis"],
                    "hypothesis": proposal["hypothesis"],
                    "seed_1_train_acc": "",
                    "seed_1_val_acc": "",
                    "seed_1_gap": "",
                    "seed_2_val_acc": "",
                    "seed_3_val_acc": "",
                    "avg_train_acc": "",
                    "avg_val_acc": "",
                    "avg_gap": "",
                    "param_count": "",
                    "epochs_completed": "",
                    "steps_completed": "",
                    "status": "crashed",
                    "error_summary": _one_line_error(err_full),
                    "run_time_sec": "0.00",
                }
                _append_result_row(results_path, row)
                stage2_history.append({**row, "stderr": err_full})
                print(
                    f"[Stage 2 Exp {exp_id}/{num_llm_experiments}] ({proposal['strategy']}) "
                    f"crashed on Seed 1: {row['error_summary']}",
                    flush=True,
                )
                continue

            s1_val = float(res_1["val_acc"])
            s1_train = float(res_1["train_acc"])
            s1_gap = float(res_1["train_val_gap"])
            s1_time = float(res_1["run_time_sec"])

            if not _meets_strict_improvement(s1_val, best_seed1_val, min_improvement):
                if use_git and committed:
                    sandbox.rollback_candidate(repo_dir=repo_dir, train_model_rel=train_model_rel)
                else:
                    train_model_path.write_text(current_code, encoding="utf-8")

                row = {
                    "run_id": exp_id,
                    "strategy": proposal["strategy"],
                    "diagnosis": proposal["diagnosis"],
                    "hypothesis": proposal["hypothesis"],
                    "seed_1_train_acc": _fmt_acc(s1_train),
                    "seed_1_val_acc": _fmt_acc(s1_val),
                    "seed_1_gap": _fmt_gap(s1_gap),
                    "seed_2_val_acc": "",
                    "seed_3_val_acc": "",
                    "avg_train_acc": "",
                    "avg_val_acc": "",
                    "avg_gap": "",
                    "param_count": int(res_1["param_count"]),
                    "epochs_completed": int(res_1["epochs_completed"]),
                    "steps_completed": int(res_1["steps_completed"]),
                    "status": "rejected_screen",
                    "error_summary": "",
                    "run_time_sec": f"{s1_time:.2f}",
                }
                _append_result_row(results_path, row)
                stage2_history.append(row)
                print(
                    f"[Stage 2 Exp {exp_id}/{num_llm_experiments}] ({proposal['strategy']}) "
                    f"rejected_screen: Seed 1 val={s1_val:.2f}% <= best Seed 1 {best_seed1_val:.2f}% "
                    f"(gap={s1_gap:+.2f} pp, {s1_time:.2f}s)",
                    flush=True,
                )
                continue

            # Seed 1 beat best_seed1_val -> run Seeds 2 and 3 for full 3-seed confirmation.
            print(
                f"[Stage 2 Exp {exp_id}/{num_llm_experiments}] Seed 1 passed screen "
                f"({s1_val:.2f}% > {best_seed1_val:.2f}%). Running Seeds {seeds[1]} & {seeds[2]}...",
                flush=True,
            )
            ckpt_2 = tmp_ckpt_dir / f"stage2_seed_{seeds[1]}.pt"
            ckpt_3 = tmp_ckpt_dir / f"stage2_seed_{seeds[2]}.pt"
            res_2 = seed_runner_fn(seeds[1], epochs, train_model_path, ckpt_2)
            res_3 = None
            if res_2.get("ok", False):
                res_3 = seed_runner_fn(seeds[2], epochs, train_model_path, ckpt_3)

            if not res_2.get("ok", False) or not res_3.get("ok", False):
                if use_git and committed:
                    sandbox.rollback_candidate(repo_dir=repo_dir, train_model_rel=train_model_rel)
                else:
                    train_model_path.write_text(current_code, encoding="utf-8")

                failed_res = res_2 if not res_2.get("ok", False) else res_3
                err_full = failed_res.get("stderr", "Subprocess failed on Seed 2/3")
                row = {
                    "run_id": exp_id,
                    "strategy": proposal["strategy"],
                    "diagnosis": proposal["diagnosis"],
                    "hypothesis": proposal["hypothesis"],
                    "seed_1_train_acc": _fmt_acc(s1_train),
                    "seed_1_val_acc": _fmt_acc(s1_val),
                    "seed_1_gap": _fmt_gap(s1_gap),
                    "seed_2_val_acc": _fmt_acc(res_2["val_acc"]) if res_2.get("ok") else "",
                    "seed_3_val_acc": "",
                    "avg_train_acc": "",
                    "avg_val_acc": "",
                    "avg_gap": "",
                    "param_count": int(res_1["param_count"]),
                    "epochs_completed": int(res_1["epochs_completed"]),
                    "steps_completed": int(res_1["steps_completed"]),
                    "status": "crashed",
                    "error_summary": _one_line_error(err_full),
                    "run_time_sec": f"{s1_time:.2f}",
                }
                _append_result_row(results_path, row)
                stage2_history.append({**row, "stderr": err_full})
                print(
                    f"[Stage 2 Exp {exp_id}/{num_llm_experiments}] ({proposal['strategy']}) "
                    f"crashed on Seed 2/3: {row['error_summary']}",
                    flush=True,
                )
                continue

            s2_val = float(res_2["val_acc"])
            s3_val = float(res_3["val_acc"])
            avg_val = (s1_val + s2_val + s3_val) / 3.0
            avg_train = (s1_train + float(res_2["train_acc"]) + float(res_3["train_acc"])) / 3.0
            avg_gap = avg_train - avg_val
            total_time = s1_time + float(res_2["run_time_sec"]) + float(res_3["run_time_sec"])

            if _meets_strict_improvement(avg_val, best_avg_val, min_improvement):
                status = "accepted"
                accepted_count += 1
                best_avg_val = avg_val
                best_seed1_val = s1_val
                checkpoints_dir.mkdir(parents=True, exist_ok=True)
                for src_ckpt in (ckpt_1, ckpt_2, ckpt_3):
                    if src_ckpt.exists():
                        shutil.copy2(src_ckpt, checkpoints_dir / src_ckpt.name)
            else:
                status = "rejected"
                if use_git and committed:
                    sandbox.rollback_candidate(repo_dir=repo_dir, train_model_rel=train_model_rel)
                else:
                    train_model_path.write_text(current_code, encoding="utf-8")

            row = {
                "run_id": exp_id,
                "strategy": proposal["strategy"],
                "diagnosis": proposal["diagnosis"],
                "hypothesis": proposal["hypothesis"],
                "seed_1_train_acc": _fmt_acc(s1_train),
                "seed_1_val_acc": _fmt_acc(s1_val),
                "seed_1_gap": _fmt_gap(s1_gap),
                "seed_2_val_acc": _fmt_acc(s2_val),
                "seed_3_val_acc": _fmt_acc(s3_val),
                "avg_train_acc": _fmt_acc(avg_train),
                "avg_val_acc": _fmt_acc(avg_val),
                "avg_gap": _fmt_gap(avg_gap),
                "param_count": int(res_1["param_count"]),
                "epochs_completed": int(res_1["epochs_completed"]),
                "steps_completed": int(res_1["steps_completed"]),
                "status": status,
                "error_summary": "",
                "run_time_sec": f"{total_time:.2f}",
            }
            _append_result_row(results_path, row)
            stage2_history.append(row)
            print(
                f"[Stage 2 Exp {exp_id}/{num_llm_experiments}] ({proposal['strategy']}) "
                f"3-seed avg={avg_val:.2f}% (best={best_avg_val:.2f}%, gap={avg_gap:+.2f} pp) | {status}",
                flush=True,
            )

    return {
        "stage1_summary": hpo_summary,
        "stage2_triggered": True,
        "accepted_count": accepted_count,
        "best_avg_val": best_avg_val,
        "stopped_reason": stopped_reason,
        "results_path": results_path,
        "checkpoints_dir": checkpoints_dir,
    }


def _make_fake_hpo_fn(out_dir, trials, target_val_acc):
    def fake_hpo():
        def scorer(cfg):
            score = 85.0
            if cfg["num_filters"] == 32:
                score += 1.5
            elif cfg["num_filters"] == 64:
                score += 2.2
            if cfg["dropout"] == 0.25:
                score += 0.5
            return score

        def single_fn(cfg, seed, ep, epoch_callback=None):
            val = scorer(cfg)
            if epoch_callback:
                for i in range(ep):
                    epoch_callback(i, val)
            return {
                "seed": seed,
                "train_acc": val + 4.0,
                "val_acc": val,
                "train_val_gap": 4.0,
                "param_count": 206922,
                "train_time_sec": 0.01,
                "epochs_completed": ep,
                "steps": ep * 10,
                "steps_completed": ep * 10,
                "device": "cpu",
                "state_dict": {},
            }

        def multi_fn(cfg, seeds, ep):
            val = scorer(cfg)
            return {
                "seed_accuracies": [val, val, val],
                "seed_train_accuracies": [val + 4.0, val + 4.0, val + 4.0],
                "avg_train_acc": val + 4.0,
                "avg_acc": val,
                "avg_train_val_gap": 4.0,
                "param_count": 206922,
                "run_time_sec": 0.02,
                "device": "cpu",
                "checkpoints": {s: {} for s in seeds},
            }

        return hpo.run_hpo(
            trials=trials,
            epochs=2,
            target_val_acc=target_val_acc,
            config_path=out_dir / "config.json",
            hpo_results_path=out_dir / "hpo_results.csv",
            hpo_summary_path=out_dir / "hpo_summary.json",
            checkpoints_dir=out_dir / "checkpoints",
            single_seed_fn=single_fn,
            multi_seed_fn=multi_fn,
        )

    return fake_hpo


def _make_fake_seed_runner():
    def runner(seed, ep, path, ckpt_out):
        text = Path(path).read_text(encoding="utf-8")
        base = 87.7 if "BatchNorm2d" in text else 87.2
        if "weight_decay" in text:
            base += 0.4
        val = base + (seed - 2) * 0.05
        if ckpt_out is not None:
            Path(ckpt_out).parent.mkdir(parents=True, exist_ok=True)
            Path(ckpt_out).write_bytes(b"fake-ckpt")
        return {
            "ok": True,
            "seed": seed,
            "train_acc": val + 3.5,
            "val_acc": val,
            "train_val_gap": 3.5,
            "param_count": 207050,
            "epochs_completed": ep,
            "steps_completed": ep * 10,
            "run_time_sec": 0.02,
        }

    return runner


def main():
    parser = argparse.ArgumentParser(description="Run the Two-Stage Hybrid Autoresearch pipeline.")
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Run offline two-stage simulation inside fake_run/ with zero API calls.",
    )
    parser.add_argument(
        "--hpo-trials",
        type=int,
        default=settings.HPO_TRIALS,
        help=f"Stage 1 Optuna trials (default: {settings.HPO_TRIALS}).",
    )
    parser.add_argument(
        "--experiments",
        type=int,
        default=settings.NUM_LLM_EXPERIMENTS,
        help=f"Stage 2 LLM experiments (default: {settings.NUM_LLM_EXPERIMENTS}).",
    )
    parser.add_argument(
        "--resume-stage2",
        action="store_true",
        help="Resume Stage 2 from existing hpo_summary.json and results.csv without re-running Stage 1.",
    )
    args = parser.parse_args()

    if args.hpo_trials <= 0 or args.experiments <= 0:
        raise SystemExit("--hpo-trials and --experiments must be positive integers.")

    if args.fake:
        FAKE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (FAKE_OUTPUT_DIR / ".gitignore").write_text(
            "api_usage.json\nresults.csv\nhpo_results.csv\nhpo_summary.json\ncheckpoints/\n",
            encoding="utf-8",
        )
        fake_proposer = proposer.FakeCodeProposer()
        summary = run_hybrid_loop(
            repo_dir=FAKE_OUTPUT_DIR,
            config_path=FAKE_OUTPUT_DIR / "config.json",
            hpo_results_path=FAKE_OUTPUT_DIR / "hpo_results.csv",
            hpo_summary_path=FAKE_OUTPUT_DIR / "hpo_summary.json",
            train_model_path=FAKE_OUTPUT_DIR / "train_model.py",
            results_path=FAKE_OUTPUT_DIR / "results.csv",
            checkpoints_dir=FAKE_OUTPUT_DIR / "checkpoints",
            hpo_fn=_make_fake_hpo_fn(FAKE_OUTPUT_DIR, trials=5, target_val_acc=settings.TARGET_VAL_ACC),
            proposer_fn=lambda code, hpo_sum, hist, strat: proposer.propose_code_change(
                code, hpo_sum, hist, expected_strategy=strat, mode="fake", fake_proposer=fake_proposer
            ),
            seed_runner_fn=_make_fake_seed_runner(),
            use_git=True,
            num_llm_experiments=min(4, args.experiments),
        )
        print(
            f"\nFake hybrid loop finished cleanly in {FAKE_OUTPUT_DIR}.\n"
            f"Stage 2 triggered: {summary['stage2_triggered']}\n"
            f"Best avg val: {summary['best_avg_val']:.2f}%\n"
            f"Accepted Stage 2 runs: {summary['accepted_count']}",
            flush=True,
        )
        return

    try:
        gemini = proposer.GeminiProposer()
    except ValueError as exc:
        raise SystemExit(f"Setup error: {exc}") from None

    usage_before = gemini.rate_limiter.get_summary()
    if usage_before["requests"] >= usage_before["rpd_limit"]:
        raise SystemExit(
            f"Daily Gemini API limit already reached ({usage_before['requests']}/"
            f"{usage_before['rpd_limit']} requests on {usage_before['date']}). Stopping safely."
        )

    summary = run_hybrid_loop(
        repo_dir=settings.PROJECT_DIR,
        config_path=settings.CONFIG_PATH,
        hpo_results_path=settings.HPO_RESULTS_PATH,
        hpo_summary_path=settings.HPO_SUMMARY_PATH,
        train_model_path=settings.TRAIN_MODEL_PATH,
        results_path=settings.RESULTS_PATH,
        checkpoints_dir=settings.CHECKPOINTS_DIR,
        proposer_fn=lambda code, hpo_sum, hist, strat: proposer.propose_code_change(
            code, hpo_sum, hist, expected_strategy=strat, mode="gemini", gemini_proposer=gemini
        ),
        use_git=True,
        hpo_trials=args.hpo_trials,
        num_llm_experiments=args.experiments,
        resume_stage2=args.resume_stage2,
    )
    usage_after = gemini.rate_limiter.get_summary()
    print(
        f"\nHybrid loop finished.\n"
        f"Stage 2 triggered: {summary['stage2_triggered']}\n"
        f"Best avg val accuracy: {summary['best_avg_val']:.2f}%\n"
        f"Accepted Stage 2 runs: {summary['accepted_count']}/{args.experiments}\n"
        f"Daily API usage: requests={usage_after['requests']}/{usage_after['rpd_limit']}, "
        f"retries={usage_after['retries']}, tokens={usage_after['tokens']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
