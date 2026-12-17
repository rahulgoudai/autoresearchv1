"""Unit tests for Phase 5: Two-stage hybrid loop, 1-seed screening, 3-seed ratchet, and Git rollback."""

import csv
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import loop
import proposer
import sandbox
import settings


def _make_stub_hpo(avg_val_acc, reached_target, seed1_val=None):
    if seed1_val is None:
        seed1_val = avg_val_acc

    def hpo_fn():
        return {
            "baseline": {
                "config": settings.BASELINE_CONFIG,
                "seed_val_accs": [85.0, 84.9, 85.1],
                "avg_val_acc": 85.0,
                "seed_train_accs": [90.0, 90.0, 90.0],
                "avg_train_acc": 90.0,
                "avg_train_val_gap": 5.0,
                "param_count": 206922,
                "run_time_sec": 0.1,
            },
            "stage1_best": {
                "config": {**settings.BASELINE_CONFIG, "num_filters": 32},
                "seed_val_accs": [seed1_val, avg_val_acc, avg_val_acc],
                "avg_val_acc": avg_val_acc,
                "seed_train_accs": [94.0, 94.0, 94.0],
                "avg_train_acc": 94.0,
                "avg_train_val_gap": 94.0 - avg_val_acc,
                "param_count": 400000,
                "run_time_sec": 0.2,
            },
            "target_val_acc": settings.TARGET_VAL_ACC,
            "reached_target": reached_target,
            "param_importances": {"num_filters": 0.7, "dropout": 0.3},
            "param_importances_note": "computed",
            "top_3_trials": [],
            "bottom_3_trials": [],
        }

    return hpo_fn


class TestHybridLoop(unittest.TestCase):
    def test_skips_stage2_when_stage1_reaches_target_val_acc(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            called = {"proposer": 0}

            def unexpected_proposer(*args, **kwargs):
                called["proposer"] += 1
                raise AssertionError("Proposer should not be called when Stage 1 reaches target!")

            summary = loop.run_hybrid_loop(
                repo_dir=tmp_dir,
                config_path=tmp_dir / "config.json",
                hpo_results_path=tmp_dir / "hpo_results.csv",
                hpo_summary_path=tmp_dir / "hpo_summary.json",
                train_model_path=tmp_dir / "train_model.py",
                results_path=tmp_dir / "results.csv",
                checkpoints_dir=tmp_dir / "checkpoints",
                hpo_fn=_make_stub_hpo(avg_val_acc=92.1, reached_target=True),
                proposer_fn=unexpected_proposer,
                use_git=False,
                target_val_acc=91.5,
            )

            self.assertFalse(summary["stage2_triggered"])
            self.assertEqual(called["proposer"], 0)
            self.assertTrue((tmp_dir / "train_model.py").exists())
            with open(tmp_dir / "results.csv", "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 0)

    def test_fast_1seed_screen_3seed_ratchet_crash_feedback_and_git_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / ".gitignore").write_text(
                "api_usage.json\nresults.csv\nhpo_results.csv\nhpo_summary.json\ncheckpoints/\n",
                encoding="utf-8",
            )
            (repo / "api_usage.json").write_text('{"requests": 3}\n', encoding="utf-8")

            base_code = sandbox.render_train_model_from_config(
                {**settings.BASELINE_CONFIG, "num_filters": 32}
            )
            cand_1 = base_code + "\n# exp1_screen_fail\n"
            cand_2 = base_code + "\n# exp2_accept_winner\n"
            cand_3 = cand_2 + "\n# exp3_seed1_pass_3seed_fail\n"
            cand_4 = cand_2 + "\n# exp4_crash\n"
            cand_5 = cand_2 + "\n# exp5_fix_crash_and_accept\n"

            seen_histories = []

            def stub_proposer(cur_code, hpo_sum, hist, expected_strategy):
                seen_histories.append((expected_strategy, list(hist)))
                idx = len(seen_histories)
                mapping = {
                    1: ("explore", cand_1, "Try small change"),
                    2: ("exploit", cand_2, "Solid improvement"),
                    3: ("explore", cand_3, "High variance"),
                    4: ("exploit", cand_4, "Broken shape"),
                    5: ("explore", cand_5, "Fix crash and stack"),
                }
                strat, code, hyp = mapping[idx]
                self.assertEqual(strat, expected_strategy)
                return proposer.validate_code_proposal(
                    {
                        "diagnosis": f"Diagnosis {idx}",
                        "strategy": strat,
                        "hypothesis": hyp,
                        "updated_code": code,
                    },
                    cur_code,
                    expected_strategy=expected_strategy,
                )

            seed_calls = []

            def stub_runner(seed, ep, path, ckpt_out):
                code = Path(path).read_text(encoding="utf-8")
                seed_calls.append((seed, code.splitlines()[-1]))
                if "# exp4_crash" in code:
                    return {
                        "ok": False,
                        "seed": seed,
                        "error_type": "runtime_error",
                        "stderr": "Traceback:\nRuntimeError: shape mismatch in exp4",
                    }

                if "# exp5_fix_crash_and_accept" in code:
                    scores = {1: 89.3, 2: 89.1, 3: 89.2}
                elif "# exp3_seed1_pass_3seed_fail" in code:
                    scores = {1: 89.0, 2: 87.5, 3: 87.6}  # avg 88.03 <= 88.50
                elif "# exp2_accept_winner" in code:
                    scores = {1: 88.6, 2: 88.4, 3: 88.5}  # avg 88.50 > 88.00
                else:  # exp1_screen_fail
                    scores = {1: 87.5, 2: 89.9, 3: 89.9}  # seed1 fails screen <= 88.10

                val = scores[seed]
                if ckpt_out is not None:
                    Path(ckpt_out).parent.mkdir(parents=True, exist_ok=True)
                    Path(ckpt_out).write_text(f"ckpt:{code.splitlines()[-1]}:seed{seed}", encoding="utf-8")
                return {
                    "ok": True,
                    "seed": seed,
                    "train_acc": val + 3.0,
                    "val_acc": val,
                    "train_val_gap": 3.0,
                    "param_count": 410000,
                    "epochs_completed": ep,
                    "steps_completed": ep * 10,
                    "run_time_sec": 0.1,
                }

            summary = loop.run_hybrid_loop(
                repo_dir=repo,
                config_path=repo / "config.json",
                hpo_results_path=repo / "hpo_results.csv",
                hpo_summary_path=repo / "hpo_summary.json",
                train_model_path=repo / "train_model.py",
                results_path=repo / "results.csv",
                checkpoints_dir=repo / "checkpoints",
                hpo_fn=_make_stub_hpo(avg_val_acc=88.00, reached_target=False, seed1_val=88.10),
                proposer_fn=stub_proposer,
                seed_runner_fn=stub_runner,
                use_git=True,
                num_llm_experiments=5,
                epochs=2,
            )

            self.assertTrue(summary["stage2_triggered"])
            self.assertEqual(summary["accepted_count"], 2)
            self.assertAlmostEqual(summary["best_avg_val"], 89.2, places=3)

            # Exp 1 must ONLY run Seed 1 (fast 1-seed screen skipped Seeds 2 & 3!)
            exp1_calls = [c for c in seed_calls if c[1] == "# exp1_screen_fail"]
            self.assertEqual(len(exp1_calls), 1)
            self.assertEqual(exp1_calls[0][0], 1)

            # Exp 5 must receive Exp 4's exact crash stderr in stage2_history
            exp5_history = seen_histories[4][1]
            self.assertEqual(exp5_history[3]["status"], "crashed")
            self.assertIn("RuntimeError: shape mismatch in exp4", exp5_history[3]["stderr"])

            # Final train_model.py must be exp5, and stage2 checkpoints must come from exp5
            self.assertEqual(
                (repo / "train_model.py").read_text(encoding="utf-8"),
                cand_5.rstrip() + "\n",
            )
            for s in [1, 2, 3]:
                ckpt_txt = (repo / "checkpoints" / f"stage2_seed_{s}.pt").read_text(encoding="utf-8")
                self.assertIn("# exp5_fix_crash_and_accept", ckpt_txt)

            # Git autoresearch branch should contain ONLY initial + stage1 + exp2 + exp5 commits
            git_log = subprocess.run(
                ["git", "log", "--oneline", settings.AUTORESEARCH_BRANCH],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertIn("Stage 2 exp 2", git_log)
            self.assertIn("Stage 2 exp 5", git_log)
            self.assertNotIn("Stage 2 exp 1", git_log)
            self.assertNotIn("Stage 2 exp 3", git_log)
            self.assertNotIn("Stage 2 exp 4", git_log)

            # Protected logs & api_usage.json survived all rollbacks
            self.assertEqual((repo / "api_usage.json").read_text(encoding="utf-8"), '{"requests": 3}\n')
            with open(repo / "results.csv", "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(
                [r["status"] for r in rows],
                ["rejected_screen", "accepted", "rejected", "crashed", "accepted"],
            )

    def test_stops_safely_on_daily_limit_and_invalid_proposals(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / ".gitignore").write_text("results.csv\ncheckpoints/\n", encoding="utf-8")
            calls = {"n": 0}

            def bad_then_rpd_proposer(cur_code, hpo_sum, hist, strat):
                calls["n"] += 1
                if calls["n"] <= 3:
                    raise ValueError("AST blocked import os")
                raise proposer.DailyLimitReachedError("Daily limit 500/500 reached")

            summary = loop.run_hybrid_loop(
                repo_dir=repo,
                config_path=repo / "config.json",
                hpo_results_path=repo / "hpo_results.csv",
                hpo_summary_path=repo / "hpo_summary.json",
                train_model_path=repo / "train_model.py",
                results_path=repo / "results.csv",
                checkpoints_dir=repo / "checkpoints",
                hpo_fn=_make_stub_hpo(avg_val_acc=88.0, reached_target=False),
                proposer_fn=bad_then_rpd_proposer,
                seed_runner_fn=lambda *a: {"ok": True},
                use_git=True,
                num_llm_experiments=3,
                max_proposal_attempts=3,
            )

            self.assertIn("Daily limit 500/500 reached", summary["stopped_reason"])
            with open(repo / "results.csv", "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "rejected_invalid")
            self.assertIn("AST blocked", rows[0]["error_summary"])

    def test_resume_stage2_after_transient_api_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / ".gitignore").write_text(
                "api_usage.json\nresults.csv\nhpo_results.csv\nhpo_summary.json\ncheckpoints/\n",
                encoding="utf-8",
            )
            base_code = sandbox.render_train_model_from_config({**settings.BASELINE_CONFIG, "num_filters": 32})
            cand_1 = base_code + "\n# exp1_accept\n"
            cand_2 = base_code + "\n# exp2_reject\n"
            cand_3 = base_code + "\n# exp3_accept\n"

            hpo_calls = {"n": 0}

            def tracking_hpo():
                hpo_calls["n"] += 1
                summary = _make_stub_hpo(avg_val_acc=88.0, reached_target=False, seed1_val=88.1)()
                (repo / "hpo_summary.json").write_text(json.dumps(summary), encoding="utf-8")
                return summary

            seen_exp_ids = []

            def failing_proposer(cur_code, hpo_sum, hist, strat):
                exp_idx = len(hist) + 1
                seen_exp_ids.append(exp_idx)
                if exp_idx == 1:
                    return {
                        "diagnosis": "Gap",
                        "strategy": strat,
                        "hypothesis": "Accept exp 1",
                        "updated_code": cand_1,
                    }
                raise RuntimeError("Gemini API 503 UNAVAILABLE after retries")

            def stub_runner(seed, ep, path, ckpt_out):
                code = Path(path).read_text(encoding="utf-8")
                Path(ckpt_out).parent.mkdir(parents=True, exist_ok=True)
                Path(ckpt_out).write_text(f"ckpt:{code.splitlines()[-1]}", encoding="utf-8")
                if "# exp1_accept" in code:
                    val = 89.0
                elif "# exp2_reject" in code:
                    val = 88.2
                elif "# exp3_accept" in code:
                    val = 89.6
                else:
                    val = 88.0
                return {
                    "ok": True,
                    "seed": seed,
                    "train_acc": 93.0,
                    "val_acc": val,
                    "train_val_gap": 93.0 - val,
                    "param_count": 400000,
                    "epochs_completed": ep,
                    "steps_completed": ep * 10,
                    "run_time_sec": 0.1,
                }

            part1 = loop.run_hybrid_loop(
                repo_dir=repo,
                config_path=repo / "config.json",
                hpo_results_path=repo / "hpo_results.csv",
                hpo_summary_path=repo / "hpo_summary.json",
                train_model_path=repo / "train_model.py",
                results_path=repo / "results.csv",
                checkpoints_dir=repo / "checkpoints",
                hpo_fn=tracking_hpo,
                proposer_fn=failing_proposer,
                seed_runner_fn=stub_runner,
                use_git=True,
                num_llm_experiments=3,
                epochs=2,
            )

            self.assertEqual(hpo_calls["n"], 1)
            self.assertEqual(part1["accepted_count"], 1)
            self.assertIn("503", part1["stopped_reason"])
            self.assertIn("# exp1_accept", (repo / "checkpoints" / "stage2_seed_1.pt").read_text(encoding="utf-8"))

            def unexpected_hpo():
                raise AssertionError("Stage 1 must not re-run during --resume-stage2!")

            def resumed_proposer(cur_code, hpo_sum, hist, strat):
                exp_idx = len(hist) + 1
                seen_exp_ids.append(exp_idx)
                if exp_idx == 2:
                    self.assertIn("# exp1_accept", cur_code)
                    return {
                        "diagnosis": "Try tweaking",
                        "strategy": strat,
                        "hypothesis": "Reject exp 2",
                        "updated_code": cand_2,
                    }
                if exp_idx == 3:
                    return {
                        "diagnosis": "Better block",
                        "strategy": strat,
                        "hypothesis": "Accept exp 3",
                        "updated_code": cand_3,
                    }
                raise AssertionError(f"Unexpected exp_idx={exp_idx}")

            part2 = loop.run_hybrid_loop(
                repo_dir=repo,
                config_path=repo / "config.json",
                hpo_results_path=repo / "hpo_results.csv",
                hpo_summary_path=repo / "hpo_summary.json",
                train_model_path=repo / "train_model.py",
                results_path=repo / "results.csv",
                checkpoints_dir=repo / "checkpoints",
                hpo_fn=unexpected_hpo,
                proposer_fn=resumed_proposer,
                seed_runner_fn=stub_runner,
                use_git=True,
                num_llm_experiments=3,
                epochs=2,
                resume_stage2=True,
            )

            self.assertEqual(hpo_calls["n"], 1)
            self.assertIsNone(part2["stopped_reason"])
            self.assertEqual(part2["accepted_count"], 2)
            self.assertAlmostEqual(part2["best_avg_val"], 89.6, places=3)
            self.assertIn("# exp3_accept", (repo / "checkpoints" / "stage2_seed_1.pt").read_text(encoding="utf-8"))

            with open(repo / "results.csv", "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["run_id"] for r in rows], ["1", "2", "3"])
            self.assertEqual([r["status"] for r in rows], ["accepted", "rejected_screen", "accepted"])

            git_log = subprocess.run(
                ["git", "log", "--oneline", settings.AUTORESEARCH_BRANCH],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertIn("Stage 2 exp 1", git_log)
            self.assertIn("Stage 2 exp 3", git_log)
            self.assertNotIn("Stage 2 exp 2", git_log)


if __name__ == "__main__":
    unittest.main()
