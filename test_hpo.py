"""Unit tests for Phase 3: Stage 1 Optuna HPO, pruning, summaries, and baseline isolation."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch

import hpo
import settings
import train


def _make_stub_evaluators(score_fn=None, prune_trial_nums=None):
    """Build fast deterministic single-seed and multi-seed stub evaluators."""
    prune_trial_nums = set(prune_trial_nums or [])
    single_call_counter = {"n": 0}

    def default_score(cfg):
        score = 84.0
        if cfg["num_filters"] == 32:
            score += 2.0
        elif cfg["num_filters"] == 64:
            score += 3.5
        elif cfg["num_filters"] == 8:
            score -= 2.0
        if cfg["dropout"] == 0.25:
            score += 0.7
        elif cfg["dropout"] == 0.5:
            score += 1.0
        if cfg["batch_size"] == 32:
            score += 0.5
        if cfg["optimizer"] == "sgd":
            score -= 3.0
        if cfg["learning_rate"] == 0.01:
            score -= 2.5
        return score

    scorer = score_fn or default_score

    def single_seed_fn(config, seed, epochs, epoch_callback=None):
        idx = single_call_counter["n"]
        single_call_counter["n"] += 1
        target_val = scorer(config)
        if idx in prune_trial_nums:
            target_val = 50.0  # Force median pruner to prune once warmup finishes

        if epoch_callback is not None:
            for ep in range(epochs):
                ep_val = target_val * (0.6 + 0.4 * ((ep + 1) / epochs))
                epoch_callback(ep, ep_val)

        train_acc = min(99.5, target_val + 4.5)
        return {
            "seed": seed,
            "train_acc": train_acc,
            "val_acc": target_val,
            "train_val_gap": train_acc - target_val,
            "param_count": 12345 if config["num_filters"] == 16 else 54321,
            "train_time_sec": 0.02,
            "epochs_completed": epochs,
            "steps": epochs * 10,
            "steps_completed": epochs * 10,
            "device": "cpu",
            "state_dict": {"tag": torch.tensor([float(config["num_filters"]), float(seed)])},
        }

    def multi_seed_fn(config, seeds, epochs):
        val_accs = []
        train_accs = []
        checkpoints = {}
        for i, s in enumerate(seeds):
            base = scorer(config) + (i - 1) * 0.1
            val_accs.append(base)
            train_accs.append(min(99.5, base + 4.0))
            checkpoints[s] = {"tag": torch.tensor([float(config["num_filters"]), float(s)])}
        avg_val = sum(val_accs) / len(val_accs)
        avg_train = sum(train_accs) / len(train_accs)
        return {
            "seed_accuracies": val_accs,
            "seed_train_accuracies": train_accs,
            "avg_train_acc": avg_train,
            "avg_acc": avg_val,
            "avg_train_val_gap": avg_train - avg_val,
            "param_count": 12345 if config["num_filters"] == 16 else 54321,
            "run_time_sec": 0.05,
            "device": "cpu",
            "checkpoints": checkpoints,
        }

    return single_seed_fn, multi_seed_fn


class TestStage1HPO(unittest.TestCase):
    def test_always_evaluates_baseline_config_not_dirty_config_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_path = tmp_dir / "config.json"
            # Put a non-baseline config in config.json before starting HPO
            dirty = {**settings.BASELINE_CONFIG, "num_filters": 64, "dropout": 0.5}
            train.save_config(dirty, cfg_path)

            single_fn, multi_fn = _make_stub_evaluators()
            summary = hpo.run_hpo(
                trials=6,
                epochs=2,
                target_val_acc=99.0,
                config_path=cfg_path,
                hpo_results_path=tmp_dir / "hpo_results.csv",
                hpo_summary_path=tmp_dir / "hpo_summary.json",
                checkpoints_dir=tmp_dir / "checkpoints",
                single_seed_fn=single_fn,
                multi_seed_fn=multi_fn,
            )

            self.assertEqual(summary["baseline"]["config"], settings.BASELINE_CONFIG)
            # Baseline checkpoint tag must reflect num_filters=16 (not 64 from dirty config.json)
            ckpt = torch.load(tmp_dir / "checkpoints" / "baseline_seed_1.pt", weights_only=True)
            self.assertEqual(ckpt["tag"].tolist(), [16.0, 1.0])

    def test_logs_completed_and_pruned_trials_and_computes_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Trials 0..4 establish median > 80; trial 6 gets low score 50.0 and gets pruned!
            single_fn, multi_fn = _make_stub_evaluators(prune_trial_nums={6})
            summary = hpo.run_hpo(
                trials=8,
                epochs=5,
                target_val_acc=95.0,
                config_path=tmp_dir / "config.json",
                hpo_results_path=tmp_dir / "hpo_results.csv",
                hpo_summary_path=tmp_dir / "hpo_summary.json",
                checkpoints_dir=tmp_dir / "checkpoints",
                single_seed_fn=single_fn,
                multi_seed_fn=multi_fn,
            )

            self.assertFalse(summary["reached_target"])
            self.assertEqual(summary["total_trials"], 8)
            self.assertGreaterEqual(summary["pruned_trials"], 1)
            self.assertEqual(summary["completed_trials"] + summary["pruned_trials"], 8)
            self.assertTrue((tmp_dir / "checkpoints" / "stage1_seed_1.pt").exists())
            self.assertTrue((tmp_dir / "checkpoints" / "stage1_seed_2.pt").exists())
            self.assertTrue((tmp_dir / "checkpoints" / "stage1_seed_3.pt").exists())
            self.assertEqual(len(summary["top_3_trials"]), 3)
            self.assertEqual(len(summary["bottom_3_trials"]), 3)
            self.assertIsInstance(summary["param_importances"], dict)
            self.assertGreater(len(summary["param_importances"]), 0)

            with open(tmp_dir / "hpo_results.csv", "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 8)
            statuses = [r["status"] for r in rows]
            self.assertIn("pruned", statuses)
            self.assertIn("completed", statuses)
            self.assertEqual(rows[0]["status"], "completed")
            self.assertNotEqual(rows[0]["train_val_gap"], "")

            saved_summary = json.loads((tmp_dir / "hpo_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_summary["reached_target"], False)

    def test_early_stop_flag_when_target_val_acc_reached(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            single_fn, multi_fn = _make_stub_evaluators(score_fn=lambda cfg: 92.5)
            summary = hpo.run_hpo(
                trials=3,
                epochs=2,
                target_val_acc=91.5,
                config_path=tmp_dir / "config.json",
                hpo_results_path=tmp_dir / "hpo_results.csv",
                hpo_summary_path=tmp_dir / "hpo_summary.json",
                checkpoints_dir=tmp_dir / "checkpoints",
                single_seed_fn=single_fn,
                multi_seed_fn=multi_fn,
            )
            self.assertTrue(summary["reached_target"])
            self.assertGreaterEqual(summary["stage1_best"]["avg_val_acc"], 91.5)

    def test_small_run_gracefully_handles_param_importance_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Only 1 trial completed -> get_param_importances cannot run; must fall back cleanly
            single_fn, multi_fn = _make_stub_evaluators()
            summary = hpo.run_hpo(
                trials=1,
                epochs=2,
                target_val_acc=95.0,
                config_path=tmp_dir / "config.json",
                hpo_results_path=tmp_dir / "hpo_results.csv",
                hpo_summary_path=tmp_dir / "hpo_summary.json",
                checkpoints_dir=tmp_dir / "checkpoints",
                single_seed_fn=single_fn,
                multi_seed_fn=multi_fn,
            )
            self.assertEqual(summary["completed_trials"], 1)
            self.assertEqual(summary["param_importances"], {})
            self.assertIn("Too few completed trials", summary["param_importances_note"])

    def test_tpe_sampler_seed_42_is_reproducible(self):
        def run_once(tmp_dir):
            single_fn, multi_fn = _make_stub_evaluators()
            hpo.run_hpo(
                trials=5,
                epochs=2,
                target_val_acc=95.0,
                config_path=tmp_dir / "config.json",
                hpo_results_path=tmp_dir / "hpo_results.csv",
                hpo_summary_path=tmp_dir / "hpo_summary.json",
                checkpoints_dir=tmp_dir / "checkpoints",
                single_seed_fn=single_fn,
                multi_seed_fn=multi_fn,
            )
            with open(tmp_dir / "hpo_results.csv", "r", encoding="utf-8") as f:
                return [
                    (r["learning_rate"], r["batch_size"], r["optimizer"], r["num_filters"], r["dropout"])
                    for r in csv.DictReader(f)
                ]

        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            seq1 = run_once(Path(d1))
            seq2 = run_once(Path(d2))
            self.assertEqual(seq1, seq2)


if __name__ == "__main__":
    unittest.main()
