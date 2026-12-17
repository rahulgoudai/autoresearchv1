"""Unit tests for Phase 6: 3-stage hybrid report, architecture-aware loading, and progress plot."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import loop
import model as cnn_model
import report
import sandbox
import settings


def _make_tiny_test_loader():
    x = torch.randn(16, 1, 28, 28)
    y = torch.arange(16) % 10
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


class TestHybridReport(unittest.TestCase):
    def _write_hpo_artifacts(self, tmp_dir, stage1_cfg, stage1_val=89.5, reached_target=False):
        baseline_cfg = dict(settings.BASELINE_CONFIG)
        summary = {
            "baseline": {
                "config": baseline_cfg,
                "seed_val_accs": [88.0, 88.1, 88.2],
                "avg_val_acc": 88.1,
                "seed_train_accs": [93.0, 93.0, 93.0],
                "avg_train_acc": 93.0,
                "avg_train_val_gap": 4.9,
                "param_count": 206922,
                "run_time_sec": 30.0,
            },
            "stage1_best": {
                "config": stage1_cfg,
                "seed_val_accs": [stage1_val, stage1_val - 0.1, stage1_val + 0.1],
                "avg_val_acc": stage1_val,
                "seed_train_accs": [95.0, 95.0, 95.0],
                "avg_train_acc": 95.0,
                "avg_train_val_gap": 95.0 - stage1_val,
                "param_count": 878730 if stage1_cfg["num_filters"] == 64 else 206922,
                "run_time_sec": 45.0,
            },
            "target_val_acc": 91.5,
            "reached_target": reached_target,
            "completed_trials": 20,
            "pruned_trials": 5,
            "total_trials": 25,
            "param_importances": {"num_filters": 0.65, "dropout": 0.35},
            "param_importances_note": "computed",
        }
        (tmp_dir / "hpo_summary.json").write_text(json.dumps(summary), encoding="utf-8")

        with open(tmp_dir / "hpo_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["trial_number", "val_acc", "status"],
            )
            writer.writeheader()
            writer.writerow({"trial_number": 0, "val_acc": "88.00", "status": "completed"})
            writer.writerow({"trial_number": 1, "val_acc": "89.50", "status": "completed"})
            writer.writerow({"trial_number": 2, "val_acc": "72.00", "status": "pruned"})

        ckpt_dir = tmp_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for s in [1, 2, 3]:
            b_net = cnn_model.SmallCNN(
                num_filters=baseline_cfg["num_filters"],
                dropout=baseline_cfg["dropout"],
            )
            torch.save(b_net.state_dict(), ckpt_dir / f"baseline_seed_{s}.pt")

            s1_net = cnn_model.SmallCNN(
                num_filters=stage1_cfg["num_filters"],
                dropout=stage1_cfg["dropout"],
            )
            torch.save(s1_net.state_dict(), ckpt_dir / f"stage1_seed_{s}.pt")

    def test_three_stage_report_loads_evolved_stage2_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            stage1_cfg = {**settings.BASELINE_CONFIG, "num_filters": 64, "dropout": 0.5}
            self._write_hpo_artifacts(tmp_dir, stage1_cfg, stage1_val=89.5, reached_target=False)

            # Custom Stage 2 architecture with BatchNorm2d (different state_dict keys than SmallCNN!)
            evolved_code = """
import torch
from torch import nn, optim

def get_batch_size():
    return 64

class EvolvedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(24, 10),
        )
    def forward(self, x):
        return self.net(x)

def build_model():
    return EvolvedCNN()

def run_training(model, train_loader, seed, epochs, device):
    return {"epochs_completed": epochs, "steps_completed": 1}
"""
            train_model_path = tmp_dir / "train_model.py"
            train_model_path.write_text(evolved_code, encoding="utf-8")

            ns = {}
            exec(compile(evolved_code, str(train_model_path), "exec"), ns)
            for s in [1, 2, 3]:
                s2_net = ns["build_model"]()
                torch.save(s2_net.state_dict(), tmp_dir / "checkpoints" / f"stage2_seed_{s}.pt")

            with open(tmp_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=loop.CSV_FIELDNAMES)
                writer.writeheader()
                writer.writerow(
                    {
                        "run_id": 1,
                        "strategy": "explore",
                        "diagnosis": "Overfitting gap",
                        "hypothesis": "Add BatchNorm2d and AdaptiveAvgPool2d",
                        "seed_1_train_acc": "93.20",
                        "seed_1_val_acc": "91.80",
                        "seed_1_gap": "+1.40",
                        "seed_2_val_acc": "91.70",
                        "seed_3_val_acc": "91.90",
                        "avg_train_acc": "93.20",
                        "avg_val_acc": "91.80",
                        "avg_gap": "+1.40",
                        "param_count": "546",
                        "epochs_completed": "15",
                        "steps_completed": "2355",
                        "status": "accepted",
                        "error_summary": "",
                        "run_time_sec": "40.00",
                    }
                )
                writer.writerow(
                    {
                        "run_id": 2,
                        "strategy": "exploit",
                        "diagnosis": "Shape bug",
                        "hypothesis": "Broken reshape",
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
                        "error_summary": "RuntimeError: shape mismatch",
                        "run_time_sec": "0.00",
                    }
                )

            (tmp_dir / "api_usage.json").write_text(
                json.dumps({"date": "2026-12-17", "requests": 2, "retries": 0, "tokens": 900}),
                encoding="utf-8",
            )

            res = report.generate_hybrid_report(
                hpo_summary_path=tmp_dir / "hpo_summary.json",
                hpo_results_path=tmp_dir / "hpo_results.csv",
                results_path=tmp_dir / "results.csv",
                train_model_path=train_model_path,
                checkpoints_dir=tmp_dir / "checkpoints",
                plot_path=tmp_dir / "progress.png",
                report_path=tmp_dir / "report.md",
                usage_path=tmp_dir / "api_usage.json",
                test_loader=_make_tiny_test_loader(),
            )

            self.assertTrue(res["stage2_improved"])
            self.assertFalse(res["stage2_skipped"])
            self.assertTrue((tmp_dir / "progress.png").exists())
            md = (tmp_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("Initial Baseline", md)
            self.assertIn("Stage 1 Optuna Best", md)
            self.assertIn("Stage 2 LLM Best", md)
            self.assertIn("BatchNorm layers", md)
            self.assertIn("Add BatchNorm2d and AdaptiveAvgPool2d", md)

    def test_reuses_stage1_when_stage2_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            stage1_cfg = {**settings.BASELINE_CONFIG, "num_filters": 32}
            self._write_hpo_artifacts(tmp_dir, stage1_cfg, stage1_val=92.0, reached_target=True)
            with open(tmp_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=loop.CSV_FIELDNAMES).writeheader()

            res = report.generate_hybrid_report(
                hpo_summary_path=tmp_dir / "hpo_summary.json",
                hpo_results_path=tmp_dir / "hpo_results.csv",
                results_path=tmp_dir / "results.csv",
                train_model_path=tmp_dir / "train_model.py",
                checkpoints_dir=tmp_dir / "checkpoints",
                plot_path=tmp_dir / "progress.png",
                report_path=tmp_dir / "report.md",
                usage_path=tmp_dir / "api_usage.json",
                test_loader=_make_tiny_test_loader(),
            )

            self.assertTrue(res["stage2_skipped"])
            self.assertAlmostEqual(res["stage2_test_avg"], res["stage1_test_avg"], places=4)
            md = (tmp_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("Stage 2 LLM fallback was skipped", md)


if __name__ == "__main__":
    unittest.main()
