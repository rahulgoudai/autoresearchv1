"""Unit tests for Phase 4: AST allowlist, eval_worker isolation, timeouts, and Git ratchet."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import sandbox
import settings
import train


class TestASTValidator(unittest.TestCase):
    def test_allows_starter_and_evolved_pytorch_code(self):
        starter = sandbox.render_train_model_from_config(settings.BASELINE_CONFIG)
        sandbox.validate_code_ast(starter)

        evolved = """
import math
import random
from functools import partial
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision.transforms as T
import torchvision.transforms.v2 as v2

def get_batch_size():
    return 64

class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
    def forward(self, x):
        return F.relu(self.bn1(self.conv1(x)) + x)

def build_model():
    return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), ResBlock(32), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10))

def run_training(model, train_loader, seed, epochs, device):
    aug = v2.RandomHorizontalFlip(p=0.5)
    opt = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=max(1, epochs))
    model.eval()
    model.train()
    for _ in range(epochs):
        for x, y in train_loader:
            x = aug(x.to(device))
            y = y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            break
        sched.step()
    return {"epochs_completed": epochs, "steps_completed": epochs}
"""
        sandbox.validate_code_ast(evolved)

    def test_blocks_disallowed_imports(self):
        base = sandbox.render_train_model_from_config(settings.BASELINE_CONFIG)
        bad_imports = [
            "import os\n",
            "import sys\n",
            "import subprocess\n",
            "import socket\n",
            "import urllib.request\n",
            "import data\n",
            "import settings\n",
            "from pathlib import Path\n",
            "from os import system\n",
            "from . import model\n",
            "from torch import *\n",
        ]
        for stmt in bad_imports:
            with self.assertRaises(ValueError, msg=f"Should reject: {stmt.strip()}"):
                sandbox.validate_code_ast(stmt + base)

    def test_blocks_dangerous_builtins_and_introspection_dunders(self):
        base = sandbox.render_train_model_from_config(settings.BASELINE_CONFIG)
        bad_snippets = [
            "x = eval('1+1')\n",
            "exec('x=1')\n",
            "f = open('secret.txt')\n",
            "m = __import__('os')\n",
            "c = compile('1+1', '', 'eval')\n",
            "g = getattr(torch, 'load')\n",
            "setattr(torch, 'x', 1)\n",
            "delattr(torch, 'x')\n",
            "d = globals()\n",
            "l = locals()\n",
            "v = vars()\n",
            "breakpoint()\n",
            "s = input()\n",
            "subs = ().__class__.__bases__[0].__subclasses__()\n",
            "b = __builtins__\n",
            "gl = build_model.__globals__\n",
            "mro = object.__mro__\n",
            "x = torch.load('bad.pt')\n",
            "import torch as t\ny = t.save({}, 'bad.pt')\n",
        ]
        for snippet in bad_snippets:
            code = base + "\n" + snippet
            with self.assertRaises(ValueError, msg=f"Should reject: {snippet.strip()}"):
                sandbox.validate_code_ast(code)

    def test_blocks_syntax_errors_and_missing_contract(self):
        with self.assertRaises(ValueError):
            sandbox.validate_code_ast("def get_batch_size(:\n    return 64\n")
        with self.assertRaises(ValueError):
            sandbox.validate_code_ast("import torch\ndef get_batch_size():\n    return 64\n")


class TestEvalWorkerAndSandboxSubprocess(unittest.TestCase):
    def test_eval_worker_ignores_noisy_stdout_and_receives_only_train_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            candidate_path = tmp_dir / "train_model.py"
            ckpt_path = tmp_dir / "ckpt.pt"

            # Candidate prints invalid JSON to stdout and verifies train_loader size == 10,000
            code = """
import torch
from torch import nn, optim

def get_batch_size():
    return 128

def build_model():
    return nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))

def run_training(model, train_loader, seed, epochs, device):
    print("NOISY STDOUT {not: valid json", flush=True)
    assert len(train_loader.dataset) == 10000
    opt = optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()
    steps = 0
    model.train()
    for images, labels in train_loader:
        opt.zero_grad()
        loss = loss_fn(model(images.to(device)), labels.to(device))
        loss.backward()
        opt.step()
        steps += 1
        if steps >= 5:
            break
    return {"epochs_completed": epochs, "steps_completed": steps}
"""
            candidate_path.write_text(code, encoding="utf-8")
            result = sandbox.run_train_model_seed(
                seed=1,
                epochs=1,
                train_model_path=candidate_path,
                checkpoint_out=ckpt_path,
                timeout_sec=60,
            )

            self.assertTrue(result["ok"], msg=result.get("stderr"))
            self.assertEqual(result["seed"], 1)
            self.assertEqual(result["param_count"], 7850)
            self.assertEqual(result["steps_completed"], 5)
            self.assertIn("train_acc", result)
            self.assertIn("val_acc", result)
            self.assertIn("train_val_gap", result)
            self.assertAlmostEqual(
                result["train_val_gap"], result["train_acc"] - result["val_acc"], places=4
            )
            self.assertTrue(ckpt_path.exists())

    def test_captures_exact_stderr_traceback_on_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            candidate_path = Path(tmp) / "train_model.py"
            code = """
import torch
from torch import nn

def get_batch_size():
    return 64

def build_model():
    # Wrong Linear input dimension to trigger an intentional shape RuntimeError
    return nn.Sequential(nn.Flatten(), nn.Linear(10, 10))

def run_training(model, train_loader, seed, epochs, device):
    for images, _ in train_loader:
        model(images.to(device))
        break
    return {"epochs_completed": 1, "steps_completed": 1}
"""
            candidate_path.write_text(code, encoding="utf-8")
            result = sandbox.run_train_model_seed(
                seed=1,
                epochs=1,
                train_model_path=candidate_path,
                timeout_sec=60,
            )

            self.assertFalse(result["ok"])
            self.assertEqual(result["error_type"], "runtime_error")
            self.assertIn("Traceback", result["stderr"])
            self.assertIn("RuntimeError", result["stderr"])

    def test_enforces_subprocess_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            candidate_path = Path(tmp) / "train_model.py"
            code = """
import torch
from torch import nn

def get_batch_size():
    return 64

def build_model():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 10))

def run_training(model, train_loader, seed, epochs, device):
    x = 0
    while True:
        x += 1
    return {"epochs_completed": 1, "steps_completed": 1}
"""
            candidate_path.write_text(code, encoding="utf-8")
            result = sandbox.run_train_model_seed(
                seed=1,
                epochs=1,
                train_model_path=candidate_path,
                timeout_sec=1.5,
            )

            self.assertFalse(result["ok"])
            self.assertEqual(result["error_type"], "timeout")
            self.assertIn("timed out", result["stderr"])


@unittest.skipUnless(shutil.which("git"), "git CLI is required for Git ratchet tests")
class TestGitRatchetInTempRepo(unittest.TestCase):
    def test_commits_only_train_model_and_rollbacks_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / ".gitignore").write_text(
                "api_usage.json\nresults.csv\nhpo_results.csv\nhpo_summary.json\n",
                encoding="utf-8",
            )
            (repo / "README.md").write_text("initial readme\n", encoding="utf-8")
            initial_code = sandbox.render_train_model_from_config(settings.BASELINE_CONFIG)
            (repo / "train_model.py").write_text(initial_code, encoding="utf-8")

            # Make initial commit with README.md + .gitignore + train_model.py on main
            subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "test@local"], cwd=repo, check=True)
            subprocess.run(["git", "add", ".gitignore", "README.md", "train_model.py"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True, capture_output=True)

            sandbox.ensure_autoresearch_branch(repo_dir=repo)
            branch = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            self.assertEqual(branch, settings.AUTORESEARCH_BRANCH)

            # Create runtime logs/usage AND an unrelated dirty tracked edit
            (repo / "api_usage.json").write_text('{"requests": 5}\n', encoding="utf-8")
            (repo / "results.csv").write_text("run_id,status\n1,rejected\n", encoding="utf-8")
            (repo / "README.md").write_text("unrelated dirty edit\n", encoding="utf-8")

            # Candidate 1 (rejected) -> commit then rollback
            bad_code = initial_code.replace("BATCH_SIZE = 64", "BATCH_SIZE = 128")
            (repo / "train_model.py").write_text(bad_code, encoding="utf-8")
            committed = sandbox.commit_candidate(repo_dir=repo, message="Exp 1 candidate")
            self.assertTrue(committed)

            # Confirm candidate commit touched ONLY train_model.py
            changed_files = subprocess.run(
                ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.splitlines()
            self.assertEqual(changed_files, ["train_model.py"])

            sandbox.rollback_candidate(repo_dir=repo)

            # train_model.py reverted, logs preserved, unrelated dirty edit preserved!
            self.assertEqual((repo / "train_model.py").read_text(encoding="utf-8"), initial_code)
            self.assertEqual((repo / "api_usage.json").read_text(encoding="utf-8"), '{"requests": 5}\n')
            self.assertEqual((repo / "results.csv").read_text(encoding="utf-8"), "run_id,status\n1,rejected\n")
            self.assertEqual((repo / "README.md").read_text(encoding="utf-8"), "unrelated dirty edit\n")

            # Candidate 2 (accepted) -> stays committed on autoresearch branch
            good_code = initial_code.replace("BATCH_SIZE = 64", "BATCH_SIZE = 32")
            (repo / "train_model.py").write_text(good_code, encoding="utf-8")
            sandbox.commit_candidate(repo_dir=repo, message="Exp 2 accepted")
            log_lines = subprocess.run(
                ["git", "log", "--oneline"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.splitlines()
            self.assertEqual(len(log_lines), 2)
            self.assertIn("Exp 2 accepted", log_lines[0])

    def test_clean_repo_hard_reset_preserves_gitignored_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / ".gitignore").write_text(
                "api_usage.json\nresults.csv\nhpo_results.csv\nhpo_summary.json\n",
                encoding="utf-8",
            )
            initial_code = sandbox.render_train_model_from_config(settings.BASELINE_CONFIG)
            (repo / "train_model.py").write_text(initial_code, encoding="utf-8")
            sandbox.ensure_autoresearch_branch(repo_dir=repo)

            (repo / "api_usage.json").write_text('{"requests": 12}\n', encoding="utf-8")
            (repo / "results.csv").write_text("run_id,status\n1,rejected\n", encoding="utf-8")

            bad_code = initial_code.replace("DROPOUT = 0.0", "DROPOUT = 0.5")
            (repo / "train_model.py").write_text(bad_code, encoding="utf-8")
            sandbox.commit_candidate(repo_dir=repo, message="Bad candidate")
            sandbox.rollback_candidate(repo_dir=repo)

            self.assertEqual((repo / "train_model.py").read_text(encoding="utf-8"), initial_code)
            self.assertEqual((repo / "api_usage.json").read_text(encoding="utf-8"), '{"requests": 12}\n')
            self.assertEqual((repo / "results.csv").read_text(encoding="utf-8"), "run_id,status\n1,rejected\n")


if __name__ == "__main__":
    unittest.main()
