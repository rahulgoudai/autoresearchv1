"""AST safety validator, subprocess runner, starter template renderer, and Git ratchet for Stage 2."""

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import settings
import train

ALLOWED_IMPORTS = frozenset(
    {
        "torch",
        "torch.nn",
        "torch.nn.functional",
        "torch.optim",
        "torch.optim.lr_scheduler",
        "torchvision.transforms",
        "torchvision.transforms.v2",
        "math",
        "random",
        "typing",
        "functools",
    }
)

FORBIDDEN_BUILTINS = frozenset(
    {
        "eval",
        "exec",
        "open",
        "__import__",
        "compile",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "input",
    }
)

FORBIDDEN_DUNDERS = frozenset(
    {
        "__subclasses__",
        "__builtins__",
        "__globals__",
        "__bases__",
        "__mro__",
        "__code__",
        "__closure__",
        "__getattribute__",
        "__loader__",
        "__spec__",
    }
)

FORBIDDEN_TORCH_ATTRS = frozenset({"load", "save", "hub"})
REQUIRED_FUNCTIONS = ("get_batch_size", "build_model", "run_training")


def validate_code_ast(source_code):
    """Parse source_code with AST and enforce strict import, builtin, dunder, and contract safety."""
    if not isinstance(source_code, str) or not source_code.strip():
        raise ValueError("Candidate train_model.py code must be a non-empty string.")

    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError in train_model.py at line {exc.lineno}: {exc.msg}") from exc

    top_level_funcs = {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    missing_funcs = [fn for fn in REQUIRED_FUNCTIONS if fn not in top_level_funcs]
    if missing_funcs:
        raise ValueError(
            f"train_model.py is missing required top-level function(s): {missing_funcs}"
        )

    torch_aliases = {"torch"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    raise ValueError(
                        f"Disallowed import '{alias.name}'. Allowed: {sorted(ALLOWED_IMPORTS)}"
                    )
                if alias.name == "torch":
                    torch_aliases.add(alias.asname or alias.name)

        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise ValueError("Relative imports are not allowed in train_model.py.")
            for alias in node.names:
                if alias.name == "*":
                    raise ValueError("Wildcard imports ('*') are not allowed in train_model.py.")
                full_name = f"{node.module}.{alias.name}"
                if node.module not in ALLOWED_IMPORTS and full_name not in ALLOWED_IMPORTS:
                    raise ValueError(
                        f"Disallowed import 'from {node.module} import {alias.name}'."
                    )

        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_BUILTINS:
                raise ValueError(f"Forbidden builtin reference '{node.id}' in train_model.py.")
            if node.id in FORBIDDEN_DUNDERS:
                raise ValueError(f"Forbidden dunder reference '{node.id}' in train_model.py.")

        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DUNDERS:
                raise ValueError(f"Forbidden dunder attribute '.{node.attr}' in train_model.py.")
            if isinstance(node.value, ast.Name) and node.value.id in torch_aliases:
                if node.attr in FORBIDDEN_TORCH_ATTRS:
                    raise ValueError(f"Forbidden torch disk/hub attribute 'torch.{node.attr}'.")


def render_train_model_from_config(config):
    """Render a clean, self-contained initial train_model.py from a validated config dict."""
    clean = train.validate_config(config)
    opt_name = clean["optimizer"]
    lr = clean["learning_rate"]
    if opt_name == "adam":
        opt_line = f"    optimizer = optim.Adam(model.parameters(), lr={lr})"
    elif opt_name == "adamw":
        opt_line = f"    optimizer = optim.AdamW(model.parameters(), lr={lr})"
    else:
        opt_line = f"    optimizer = optim.SGD(model.parameters(), lr={lr}, momentum=0.9)"

    return (
        '"""Self-contained mutable training script for Stage 2 LLM evolution."""\n\n'
        "import torch\n"
        "from torch import nn\n"
        "from torch import optim\n\n"
        f"BATCH_SIZE = {clean['batch_size']}\n"
        f"NUM_FILTERS = {clean['num_filters']}\n"
        f"DROPOUT = {clean['dropout']}\n\n\n"
        "def get_batch_size():\n"
        '    """Return training DataLoader batch size."""\n'
        "    return BATCH_SIZE\n\n\n"
        "class SmallCNN(nn.Module):\n"
        '    """Baseline 2-layer CNN seeded from Stage 1 best configuration."""\n\n'
        "    def __init__(self, num_filters=NUM_FILTERS, dropout=DROPOUT, num_classes=10):\n"
        "        super().__init__()\n"
        "        self.features = nn.Sequential(\n"
        "            nn.Conv2d(1, num_filters, kernel_size=3, padding=1),\n"
        "            nn.ReLU(),\n"
        "            nn.MaxPool2d(kernel_size=2),\n"
        "            nn.Conv2d(num_filters, num_filters * 2, kernel_size=3, padding=1),\n"
        "            nn.ReLU(),\n"
        "            nn.MaxPool2d(kernel_size=2),\n"
        "        )\n"
        "        flat_size = (num_filters * 2) * 7 * 7\n"
        "        self.classifier = nn.Sequential(\n"
        "            nn.Flatten(),\n"
        "            nn.Dropout(p=dropout),\n"
        "            nn.Linear(flat_size, 128),\n"
        "            nn.ReLU(),\n"
        "            nn.Dropout(p=dropout),\n"
        "            nn.Linear(128, num_classes),\n"
        "        )\n\n"
        "    def forward(self, x):\n"
        "        x = self.features(x)\n"
        "        return self.classifier(x)\n\n\n"
        "def build_model():\n"
        '    """Construct and return the PyTorch model."""\n'
        "    return SmallCNN()\n\n\n"
        "def run_training(model, train_loader, seed, epochs, device):\n"
        '    """Train model using only train_loader for the requested number of epochs."""\n'
        f"{opt_line}\n"
        "    loss_fn = nn.CrossEntropyLoss()\n"
        "    steps = 0\n"
        "    epochs_completed = 0\n\n"
        "    for epoch_idx in range(epochs):\n"
        "        model.train()\n"
        "        for images, labels in train_loader:\n"
        "            images = images.to(device)\n"
        "            labels = labels.to(device)\n"
        "            optimizer.zero_grad()\n"
        "            logits = model(images)\n"
        "            loss = loss_fn(logits, labels)\n"
        "            loss.backward()\n"
        "            optimizer.step()\n"
        "            steps += 1\n"
        "        epochs_completed = epoch_idx + 1\n\n"
        '    return {"epochs_completed": epochs_completed, "steps_completed": steps}\n'
    )


def run_train_model_seed(
    seed,
    epochs=settings.EPOCHS,
    train_model_path=settings.TRAIN_MODEL_PATH,
    checkpoint_out=None,
    timeout_sec=settings.SUBPROCESS_TIMEOUT_SECONDS,
    python_executable=sys.executable,
    eval_worker_path=None,
):
    """Validate train_model.py via AST and evaluate 1 seed inside an isolated subprocess."""
    train_model_path = Path(train_model_path)
    if eval_worker_path is None:
        eval_worker_path = settings.PROJECT_DIR / "eval_worker.py"
    eval_worker_path = Path(eval_worker_path)

    source_code = train_model_path.read_text(encoding="utf-8")
    try:
        validate_code_ast(source_code)
    except ValueError as exc:
        return {
            "ok": False,
            "seed": seed,
            "error_type": "ast_validation",
            "stderr": str(exc),
        }

    with tempfile.TemporaryDirectory() as tmp_dir:
        metrics_path = Path(tmp_dir) / "metrics.json"
        cmd = [
            str(python_executable),
            str(eval_worker_path),
            "--seed",
            str(seed),
            "--epochs",
            str(epochs),
            "--train-model-path",
            str(train_model_path),
            "--metrics-out",
            str(metrics_path),
        ]
        if checkpoint_out is not None:
            cmd.extend(["--checkpoint-out", str(checkpoint_out)])

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(settings.PROJECT_DIR),
                capture_output=True,
                text=True,
                timeout=float(timeout_sec),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "seed": seed,
                "error_type": "timeout",
                "stderr": f"Subprocess timed out after {timeout_sec}s on seed {seed}.",
            }

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"Process exited with code {proc.returncode}").strip()
            return {
                "ok": False,
                "seed": seed,
                "error_type": "runtime_error",
                "returncode": proc.returncode,
                "stderr": err,
            }

        if not metrics_path.exists():
            return {
                "ok": False,
                "seed": seed,
                "error_type": "missing_metrics",
                "stderr": "eval_worker.py exited 0 without writing metrics JSON.",
            }

        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return {
                "ok": False,
                "seed": seed,
                "error_type": "invalid_metrics",
                "stderr": f"Failed to parse metrics JSON: {exc}",
            }

        return {"ok": True, **metrics}


def _run_git(repo_dir, args):
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )


def _git_checked(repo_dir, args):
    proc = _run_git(repo_dir, args)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {msg}")
    return proc.stdout.rstrip("\r\n")


def ensure_autoresearch_branch(
    repo_dir=settings.PROJECT_DIR,
    branch_name=settings.AUTORESEARCH_BRANCH,
    train_model_rel="train_model.py",
):
    """Initialize Git if needed, ensure baseline commit exists, and switch to autoresearch branch."""
    repo_dir = Path(repo_dir)
    if not (repo_dir / ".git").exists():
        init_proc = _run_git(repo_dir, ["init", "-b", "main"])
        if init_proc.returncode != 0:
            _git_checked(repo_dir, ["init"])

    # Configure local git identity if missing so automated commits always succeed.
    if _run_git(repo_dir, ["config", "user.name"]).returncode != 0:
        _git_checked(repo_dir, ["config", "user.name", "Autoresearch Bot"])
    if _run_git(repo_dir, ["config", "user.email"]).returncode != 0:
        _git_checked(repo_dir, ["config", "user.email", "autoresearch@local"])

    has_head = _run_git(repo_dir, ["rev-parse", "--verify", "HEAD"]).returncode == 0
    if not has_head:
        gitignore_path = repo_dir / ".gitignore"
        if gitignore_path.exists():
            _git_checked(repo_dir, ["add", "--", ".gitignore"])
        train_path = repo_dir / train_model_rel
        if train_path.exists():
            _git_checked(repo_dir, ["add", "--", train_model_rel])
        if _run_git(repo_dir, ["diff", "--cached", "--quiet"]).returncode != 0:
            _git_checked(repo_dir, ["commit", "-m", "Initialize autoresearch baseline"])

    branch_exists = (
        _run_git(repo_dir, ["rev-parse", "--verify", f"refs/heads/{branch_name}"]).returncode == 0
    )
    if branch_exists:
        _git_checked(repo_dir, ["checkout", branch_name])
    else:
        _git_checked(repo_dir, ["checkout", "-b", branch_name])

    train_path = repo_dir / train_model_rel
    if train_path.exists():
        _git_checked(repo_dir, ["add", "--", train_model_rel])
        if _run_git(repo_dir, ["diff", "--cached", "--quiet", "--", train_model_rel]).returncode != 0:
            _git_checked(
                repo_dir,
                ["commit", "-m", "Stage 1 baseline train_model.py", "--", train_model_rel],
            )


def commit_candidate(
    repo_dir=settings.PROJECT_DIR,
    message="Stage 2 candidate",
    train_model_rel="train_model.py",
):
    """Commit only train_model.py on the current branch; return True if a commit was created."""
    repo_dir = Path(repo_dir)
    _git_checked(repo_dir, ["add", "--", train_model_rel])
    if _run_git(repo_dir, ["diff", "--cached", "--quiet", "--", train_model_rel]).returncode == 0:
        return False
    _git_checked(repo_dir, ["commit", "-m", message, "--", train_model_rel])
    return True


def rollback_candidate(
    repo_dir=settings.PROJECT_DIR,
    train_model_rel="train_model.py",
):
    """Undo the candidate commit cleanly without risking unrelated working-tree files."""
    repo_dir = Path(repo_dir)
    status_out = _git_checked(repo_dir, ["status", "--porcelain", "--untracked-files=no"])
    other_dirty = False
    for line in status_out.splitlines():
        if not line.strip():
            continue
        rel_path = line[3:].strip().strip('"')
        if rel_path != train_model_rel:
            other_dirty = True
            break

    if other_dirty:
        # Preserve unrelated modified tracked files while rolling back train_model.py commit.
        _git_checked(repo_dir, ["reset", "--soft", "HEAD~1"])
        _git_checked(repo_dir, ["reset", "HEAD", "--", train_model_rel])
        _git_checked(repo_dir, ["checkout", "--", train_model_rel])
    else:
        _git_checked(repo_dir, ["reset", "--hard", "HEAD~1"])
