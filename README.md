# Fashion-MNIST Hybrid Autoresearch (`v2`)

A two-stage autonomous ML research system built in PyTorch, Optuna, and the Google Gemini API. Fashion-MNIST is used deliberately as a fast, deterministic testbed (`~15–30s` per run on Apple Silicon MPS / GPU) for testing whether classical HPO + a sandboxed, diagnostic code-evolving LLM agent can systematically diagnose failure modes, propose architectural upgrades, and beat tuned baselines under strict leakage, compute, and API safety guardrails.

![Hybrid Progress](progress.png)

---

## Architecture Overview

```text
Fixed 10k Train / 10k Val Split (SPLIT_SEED=42) ──► Official 10k Test Set (single-pass at end)
                     │
                     ▼
Stage 1: Classical HPO (hpo.py)
  • Optuna TPESampler(seed=42) + MedianPruner (25 trials, 15 epochs, Seed 1)
  • Optimizes discrete config.json: lr, batch_size, optimizer, num_filters, dropout
  • Computes parameter importances + Top-3 vs. Bottom-3 trial diagnostics
  • Evaluates 3 seeds [1, 2, 3]; skips Stage 2 automatically if avg val >= TARGET_VAL_ACC (91.5%)
                     │
         Plateaued at 89.61% (< 91.5%)
                     ▼
Stage 2: Diagnostic Code-Evolving Gemini Agent (proposer.py + loop.py + sandbox.py)
  • Alternating explore / exploit proposals via strict JSON schema:
    { diagnosis, strategy, hypothesis, updated_code }
  • Contrastive diagnostic prompt: Optuna importances, Top-3 vs. Bottom-3 trials,
    train/val overfitting gaps, parameter counts, and exact crash/timeout tracebacks
  • AST Allowlist Sandbox: blocks dangerous builtins & introspection dunders; enforces
    { get_batch_size, build_model, run_training } contract
  • Leak-Proof Subprocess (eval_worker.py): passes ONLY train_loader (never val_loader),
    computes clean eval metrics externally via --metrics-out JSON under 120s timeout
  • Two-Tier Ratchet + Git Rollback: fast 1-seed screen -> 3-seed confirmation ->
    commit winning train_model.py on `autoresearch` branch or roll back cleanly
```

---

## Official Three-Stage Results

All runs used identical fixed splits (`10,000` train / `10,000` validation from the official training set, `0` overlap), `15` epochs per seed on Apple `mps`, and the held-out `10,000`-image official test set evaluated **once** at the end in [`report.py`](report.py):

| Metric | Initial Baseline | Stage 1 Optuna Best | Stage 2 LLM Best (`ResNetCNN`) |
| :--- | :--- | :--- | :--- |
| **Model Class** | `SmallCNN` ([`model.py`](model.py)) | `SmallCNN` ([`model.py`](model.py)) | `ResNetCNN` ([`train_model.py`](train_model.py)) |
| **3-Seed Validation Avg** | **88.93%** | **89.61%** (+0.69 pp) | **91.57%** (+1.96 pp vs S1 / **+2.64 pp** total) |
| **Validation Seeds `[1, 2, 3]`** | `89.17%, 88.73%, 88.88%` | `89.71%, 89.89%, 89.24%` | `91.50%, 91.80%, 91.42%` |
| **Train Avg / Overfit Gap** | `96.69%` (+7.76 pp) | `98.66%` (+9.05 pp) | `96.84%` (**+5.27 pp**) |
| **3-Seed Official Test Avg** | **88.33%** | **89.22%** (+0.89 pp) | **90.95%** (+1.73 pp vs S1 / **+2.62 pp** total) |
| **Official Test Seeds `[1, 2, 3]`** | `88.43%, 88.29%, 88.27%` | `89.24%, 89.40%, 89.02%` | `90.83%, 91.10%, 90.93%` |
| **Parameter Count** | `206,922` | `878,730` | `2,053,130` |

**Stage 1 Optuna Insights ([`hpo_summary.json`](hpo_summary.json)):**
- **Sweep:** `25` trials (`9` completed, `16` pruned by `MedianPruner`), winning config `lr=0.001, batch_size=128, optimizer=adamw, num_filters=64, dropout=0.0`.
- **Optuna Parameter Importances:** `num_filters: 0.3101`, `batch_size: 0.2770`, `dropout: 0.2770`, `learning_rate: 0.0804`, `optimizer: 0.0553`.
- **Why Classical HPO Plateaued:** Scaling filters from `16 → 64` pushed training accuracy to `98.66%`, widening the train–validation overfitting gap to `+9.05 pp` (`89.61%` val < `91.50%` target).

---

## What Gemini Evolved & Safeguards Observed in Production

Gemini (`gemini-3.5-flash-lite`) used Stage 1's overfitting signal across `10` Stage 2 iterations (`2/10` accepted on the `autoresearch` branch):

1. **Commit `21af5fd` — Run 2 (`exploit`, `91.33%` 3-seed val):** Added `BatchNorm2d` after convolutional layers, `AdamW(lr=0.002, weight_decay=1e-4)`, `CosineAnnealingLR`, and `Dropout(0.15)` in the classifier head, jumping `+1.72 pp` over tuned `SmallCNN`.
2. **Commit `54390cb` — Run 5 (`explore`, `91.57%` 3-seed val):** Refactored the backbone into `ResNetCNN` by wrapping both conv stages in `ResidualBlock` skip connections and enabling `CrossEntropyLoss(label_smoothing=0.1)`, cutting the overfitting gap from **`+9.05 pp` → `+5.27 pp`** and clearing the `91.50%` target.

**Autonomous Safeguards Verified During the Live Run:**
- **1-Seed Screen False Positive Caught by 3-Seed Confirmation (Run 4):** A larger `3.42M`-param variant marginally beat Seed 1 screening (`91.40% > 91.39%`), then dropped to `91.12%` across Seeds `[1, 2, 3]` (`< 91.33%`) and was rejected and rolled back automatically.
- **Subprocess Timeout Enforcement (Run 8):** A candidate that exceeded `SUBPROCESS_TIMEOUT_SECONDS = 120` on Seed 1 was terminated, rolled back via Git, logged as `crashed`, and surfaced to subsequent iterations as diagnostic feedback.
- **Transient API Outage Recovery (`503` + `--resume-stage2`):** Before Run 2, transient `503` errors exhausted `MAX_API_RETRIES = 3`. [`loop.py`](loop.py) recorded retries in gitignored `api_usage.json`, preserved Stage 1 checkpoints and Run 1 in [`results.csv`](results.csv), and resumed Stage 2 seamlessly via `--resume-stage2`.

---

## Project Layout

| File | Role |
| :--- | :--- |
| [`settings.py`](settings.py) | Central paths, fixed seeds, epochs, Stage 1/2 thresholds, and RPM/TPM/RPD limits |
| [`data.py`](data.py) | Deterministic 10k/10k disjoint Fashion-MNIST split creator (`splits.json`) and held-out test loader |
| [`model.py`](model.py) | `SmallCNN` baseline/Stage-1 architecture and device selector (`cuda`/`mps`/`cpu`) |
| [`train.py`](train.py) | Reproducible 3-seed trainer, hyperparameter validator, and overfitting-gap diagnostics |
| [`hpo.py`](hpo.py) | Stage 1 Optuna TPE + `MedianPruner` sweep and parameter importance analyzer |
| [`train_model.py`](train_model.py) | Mutable Stage 2 candidate module (`get_batch_size`, `build_model`, `run_training`) |
| [`eval_worker.py`](eval_worker.py) | Leak-proof subprocess worker (passes only `train_loader`, writes `--metrics-out` JSON) |
| [`sandbox.py`](sandbox.py) | AST allowlist security validator, subprocess timeout runner, and Git branch/rollback ratchet |
| [`proposer.py`](proposer.py) | Gemini SDK structured JSON code proposer, `.env` loader, sliding-window & daily rate limiter |
| [`loop.py`](loop.py) | End-to-end Stage 1 → Stage 2 orchestrator with `--fake` and `--resume-stage2` modes |
| [`report.py`](report.py) | Architecture-aware 3-stage test evaluator, [`progress.png`](progress.png) plotter, and [`report.md`](report.md) writer |
| [`progress.png`](progress.png), [`report.md`](report.md), [`results.csv`](results.csv), [`hpo_results.csv`](hpo_results.csv), [`hpo_summary.json`](hpo_summary.json) | Saved artifacts from the completed v2 run |
| `test_*.py` | Offline unit test suites ([`test_api.py`](test_api.py), [`test_loop.py`](test_loop.py), [`test_hpo.py`](test_hpo.py), [`test_sandbox.py`](test_sandbox.py), [`test_report.py`](test_report.py)) |

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

cp .env.example .env
# Edit .env with your GEMINI_API_KEY and GEMINI_MODEL (never committed)

# Verify data split (10k train / 10k val / 0 overlap / 10k test)
.venv/bin/python data.py

# Fast offline dry run in isolated fake_run/ directory (0 API calls)
.venv/bin/python loop.py --fake

# Full hybrid run (Stage 1 Optuna HPO -> Stage 2 Gemini Code Evolution)
.venv/bin/python loop.py

# Resume Stage 2 cleanly if interrupted by transient API errors or daily quota
.venv/bin/python loop.py --resume-stage2

# Single-pass held-out official test evaluation, plot, and report
.venv/bin/python report.py
```

---

## Verification Tests

All 33 offline unit tests run completely free of API quota and touch no real repo history or runtime state:

```bash
.venv/bin/python -m unittest -v test_api.py test_loop.py test_hpo.py test_sandbox.py test_report.py
```
