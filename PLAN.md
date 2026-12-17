# Project Plan: Two-Stage Hybrid Fashion-MNIST Autoresearch

This project upgrades our Fashion-MNIST autoresearch system into a **two-stage hybrid pipeline**:
1. **Stage 1 (Classical HPO):** Fast Optuna TPE sweep with median pruning over numeric/categorical hyperparameters (`config.json`). Stops early if `TARGET_VAL_ACC` is reached.
2. **Stage 2 (Diagnostic Code-Evolving LLM Fallback):** Triggers only if Stage 1 plateaus below `TARGET_VAL_ACC`. Uses Gemini (`gemini-3.5-flash-lite`) with contrastive diagnostics to evolve a self-contained `train_model.py` inside a strict AST + subprocess sandbox, screened on 1 seed first and ratcheted across 3 seeds with Git rollback.

---

## 1. File Structure and What Each File Does

All code files live in `/Users/rahul/Projects/autoresearchv1`.

### Planning & Configuration Files
- `PROJECT_SPEC.md` — Specification for the two-stage hybrid system.
- `PLAN.md` — Architecture, libraries, phase-by-phase build plan, and checks.
- `requirements.txt` — External packages: `torch`, `torchvision`, `google-genai`, `matplotlib`, and `optuna`.
- `settings.py` — Central constants:
  - Data splits (`10,000` train / `10,000` val), seeds (`[1, 2, 3]`), `EPOCHS = 15`.
  - Stage 1 settings: `HPO_TRIALS = 25`, `TARGET_VAL_ACC = 91.5`, Optuna search ranges/choices.
  - Stage 2 settings: `NUM_LLM_EXPERIMENTS = 10`, `MIN_IMPROVEMENT = 0.0`, `SUBPROCESS_TIMEOUT_SECONDS = 120`, `AUTORESEARCH_BRANCH = "autoresearch"`.
  - Gemini API limits (`RPM = 15`, `TPM = 250000`, `RPD = 500`, `MAX_API_RETRIES = 3`, `MAX_PROPOSAL_ATTEMPTS = 3`).
- `.env` — Local credentials (`GEMINI_API_KEY`, `GEMINI_MODEL=gemini-3.5-flash-lite`), ignored by Git and never logged.
- `.gitignore` — Excludes `.env`, `.venv/`, `data/`, `checkpoints/`, `api_usage.json`, `results.csv`, `hpo_results.csv`, `hpo_summary.json`, `progress.png`, `report.md`, and `__pycache__/` so Git rollbacks (`git reset --hard HEAD~1`) on the `autoresearch` branch only touch tracked code (`train_model.py`) and never erase rejected run logs or daily API counts.
- `config.json` — Holds baseline and Stage 1 best hyperparameter settings (`learning_rate`, `batch_size`, `optimizer`, `num_filters`, `dropout`).

### Immutable Core & Evaluation Modules
- `data.py` — **Immutable.** Loads fixed non-overlapping 10,000 train / 10,000 val splits (`data/splits.json`) and holds out the official 10,000 test set for single-pass Phase 6 reporting.
- `model.py` — Defines the baseline `SmallCNN` and `get_device()` (`cuda`, Apple `mps`, or `cpu`).
- `train.py` — **Immutable training/metrics harness for Baseline & Stage 1.** Computes `train_acc`, `val_acc`, `train_val_gap` (`train_acc - val_acc`), `param_count`, `epochs_completed`, `steps_completed`, and GPU-synchronized wall-clock `train_time_sec`. Supports Optuna per-epoch pruning callbacks.
- `eval_worker.py` — **Immutable Stage 2 subprocess evaluator.** Receives a seed and output checkpoint path, loads `data.py` splits, imports `train_model.py`, passes **only `train_loader`** (never `val_loader`) into `train_model.py`, then evaluates `train_acc` and `val_acc` on clean, unaugmented loaders afterward and prints structured JSON metrics (or crashes cleanly with `stderr` traceback on error).

### Stage 1 & Stage 2 Modules
- `hpo.py` — **Stage 1 Classical HPO (`optuna` TPE + `MedianPruner`).**
  - Evaluates (or reuses) the 3-seed Initial Baseline (`checkpoints/baseline_seed_*.pt`).
  - Runs `HPO_TRIALS` (25) single-seed trials on Seed 1 with epoch-level median pruning, logging every trial (`train_acc`, `val_acc`, `train_val_gap`, `status`, `run_time_sec`) to `hpo_results.csv`.
  - Evaluates the top Stage 1 candidate across all 3 seeds (`checkpoints/stage1_seed_*.pt`), computes Optuna parameter importances (`get_param_importances`—gracefully falling back when too few completed trials exist, such as a `--trials 3` smoke test) and top-3 vs. bottom-3 summaries, and saves `hpo_summary.json`.
  - Checks if Stage 1 3-seed average `val_acc >= TARGET_VAL_ACC` (stop early if met).
- `train_model.py` — **Mutable Stage 2 training file (the ONLY code file Gemini edits).**
  - Starts seeded from Stage 1's best CNN architecture and hyperparameters (`num_filters`, `dropout`, optimizer, LR, batch size).
  - Exposes a locked contract (`get_batch_size()`, `build_model()`, `run_training(train_loader, seed, epochs, device)`) receiving **only `train_loader`** (never `val_loader`) so `eval_worker.py` stays in full control of validation data, clean `train_acc`/`val_acc` accuracy evaluation, and device timing.
  - May be edited by Gemini to add BatchNorm, residual blocks, LR schedulers, weight decay, or batch-level data augmentation applied during training.
- `sandbox.py` — **AST Safety Validator, Subprocess Runner, and Git Ratchet.**
  - Parses proposed `train_model.py` code with `ast.parse()` and rejects syntax errors, forbidden imports (`os`, `sys`, `subprocess`, `socket`, `urllib`, `requests`, `shutil`, `pathlib`, `data`, `settings`, etc.), and dangerous builtins (`eval`, `exec`, `open`, `__import__`, `compile`).
  - Runs `eval_worker.py` in a bounded subprocess with `SUBPROCESS_TIMEOUT_SECONDS`, returning parsed diagnostics (`train_acc`, `val_acc`, `train_val_gap`, `param_count`, `epochs_completed`, `steps_completed`, `run_time_sec`, checkpoint) or exact `stderr` traceback on crash/timeout.
  - Manages the `autoresearch` Git branch: commits **only `train_model.py`** (`git add train_model.py && git commit ...`) before running and executes `git reset --hard HEAD~1` on any regression, crash, or failed Seed-1 screen (keeping runtime logs `results.csv`, `hpo_results.csv`, `hpo_summary.json` and `api_usage.json` gitignored/untracked so rollbacks never erase rejected rows or API usage counts).
- `proposer.py` — **Diagnostic Gemini Proposer + Rate Limiter.**
  - Keeps `.env` loading, `RPM`/`TPM`/`RPD` rate limiting, `api_usage.json` daily persistence, retry tracking, and `flush=True` status prints.
  - Builds the **Contrastive Diagnostic Prompt** containing:
    1. Optuna parameter importances and top-3 vs. bottom-3 Stage 1 trials.
    2. Execution diagnostics for every Stage 2 run (`train_acc`, `val_acc`, `train_val_gap`, `param_count`, `epochs`/`steps`, and `stderr` tracebacks on crashes).
    3. Current `train_model.py` code.
    4. Explicit instruction to alternate between `"exploit"` and `"explore"` strategies.
  - Enforces structured JSON output:
    `{ "diagnosis": "...", "strategy": "exploit|explore", "hypothesis": "...", "updated_code": "..." }`.
- `loop.py` — **Two-Stage Hybrid Orchestrator.**
  1. Runs Stage 1 (`hpo.py`) to get Initial Baseline + Optuna Best.
  2. If Stage 1 reaches `TARGET_VAL_ACC`, skips Stage 2 cleanly.
  3. Otherwise, initializes `train_model.py` from Stage 1 Best on the `autoresearch` Git branch and runs up to `NUM_LLM_EXPERIMENTS` (10) diagnostic LLM iterations:
     - **Fast 1-seed screen:** Run Seed 1 in `eval_worker.py`. Reject and `git reset --hard HEAD~1` immediately if it crashes or Seed 1 `val_acc <= best_seed_1_val_acc`.
     - **3-seed ratchet:** If Seed 1 improves, run Seeds 2 & 3. Accept and keep commit + save `checkpoints/stage2_seed_*.pt` only if 3-seed average `val_acc > best_avg_val_acc`; otherwise `git reset --hard HEAD~1`.
  4. Logs every Stage 2 attempt to `results.csv` (including `strategy`, `diagnosis`, `hypothesis`, `train_acc`, `val_acc`, `train_val_gap`, `param_count`, `status`, `error_summary`, `run_time_sec`).
- `report.py` — **Final Single-Pass Evaluation & Reporting.**
  - Loads saved checkpoints using the matching architecture for each stage: `model.SmallCNN` for **Initial Baseline** (`baseline_seed_*.pt`) and **Stage 1 Optuna Best** (`stage1_seed_*.pt`), and `train_model.build_model()` (at the final winning commit on `autoresearch`) for **Stage 2 LLM Best** (`stage2_seed_*.pt`, reusing Stage 1 if Stage 2 was skipped or found no improvement).
  - Evaluates each distinct checkpoint set **once** on the official Fashion-MNIST test set.
  - Saves `progress.png` (showing Baseline, Stage 1 progression/best, and Stage 2 experiments) and writes an honest `report.md` comparing all three stages.

### Test Files
- `test_hpo.py` — Unit tests for Stage 1 HPO (`hpo_results.csv` logging, pruning, parameter importances, top-3/bottom-3 summary, early exit at `TARGET_VAL_ACC`, and checkpoint saving using fast 1-epoch/mocked runs).
- `test_sandbox.py` — Unit tests for AST safety filtering (rejecting dangerous imports/calls while allowing PyTorch layers/schedulers/transforms), subprocess timeout and `stderr` capture, and Git `commit` / `reset --hard HEAD~1` rollback in a temporary repo.
- `test_api.py` — Existing mocked rate-limiter/env tests plus new tests for the contrastive diagnostic prompt, exploit/explore alternation, and 4-key structured JSON schema (`diagnosis`, `strategy`, `hypothesis`, `updated_code`).
- `test_loop.py` — End-to-end hybrid loop tests using fake/stub evaluators and fake code proposals (verifying early exit at `TARGET_VAL_ACC`, 1-seed screening skip, 3-seed ratchet + Git rollback, and `results.csv` logging).

### Runtime Artifacts Created Automatically
- `data/` — Fashion-MNIST and `data/splits.json`.
- `checkpoints/` — `baseline_seed_*.pt`, `stage1_seed_*.pt`, `stage2_seed_*.pt`.
- `hpo_results.csv` & `hpo_summary.json` — Stage 1 Optuna trial logs, importances, and top/bottom summaries.
- `results.csv` — Stage 2 LLM experiment log.
- `api_usage.json` — Persistent daily Gemini request, retry, and token counter.
- `progress.png` & `report.md` — Final hybrid progress chart and comparison report.

---

## 2. Libraries Needed

1. **`torch`** — CNN training, GPU (`cuda`/`mps`) synchronization, and checkpoints.
2. **`torchvision`** — Fashion-MNIST dataset and transforms (including optional Stage 2 augmentation).
3. **`optuna`** *(New)* — Classical TPE hyperparameter optimization, `MedianPruner`, and parameter importance scoring (`get_param_importances`).
4. **`google-genai`** — Current official Gemini Python SDK (`client.interactions.create` + JSON schema).
5. **`matplotlib`** — Generates `progress.png`.
6. **Python Standard Library** — `ast`, `subprocess`, `json`, `csv`, `os`, `time`, `datetime`, `random`, `pathlib`, `argparse`, `unittest`.

---

## 3. Six Phases for the Hybrid Upgrade (and How to Check Each)

In every phase, only that phase's files will be created or updated, followed by verification and a pause for your approval.

### Phase 1: Plan *(Current Phase)*
- **Build:** Update `PROJECT_SPEC.md` and `PLAN.md` only. No code, no installs, no API calls.
- **How you check:** Review `PROJECT_SPEC.md` and `PLAN.md` and approve moving to Phase 2.

### Phase 2: Settings, Optuna Dependency & Training Diagnostics
- **Build:** Add `optuna` to `requirements.txt`, install it into `.venv`, update `settings.py` (with `TARGET_VAL_ACC = 91.5`, `HPO_TRIALS = 25`, Stage 2 constants, `.gitignore`), and extend `train.py` to return `train_acc`, `train_val_gap`, `param_count`, `epochs_completed`, and `steps_completed`.
- **How you check:**
  1. Run `.venv/bin/python -c "import optuna; print(optuna.__version__)"`.
  2. Run `.venv/bin/python train.py --single-run` and confirm it prints `train_acc`, `val_acc`, `train_val_gap`, `param_count`, and elapsed seconds.
  3. Run `.venv/bin/python train.py --test-validation` and confirm invalid configs are still rejected.

### Phase 3: Stage 1 Classical HPO (`hpo.py`)
- **Build:** `hpo.py` and `test_hpo.py`.
- **How you check:**
  1. Run `.venv/bin/python -m unittest -v test_hpo.py` (fast offline tests verifying `hpo_results.csv`, pruning, parameter importances, top-3/bottom-3 summary, and `TARGET_VAL_ACC` early stop).
  2. Run a tiny 3-trial, 2-epoch smoke check (`.venv/bin/python hpo.py --trials 3 --epochs 2 --output-dir hpo_smoke`) to confirm `Optuna` runs cleanly without touching real checkpoints.

### Phase 4: Mutable `train_model.py`, AST/Subprocess Sandbox & Git Ratchet
- **Build:** `train_model.py`, `eval_worker.py`, `sandbox.py`, and `test_sandbox.py`.
- **How you check:**
  1. Run `.venv/bin/python -m unittest -v test_sandbox.py` to verify:
     - Forbidden imports/calls (`os`, `subprocess`, `open`, `eval`) are blocked by AST validation.
     - Valid PyTorch edits run inside `eval_worker.py` and return exact JSON diagnostics.
     - Intentional shape/syntax errors return captured `stderr` tracebacks without crashing the parent process.
     - Timeout kills hanging code cleanly.
     - Git `autoresearch` branch commits accepted changes and executes `git reset --hard HEAD~1` on rejection/crash inside a temp repo.

### Phase 5: Diagnostic Code-Evolving Proposer & Hybrid Loop
- **Build:** Upgrade `proposer.py`, `loop.py`, `test_api.py`, and `test_loop.py`.
- **How you check:**
  1. Run `.venv/bin/python -m unittest -v test_api.py test_loop.py` (mocked API + fake evaluator tests verifying the contrastive diagnostic prompt, 4-key JSON output, exploit/explore alternation, `TARGET_VAL_ACC` skip logic, 1-seed fast screening, 3-seed ratchet, and Git rollback).
  2. Run `.venv/bin/python proposer.py --test-once` (with `gemini-3.5-flash-lite`) to verify 1 live code-evolving proposal returns valid JSON and passes AST validation.

### Phase 6: Hybrid Report & Full End-to-End Run
- **Build:** Upgrade `report.py` to compare Initial Baseline vs. Stage 1 Optuna Best vs. Stage 2 LLM Best on validation and official test sets, then run the full hybrid pipeline (`.venv/bin/python loop.py` + `.venv/bin/python report.py`).
- **How you check:**
  1. Inspect `hpo_results.csv`, `hpo_summary.json`, `results.csv`, `api_usage.json`, `progress.png`, and `report.md`.
  2. Confirm `git log --oneline autoresearch` cleanly shows only accepted Stage 2 improvements on top of Stage 1 Best.
  3. Review `report.md` for an honest three-way comparison (Initial Baseline vs. Stage 1 Optuna Best vs. Stage 2 LLM Best) on validation and official test accuracy.
