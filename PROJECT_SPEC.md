# SPECIFICATION (v2 Two-Stage Hybrid Autoresearch)

Goal: build a two-stage hybrid autoresearch system on Fashion-MNIST
(Classical Optuna HPO first, followed by a Diagnostic Code-Evolving
LLM fallback if needed), while keeping immutable evaluation, rate-limit
safety, and phase-by-phase verification.

Data:
- 10,000 training images and a separate 10,000 validation images, both
  fixed, from the official training set, with no overlap (data.py).
- data.py and evaluation accuracy calculations are immutable (never
  editable by the LLM).
- The official test set is used only once, after all experiments finish.

Training & Metrics:
- Each seed uses fixed 15-epoch training by default (configurable in
  settings.py) and records: train_acc, val_acc, train_val_gap
  (train_acc - val_acc), parameter count, epochs/steps completed, and
  exact wall-clock run time (with cuda/mps synchronization).
- Final candidate selection compares 3-seed average validation accuracy
  across the same 3 seeds ([1, 2, 3]).
- Use a GPU (cuda or Apple mps) if available, otherwise CPU.

Stage 1 — Classical HPO Sweep (hpo.py with Optuna TPE):
- Use Optuna TPE (with median pruning) for a fast classical sweep
  (e.g., 25 single-seed trials) over the config.json search space
  (learning_rate, batch_size, optimizer, num_filters, dropout).
- Evaluate the top Stage 1 candidate across all 3 seeds and save its
  3-seed checkpoints.
- Log every trial (train_acc, val_acc, train_val_gap, status, run time)
  to hpo_results.csv, and compute Optuna parameter importances (falling
  back gracefully when too few completed trials exist, e.g. tiny smoke
  runs) plus top-3 vs. bottom-3 trial summaries.
- Define TARGET_VAL_ACC in settings.py (e.g., 91.5%). If Stage 1
  reaches TARGET_VAL_ACC, stop early without calling the Gemini API.

Stage 2 — Diagnostic Code-Evolving LLM Fallback (proposer.py + loop.py):
- Trigger Stage 2 automatically only if Stage 1 plateaus below
  TARGET_VAL_ACC.
- Allow Gemini to propose targeted edits to a self-contained
  train_model.py (architecture, BatchNorm, residual blocks, LR
  schedulers, weight decay, or data augmentation). Never edit data.py,
  evaluator code, or settings.py.
- Lock the worker contract so eval_worker.py passes only train_loader
  (never val_loader) into train_model.py. train_model.py may apply
  batch-level augmentation during training, and immutable eval_worker.py
  computes train_acc and val_acc on clean loaders afterward.
- Enforce strict AST syntax/safety validation and a subprocess timeout
  when running train_model.py. Capture exact stderr tracebacks on crash.
- Contrastive Diagnostic Prompt provides Gemini with:
  1. Optuna parameter importances and top-3 vs. bottom-3 Stage 1 trials.
  2. Execution diagnostics from every run (train_acc, val_acc,
     train_val_gap, param_count, epochs/steps completed, stderr errors).
  3. Explicit instructions to alternate between "exploit" and "explore".
- Require structured JSON output:
  { "diagnosis": "...", "strategy": "exploit|explore", "hypothesis": "...", "updated_code": "..." }
- Fast 1-seed screening + 3-seed ratchet with Git rollback on an
  autoresearch branch: screen Seed 1 first; only run Seeds 2 & 3 if
  Seed 1 strictly beats current best. Accept only if 3-seed average
  strictly beats current best (> 0.0 percentage points). Commit only
  train_model.py on the autoresearch branch, keep runtime logs
  (results.csv, hpo_results.csv, hpo_summary.json) and api_usage.json
  gitignored/untracked so `git reset --hard HEAD~1` on regressions or
  crashes never erases logs or daily API counts.
- Log every Stage 2 run to results.csv.

API Limits and Safety:
- RPM, TPM, and RPD in one settings file (settings.py).
- Load GEMINI_API_KEY and GEMINI_MODEL from .env without overwriting
  existing os.environ variables and never write the key into code or logs.
- Sliding-window RPM/TPM waiting, persistent daily RPD and retry
  tracking across restarts in api_usage.json, and safe stop at RPD.

Output: a progress plot (progress.png) and a short honest report
(report.md) comparing Initial Baseline vs. Stage 1 Optuna Best (both
loaded with model.SmallCNN) vs. Stage 2 LLM Best (loaded with
train_model.build_model() from the winning commit, or reusing Stage 1
if skipped/unimproved) across validation and a single-pass official
test-set evaluation.

Phases (v2 Hybrid Upgrade):
1. Plan (update PROJECT_SPEC.md and PLAN.md only)
2. Settings, Optuna dependency, and training diagnostics
3. Stage 1 classical HPO sweep (hpo.py + test_hpo.py)
4. Mutable train_model.py, AST/subprocess sandbox, and Git ratchet
5. Diagnostic code-evolving proposer and hybrid loop
6. Hybrid report (report.py) and full end-to-end run

In every phase, build only that phase, tell me how to test it, and wait
for my approval.
