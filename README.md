# Fashion-MNIST Hybrid Autoresearch (`v2`)

This project tests whether a two-stage automated ML loop can improve a small PyTorch image classifier on its own. It uses PyTorch, Optuna, and the Google Gemini API.

We use Fashion-MNIST as a fast, repeatable testbed (`~15–30s` per training run on Apple Silicon MPS or GPU). Because each run finishes quickly, we can test real automated research safeguards without spending hours waiting for results.

![Hybrid Progress](progress.png)

---

## How the System Works

The pipeline keeps the dataset fixed (`10,000` training images and `10,000` validation images from the official training set, `SPLIT_SEED=42`, `0` overlap). The held-out `10,000`-image official test set stays untouched until the very end.

```text
Fixed 10k Train / 10k Val Split (SPLIT_SEED=42) ──► Official 10k Test Set (checked once at end)
                     │
                     ▼
Stage 1: Classical Tuning with Optuna (hpo.py)
  • Uses TPESampler(seed=42) and MedianPruner to stop weak trials early (25 trials, 15 epochs, Seed 1)
  • Tunes 5 values in config.json: learning_rate, batch_size, optimizer, num_filters, dropout
  • Finds which settings matter most and saves Top-3 vs. Bottom-3 trial stats
  • Evaluates the winner across 3 seeds [1, 2, 3]; skips Stage 2 if avg val >= TARGET_VAL_ACC (91.5%)
                     │
         Stage 1 reached 89.61% (< 91.5%)
                     ▼
Stage 2: Gemini Code Evolution Agent (proposer.py + loop.py + sandbox.py)
  • Alternates big new changes (explore) and small tweaks (exploit) in strict JSON:
    { diagnosis, strategy, hypothesis, updated_code }
  • Prompt shows Optuna importance scores, Top-3 vs. Bottom-3 trials, train/val overfitting gaps,
    parameter counts, and exact crash or timeout error messages
  • Safe AST check: blocks risky Python functions and imports, and checks that train_model.py
    keeps get_batch_size(), build_model(), and run_training()
  • Safe sandbox (eval_worker.py): runs each seed in a separate process under a 120s timeout,
    passes ONLY train_loader (never val_loader), and writes results to --metrics-out JSON
  • Two-step check + Git undo: tests Seed 1 first, checks all 3 seeds if Seed 1 improves,
    keeps only better versions on the autoresearch branch, and undoes failed edits
```

---

## Official Three-Stage Results

Every stage trained for `15` epochs per seed on Apple `mps`. At the end, [`report.py`](report.py) tested the saved baseline, Stage 1, and Stage 2 weights once on the official test set:

| Metric | Initial Baseline | Stage 1 Optuna Best | Stage 2 LLM Best (`ResNetCNN`) |
| :--- | :--- | :--- | :--- |
| **Model Class** | `SmallCNN` ([`model.py`](model.py)) | `SmallCNN` ([`model.py`](model.py)) | `ResNetCNN` ([`train_model.py`](train_model.py)) |
| **3-Seed Validation Avg** | **88.93%** | **89.61%** (+0.69 pp) | **91.57%** (+1.96 pp vs S1 / **+2.64 pp** total) |
| **Validation Seeds `[1, 2, 3]`** | `89.17%, 88.73%, 88.88%` | `89.71%, 89.89%, 89.24%` | `91.50%, 91.80%, 91.42%` |
| **Train Avg / Overfitting Gap** | `96.69%` (+7.76 pp) | `98.66%` (+9.05 pp) | `96.84%` (**+5.27 pp**) |
| **3-Seed Official Test Avg** | **88.33%** | **89.22%** (+0.89 pp) | **90.95%** (+1.73 pp vs S1 / **+2.62 pp** total) |
| **Official Test Seeds `[1, 2, 3]`** | `88.43%, 88.29%, 88.27%` | `89.24%, 89.40%, 89.02%` | `90.83%, 91.10%, 90.93%` |
| **Parameter Count** | `206,922` | `878,730` | `2,053,130` |

**Why Stage 1 hit a ceiling ([`hpo_summary.json`](hpo_summary.json)):**
- **Optuna sweep:** Out of `25` trials, `9` finished and `16` stopped early via `MedianPruner`. The best config was `learning_rate=0.001, batch_size=128, optimizer=adamw, num_filters=64, dropout=0.0`.
- **What mattered most:** `num_filters` (`0.3101`), `batch_size` (`0.2770`), `dropout` (`0.2770`), `learning_rate` (`0.0804`), and `optimizer` (`0.0553`).
- **Why it stopped improving:** Increasing filters from `16 → 64` pushed training accuracy to `98.66%`, so the model memorized training images too easily. The overfitting gap grew to `+9.05 pp`, and validation accuracy stopped at `89.61%`.

---

## What Gemini Changed and How the Safety Checks Worked

Gemini (`gemini-3.5-flash-lite`) saw that `+9.05 pp` overfitting gap in its feedback prompt and ran `10` Stage 2 experiments (`2/10` accepted onto the `autoresearch` branch):

1. **Commit `21af5fd` — Run 2 (`exploit`, `91.33%` 3-seed val):** Added `BatchNorm2d` layers after convolutions, switched to `AdamW(lr=0.002, weight_decay=1e-4)` with `CosineAnnealingLR`, and added `Dropout(0.15)` in the final classifier layers. This jumped validation accuracy by `+1.72 pp` over the best Stage 1 model.
2. **Commit `54390cb` — Run 5 (`explore`, `91.57%` 3-seed val):** Built `ResNetCNN` with `ResidualBlock` skip connections around both conv stages and added `CrossEntropyLoss(label_smoothing=0.1)`. This dropped the overfitting gap from **`+9.05 pp` down to `+5.27 pp`** and beat the `91.5%` target.

**Safety checks seen in action during the live run:**
- **Lucky Seed-1 run caught by 3-seed testing (Run 4):** A bigger `3.42M`-parameter model beat the best Seed 1 score (`91.40% > 91.39%`), so it moved to full 3-seed confirmation. Across Seeds `[1, 2, 3]`, it averaged only `91.12%` (`< 91.33%`), so the loop rejected it and undid the Git commit automatically.
- **Slow model stopped by timeout (Run 8):** An edit took longer than `SUBPROCESS_TIMEOUT_SECONDS = 120` on Seed 1. The safe sandbox killed the run, undid the commit, marked it as `crashed`, and sent the timeout error to Run 9 so Gemini would not repeat the mistake.
- **Cloud `503` recovery with `--resume-stage2`:** Before Run 2, `gemini-3.5-flash-lite` returned `503` busy errors across all `MAX_API_RETRIES = 3` retries. [`loop.py`](loop.py) logged the retries in `api_usage.json`, kept Stage 1 weights and Run 1 in [`results.csv`](results.csv), and restarted cleanly from Run 2 using `--resume-stage2`.

---

## Advantages

- **Saves API calls with classical tuning first:** Optuna searches the cheap numeric config space (`config.json`) offline before spending any Gemini API calls, and skips Stage 2 completely if Optuna already hits the `91.5%` target.
- **Strong safety and anti-leak rules:** Every LLM edit passes an AST import and builtin allowlist, runs inside a separate subprocess with a `120s` time limit, and only receives `train_loader` (never `val_loader`). Git automatically undoes rejected or crashed edits while keeping logs and `api_usage.json` safe.
- **Honest evaluation:** Every accepted model must improve the 3-seed average, and the final models run on the official test set only once at the very end in [`report.py`](report.py).

---

## Limitations and Why Experiments Fail

- **Short training window (`15` epochs):** Heavy data augmentations (Runs 3, 7, and 9) make each epoch harder to learn. Because the runs only had `15` epochs, those models did not finish learning in time, so they scored lower and got rejected.
- **Larger, slower models:** Because the loop only scores accuracy, the winning model grew about `10×` larger (`206K → 2.05M` parameters), and Run 8 became too slow and hit the `120s` timeout.
- **Single-seed screening noise:** Testing Seed 1 first saves time, but lucky or noisy runs can still slip past the screen—Run 4 beat the best score on Seed 1 (`91.40%`) before dropping across all 3 seeds (`91.12%`).
- **Cloud API issues:** Free or low-tier cloud endpoints can return `503` busy errors or hit daily rate limits, which is why this project tracks usage across restarts and supports `--resume-stage2`.
- **Full-file rewrites and small dataset limits:** Asking Gemini to return the full `train_model.py` file uses more tokens than small patches, and a `10,000`-image Fashion-MNIST split is still a small testbed compared to larger vision or language tasks.

---

## Future Improvements

- **Score accuracy together with speed and size:** Penalize slow run times or extra parameters so the agent discovers smaller, faster architectures instead of just scaling up weights.
- **Switch from full-file rewrites to small diffs:** Ask the LLM for small unified patches instead of rewriting all of `train_model.py` each step to save tokens and cut down syntax mistakes.
- **Add a local LLM fallback:** Fall back to a local model when cloud APIs return `503` errors or hit daily request limits, so longer runs can finish overnight without stopping.
- **Test harder datasets and parallel branches:** Run the same safe loop on tougher tasks (such as CIFAR-10/100 or small language models) and evaluate multiple candidate Git branches in parallel.

---

## Project Layout

| File | What It Does |
| :--- | :--- |
| [`settings.py`](settings.py) | Stores paths, fixed seeds, epochs, Stage 1/2 thresholds, and API rate limits |
| [`data.py`](data.py) | Creates the fixed `10k`/`10k` train/validation split (`splits.json`) and loads the official test set |
| [`model.py`](model.py) | Defines the starting `SmallCNN` model and picks `cuda`, `mps`, or `cpu` |
| [`train.py`](train.py) | Runs reproducible 3-seed training, checks config values, and measures the overfitting gap |
| [`hpo.py`](hpo.py) | Runs Stage 1 Optuna TPE tuning with `MedianPruner` and computes parameter importances |
| [`train_model.py`](train_model.py) | Editable Stage 2 file that defines `get_batch_size()`, `build_model()`, and `run_training()` |
| [`eval_worker.py`](eval_worker.py) | Separate worker script that passes only `train_loader` to `train_model.py` and writes `--metrics-out` JSON |
| [`sandbox.py`](sandbox.py) | Checks AST code safety, runs subprocess timeouts, and handles `autoresearch` Git commits/rollbacks |
| [`proposer.py`](proposer.py) | Calls Gemini for structured JSON code edits, loads `.env`, and enforces RPM/TPM/RPD limits |
| [`loop.py`](loop.py) | Runs the full Stage 1 → Stage 2 loop, plus `--fake` dry runs and `--resume-stage2` |
| [`report.py`](report.py) | Evaluates baseline, Stage 1, and Stage 2 weights on the test set and creates [`progress.png`](progress.png) and [`report.md`](report.md) |
| [`progress.png`](progress.png), [`report.md`](report.md), [`results.csv`](results.csv), [`hpo_results.csv`](hpo_results.csv), [`hpo_summary.json`](hpo_summary.json) | Saved results from the completed `v2` hybrid run |
| `test_*.py` | Offline unit test files ([`test_api.py`](test_api.py), [`test_loop.py`](test_loop.py), [`test_hpo.py`](test_hpo.py), [`test_sandbox.py`](test_sandbox.py), [`test_report.py`](test_report.py)) |

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

cp .env.example .env
# Add your GEMINI_API_KEY and GEMINI_MODEL to .env (this file stays gitignored)

# 1. Verify the fixed data splits (10k train / 10k val / 0 overlap / 10k test)
.venv/bin/python data.py

# 2. Run a fast offline simulation in fake_run/ (0 API calls)
.venv/bin/python loop.py --fake

# 3. Run the full hybrid loop (Stage 1 Optuna -> Stage 2 Gemini code evolution)
.venv/bin/python loop.py

# 4. Resume Stage 2 cleanly if a run stops on a 503 error or daily API limit
.venv/bin/python loop.py --resume-stage2

# 5. Evaluate saved checkpoints once on the official test set and build the report
.venv/bin/python report.py
```

---

## Running the Unit Tests

All `33` offline unit tests across the 5 test files use mock data or temporary folders, so they spend zero API quota and leave your Git history untouched:

```bash
.venv/bin/python -m unittest -v test_api.py test_loop.py test_hpo.py test_sandbox.py test_report.py
```
