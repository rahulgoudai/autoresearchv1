"""Central settings and constants for the Fashion-MNIST autoresearch project."""

from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
DOTENV_PATH = PROJECT_DIR / ".env"
DATA_DIR = PROJECT_DIR / "data"
SPLITS_PATH = DATA_DIR / "splits.json"
CONFIG_PATH = PROJECT_DIR / "config.json"
RESULTS_PATH = PROJECT_DIR / "results.csv"
CHECKPOINTS_DIR = PROJECT_DIR / "checkpoints"
API_USAGE_PATH = PROJECT_DIR / "api_usage.json"
PROGRESS_PLOT_PATH = PROJECT_DIR / "progress.png"
REPORT_PATH = PROJECT_DIR / "report.md"
HPO_RESULTS_PATH = PROJECT_DIR / "hpo_results.csv"
HPO_SUMMARY_PATH = PROJECT_DIR / "hpo_summary.json"
TRAIN_MODEL_PATH = PROJECT_DIR / "train_model.py"

# Fixed data split settings (from the 60,000-image official Fashion-MNIST training set)
TRAIN_SIZE = 10_000
VAL_SIZE = 10_000
SPLIT_SEED = 42
EVAL_BATCH_SIZE = 256

# Training and experiment loop settings
SEEDS = [1, 2, 3]
EPOCHS = 15
NUM_EXPERIMENTS = 10
MIN_IMPROVEMENT = 0.0

# Stage 1 (Optuna HPO) and Stage 2 (Code-Evolving LLM) settings
HPO_TRIALS = 25
TARGET_VAL_ACC = 91.5
NUM_LLM_EXPERIMENTS = 10
SUBPROCESS_TIMEOUT_SECONDS = 120
AUTORESEARCH_BRANCH = "autoresearch"

# Baseline config and allowed values for config.json
BASELINE_CONFIG = {
    "learning_rate": 0.001,
    "batch_size": 64,
    "optimizer": "adam",
    "num_filters": 16,
    "dropout": 0.0,
}

ALLOWED_CONFIG_VALUES = {
    "learning_rate": [0.0003, 0.001, 0.003, 0.01],
    "batch_size": [32, 64, 128, 256],
    "optimizer": ["adam", "adamw", "sgd"],
    "num_filters": [8, 16, 32, 64],
    "dropout": [0.0, 0.1, 0.25, 0.5],
}

# Gemini API rate limits and safety settings.
# Before running Phase 5 live tests or Phase 6, replace "FILL_IN" with your
# integer limits for your chosen GEMINI_MODEL (Requests/Min, Tokens/Min, Requests/Day).
RPM = 15
TPM = 250000
RPD = 500


MAX_API_RETRIES = 3
MAX_PROPOSAL_ATTEMPTS = 3
