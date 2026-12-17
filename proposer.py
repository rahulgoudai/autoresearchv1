"""Diagnostic code-evolving Gemini proposer, AST validation, rate limiter, and fake proposer."""

import argparse
from datetime import date
import json
import os
from pathlib import Path
import time
from typing import Literal

from google import genai
from google.genai import errors as genai_errors
from google.genai import _interactions_errors as interactions_errors
import google.genai._gaos.errors as gaos_errors
try:
    import httpx
except ImportError:
    import httpx2 as httpx
from pydantic import BaseModel, ConfigDict, Field

import sandbox
import settings

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class DailyLimitReachedError(Exception):
    """Raised when the daily API request limit (RPD) has been reached."""


class CodeProposalSchema(BaseModel):
    """Two-step structured JSON output enforced on Gemini Stage 2 proposals."""

    model_config = ConfigDict(extra="forbid")

    diagnosis: str = Field(
        description=(
            "Diagnostic summary of why previous runs plateaued or failed "
            "(for example overfitting vs. underfitting from train_val_gap, capacity bottleneck, or traceback root cause)."
        )
    )
    strategy: Literal["exploit", "explore"] = Field(
        description="Must match the requested strategy ('exploit' or 'explore') for this step."
    )
    hypothesis: str = Field(
        description="Specific testable hypothesis for why the code edit will improve 3-seed validation accuracy."
    )
    updated_code: str = Field(
        description=(
            "Complete, self-contained valid Python source code for train_model.py defining "
            "get_batch_size(), build_model(), and run_training(model, train_loader, seed, epochs, device)."
        )
    )


def _sanitize_text(text, secret):
    """Ensure API keys never leak into exception messages or logs."""
    message = str(text)
    if secret:
        message = message.replace(secret, "[REDACTED]")
    return message


def validate_rate_limits(rpm=None, tpm=None, rpd=None):
    """Verify RPM, TPM, and RPD in settings.py are positive integers."""
    if rpm is None:
        rpm = settings.RPM
    if tpm is None:
        tpm = settings.TPM
    if rpd is None:
        rpd = settings.RPD

    missing = []
    parsed = {}
    for name, raw in [("RPM", rpm), ("TPM", tpm), ("RPD", rpd)]:
        if isinstance(raw, str) and raw.strip().upper() == "FILL_IN":
            missing.append(name)
        elif isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            raise ValueError(
                f"{name} in settings.py must be a positive integer (got {raw!r})."
            )
        else:
            parsed[name] = raw

    if missing:
        joined = ", ".join(missing)
        raise ValueError(
            f"API rate limits are still set to 'FILL_IN' in settings.py ({joined}). "
            "Please edit settings.py and replace FILL_IN with positive integers for RPM, TPM, and RPD."
        )

    return parsed["RPM"], parsed["TPM"], parsed["RPD"]


def load_env_file(env_path=settings.DOTENV_PATH):
    """Load GEMINI_API_KEY and GEMINI_MODEL from .env without overwriting existing os.environ."""
    env_path = Path(env_path)
    if not env_path.is_file():
        return

    allowed_keys = {"GEMINI_API_KEY", "GEMINI_MODEL"}
    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]

            if key in allowed_keys and value and not os.environ.get(key, "").strip():
                os.environ[key] = value


def read_gemini_env(env_path=settings.DOTENV_PATH):
    """Read GEMINI_API_KEY and GEMINI_MODEL from env (loading .env fallback) without logging keys."""
    load_env_file(env_path)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", "").strip()
    missing = []
    if not api_key:
        missing.append("GEMINI_API_KEY")
    if not model:
        missing.append("GEMINI_MODEL")
    if missing:
        raise ValueError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Set GEMINI_API_KEY and GEMINI_MODEL in your shell or in .env before calling the Gemini API."
        )
    return api_key, model


def estimate_tokens(text):
    """Conservative local token estimate (~1 token per 4 chars, minimum 1)."""
    if not text:
        return 1
    return max(1, (len(text) + 3) // 4)


def extract_usage_tokens(interaction):
    """Read total_tokens from an Interaction's usage object if present."""
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return None
    if isinstance(usage, dict):
        total = usage.get("total_tokens")
    else:
        total = getattr(usage, "total_tokens", None)
    if isinstance(total, int) and not isinstance(total, bool) and total >= 0:
        return total
    return None


class RateLimiter:
    """Enforces RPM, TPM, and persistent daily RPD limits across restarts."""

    def __init__(
        self,
        rpm,
        tpm,
        rpd,
        usage_path=settings.API_USAGE_PATH,
        time_fn=time.time,
        sleep_fn=time.sleep,
        date_fn=None,
    ):
        self.rpm, self.tpm, self.rpd = validate_rate_limits(rpm, tpm, rpd)
        self.usage_path = Path(usage_path)
        self.time_fn = time_fn
        self.sleep_fn = sleep_fn
        self.date_fn = date_fn or (lambda: date.today().isoformat())
        self.state = self._load_state()

    def _empty_state(self, today_str):
        return {
            "date": today_str,
            "requests": 0,
            "retries": 0,
            "tokens": 0,
            "recent_events": [],
        }

    def _load_state(self):
        today_str = self.date_fn()
        if not self.usage_path.exists():
            return self._empty_state(today_str)

        with open(self.usage_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        recent = self._prune_events(raw.get("recent_events", []), self.time_fn())
        if raw.get("date") != today_str:
            state = self._empty_state(today_str)
            state["recent_events"] = recent
            return state

        return {
            "date": today_str,
            "requests": int(raw.get("requests", 0)),
            "retries": int(raw.get("retries", 0)),
            "tokens": int(raw.get("tokens", 0)),
            "recent_events": recent,
        }

    def _save_state(self):
        self.usage_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.usage_path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2)
            f.write("\n")

    def _prune_events(self, events, now):
        kept = []
        for ev in events:
            ts = ev.get("ts")
            tok = ev.get("tokens")
            if isinstance(ts, (int, float)) and isinstance(tok, int) and (now - ts) < 60.0:
                kept.append({"ts": float(ts), "tokens": int(tok)})
        kept.sort(key=lambda ev: ev["ts"])
        return kept

    def _roll_day_if_needed(self):
        today_str = self.date_fn()
        if self.state["date"] != today_str:
            recent = self.state.get("recent_events", [])
            self.state = self._empty_state(today_str)
            self.state["recent_events"] = recent
            self._save_state()

    def get_summary(self):
        """Return a copy of current daily usage stats."""
        self._roll_day_if_needed()
        return {
            "date": self.state["date"],
            "requests": self.state["requests"],
            "retries": self.state["retries"],
            "tokens": self.state["tokens"],
            "rpd_limit": self.rpd,
        }

    def acquire(self, estimated_tokens, is_retry=False):
        """Wait for RPM/TPM if needed, stop at RPD, and persist the request attempt."""
        estimated_tokens = max(1, int(estimated_tokens))

        while True:
            self._roll_day_if_needed()
            if self.state["requests"] >= self.rpd:
                raise DailyLimitReachedError(
                    f"Daily Gemini API limit reached ({self.state['requests']}/{self.rpd} "
                    f"requests on {self.state['date']}). Stopping safely."
                )

            now = self.time_fn()
            recent = self._prune_events(self.state["recent_events"], now)
            self.state["recent_events"] = recent

            tokens_in_window = sum(ev["tokens"] for ev in recent)
            if not recent and estimated_tokens > self.tpm:
                raise ValueError(
                    f"Single request estimate ({estimated_tokens} tokens) exceeds TPM limit ({self.tpm})."
                )

            rpm_blocked = len(recent) >= self.rpm
            tpm_blocked = bool(recent) and (tokens_in_window + estimated_tokens > self.tpm)
            if not rpm_blocked and not tpm_blocked:
                break

            oldest_ts = recent[0]["ts"]
            wait_sec = max((oldest_ts + 60.0) - now, 0.01)
            print(f"Per-minute Gemini limit reached; waiting {wait_sec:.2f}s...", flush=True)
            self.sleep_fn(wait_sec)

        event = {"ts": float(now), "tokens": estimated_tokens}
        self.state["recent_events"].append(event)
        self.state["requests"] += 1
        if is_retry:
            self.state["retries"] += 1
        self.state["tokens"] += estimated_tokens
        self._save_state()
        return event

    def record_actual_tokens(self, event, actual_tokens):
        """Update the recorded token count once the API returns real usage metadata."""
        if not isinstance(actual_tokens, int) or isinstance(actual_tokens, bool) or actual_tokens < 0:
            return
        delta = actual_tokens - event["tokens"]
        event["tokens"] = actual_tokens
        self.state["tokens"] = max(0, self.state["tokens"] + delta)
        self._save_state()


def _clean_single_line(text, field_name):
    if not isinstance(text, str):
        raise ValueError(f"Proposal '{field_name}' must be a string.")
    collapsed = " ".join(text.strip().splitlines()).strip()
    if not collapsed:
        raise ValueError(f"Proposal '{field_name}' cannot be empty.")
    return collapsed


def _normalize_candidate_code(raw_code):
    """Strip accidental markdown fences or double-escaped newlines if raw code has SyntaxError."""
    code = raw_code.strip()
    if code.startswith("```"):
        lines = code.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
            code = "\n".join(lines[1:-1]).strip()

    try:
        import ast
        ast.parse(code)
        return code.rstrip() + "\n"
    except SyntaxError:
        if "\n" not in code and "\\n" in code:
            unescaped = (
                code.replace("\\r\\n", "\n")
                .replace("\\n", "\n")
                .replace("\\t", "\t")
                .replace('\\"', '"')
                .replace("\\'", "'")
            )
            return unescaped.rstrip() + "\n"
        return code.rstrip() + "\n"


def validate_code_proposal(proposal, current_code, expected_strategy=None):
    """Validate 4-key code proposal, AST safety, non-noop edit, and strategy alternation."""
    if not isinstance(proposal, dict):
        raise ValueError("Code proposal must be a JSON object.")

    expected_keys = {"diagnosis", "strategy", "hypothesis", "updated_code"}
    actual_keys = set(proposal.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Proposal must contain exact keys {sorted(expected_keys)}. "
            f"Missing: {missing}, Extra: {extra}"
        )

    diagnosis = _clean_single_line(proposal["diagnosis"], "diagnosis")
    hypothesis = _clean_single_line(proposal["hypothesis"], "hypothesis")

    strategy = proposal["strategy"]
    if strategy not in ("exploit", "explore"):
        raise ValueError(f"Proposal 'strategy' must be 'exploit' or 'explore', got {strategy!r}.")
    if expected_strategy is not None and strategy != expected_strategy:
        raise ValueError(
            f"Proposal 'strategy' was {strategy!r}, expected {expected_strategy!r} for alternation."
        )

    updated_code = proposal["updated_code"]
    if not isinstance(updated_code, str) or not updated_code.strip():
        raise ValueError("Proposal 'updated_code' must be a non-empty Python source string.")

    normalized_new = _normalize_candidate_code(updated_code)
    normalized_cur = (current_code or "").rstrip() + "\n"
    if normalized_new == normalized_cur:
        raise ValueError("No-op proposal: 'updated_code' is identical to current train_model.py.")

    # Enforce strict AST allowlist + contract validation before touching disk or Git.
    sandbox.validate_code_ast(normalized_new)

    return {
        "diagnosis": diagnosis,
        "strategy": strategy,
        "hypothesis": hypothesis,
        "updated_code": normalized_new,
    }


def parse_and_validate_code_proposal(raw_text, current_code, expected_strategy=None):
    """Parse JSON proposal string and validate it with AST/safety rules."""
    if not isinstance(raw_text, str):
        raise ValueError("Proposal text must be a string.")
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON proposal: {exc}") from exc
    return validate_code_proposal(parsed, current_code, expected_strategy=expected_strategy)


def _format_trial_list(trials):
    if not trials:
        return "  - (none)"
    lines = []
    for t in trials:
        lines.append(
            f"  - trial {t.get('trial_number')}: params={json.dumps(t.get('params'))} | "
            f"train={t.get('train_acc')}% | val={t.get('val_acc')}% | "
            f"gap={t.get('train_val_gap')} pp | time={t.get('run_time_sec')}s"
        )
    return "\n".join(lines)


def _format_stage2_history(stage2_history):
    if not stage2_history:
        return "- (no Stage 2 experiments run yet)"
    lines = []
    for row in stage2_history:
        s1_train = row.get("seed_1_train_acc", "")
        s1_val = row.get("seed_1_val_acc", "")
        s1_gap = row.get("seed_1_gap", "")
        s2_val = row.get("seed_2_val_acc", "")
        s3_val = row.get("seed_3_val_acc", "")
        avg_val = row.get("avg_val_acc", "")
        avg_train = row.get("avg_train_acc", "")
        avg_gap = row.get("avg_gap", "")

        metrics_part = f"seed1(train={s1_train}%, val={s1_val}%, gap={s1_gap})"
        if s2_val != "" or s3_val != "":
            metrics_part += f", seed2_val={s2_val}%, seed3_val={s3_val}%"
        if avg_val != "":
            metrics_part += f", avg(train={avg_train}%, val={avg_val}%, gap={avg_gap})"

        line = (
            f"- run {row.get('run_id')} [{row.get('strategy')}]: status={row.get('status')} | "
            f"{metrics_part} | params={row.get('param_count')} | "
            f"epochs={row.get('epochs_completed')} steps={row.get('steps_completed')} "
            f"time={row.get('run_time_sec')}s\n"
            f"  diagnosis: {row.get('diagnosis')}\n"
            f"  hypothesis: {row.get('hypothesis')}"
        )
        stderr_full = row.get("stderr") or row.get("error_summary") or ""
        if stderr_full:
            tail = stderr_full[-1200:] if len(stderr_full) > 1200 else stderr_full
            line += f"\n  stderr_traceback:\n{tail}"
        lines.append(line)
    return "\n".join(lines)


def build_diagnostic_prompt(current_code, hpo_summary, stage2_history, expected_strategy):
    """Build the Contrastive Diagnostic Prompt with Optuna insights, diagnostics, and code."""
    baseline = hpo_summary.get("baseline", {})
    stage1 = hpo_summary.get("stage1_best", {})
    importances = hpo_summary.get("param_importances", {})
    top_3 = _format_trial_list(hpo_summary.get("top_3_trials", []))
    bottom_3 = _format_trial_list(hpo_summary.get("bottom_3_trials", []))
    history_block = _format_stage2_history(stage2_history)

    strategy_guidance = (
        "EXPLORE: Propose a bold structural/algorithmic improvement (such as BatchNorm2d, "
        "residual skip connections, global average pooling, a CosineAnnealingLR/OneCycleLR scheduler, "
        "weight decay, label smoothing, or batch-level Fashion-MNIST augmentation like random horizontal "
        "flip/crop/cutout inside run_training)."
        if expected_strategy == "explore"
        else "EXPLOIT: Refine and tune around the strongest working pattern from Stage 1 / prior "
        "accepted runs (adjust channel widths, regularization strength, LR schedule warmup/decay, "
        "or fix any bug/bottleneck seen in recent diagnostics)."
    )

    return (
        "Task: Evolve train_model.py to strictly improve 3-seed average validation accuracy on "
        "Fashion-MNIST (28x28 grayscale images, 10 classes, fixed 10,000 train / 10,000 val split, "
        f"{settings.EPOCHS} epochs per seed, seeds={settings.SEEDS}).\n\n"
        "Strict Acceptance & Screening Protocol:\n"
        f"- Stage 1 classical HPO plateaued at {stage1.get('avg_val_acc')}% vs. target {settings.TARGET_VAL_ACC}%.\n"
        "- Fast 1-seed screening: Seed 1 runs first; Seeds 2 & 3 run only if Seed 1 strictly beats current best.\n"
        f"- Ratchet rule: accepted only if 3-seed avg val_acc strictly beats current best (> {settings.MIN_IMPROVEMENT:.1f} pp).\n\n"
        "Stage 1 Optuna Contrastive Summary:\n"
        f"- Initial Baseline: train={baseline.get('avg_train_acc')}%, val={baseline.get('avg_val_acc')}%, "
        f"gap={baseline.get('avg_train_val_gap')} pp, params={baseline.get('param_count')}\n"
        f"- Stage 1 Best ({json.dumps(stage1.get('config'))}): train={stage1.get('avg_train_acc')}%, "
        f"val={stage1.get('avg_val_acc')}%, gap={stage1.get('avg_train_val_gap')} pp, params={stage1.get('param_count')}\n"
        f"- Optuna Parameter Importances: {json.dumps(importances)} ({hpo_summary.get('param_importances_note', '')})\n"
        f"- Top-3 Stage 1 Trials:\n{top_3}\n"
        f"- Bottom-3 Stage 1 Trials:\n{bottom_3}\n\n"
        "Stage 2 Execution Diagnostics (watch train_val_gap for overfitting vs. underfitting and stderr for crashes):\n"
        f"{history_block}\n\n"
        "Immutable Sandbox & Contract Rules for train_model.py:\n"
        "- Must be self-contained and define top-level: get_batch_size() -> int, build_model() -> nn.Module, "
        "and run_training(model, train_loader, seed, epochs, device) -> {'epochs_completed': ..., 'steps_completed': ...}.\n"
        "- run_training receives ONLY train_loader (never val_loader). Images in train_loader have shape (B, 1, 28, 28).\n"
        f"- Allowed imports ONLY: {sorted(sandbox.ALLOWED_IMPORTS)}.\n"
        "- Forbidden: os, sys, subprocess, file I/O (open/torch.load/torch.save), eval/exec/getattr/dunders.\n"
        f"- Subprocess timeout is {settings.SUBPROCESS_TIMEOUT_SECONDS}s per seed, so keep architecture fast on MPS/GPU/CPU.\n\n"
        f"Required Strategy For This Experiment: {expected_strategy.upper()}\n"
        f"{strategy_guidance}\n\n"
        f"Current best train_model.py:\n```python\n{current_code.rstrip()}\n```\n\n"
        "Return valid JSON with exact keys: diagnosis, strategy, hypothesis, updated_code. "
        "In updated_code, output plain valid Python source code directly inside the JSON string "
        "(no markdown code fences and no double-escaped newlines)."
    )


def _get_retry_status_and_delay(exc):
    """Return (is_retryable, status_code, retry_after_sec) for SDK/network exceptions."""
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int) or isinstance(status, bool):
        status = getattr(exc, "code", None)

    if isinstance(status, int) and not isinstance(status, bool):
        retry_after = None
        headers = getattr(exc, "headers", None)
        if headers is None and getattr(exc, "response", None) is not None:
            headers = getattr(exc.response, "headers", None)
        if headers is not None:
            raw_after = headers.get("retry-after")
            if raw_after is not None:
                try:
                    retry_after = float(raw_after)
                except ValueError:
                    retry_after = None
        return status in RETRYABLE_STATUS_CODES, status, retry_after

    if isinstance(
        exc,
        (
            interactions_errors.APIConnectionError,
            interactions_errors.APITimeoutError,
            httpx.HTTPError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True, None, None

    if isinstance(exc, genai_errors.ContinuationInterruptedError):
        return True, None, None

    return False, None, None


class FakeCodeProposer:
    """Offline Stage 2 code proposer for dry runs and loop unit tests."""

    def __init__(self):
        self.step = 0

    def propose(self, current_code, hpo_summary, stage2_history, expected_strategy="explore"):
        """Return a deterministic AST-valid train_model.py edit following expected_strategy."""
        self.step += 1
        if expected_strategy == "explore":
            updated = current_code.replace(
                "nn.ReLU(),\n            nn.MaxPool2d(kernel_size=2),",
                "nn.BatchNorm2d(num_filters),\n            nn.ReLU(),\n            nn.MaxPool2d(kernel_size=2),",
                1,
            )
            if updated == current_code:
                updated = current_code + f"\n# fake_explore_step_{self.step}\n"
            proposal = {
                "diagnosis": f"Fake diagnosis step {self.step}: train_val_gap shows capacity/norm room.",
                "strategy": "explore",
                "hypothesis": "Add BatchNorm2d to stabilize feature activations and reduce overfitting.",
                "updated_code": updated,
            }
        else:
            if "weight_decay" not in current_code:
                updated = current_code.replace(
                    "lr=0.001)",
                    "lr=0.001, weight_decay=1e-4)",
                    1,
                )
            else:
                updated = current_code + f"\n# fake_exploit_step_{self.step}\n"
            if updated == current_code:
                updated = current_code + f"\n# fake_exploit_step_{self.step}\n"
            proposal = {
                "diagnosis": f"Fake diagnosis step {self.step}: refine regularization around winner.",
                "strategy": "exploit",
                "hypothesis": "Add light weight_decay=1e-4 to tighten train-val generalization gap.",
                "updated_code": updated,
            }
        return validate_code_proposal(
            proposal, current_code, expected_strategy=expected_strategy
        )


class GeminiProposer:
    """Live Gemini API diagnostic code proposer with structured JSON, rate limits, and retries."""

    def __init__(
        self,
        rate_limiter=None,
        client=None,
        model=None,
        api_key=None,
        max_retries=settings.MAX_API_RETRIES,
        sleep_fn=time.sleep,
        env_path=settings.DOTENV_PATH,
    ):
        if rate_limiter is None:
            rate_limiter = RateLimiter(settings.RPM, settings.TPM, settings.RPD)
        self.rate_limiter = rate_limiter

        if client is None:
            env_key, env_model = read_gemini_env(env_path=env_path)
            self._api_key = api_key or env_key
            self.model = model or env_model
            self.client = genai.Client(
                api_key=self._api_key,
                http_options={"retry_options": {"attempts": 1}},
            )
        else:
            load_env_file(env_path)
            self._api_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
            self.model = model or os.environ.get("GEMINI_MODEL", "").strip()
            if not self.model:
                raise ValueError("Missing GEMINI_MODEL for GeminiProposer.")
            self.client = client

        self.max_retries = max_retries
        self.sleep_fn = sleep_fn

    def propose(self, current_code, hpo_summary, stage2_history, expected_strategy="explore"):
        """Call Gemini Interactions API for one validated AST-safe train_model.py evolution."""
        prompt = build_diagnostic_prompt(
            current_code, hpo_summary, stage2_history, expected_strategy=expected_strategy
        )
        system_instruction = (
            "You are an expert PyTorch researcher evolving train_model.py on Fashion-MNIST. "
            "Analyze train_val_gap and tracebacks carefully before editing code. "
            "Output only valid JSON matching the schema."
        )
        estimated = estimate_tokens(system_instruction + "\n" + prompt) + 512
        schema = CodeProposalSchema.model_json_schema()
        total_attempts = self.max_retries + 1

        last_exc = None
        for attempt in range(total_attempts):
            event = self.rate_limiter.acquire(estimated, is_retry=(attempt > 0))
            print(
                f"[Gemini] Calling {self.model} ({expected_strategy}, attempt {attempt + 1}/{total_attempts})...",
                flush=True,
            )
            call_start = time.monotonic()
            try:
                interaction = self.client.interactions.create(
                    model=self.model,
                    input=prompt,
                    system_instruction=system_instruction,
                    store=False,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                )
            except Exception as exc:
                last_exc = exc
                elapsed = time.monotonic() - call_start
                is_retryable, status_code, retry_after = _get_retry_status_and_delay(exc)
                if not is_retryable:
                    print(
                        f"[Gemini] Error after {elapsed:.2f}s (status={status_code})",
                        flush=True,
                    )
                    safe_msg = _sanitize_text(exc, self._api_key)
                    raise RuntimeError(
                        f"Gemini API request failed (status={status_code}): {safe_msg}"
                    ) from None

                if attempt >= self.max_retries:
                    print(
                        f"[Gemini] Failed after {elapsed:.2f}s (status={status_code})",
                        flush=True,
                    )
                    safe_msg = _sanitize_text(exc, self._api_key)
                    raise RuntimeError(
                        f"Gemini API request failed after {self.max_retries} retries "
                        f"(status={status_code}): {safe_msg}"
                    ) from None

                delay = (
                    retry_after
                    if (retry_after is not None and retry_after > 0)
                    else min(2.0 ** attempt, 16.0)
                )
                print(
                    f"[Gemini] Retryable error after {elapsed:.2f}s (status={status_code}); "
                    f"retrying in {delay:.1f}s...",
                    flush=True,
                )
                self.sleep_fn(delay)
                continue

            elapsed = time.monotonic() - call_start
            print(f"[Gemini] Received response in {elapsed:.2f}s", flush=True)

            actual_tokens = extract_usage_tokens(interaction)
            if actual_tokens is not None:
                self.rate_limiter.record_actual_tokens(event, actual_tokens)

            status = getattr(interaction, "status", "completed")
            if status in ("failed", "cancelled"):
                raise RuntimeError(f"Gemini interaction ended with status={status!r}.")

            raw_text = getattr(interaction, "output_text", None)
            return parse_and_validate_code_proposal(
                raw_text, current_code, expected_strategy=expected_strategy
            )

        safe_msg = _sanitize_text(last_exc, self._api_key)
        raise RuntimeError(f"Gemini API proposal failed: {safe_msg}")


def propose_code_change(
    current_code,
    hpo_summary,
    stage2_history,
    expected_strategy="explore",
    mode="fake",
    fake_proposer=None,
    gemini_proposer=None,
):
    """Return one validated Stage 2 code proposal using the requested proposer mode."""
    if mode == "fake":
        if fake_proposer is None:
            fake_proposer = FakeCodeProposer()
        return fake_proposer.propose(
            current_code, hpo_summary, stage2_history, expected_strategy=expected_strategy
        )
    if mode == "gemini":
        if gemini_proposer is None:
            gemini_proposer = GeminiProposer()
        return gemini_proposer.propose(
            current_code, hpo_summary, stage2_history, expected_strategy=expected_strategy
        )
    raise ValueError(f"Unknown proposer mode: {mode!r}")


def main():
    parser = argparse.ArgumentParser(description="Test Stage 2 diagnostic code proposal generation.")
    parser.add_argument(
        "--test-once",
        action="store_true",
        help="Make 1 live Gemini API code-evolution proposal call and validate its AST.",
    )
    args = parser.parse_args()

    if not args.test_once:
        parser.print_help()
        return

    current_code = (
        settings.TRAIN_MODEL_PATH.read_text(encoding="utf-8")
        if settings.TRAIN_MODEL_PATH.exists()
        else sandbox.render_train_model_from_config(settings.BASELINE_CONFIG)
    )
    if settings.HPO_SUMMARY_PATH.exists():
        hpo_summary = json.loads(settings.HPO_SUMMARY_PATH.read_text(encoding="utf-8"))
    else:
        hpo_summary = {
            "baseline": {
                "config": settings.BASELINE_CONFIG,
                "avg_train_acc": 93.8,
                "avg_val_acc": 88.93,
                "avg_train_val_gap": 4.87,
                "param_count": 206922,
            },
            "stage1_best": {
                "config": {**settings.BASELINE_CONFIG, "num_filters": 64, "dropout": 0.5},
                "avg_train_acc": 95.7,
                "avg_val_acc": 89.79,
                "avg_train_val_gap": 5.91,
                "param_count": 878730,
            },
            "param_importances": {"num_filters": 0.55, "dropout": 0.25, "learning_rate": 0.20},
            "param_importances_note": "smoke summary",
            "top_3_trials": [],
            "bottom_3_trials": [],
        }

    try:
        gemini = GeminiProposer()
        proposal = gemini.propose(
            current_code=current_code,
            hpo_summary=hpo_summary,
            stage2_history=[],
            expected_strategy="explore",
        )
    except (ValueError, DailyLimitReachedError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from None

    preview = {
        "diagnosis": proposal["diagnosis"],
        "strategy": proposal["strategy"],
        "hypothesis": proposal["hypothesis"],
        "updated_code_lines": len(proposal["updated_code"].splitlines()),
        "ast_valid": True,
    }
    print("Validated Gemini Stage 2 proposal:")
    print(json.dumps(preview, indent=2))
    print("Daily API usage:", json.dumps(gemini.rate_limiter.get_summary()))


if __name__ == "__main__":
    main()
