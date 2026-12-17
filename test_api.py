"""Mocked unit tests for Phase 5: Diagnostic code proposer, rate limits, retries, and safety."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import httpx
except ImportError:
    import httpx2 as httpx

from google.genai import _interactions_errors as interactions_errors
import google.genai._gaos.errors as gaos_errors
from google.genai._gaos.types.interactions.error import Error as GaosErrorBody

import proposer
import sandbox
import settings


class FakeClock:
    """Deterministic virtual clock whose sleep advances time instantaneously."""

    def __init__(self, start_ts=1_700_000_000.0, start_date="2026-12-16"):
        self.now = start_ts
        self.today = start_date
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def date(self):
        return self.today


def _make_interaction(payload_dict, total_tokens=250):
    return SimpleNamespace(
        status="completed",
        output_text=json.dumps(payload_dict),
        usage=SimpleNamespace(total_tokens=total_tokens),
    )


def _make_http_client_error(status_code, message="Rate limited", headers=None):
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1/interactions")
    resp = httpx.Response(status_code, request=req, headers=headers or {})
    data = SimpleNamespace(error=GaosErrorBody(message=message))
    return gaos_errors.CreateInteractionClientError(data=data, raw_response=resp, body=message)


def _make_interactions_status_error(status_code, message="Server error", headers=None):
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1/interactions")
    resp = httpx.Response(status_code, request=req, headers=headers or {})
    if status_code == 429:
        return interactions_errors.RateLimitError(
            message, response=resp, body={"error": {"message": message}}
        )
    return interactions_errors.InternalServerError(
        message, response=resp, body={"error": {"message": message}}
    )


class FakeInteractionsAPI:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, outcomes):
        self.interactions = FakeInteractionsAPI(outcomes)


SAMPLE_HPO_SUMMARY = {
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
    "param_importances": {"num_filters": 0.62, "dropout": 0.23, "learning_rate": 0.15},
    "param_importances_note": "computed",
    "top_3_trials": [
        {
            "trial_number": 5,
            "params": {**settings.BASELINE_CONFIG, "num_filters": 64, "dropout": 0.5},
            "train_acc": 95.7,
            "val_acc": 89.79,
            "train_val_gap": 5.91,
            "run_time_sec": 26.5,
        }
    ],
    "bottom_3_trials": [
        {
            "trial_number": 2,
            "params": {**settings.BASELINE_CONFIG, "optimizer": "sgd"},
            "train_acc": 84.0,
            "val_acc": 82.8,
            "train_val_gap": 1.2,
            "run_time_sec": 12.1,
        }
    ],
}


class TestRateLimitSettingsAndEnv(unittest.TestCase):
    def test_fill_in_limits_raise_clear_error(self):
        with self.assertRaises(ValueError) as ctx:
            proposer.validate_rate_limits("FILL_IN", 10000, 100)
        self.assertIn("FILL_IN", str(ctx.exception))
        self.assertIn("settings.py", str(ctx.exception))

        with patch.object(settings, "RPM", "FILL_IN"):
            with self.assertRaises(ValueError) as ctx2:
                proposer.validate_rate_limits()
            self.assertIn("FILL_IN", str(ctx2.exception))

        rpm, tpm, rpd = proposer.validate_rate_limits()
        self.assertGreater(rpm, 0)
        self.assertGreater(tpm, 0)
        self.assertGreater(rpd, 0)

    def test_reads_env_vars_and_errors_when_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_env = Path(tmp) / ".env"
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError) as ctx:
                    proposer.read_gemini_env(env_path=missing_env)
                self.assertIn("GEMINI_API_KEY", str(ctx.exception))
                self.assertIn("GEMINI_MODEL", str(ctx.exception))

            with patch.dict(
                os.environ,
                {"GEMINI_API_KEY": "super-secret-key", "GEMINI_MODEL": "gemini-3.5-flash-lite"},
                clear=True,
            ):
                key, model = proposer.read_gemini_env(env_path=missing_env)
                self.assertEqual(key, "super-secret-key")
                self.assertEqual(model, "gemini-3.5-flash-lite")

    def test_dotenv_loading_without_overwriting_real_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "# Comment line\n"
                "export GEMINI_API_KEY='dotenv-key'\n"
                'GEMINI_MODEL="gemini-3.5-flash-lite"\n'
                "OTHER_VAR=ignored\n",
                encoding="utf-8",
            )

            with patch.dict(os.environ, {}, clear=True):
                key, model = proposer.read_gemini_env(env_path=env_path)
                self.assertEqual(key, "dotenv-key")
                self.assertEqual(model, "gemini-3.5-flash-lite")
                self.assertNotIn("OTHER_VAR", os.environ)

            with patch.dict(os.environ, {"GEMINI_API_KEY": "real-env-key"}, clear=True):
                key, model = proposer.read_gemini_env(env_path=env_path)
                self.assertEqual(key, "real-env-key")
                self.assertEqual(model, "gemini-3.5-flash-lite")


class TestRateLimiter(unittest.TestCase):
    def test_waits_when_rpm_reached(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = FakeClock()
            limiter = proposer.RateLimiter(
                rpm=2,
                tpm=10_000,
                rpd=10,
                usage_path=Path(tmp) / "api_usage.json",
                time_fn=clock.time,
                sleep_fn=clock.sleep,
                date_fn=clock.date,
            )

            limiter.acquire(100)
            clock.now += 10.0
            limiter.acquire(100)
            limiter.acquire(100)

            self.assertEqual(len(clock.sleeps), 1)
            self.assertAlmostEqual(clock.sleeps[0], 50.0, places=3)

    def test_waits_when_tpm_reached_using_actual_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = FakeClock()
            limiter = proposer.RateLimiter(
                rpm=10,
                tpm=500,
                rpd=10,
                usage_path=Path(tmp) / "api_usage.json",
                time_fn=clock.time,
                sleep_fn=clock.sleep,
                date_fn=clock.date,
            )

            ev1 = limiter.acquire(100)
            limiter.record_actual_tokens(ev1, 450)
            clock.now += 15.0
            limiter.acquire(100)

            self.assertEqual(len(clock.sleeps), 1)
            self.assertAlmostEqual(clock.sleeps[0], 45.0, places=3)

    def test_stops_safely_at_rpd_and_persists_across_restarts(self):
        with tempfile.TemporaryDirectory() as tmp:
            usage_path = Path(tmp) / "api_usage.json"
            clock = FakeClock()

            limiter1 = proposer.RateLimiter(
                rpm=10,
                tpm=10_000,
                rpd=2,
                usage_path=usage_path,
                time_fn=clock.time,
                sleep_fn=clock.sleep,
                date_fn=clock.date,
            )
            limiter1.acquire(50)
            clock.now += 120.0

            limiter2 = proposer.RateLimiter(
                rpm=10,
                tpm=10_000,
                rpd=2,
                usage_path=usage_path,
                time_fn=clock.time,
                sleep_fn=clock.sleep,
                date_fn=clock.date,
            )
            self.assertEqual(limiter2.get_summary()["requests"], 1)
            limiter2.acquire(50)
            self.assertEqual(limiter2.get_summary()["requests"], 2)

            with self.assertRaises(proposer.DailyLimitReachedError):
                limiter2.acquire(50)

            clock.today = "2026-12-17"
            clock.now += 120.0
            limiter2.acquire(50)
            self.assertEqual(limiter2.get_summary()["requests"], 1)


class TestDiagnosticGeminiProposer(unittest.TestCase):
    def setUp(self):
        self.base_code = sandbox.render_train_model_from_config(settings.BASELINE_CONFIG)
        self.valid_evolved_code = self.base_code.replace(
            "nn.ReLU(),\n            nn.MaxPool2d(kernel_size=2),",
            "nn.BatchNorm2d(num_filters),\n            nn.ReLU(),\n            nn.MaxPool2d(kernel_size=2),",
            1,
        )

    def test_valid_4_key_code_proposal_and_usage_tracking(self):
        with tempfile.TemporaryDirectory() as tmp:
            usage_path = Path(tmp) / "api_usage.json"
            clock = FakeClock()
            limiter = proposer.RateLimiter(
                rpm=15,
                tpm=250_000,
                rpd=500,
                usage_path=usage_path,
                time_fn=clock.time,
                sleep_fn=clock.sleep,
                date_fn=clock.date,
            )
            client = FakeClient(
                [
                    _make_interaction(
                        {
                            "diagnosis": "Large +5.91 pp train_val_gap indicates overfitting without normalization.",
                            "strategy": "explore",
                            "hypothesis": "Adding BatchNorm2d stabilizes activations and improves generalization.",
                            "updated_code": self.valid_evolved_code,
                        },
                        total_tokens=410,
                    )
                ]
            )
            gemini = proposer.GeminiProposer(
                rate_limiter=limiter,
                client=client,
                model="gemini-3.5-flash-lite",
                api_key="TEST_SECRET_KEY_XYZ",
                sleep_fn=clock.sleep,
            )

            result = gemini.propose(
                self.base_code, SAMPLE_HPO_SUMMARY, [], expected_strategy="explore"
            )
            self.assertEqual(result["strategy"], "explore")
            self.assertIn("BatchNorm2d", result["updated_code"])

            sent = client.interactions.calls[0]
            self.assertEqual(sent["model"], "gemini-3.5-flash-lite")
            self.assertEqual(sent["store"], False)
            self.assertEqual(sent["response_format"]["type"], "text")
            self.assertEqual(sent["response_format"]["mime_type"], "application/json")
            schema_props = sent["response_format"]["schema"]["properties"]
            self.assertEqual(
                set(schema_props.keys()),
                {"diagnosis", "strategy", "hypothesis", "updated_code"},
            )

            summary = limiter.get_summary()
            self.assertEqual(summary["requests"], 1)
            self.assertEqual(summary["retries"], 0)
            self.assertEqual(summary["tokens"], 410)

    def test_real_client_disables_sdk_retries_with_default_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "GEMINI_API_KEY=dummy-key\nGEMINI_MODEL=gemini-3.5-flash-lite\n",
                encoding="utf-8",
            )
            limiter = proposer.RateLimiter(
                rpm=15,
                tpm=250_000,
                rpd=500,
                usage_path=Path(tmp) / "api_usage.json",
            )
            with patch.dict(os.environ, {}, clear=True):
                gemini = proposer.GeminiProposer(rate_limiter=limiter, env_path=env_path)
                sdk_cfg = gemini.client.interactions.sdk_configuration
                self.assertIsNone(sdk_cfg.timeout_ms)
                self.assertEqual(sdk_cfg.retry_config.max_retries, 0)

    def test_counts_retries_on_429_and_never_leaks_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            usage_path = Path(tmp) / "api_usage.json"
            clock = FakeClock()
            limiter = proposer.RateLimiter(
                rpm=15,
                tpm=250_000,
                rpd=500,
                usage_path=usage_path,
                time_fn=clock.time,
                sleep_fn=clock.sleep,
                date_fn=clock.date,
            )
            secret = "AIzaFAKE_SECRET_DO_NOT_LOG"
            err_429 = _make_http_client_error(429, message=f"Rate limit for {secret}")
            client = FakeClient(
                [
                    err_429,
                    _make_interaction(
                        {
                            "diagnosis": "Overfitting gap",
                            "strategy": "explore",
                            "hypothesis": "BatchNorm helps",
                            "updated_code": self.valid_evolved_code,
                        },
                        total_tokens=200,
                    ),
                ]
            )
            gemini = proposer.GeminiProposer(
                rate_limiter=limiter,
                client=client,
                model="gemini-3.5-flash-lite",
                api_key=secret,
                max_retries=2,
                sleep_fn=clock.sleep,
            )

            result = gemini.propose(
                self.base_code, SAMPLE_HPO_SUMMARY, [], expected_strategy="explore"
            )
            self.assertEqual(result["strategy"], "explore")
            summary = limiter.get_summary()
            self.assertEqual(summary["requests"], 2)
            self.assertEqual(summary["retries"], 1)

            self.assertNotIn(secret, usage_path.read_text(encoding="utf-8"))

            err_401 = _make_http_client_error(401, message=f"Bad api key {secret}")
            gemini_bad = proposer.GeminiProposer(
                rate_limiter=limiter,
                client=FakeClient([err_401]),
                model="gemini-3.5-flash-lite",
                api_key=secret,
                sleep_fn=clock.sleep,
            )
            with self.assertRaises(RuntimeError) as ctx:
                gemini_bad.propose(self.base_code, SAMPLE_HPO_SUMMARY, [], expected_strategy="explore")
            self.assertNotIn(secret, str(ctx.exception))
            self.assertIn("[REDACTED]", str(ctx.exception))

    def test_retries_interactions_503_and_connection_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            usage_path = Path(tmp) / "api_usage.json"
            clock = FakeClock()
            limiter = proposer.RateLimiter(
                rpm=15,
                tpm=250_000,
                rpd=500,
                usage_path=usage_path,
                time_fn=clock.time,
                sleep_fn=clock.sleep,
                date_fn=clock.date,
            )
            req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1/interactions")
            err_503 = _make_interactions_status_error(503, message="service_unavailable")
            err_conn = interactions_errors.APIConnectionError(message="Dropped", request=req)
            client = FakeClient(
                [
                    err_503,
                    err_conn,
                    _make_interaction(
                        {
                            "diagnosis": "Retry succeeded",
                            "strategy": "exploit",
                            "hypothesis": "BatchNorm improves stability",
                            "updated_code": self.valid_evolved_code,
                        },
                        total_tokens=180,
                    ),
                ]
            )
            gemini = proposer.GeminiProposer(
                rate_limiter=limiter,
                client=client,
                model="gemini-3.5-flash-lite",
                api_key="dummy",
                max_retries=2,
                sleep_fn=clock.sleep,
            )
            result = gemini.propose(
                self.base_code, SAMPLE_HPO_SUMMARY, [], expected_strategy="exploit"
            )
            self.assertEqual(result["strategy"], "exploit")
            summary = limiter.get_summary()
            self.assertEqual(summary["requests"], 3)
            self.assertEqual(summary["retries"], 2)

    def test_retries_transient_network_error_and_stops_when_exhausted(self):
        with tempfile.TemporaryDirectory() as tmp:
            usage_path = Path(tmp) / "api_usage.json"
            clock = FakeClock()
            limiter = proposer.RateLimiter(
                rpm=15,
                tpm=250_000,
                rpd=500,
                usage_path=usage_path,
                time_fn=clock.time,
                sleep_fn=clock.sleep,
                date_fn=clock.date,
            )
            net_err = httpx.ConnectError("Network down")
            gemini = proposer.GeminiProposer(
                rate_limiter=limiter,
                client=FakeClient([net_err, net_err]),
                model="gemini-3.5-flash-lite",
                api_key="dummy",
                max_retries=1,
                sleep_fn=clock.sleep,
            )
            with self.assertRaises(RuntimeError):
                gemini.propose(self.base_code, SAMPLE_HPO_SUMMARY, [], expected_strategy="explore")
            summary = limiter.get_summary()
            self.assertEqual(summary["requests"], 2)
            self.assertEqual(summary["retries"], 1)

    def test_rejects_noop_unsafe_wrong_strategy_and_malformed_code(self):
        # 1. No-op identical code
        with self.assertRaises(ValueError):
            proposer.validate_code_proposal(
                {
                    "diagnosis": "d",
                    "strategy": "explore",
                    "hypothesis": "h",
                    "updated_code": self.base_code,
                },
                self.base_code,
                expected_strategy="explore",
            )

        # 2. Unsafe AST import inside updated_code
        with self.assertRaises(ValueError):
            proposer.validate_code_proposal(
                {
                    "diagnosis": "d",
                    "strategy": "explore",
                    "hypothesis": "h",
                    "updated_code": "import os\n" + self.valid_evolved_code,
                },
                self.base_code,
                expected_strategy="explore",
            )

        # 3. Wrong strategy alternation
        with self.assertRaises(ValueError):
            proposer.validate_code_proposal(
                {
                    "diagnosis": "d",
                    "strategy": "exploit",
                    "hypothesis": "h",
                    "updated_code": self.valid_evolved_code,
                },
                self.base_code,
                expected_strategy="explore",
            )

        # 4. Malformed JSON
        with self.assertRaises(ValueError):
            proposer.parse_and_validate_code_proposal("{bad json", self.base_code)

        # 5. Normalizes accidental markdown fences or double-escaped single-line code
        fenced = "```python\n" + self.valid_evolved_code + "```"
        res_fenced = proposer.validate_code_proposal(
            {"diagnosis": "d", "strategy": "explore", "hypothesis": "h", "updated_code": fenced},
            self.base_code,
            expected_strategy="explore",
        )
        self.assertNotIn("```", res_fenced["updated_code"])

        double_escaped = self.valid_evolved_code.replace("\n", "\\n")
        res_unescaped = proposer.validate_code_proposal(
            {
                "diagnosis": "d",
                "strategy": "explore",
                "hypothesis": "h",
                "updated_code": double_escaped,
            },
            self.base_code,
            expected_strategy="explore",
        )
        self.assertIn("\n", res_unescaped["updated_code"])
        sandbox.validate_code_ast(res_unescaped["updated_code"])

    def test_contrastive_diagnostic_prompt_includes_optuna_diagnostics_and_stderr(self):
        history = [
            {
                "run_id": 1,
                "strategy": "explore",
                "diagnosis": "Overfitting gap",
                "hypothesis": "Add linear layer",
                "seed_1_train_acc": "95.10",
                "seed_1_val_acc": "88.50",
                "seed_1_gap": "+6.60",
                "seed_2_val_acc": "",
                "seed_3_val_acc": "",
                "avg_train_acc": "",
                "avg_val_acc": "",
                "avg_gap": "",
                "param_count": 300000,
                "epochs_completed": 15,
                "steps_completed": 2355,
                "status": "crashed",
                "stderr": "Traceback (most recent call last):\nRuntimeError: mat1 and mat2 shapes cannot be multiplied",
                "run_time_sec": "0.00",
            }
        ]
        prompt = proposer.build_diagnostic_prompt(
            self.base_code, SAMPLE_HPO_SUMMARY, history, expected_strategy="exploit"
        )
        self.assertIn("Optuna Parameter Importances", prompt)
        self.assertIn("Top-3 Stage 1 Trials", prompt)
        self.assertIn("Bottom-3 Stage 1 Trials", prompt)
        self.assertIn("train=95.10%, val=88.50%, gap=+6.60", prompt)
        self.assertIn("RuntimeError: mat1 and mat2 shapes cannot be multiplied", prompt)
        self.assertIn("Required Strategy For This Experiment: EXPLOIT", prompt)
        self.assertIn("ONLY train_loader (never val_loader)", prompt)


if __name__ == "__main__":
    unittest.main()
