import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.demo import run_once  # noqa: E402
from src.model_loader import DecodingConfig  # noqa: E402
from src.pipeline import run_task  # noqa: E402


class _BrokenModel:
    backend = "fake"

    def generate(self, messages, decoding):
        raise RuntimeError("model unavailable")


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.task = {
            "task_id": "sample-test",
            "split": "tune",
            "prompt": "Return 42 from solution().",
            "entry_point": "solution",
            "examples": [],
            "test_code": "assert solution() == 42\n",
            "reference_code": "def solution():\n    return 42\n",
        }

    def test_offline_pipeline_returns_complete_record(self):
        result = run_task(self.task, variant="B", offline=True)
        record = result.record
        self.assertEqual(record["backend"], "offline-fixture")
        self.assertTrue(record["syntax_valid"])
        self.assertTrue(record["test_passed"])
        self.assertIn(record["error_type"], (None, "none"))
        self.assertIn("def solution", result.code)
        for key in ("task_id", "revision", "decoding_config", "latency_s",
                    "exec_seconds", "generation"):
            self.assertIn(key, record)

    def test_generation_error_is_logged_without_crashing(self):
        result = run_task(self.task, variant="A", model=_BrokenModel(),
                          decoding=DecodingConfig())
        self.assertEqual(result.record["error_type"], "generation_error")
        self.assertFalse(result.record["test_passed"])
        self.assertIn("model unavailable", result.record["stderr"])

    def test_demo_run_once_offline(self):
        record, code, info = run_once(
            "Return 42 from solution().", "solution", "B",
            0.0, 1.0, 256, True, self.task["reference_code"], {},
        )
        self.assertTrue(record["test_passed"])
        self.assertIn("def solution", code)
        self.assertEqual(info["backend"], "offline-fixture")


if __name__ == "__main__":
    unittest.main()
