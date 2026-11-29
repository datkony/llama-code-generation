"""End-to-end pipeline shared by the demo, smoke test and benchmark.

One call covers: prompt -> generation -> code extraction -> syntax check ->
sandbox unit tests -> JSONL-ready record. Offline mode uses ``reference_code``
only to validate the pipeline; its numbers are never reported as results.
"""

from __future__ import annotations

from dataclasses import dataclass

from .code_extractor import extract_code
from .evaluator import evaluate
from .generator import generate_code
from .model_loader import DecodingConfig, load_model
from .prompt_builder import build_messages


@dataclass
class PipelineResult:
    """Everything a caller needs to display or log a single task run."""

    record: dict
    code: str
    text: str
    info: dict


def offline_output(task: dict) -> str:
    """Return a fenced fake output used only for pipeline validation."""
    return "```python\n" + (task.get("reference_code") or "") + "\n```"


def _error_score(exc: Exception) -> dict:
    message = str(exc)[:2000]
    return {
        "syntax_valid": False,
        "syntax_message": message[:500],
        "test_passed": False,
        "error_type": "generation_error",
        "exec_seconds": 0.0,
        "stdout": "",
        "stderr": message,
    }


def run_task(
    task: dict,
    variant: str = "B",
    decoding: DecodingConfig | None = None,
    config: dict | None = None,
    model=None,
    model_info: dict | None = None,
    offline: bool = False,
    backend_override: str | None = None,
) -> PipelineResult:
    """Run one (task, prompt variant) pair and return a log-ready record."""
    config = config or {}
    decoding = decoding or DecodingConfig()
    info: dict = dict(model_info or {})

    latency = 0.0
    n_new_tokens = None
    text = ""
    score: dict | None = None

    if offline:
        info = {"backend": "offline-fixture", "model_id": "reference_code", "provider": None}
        text = offline_output(task)
    else:
        if model is None:
            model, loaded_info = load_model(config, backend_override=backend_override)
            info.update(loaded_info)
        messages = build_messages(task, variant)
        try:
            result = generate_code(model, messages, decoding)
            text = result.text
            latency = result.latency_s
            n_new_tokens = result.n_new_tokens
            info.update(result.info)
        except Exception as exc:  # keep the run going and log the failure
            score = _error_score(exc)

    code = extract_code(text)
    if score is None:
        score = evaluate(code, task, config)

    record = {
        "task_id": task.get("task_id", "demo"),
        "split": task.get("split"),
        "prompt_variant": variant.upper(),
        "model_id": info.get("model_id"),
        "revision": config.get("model", {}).get("revision"),
        "backend": info.get("backend"),
        "provider": info.get("provider"),
        "decoding_config": vars(decoding),
        "latency_s": latency,
        "n_new_tokens": n_new_tokens,
        "syntax_valid": bool(score["syntax_valid"]),
        "syntax_message": score.get("syntax_message"),
        "test_passed": bool(score["test_passed"]),
        "error_type": score["error_type"],
        "exec_seconds": score["exec_seconds"],
        "stderr": score["stderr"],
        "generation": text[:4000],
    }
    return PipelineResult(record=record, code=code, text=text, info=info)
