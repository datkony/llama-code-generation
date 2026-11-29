#!/usr/bin/env python3
"""Code-generation demo: Gradio UI with a reusable CLI fallback.

The generated code is never executed in the main process: the test button goes
through ``src.evaluator.evaluate`` -> ``src.sandbox.run_tests``. Generation and
logging share ``src.pipeline.run_task`` with the smoke test and benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluator import evaluate  # noqa: E402
from src.logging_utils import append_jsonl, load_config  # noqa: E402
from src.model_loader import decoding_from_config, load_model  # noqa: E402
from src.pipeline import run_task  # noqa: E402

DEFAULT_TESTS = "assert solution() == 42\n"
DEFAULT_REFERENCE = "def solution():\n    return 42\n"

# Loading an 8B model is expensive; reuse the handle across UI interactions.
_MODEL_CACHE: dict[tuple, tuple] = {}


def get_model(config: dict, backend_override: str | None = None):
    """Return ``(model, info)``, loading once per (model, backend, dtype) key."""
    model_cfg = config.get("model", {})
    key = (
        model_cfg.get("model_id"),
        model_cfg.get("revision"),
        model_cfg.get("backend"),
        model_cfg.get("dtype"),
        bool(model_cfg.get("load_in_4bit")),
        backend_override or os.environ.get("MODEL_BACKEND"),
    )
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = load_model(config, backend_override=backend_override)
    return _MODEL_CACHE[key]


def run_once(
    description: str,
    entry_point: str,
    variant: str,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    offline: bool,
    reference_code: str,
    config: dict,
    tests: str | None = None,
    backend_override: str | None = None,
    log_path: str | Path | None = None,
) -> tuple[dict, str, dict]:
    """Run one demo request; return ``(record, code, model_info)``."""
    if not description.strip():
        raise ValueError("Mô tả bài toán đang trống.")

    task = {
        "task_id": "demo",
        "split": "tune",
        "prompt": description.strip(),
        "entry_point": entry_point or "solution",
        "examples": [],
        "test_code": tests or DEFAULT_TESTS,
        "reference_code": reference_code or DEFAULT_REFERENCE,
    }
    decoding = decoding_from_config(config)
    decoding.temperature = float(temperature)
    decoding.top_p = float(top_p)
    decoding.max_new_tokens = int(max_new_tokens)
    decoding.do_sample = bool(temperature > 0)

    model = None
    info: dict = {}
    if not offline:
        model, info = get_model(config, backend_override=backend_override)

    result = run_task(
        task,
        variant=variant,
        decoding=decoding,
        config=config,
        model=model,
        model_info=info,
        offline=offline,
    )
    if log_path:
        append_jsonl(log_path, result.record)
    return result.record, result.code, result.info


def build_ui(launch: bool = True, host: str = "127.0.0.1", port: int = 7860, share: bool = False):
    """Create (and optionally launch) the Gradio interface."""
    try:
        import gradio as gr
    except ImportError:
        print("Gradio chưa cài: chạy `pip install -r requirements.txt` hoặc dùng `--cli`.")
        return None

    config = load_config()

    def on_generate(description, entry, variant, temperature, top_p, max_tokens, offline, reference):
        if not description.strip():
            return "", "Lỗi: mô tả bài toán đang trống.", "", "Chưa sẵn sàng"
        try:
            record, code, info = run_once(
                description, entry, variant, temperature, top_p, int(max_tokens),
                offline, reference, config,
            )
            display = {
                "model_id": record["model_id"],
                "revision": record["revision"],
                "backend": record["backend"],
                "prompt_variant": record["prompt_variant"],
                "latency_s": record["latency_s"],
                "test_passed": record["test_passed"],
                "dtype": info.get("dtype"),
                "device": info.get("device"),
            }
            return code, json.dumps(display, ensure_ascii=False, indent=2), code, "Sẵn sàng"
        except Exception as exc:
            return "", f"Lỗi: {exc}", "", "Lỗi"

    def on_test(code, tests, entry):
        if not code.strip():
            return "Chưa có mã để test."
        task = {"test_code": tests or DEFAULT_TESTS, "entry_point": entry or "solution"}
        return json.dumps(evaluate(code, task, config), ensure_ascii=False, indent=2)

    with gr.Blocks(title="Llama Code Generation Demo") as demo:
        gr.Markdown(
            "# Llama sinh mã Python + kiểm thử trong sandbox\n"
            "Mã sinh ra **không** chạy trong tiến trình chính. "
            "Xem [hướng dẫn](../docs/demo_guide.md) để chạy trên GPU hoặc chế độ offline."
        )
        description = gr.Textbox(
            label="Mô tả bài toán", lines=3,
            value="Return 42 from a function named solution.",
        )
        entry = gr.Textbox(label="Tên hàm (entry point)", value="solution")
        tests = gr.Textbox(label="Unit tests (assert ...)", lines=3, value=DEFAULT_TESTS)
        with gr.Row():
            variant = gr.Dropdown(["A", "B"], value="B", label="Prompt")
            temperature = gr.Slider(0.0, 1.0, value=0.0, step=0.1, label="Temperature")
            top_p = gr.Slider(0.1, 1.0, value=1.0, step=0.1, label="Top-p")
            max_tokens = gr.Slider(32, 512, value=256, step=32, label="Max new tokens")
        offline = gr.Checkbox(value=False, label="Offline fixture (không gọi model, không báo cáo số liệu)")
        reference = gr.Textbox(label="Reference code (chỉ dùng khi Offline)", lines=3, value=DEFAULT_REFERENCE)
        status = gr.Textbox(label="Trạng thái", value="Chưa nạp model", interactive=False)
        generate_btn = gr.Button("Sinh mã")
        code_out = gr.Code(label="Mã được sinh", language="python", lines=12)
        info_out = gr.Textbox(label="Thông tin cấu hình", lines=6)
        state = gr.State("")
        test_btn = gr.Button("Chạy test trong sandbox")
        test_out = gr.Textbox(label="Kết quả test", lines=8)

        generate_btn.click(
            on_generate,
            [description, entry, variant, temperature, top_p, max_tokens, offline, reference],
            [code_out, info_out, state, status],
        )
        test_btn.click(on_test, [state, tests, entry], [test_out])

    if launch:
        demo.launch(server_name=host, server_port=port, share=share)
    return demo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", action="store_true", help="chạy không cần Gradio")
    parser.add_argument("--check-ui", action="store_true", help="chỉ kiểm tra tạo giao diện, không mở server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--description", default="Return 42 from a function named solution.")
    parser.add_argument("--entry", default="solution")
    parser.add_argument("--tests", default=DEFAULT_TESTS)
    parser.add_argument("--variant", default="B", choices=["A", "B"])
    parser.add_argument("--backend", choices=["auto", "endpoint", "local"], default=None)
    parser.add_argument("--offline", action="store_true", help="dùng reference_code làm output giả")
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--log", default=None, help="ghi record vào file JSONL này")
    args = parser.parse_args()

    config = load_config()
    if args.cli:
        try:
            record, code, info = run_once(
                args.description, args.entry, args.variant, args.temperature, args.top_p,
                args.max_tokens, args.offline, args.reference, config,
                tests=args.tests, backend_override=args.backend,
                log_path=Path(args.log) if args.log else None,
            )
        except (RuntimeError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"record": record, "generated_code": code, "model_info": info},
                         ensure_ascii=False, indent=2))
        return 0 if record["syntax_valid"] and record["test_passed"] else 1

    if args.check_ui:
        ui = build_ui(launch=False, host=args.host, port=args.port, share=args.share)
        print("UI_OK" if ui is not None else "UI_UNAVAILABLE")
        return 0 if ui is not None else 2

    build_ui(launch=True, host=args.host, port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
