#!/usr/bin/env python3
"""Code-generation demo: a focused Gradio UI with a reusable CLI fallback.

The UI exposes four areas only: a prompt, a computation log, the generated
Python code, and a sandbox panel for running that code. Generated code is never
executed in the main process; the sandbox button goes through
``src.sandbox.run_tests``. Generation and the CLI share ``src.pipeline``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.code_extractor import check_syntax, extract_code  # noqa: E402
from src.generator import generate_code  # noqa: E402
from src.logging_utils import append_jsonl, load_config  # noqa: E402
from src.model_loader import decoding_from_config, load_model  # noqa: E402
from src.pipeline import run_task  # noqa: E402
from src.prompt_builder import build_messages  # noqa: E402
from src.sandbox import run_tests  # noqa: E402

DEFAULT_TESTS = "assert solution() == 42\n"
DEFAULT_REFERENCE = "def solution():\n    return 42\n"

READY_LOG = (
    "Llama Code Studio\n"
    "Sẵn sàng. Nhập prompt rồi nhấn Enter hoặc nút Sinh mã để bắt đầu.\n"
)

# Loading an 8B model is expensive; reuse the handle across UI interactions.
_MODEL_CACHE: dict[tuple, tuple] = {}

# ---------------------------------------------------------------------------
# Prompt validation
# ---------------------------------------------------------------------------

_CODE_LIKE = re.compile(
    r"```|^\s*(?:async\s+def|def|class|import|from)\b|\b(?:print|return)\s*\(",
    re.IGNORECASE | re.MULTILINE,
)
_ARTIFACT = re.compile(
    r"\b(?:hàm|function|class|lớp|chương\s+trình|program|script|đoạn\s+mã|"
    r"code|thuật\s+toán|algorithm|lập\s+trình|module|mô-đun|api|regex|json|"
    r"csv|cấu\s+trúc\s+dữ\s+liệu)\b",
    re.IGNORECASE,
)
_PYTHON = re.compile(r"\bpython\b", re.IGNORECASE)
_ACTION = re.compile(
    r"\b(?:viết|tạo|sinh|lập\s+trình|cài\s+đặt|xây\s+dựng|làm|code|implement|"
    r"write|generate|build|tính|compute|calculate|solve|kiểm\s+tra|check|"
    r"sắp\s+xếp|sort|tìm|search|đếm|count|in\s+(?:ra|bảng|dãy|chuỗi|kết\s+quả|số|mảng)|"
    r"print|đọc|read|ghi|parse|"
    r"convert|chuyển\s+đổi|format|validate|trả\s+về|return|đảo|reverse|tách|"
    r"split|gộp|merge|lọc|filter|thêm|xóa|cập\s+nhật|update|hiển\s+thị|"
    r"display|show|vẽ|plot|mô\s+phỏng|simulate|mã\s+hóa|encode|giải\s+mã|"
    r"decode|so\s+khớp|match)\b",
    re.IGNORECASE,
)
_DATA_OBJECT = re.compile(
    r"\b(?:số|number|integer|float|string|chuỗi|list|mảng|array|dict|"
    r"dictionary|set|tuple|file|tệp|json|csv|regex|dữ\s+liệu|data|tổng|sum|"
    r"trung\s+bình|average|fibonacci|nguyên\s+tố|prime|giai\s+thừa|factorial|"
    r"phương\s+trình|equation|ma\s+trận|matrix|đồ\s+thị|graph|web|trang\s+web|"
    r"ứng\s+dụng|app|game|trò\s+chơi|bài\s+toán|problem|hello\s+world|"
    r"bảng\s+cửu\s+chương)\b",
    re.IGNORECASE,
)
_NON_CODE = re.compile(
    r"\b(?:bài\s+thơ|thơ|poem|báo\s+cáo|report|email|thư|letter|luận\s+văn|"
    r"tiểu\s+luận|đơn\s+xin|kế\s+hoạch|story|câu\s+chuyện|đoạn\s+văn|dịch|"
    r"translate|tóm\s+tắt|summary)\b",
    re.IGNORECASE,
)
_EXPLAIN = re.compile(
    r"\b(?:giải\s+thích|explain|định\s+nghĩa|define|so\s+sánh|compare|"
    r"tại\s+sao|why|như\s+thế\s+nào|làm\s+sao)\b",
    re.IGNORECASE,
)
_GREETING = re.compile(
    r"^(?:hi|hello|hey|chào|xin\s+chào|chào\s+bạn|bạn\s+khỏe\s+không|"
    r"bạn\s+là\s+ai|bạn\s+tên\s+gì|thanks|cảm\s+ơn|ok|oke)\s*[!.?]*$",
    re.IGNORECASE,
)
_MATH_EXPR = re.compile(r"\d+\s*[-+*/%]\s*\d+")


def validate_code_prompt(prompt: str) -> str | None:
    """Return a user-facing error when ``prompt`` is not a code request.

    The check is intentionally conservative: it rejects empty, meaningless,
    greeting-like and clearly non-programming prompts before any model call.
    """
    text = unicodedata.normalize("NFC", prompt or "").strip()
    if not text:
        return "Bạn chưa nhập prompt. Hãy mô tả hàm hoặc chương trình Python cần sinh."

    compact = re.sub(r"\s+", " ", text)
    if _GREETING.fullmatch(compact):
        return (
            "Prompt này là lời chào, chưa phải yêu cầu sinh mã. "
            "Hãy mô tả hàm/chương trình Python bạn muốn tạo."
        )

    if len(text) < 8 or not any(ch.isalpha() for ch in text):
        return (
            "Prompt quá ngắn hoặc không có nội dung rõ ràng. "
            "Hãy mô tả cụ thể hàm/chương trình Python cần sinh."
        )

    has_action = bool(_ACTION.search(text))
    has_artifact = bool(_ARTIFACT.search(text))
    has_python = bool(_PYTHON.search(text))
    has_object = bool(_DATA_OBJECT.search(text))

    if _NON_CODE.search(text) and not has_artifact:
        return (
            "Prompt này có vẻ không yêu cầu sinh mã. "
            "Hãy nêu rõ hàm/chương trình Python cần tạo."
        )

    if _CODE_LIKE.search(text):
        return None

    if _EXPLAIN.search(text) and not has_action:
        return (
            "Prompt này có vẻ yêu cầu giải thích chứ không phải sinh mã. "
            "Hãy mô tả hàm/chương trình Python cần tạo."
        )

    if has_action and (has_artifact or has_python or has_object):
        return None
    if (has_artifact or has_python) and has_object:
        return None
    if has_artifact and has_python:
        return None
    if has_action and _MATH_EXPR.search(text):
        return None

    return (
        "Prompt chưa đủ rõ để sinh mã. Hãy mô tả cụ thể, ví dụ: "
        "“Viết hàm Python tính tổng hai số nguyên” hoặc "
        "“Tạo script Python kiểm tra số nguyên tố”."
    )


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _short(value: object, limit: int = 700) -> str:
    text = str(value or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def _stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _resolve_backend(config: dict, backend_override: str | None) -> tuple[str, str]:
    """Return the effective backend and where it came from."""
    if backend_override:
        return backend_override.lower(), "--backend"
    env_backend = os.environ.get("MODEL_BACKEND")
    if env_backend:
        return env_backend.lower(), "biến môi trường MODEL_BACKEND"
    configured = config.get("model", {}).get("backend") or "auto"
    return str(configured).lower(), "configs/experiment.yaml"


def _runtime_diagnostics(config: dict, backend_override: str | None) -> tuple[str, bool]:
    """Describe the current Python process and return ``(text, cuda_available)``."""
    torch_version = "chưa cài"
    cuda = False
    gpu = None
    try:
        import torch

        torch_version = torch.__version__
        cuda = bool(torch.cuda.is_available())
        if cuda:
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass

    backend, source = _resolve_backend(config, backend_override)
    device = f"cuda ({gpu})" if cuda else "cpu"
    token_ready = any(
        os.environ.get(name)
        for name in ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HUGGING_FACE_HUB_TOKEN")
    )
    summary = (
        f"python={sys.version.split()[0]} | torch={torch_version} | device={device} | "
        f"backend={backend} (nguồn: {source}) | hf_token={'có' if token_ready else 'không'}"
    )
    return summary, cuda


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


# ---------------------------------------------------------------------------
# Gradio interface
# ---------------------------------------------------------------------------

_CSS = """
:root {
    --lcg-ink: #0f172a;
    --lcg-muted: #64748b;
    --lcg-line: #e2e8f0;
    --lcg-primary: #4f46e5;
}

body {
    background:
        radial-gradient(circle at 8% 0%, rgba(99, 102, 241, .10), transparent 32rem),
        radial-gradient(circle at 92% 12%, rgba(14, 165, 233, .08), transparent 30rem),
        #f8fafc;
}

.gradio-container {
    width: 100% !important;
    max-width: 1440px !important;
    margin: 0 auto !important;
    padding: 26px 28px 46px !important;
    font-family: "Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif !important;
}

.lcg-hero {
    position: relative;
    overflow: hidden;
    border-radius: 22px;
    padding: 30px 34px;
    margin-bottom: 18px;
    color: #fff;
    background:
        radial-gradient(circle at 88% 20%, rgba(129, 140, 248, .55), transparent 18rem),
        linear-gradient(135deg, #0b1120 0%, #1e1b4b 54%, #4338ca 100%);
    box-shadow: 0 24px 55px -30px rgba(49, 46, 129, .75);
}

.lcg-eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .16em;
    text-transform: uppercase;
    color: #a5b4fc;
}

.lcg-hero h1 {
    margin: 8px 0 9px;
    font-size: clamp(28px, 3.2vw, 42px);
    line-height: 1.08;
    letter-spacing: -.035em;
}

.lcg-hero p {
    max-width: 780px;
    margin: 0;
    color: #c7d2fe;
    font-size: 15px;
    line-height: 1.6;
}

.lcg-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 18px;
}

.lcg-badge {
    display: inline-flex;
    align-items: center;
    padding: 5px 10px;
    border: 1px solid rgba(255, 255, 255, .16);
    border-radius: 999px;
    background: rgba(255, 255, 255, .10);
    color: #e0e7ff;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: .02em;
}

.lcg-badge-offline {
    border-color: rgba(251, 191, 36, .45);
    background: rgba(251, 191, 36, .16);
    color: #fde68a;
}

.lcg-card {
    border: 1px solid var(--lcg-line) !important;
    border-radius: 18px !important;
    padding: 18px !important;
    background: rgba(255, 255, 255, .94) !important;
    box-shadow: 0 14px 36px -26px rgba(15, 23, 42, .35) !important;
}

.lcg-prompt {
    margin-bottom: 18px;
}

.lcg-prompt textarea,
.lcg-prompt input {
    min-height: 88px !important;
    height: 88px !important;
    font-size: 15px !important;
    line-height: 1.6 !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
}

.lcg-log textarea,
.lcg-sandbox-result textarea {
    font-family: "JetBrains Mono", Consolas, "Cascadia Code", monospace !important;
    font-size: 12.5px !important;
    line-height: 1.55 !important;
    border-radius: 12px !important;
    background: #0b1120 !important;
    color: #dbeafe !important;
    caret-color: #a5b4fc !important;
}

.lcg-log label,
.lcg-sandbox-result label {
    color: #334155 !important;
    font-weight: 600 !important;
}

.lcg-code .cm-editor {
    min-height: 430px !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}

.lcg-code .cm-scroller {
    min-height: 430px !important;
}

.lcg-sandbox {
    margin-top: 18px;
}

.lcg-sandbox-title h3 {
    margin: 0 0 2px !important;
    color: var(--lcg-ink);
    font-size: 17px !important;
    letter-spacing: -.01em;
}

.lcg-sandbox-title p {
    margin: 0 !important;
    color: var(--lcg-muted);
    font-size: 12.5px;
}

.lcg-tests textarea {
    font-family: "JetBrains Mono", Consolas, monospace !important;
    font-size: 12.5px !important;
}

.lcg-run {
    min-height: 48px !important;
    border-radius: 12px !important;
    font-weight: 650 !important;
}

@media (max-width: 900px) {
    .gradio-container { padding: 16px 14px 32px !important; }
    .lcg-hero { padding: 24px 22px; border-radius: 18px; }
    .lcg-card { padding: 14px !important; }
}
"""

# Gradio swallows Enter inside a multi-line textbox, so bind a capture listener
# that submits on Enter and inserts a newline on Shift+Enter.
_PROMPT_ENTER_JS = r"""
() => {
  const bind = () => {
    const box = document.querySelector('#lcg-prompt textarea, #lcg-prompt input');
    const button = document.querySelector('#lcg-prompt button');
    if (!box || !button) return false;
    if (box.dataset.lcgEnter === '1') return true;
    box.dataset.lcgEnter = '1';
    box.addEventListener('keydown', (event) => {
      if (event.key !== 'Enter' || event.isComposing) return;
      if (event.shiftKey && box.tagName === 'TEXTAREA') {
        event.preventDefault();
        event.stopImmediatePropagation();
        const start = box.selectionStart ?? box.value.length;
        const end = box.selectionEnd ?? start;
        box.value = box.value.slice(0, start) + '\n' + box.value.slice(end);
        box.selectionStart = start + 1;
        box.selectionEnd = start + 1;
        box.dispatchEvent(new Event('input', { bubbles: true }));
        return;
      }
      event.preventDefault();
      event.stopImmediatePropagation();
      button.click();
    }, true);
    return true;
  };
  if (bind()) return;
  const timer = setInterval(() => { if (bind()) clearInterval(timer); }, 250);
  setTimeout(() => clearInterval(timer), 20000);
}
"""


def build_ui(
    launch: bool = True,
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
    offline: bool = False,
    backend_override: str | None = None,
):
    """Create (and optionally launch) the focused Gradio interface."""
    try:
        import gradio as gr
    except ImportError:
        print("Gradio chưa cài: chạy `pip install -r requirements.txt` hoặc dùng `--cli`.")
        return None

    config = load_config()
    sandbox_cfg = config.get("sandbox", {})
    timeout_s = float(sandbox_cfg.get("timeout_s", 5))
    memory_mb = int(sandbox_cfg.get("memory_mb", 512))
    decoding = decoding_from_config(config)

    def on_generate(prompt_text):
        logs: list[str] = []

        def add(icon: str, message: str) -> None:
            logs.append(f"[{_stamp()}] {icon} {message}")

        def snapshot(code_value: str = "", sandbox_value: str = ""):
            return "\n".join(logs), code_value, sandbox_value

        add("•", "Bắt đầu phiên sinh mã.")
        error = validate_code_prompt(prompt_text)
        if error:
            add("✗", error)
            yield snapshot()
            return

        description = unicodedata.normalize("NFC", prompt_text).strip()
        add("✓", f"Prompt hợp lệ ({len(description)} ký tự).")
        yield snapshot()

        task = {
            "task_id": "demo-ui",
            "split": "tune",
            "prompt": description,
            "entry_point": "solution",
            "examples": [],
            "test_code": DEFAULT_TESTS,
            "reference_code": DEFAULT_REFERENCE,
        }

        add("→", "Dựng prompt theo mẫu B (structured).")
        try:
            messages = build_messages(task, "B")
        except Exception as exc:
            add("✗", f"Không dựng được prompt: {_short(exc)}")
            yield snapshot()
            return
        add("✓", f"Đã dựng {len(messages)} lượt hội thoại.")
        yield snapshot()

        if offline:
            add("!", "Chế độ offline: dùng reference_code làm đầu ra giả, không gọi mô hình.")
            text = "```python\n" + DEFAULT_REFERENCE + "\n```"
            latency = 0.0
            n_new = None
            info = {
                "backend": "offline-fixture",
                "model_id": "reference_code",
                "provider": None,
            }
            add("✓", "Đã tạo đầu ra mẫu để kiểm tra giao diện.")
            yield snapshot()
        else:
            runtime, cuda = _runtime_diagnostics(config, backend_override)
            add("•", f"Môi trường: {runtime}")
            if not cuda:
                add(
                    "!",
                    "Tiến trình Gradio hiện không thấy CUDA. GPU của notebook/Colab ở "
                    "runtime khác không được chia sẻ cho tiến trình này.",
                )
            yield snapshot()

            backend, _ = _resolve_backend(config, backend_override)
            if not cuda and backend == "auto":
                add(
                    "✗",
                    "Backend auto cần CUDA trong chính tiến trình Gradio, nhưng "
                    "tiến trình này chỉ thấy CPU.",
                )
                add(
                    "•",
                    "Đặt MODEL_BACKEND=local nếu muốn thử nạp trên CPU (rất chậm), "
                    "hoặc chạy UI trong runtime Colab GPU với `--backend local --share`.",
                )
                add("•", "Nếu chỉ cần kiểm tra giao diện: chạy lại với `--offline`.")
                yield snapshot()
                return
            if not cuda and backend == "local":
                add(
                    "!",
                    "Không thấy CUDA: mô hình sẽ nạp trên CPU, rất chậm và có thể hết RAM.",
                )
                yield snapshot()

            add("→", "Nạp mô hình (lần đầu có thể mất vài phút).")
            yield snapshot()
            try:
                model, info = get_model(config, backend_override=backend_override)
            except Exception as exc:
                add("✗", f"Không nạp được mô hình: {_short(exc, 1000)}")
                if not cuda:
                    add("•", f"Tiến trình đang chạy: {sys.executable}")
                    add(
                        "•",
                        "Nếu đang dùng Colab: khởi động Gradio trong chính runtime GPU "
                        "(`python app/demo.py --backend local --share`). "
                        "Nếu chỉ muốn thử giao diện trên máy CPU: dùng `--offline`.",
                    )
                yield snapshot()
                return

            details = [f"model={info.get('model_id')}"]
            for key in ("backend", "device", "dtype", "provider"):
                if info.get(key):
                    details.append(f"{key}={info[key]}")
            add("✓", "Mô hình sẵn sàng: " + " | ".join(details))
            yield snapshot()

            add(
                "→",
                "Sinh mã với greedy decoding "
                f"(max_new_tokens={decoding.max_new_tokens}).",
            )
            yield snapshot()
            try:
                result = generate_code(model, messages, decoding)
            except Exception as exc:
                add("✗", f"Sinh mã thất bại: {_short(exc, 1000)}")
                yield snapshot()
                return

            text = result.text
            latency = result.latency_s
            n_new = result.n_new_tokens
            info.update(result.info)
            suffix = f", {n_new} token mới" if n_new is not None else ""
            add("✓", f"Sinh xong sau {latency:.2f} s{suffix}.")
            yield snapshot()

        add("→", "Trích khối mã Python đầu tiên từ đầu ra.")
        code_value = extract_code(text)
        if not code_value.strip():
            add("✗", "Không tìm thấy mã Python trong đầu ra của mô hình.")
            add("•", "Hãy thử prompt cụ thể hơn, ví dụ nêu rõ tên hàm và định dạng đầu ra.")
            yield snapshot()
            return
        add("✓", f"Đã trích {len(code_value.splitlines())} dòng mã.")
        yield snapshot(code_value)

        add("→", "Kiểm tra cú pháp bằng ast.parse.")
        ok, message = check_syntax(code_value)
        if ok:
            add("✓", "Cú pháp Python hợp lệ.")
            add("✓", "Hoàn tất. Có thể chỉnh mã rồi chạy trong sandbox.")
        else:
            add("!", f"Cú pháp chưa hợp lệ: {message}")
            add("•", "Mã vẫn được giữ lại để bạn xem, sửa hoặc chạy sandbox.")
        yield snapshot(code_value)

    def on_sandbox(code_text, tests_text, current_log):
        logs = [current_log.rstrip()] if current_log and current_log.strip() else []

        def add(icon: str, message: str) -> None:
            logs.append(f"[{_stamp()}] {icon} {message}")

        add("•", "Sandbox: bắt đầu chạy mã.")
        if not (code_text or "").strip():
            add("✗", "Chưa có mã để chạy. Hãy sinh mã trước hoặc dán mã vào khung bên trên.")
            return "\n".join(logs), "Chưa có mã để chạy."

        tests = (tests_text or "").strip()
        add("→", "Kiểm tra cú pháp và chạy trong tiến trình con.")
        try:
            result = run_tests(
                code_text,
                tests,
                timeout_s=timeout_s,
                memory_mb=memory_mb,
            )
        except Exception as exc:
            add("✗", f"Sandbox lỗi: {_short(exc, 1000)}")
            return "\n".join(logs), f"Sandbox lỗi:\n{_short(exc, 1800)}"

        if result.passed:
            add("✓", f"Sandbox PASS sau {result.duration_s:.3f} s.")
        else:
            add(
                "✗",
                f"Sandbox FAIL ({result.error_type or 'không xác định'}) "
                f"sau {result.duration_s:.3f} s.",
            )
            if result.stderr:
                first = result.stderr.strip().splitlines()[0]
                add("!", f"stderr: {_short(first, 300)}")
            if not result.syntax_ok and result.syntax_message:
                add("!", f"Cú pháp: {_short(result.syntax_message, 300)}")

        lines = [
            "✓ PASS — mã chạy qua toàn bộ test."
            if result.passed
            else "✗ FAIL — mã chưa vượt qua sandbox.",
            f"Cú pháp: {'hợp lệ' if result.syntax_ok else 'lỗi'}",
            f"Thời gian: {result.duration_s:.3f} s",
        ]
        if result.error_type:
            lines.append(f"Loại lỗi: {result.error_type}")
        if not result.syntax_ok and result.syntax_message:
            lines.append(f"Thông điệp: {result.syntax_message}")
        if not tests:
            lines.append(
                "Lưu ý: chưa nhập unit test, nên chỉ kiểm tra mã nạp được, "
                "chưa kiểm chứng hành vi."
            )

        stdout = result.stdout.replace("__ALL_TESTS_PASSED__", "").strip()
        stderr = result.stderr.strip()
        if stdout:
            lines.extend(["", "--- stdout ---", _short(stdout, 1600)])
        if stderr:
            lines.extend(["", "--- stderr ---", _short(stderr, 2200)])

        return "\n".join(logs), "\n".join(lines)

    theme = gr.themes.Soft(
        primary_hue="indigo",
        neutral_hue="slate",
        radius_size="lg",
        font=["Inter", "ui-sans-serif", "system-ui", "Segoe UI", "sans-serif"],
        font_mono=["JetBrains Mono", "Consolas", "Cascadia Code", "monospace"],
    )

    offline_badge = (
        '<span class="lcg-badge lcg-badge-offline">OFFLINE FIXTURE</span>'
        if offline
        else ""
    )
    header = f"""
    <div class="lcg-hero">
        <div class="lcg-eyebrow">Llama 3.1 · Python code generation</div>
        <h1>Llama Code Studio</h1>
        <p>Sinh mã Python từ mô tả tự nhiên, theo dõi từng bước tính toán
        và chạy thử an toàn trong sandbox.</p>
        <div class="lcg-badges">
            <span class="lcg-badge">Greedy decoding</span>
            <span class="lcg-badge">ast.parse</span>
            <span class="lcg-badge">Sandbox tiến trình con</span>
            {offline_badge}
        </div>
    </div>
    """

    try:
        gradio_major = int(gr.__version__.split(".", 1)[0])
    except (AttributeError, ValueError):
        gradio_major = 5

    blocks_kwargs = {"title": "Llama Code Studio", "fill_width": True}
    launch_kwargs = {}
    if gradio_major >= 6:
        # Gradio 6 moved theme/css from Blocks to launch.
        launch_kwargs = {"theme": theme, "css": _CSS}
    else:
        blocks_kwargs.update({"theme": theme, "css": _CSS})

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(header)

        with gr.Group(elem_classes="lcg-card lcg-prompt"):
            prompt = gr.Textbox(
                label="Prompt",
                placeholder=(
                    "Ví dụ: Viết hàm Python nhận vào một danh sách số nguyên "
                    "và trả về tổng các số chẵn."
                ),
                lines=4,
                max_lines=10,
                submit_btn="Sinh mã",
                autofocus=True,
                elem_id="lcg-prompt",
                elem_classes="lcg-prompt",
                info=(
                    "Enter để sinh mã, Shift+Enter để xuống dòng. "
                    "Prompt phải mô tả rõ yêu cầu sinh mã Python."
                ),
            )

        with gr.Row(equal_height=True):
            with gr.Column(scale=1, min_width=320):
                with gr.Group(elem_classes="lcg-card"):
                    log_out = gr.Textbox(
                        label="Log tính toán",
                        value=READY_LOG,
                        lines=20,
                        max_lines=20,
                        interactive=False,
                        elem_classes="lcg-log",
                    )
            with gr.Column(scale=1, min_width=320):
                with gr.Group(elem_classes="lcg-card"):
                    code_out = gr.Code(
                        label="Mã Python được sinh",
                        language="python",
                        lines=20,
                        interactive=True,
                        show_line_numbers=True,
                        elem_classes="lcg-code",
                    )

        with gr.Group(elem_classes="lcg-card lcg-sandbox"):
            gr.Markdown(
                "### Sandbox\n"
                "Mã ở khung phía trên được chạy trong tiến trình con, "
                "với thời gian chờ và môi trường đã lọc.",
                elem_classes="lcg-sandbox-title",
            )
            with gr.Row(equal_height=True):
                tests_in = gr.Textbox(
                    label="Unit test (tùy chọn)",
                    placeholder="Ví dụ: assert solution([1, 2, 3]) == 2",
                    lines=4,
                    elem_id="lcg-tests",
                    elem_classes="lcg-tests",
                )
                with gr.Column(scale=1, min_width=180):
                    run_btn = gr.Button(
                        "Chạy trong sandbox",
                        variant="primary",
                        elem_classes="lcg-run",
                    )
            sandbox_out = gr.Textbox(
                label="Kết quả sandbox",
                value="Chưa chạy.",
                lines=9,
                max_lines=16,
                interactive=False,
                elem_classes="lcg-log lcg-sandbox-result",
            )

        demo.load(fn=None, js=_PROMPT_ENTER_JS)
        prompt.submit(
            on_generate,
            inputs=[prompt],
            outputs=[log_out, code_out, sandbox_out],
        )
        run_btn.click(
            on_sandbox,
            inputs=[code_out, tests_in, log_out],
            outputs=[log_out, sandbox_out],
        )

    if launch:
        demo.launch(
            server_name=host,
            server_port=port,
            share=share,
            show_error=True,
            **launch_kwargs,
        )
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
    parser.add_argument(
        "--offline",
        action="store_true",
        help="dùng reference_code làm output giả (CLI và UI)",
    )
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
        ui = build_ui(
            launch=False,
            host=args.host,
            port=args.port,
            share=args.share,
            offline=args.offline,
            backend_override=args.backend,
        )
        print("UI_OK" if ui is not None else "UI_UNAVAILABLE")
        return 0 if ui is not None else 2

    build_ui(
        launch=True,
        host=args.host,
        port=args.port,
        share=args.share,
        offline=args.offline,
        backend_override=args.backend,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
