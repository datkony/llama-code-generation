# Llama Code Generation — demo sinh mã Python

Repository này **chỉ chứa mã nguồn demo** cho bài toán sinh hàm Python từ mô tả ngôn ngữ tự nhiên: xây prompt → suy luận Llama 3.1 8B local → trích code → kiểm tra cú pháp → chạy unit test trong sandbox → ghi log JSONL.

> Báo cáo, slide thuyết trình và tài liệu phân tích là sản phẩm nộp riêng, **không nằm trong repository này**. Thư mục `document/` là nội bộ và đã bị `.gitignore` chặn.

**Bản phát hành hiện tại:** `v1.0.4` — tách repo thành mã nguồn demo; các tag trước: `v1.0.3`, `v1.0.2`, `v1.0.1`, `v1.0.0`, `v0.1.0-alpha`.

## 1. Tổng quan pipeline

```text
task + prompt (A/B)
  → apply_chat_template → tokenizer
  → LlamaForCausalLM (32 block · GQA · RoPE · RMSNorm · SwiGLU) + KV cache
  → greedy decode (max_new_tokens=256)
  → detokenize → trích code block → ast.parse
  → sandbox subprocess (timeout, env lọc, guard best-effort)
  → record JSONL
```

- **Model:** `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f249a16976918f6564b8830bc894c89659`.
- **Backend:** `local`, 4-bit NF4 trên GPU CUDA (Colab T4); `provider=null`. Checkpoint có `inferenceProviderMapping: {}`, nên **không dùng endpoint và không fallback** sang provider/model khác.
- **Chế độ `--offline`:** chỉ thay output bằng `reference_code` để validate pipeline; không dùng làm số liệu thử nghiệm.
- Mọi thay đổi checkpoint/dataset/prompt/decoding/sandbox sau một lượt đo phải dùng `run_id` mới — không trộn cấu hình.

## 2. Cài đặt

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env      # điền HF_TOKEN (đã chấp nhận license Llama 3.1)
```

Không commit `.env`, token hay trọng số. Máy không CUDA chạy được pipeline ở chế độ offline; để sinh thật cần GPU có đủ VRAM cho 8B 4-bit.

## 3. Chạy demo

```bash
# Kiểm tra môi trường
python scripts/check_runtime.py

# Pipeline không cần GPU/model
python scripts/smoke_test.py --offline
python scripts/generate_cli.py --offline --task-id sample-001

# Sinh thật trên Colab/Kaggle có GPU
python scripts/smoke_test.py --backend local --variant B
python scripts/generate_cli.py --task-id sample-001 --variant B --backend local \
  --log results/raw/demo_cli.jsonl
python scripts/run_benchmark.py --backend local --variants A,B

# Giao diện Gradio
python app/demo.py --host 127.0.0.1 --port 7860
python app/demo.py --cli --offline          # CLI nhanh, không GPU
python app/demo.py --check-ui               # kiểm tra khởi tạo UI trong CI
```

Xem [docs/demo_guide.md](docs/demo_guide.md) để biết chi tiết các nút điều khiển và cách đọc log.

Kết quả được ghi ra `results/raw/*.jsonl` và `results/summary/*.json` — thư mục này được tạo khi chạy và **không được commit**.

## 4. Cấu trúc mã nguồn

```text
app/demo.py             Gradio + CLI + --check-ui
src/
  model_loader.py       nạp checkpoint 4-bit NF4, fallback dtype phù hợp T4
  prompt_builder.py     xây Prompt A (trực tiếp) / B (có cấu trúc)
  generator.py          gọi model.generate, greedy decoding
  code_extractor.py     trích code block, ast.parse
  sandbox.py            thực thi con, env lọc, timeout, guard POSIX
  evaluator.py          kết hợp extraction + sandbox
  pipeline.py           run_task dùng chung UI/CLI/smoke/benchmark
  logging_utils.py      schema record JSONL
scripts/
  check_runtime.py      probe CUDA/VRAM/deps/token
  smoke_test.py         kiểm tra pipeline một bài
  generate_cli.py       sinh một bài từ CLI
  run_benchmark.py      chạy A/B và tổng hợp summary
  runtime_probe.ipynb   notebook thiết lập Colab (xóa output trước khi commit)
  check_ui_browser.py   kiểm tra UI bằng Chromium headless
  check_sandbox_posix.py kiểm tra guard trên Colab/Linux
configs/experiment.yaml cấu hình khóa (model, decoding, dataset, sandbox)
data/tasks.jsonl        40 bài tự biên soạn (5 tune + 35 report)
prompts/                A = direct.txt, B = structured.txt
tests/                  unittest cho extractor/prompt/pipeline/sandbox
docs/                   tài liệu kỹ thuật của demo (xem mục 7)
document/               tài liệu nội bộ — KHÔNG push GitHub
```

## 5. An toàn khi thực thi mã sinh ra

- Mã sinh ra **không** chạy trong tiến trình chính; luôn qua `src/sandbox.py`.
- Tiến trình con dùng thư mục tạm, `stdin=DEVNULL`, `stdout/stderr=PIPE`, `timeout_s=5`, env đã lọc.
- Runner có import guard/audit hook chặn import mạng/tiến trình, tạo socket, fork/exec và ghi file ngoài miền cho phép. Trên POSIX có thêm `RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_FSIZE`, `RLIMIT_NPROC`.
- Windows không giới hạn RAM bằng stdlib và network chưa bị cắt ở tầng OS — xem [docs/sandbox.md](docs/sandbox.md).
- Đây là guard **best-effort**, không phải hardened container. Không chạy mã không tin cậy ngoài môi trường kiểm soát.

## 6. Kiểm tra

```bash
python -m compileall -q .
python -m unittest discover -s tests -q          # 19 tests
python app/demo.py --check-ui                    # UI_OK
python scripts/check_ui_browser.py               # UI_BROWSER_OK (cần playwright)
python scripts/check_sandbox_posix.py            # POSIX_SANDBOX_OK trên Colab/Linux
```

`scripts/check_ui_browser.py` cần `pip install playwright && playwright install chromium`; trên Windows `check_sandbox_posix.py` báo `SKIP` là đúng.

## 7. Tài liệu kỹ thuật trong repo

- [Kiến trúc demo](docs/architecture.md) · [Luồng sinh mã](docs/generation_pipeline.md) · [Sandbox](docs/sandbox.md)
- [Dataset](docs/dataset.md) · [Metric](docs/metrics.md) · [Hướng dẫn demo](docs/demo_guide.md)

Các tài liệu về cơ sở lý thuyết chi tiết, báo cáo và slide được nộp ngoài repository này.
