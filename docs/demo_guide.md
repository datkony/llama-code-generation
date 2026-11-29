# Hướng dẫn chạy demo (alpha)

Demo gồm giao diện Gradio và CLI dùng chung một pipeline: `prompt → generate → extract → ast.parse → sandbox test → log JSONL`. Mã sinh ra luôn chạy trong tiến trình con; xem [docs/sandbox.md](sandbox.md).

## 1. Yêu cầu

- Python 3.10+; `pip install -r requirements.txt`.
- Chế độ thật: GPU CUDA có ≥ 8 GB VRAM (Colab T4) và HF token đã chấp nhận license Llama 3.1. Máy Windows local hiện tại có `torch+cpu`, **không chạy được 8B**; dùng `scripts/runtime_probe.ipynb`.
- Chế độ offline: không cần GPU/token, nhưng **chỉ validate pipeline** (dùng `reference_code` làm output giả). Không báo cáo số liệu offline.

## 2. Khởi động giao diện

```bash
python app/demo.py --host 127.0.0.1 --port 7860
```

Giao diện có: ô mô tả bài toán, tên hàm, unit test, chọn Prompt A/B, temperature/top-p/max tokens, nút **Sinh mã**, vùng hiển thị code, thông tin model/revision/backend/dtype/latency và nút **Chạy test trong sandbox**. Model được nạp một lần và tái dùng giữa các lượt bấm nút.

Để kiểm tra giao diện khởi tạo được mà không mở server (dùng trong CI):

```bash
python app/demo.py --check-ui
```

## 3. Chạy từ CLI

Một yêu cầu từ tập dữ liệu đã khóa:

```bash
python scripts/generate_cli.py --task-id sample-001 --variant B --backend local \
  --log results/raw/demo_cli.jsonl
```

Một yêu cầu tự nhập (kể cả offline để thử pipeline):

```bash
python scripts/generate_cli.py --description "Return 42" --entry solution \
  --tests "assert solution() == 42" --variant A --offline
```

Smoke test đầu-cuối:

```bash
python scripts/smoke_test.py --offline --variant A
python scripts/smoke_test.py --backend local --variant B --log
```

Benchmark A/B ghi `results/raw/benchmark_<run_id>.jsonl` và `results/summary/benchmark_<run_id>.json`:

```bash
python scripts/run_benchmark.py --backend local --variants A,B
```

Mỗi dòng log có: `timestamp`, `task_id`, `split`, `prompt_variant`, `model_id`, `revision`, `backend`, `decoding_config`, `latency_s`, `n_new_tokens`, `syntax_valid`, `test_passed`, `error_type`, `exec_seconds`, `stderr`, `generation`. `latency_s` đo riêng quanh lời gọi mô hình; `exec_seconds` là thời gian chạy test trong sandbox.

## 4. Xử lý sự cố

| Triệu chứng | Nguyên nhân / cách xử lý |
|---|---|
| `Không phát hiện CUDA...` | Bật T4 GPU trong Colab rồi chạy lại notebook cell 1–4; không quay lại endpoint (checkpoint có `inferenceProviderMapping: {}`). |
| `Không nạp được model` | Chấp nhận license trên trang model, đặt `HF_TOKEN` trong môi trường; không commit token. |
| `Gradio chưa cài` | `pip install -r requirements.txt`, hoặc dùng `--cli`. |
| `Mô tả bài toán đang trống` | Nhập đề bài trước khi bấm Sinh mã. |
| `error_type = timeout` | Mã sinh ra có vòng lặp; sandbox đã dừng ở `timeout_s` (mặc định 5 giây). |
| `error_type = syntax` hoặc `runtime` | Đọc `stderr`/`syntax_message` trong log; không sửa tay output trước khi chấm điểm. |
| `offline-fixture` trong log | Đang chạy chế độ kiểm tra pipeline; không dùng kết quả này làm số liệu báo cáo. |

## 5. Phạm vi alpha

- Đã có: nạp model local 4-bit, Prompt A/B, trích code, sandbox có guard best-effort, log JSONL + summary.
- Chưa có: đóng gói Docker, network namespace, hardening production.
- Nếu chạy lại benchmark sau khi sandbox đổi cấu hình, dùng `run_id` mới; không trộn với kết quả cũ. Log và summary sinh ra ở `results/` chỉ dùng cục bộ, không commit.

Cấu hình mẫu xem [configs/experiment.yaml](../configs/experiment.yaml). Định nghĩa metric xem [docs/metrics.md](metrics.md); báo cáo kết quả và slide là sản phẩm nộp riêng, không nằm trong repo này.
