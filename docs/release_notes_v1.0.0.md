# Release notes — v1.0.0 (bản cuối)

**Ngày khóa:** 29/11/2026 · **Mốc nộp:** 30/11/2026  
**Tag:** `v1.0.3` (chốt POSIX + quyết định lượt đo) · `v1.0.2` (sửa check POSIX) · `v1.0.1` (bản đối chiếu) · `v1.0.0` (bản phát hành đầu) · tiền bản: `v0.1.0-alpha` (GĐ4)

## Nội dung phát hành

- Mã nguồn demo: `app/demo.py` (Gradio + CLI + `--check-ui`), `src/pipeline.py` (luồng dùng chung), `scripts/generate_cli.py`, `scripts/run_benchmark.py`, `scripts/smoke_test.py`.
- Cấu hình khóa: `configs/experiment.yaml` — model `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f249a16976918f6564b8830bc894c89659`, backend `local` 4-bit, `provider=null`, greedy decoding, `report_deadline=2026-11-30`.
- Số liệu thật: `results/summary/benchmark_20261127T192206Z.json` (`run_id=20261127T192206Z`, `offline=false`, 35 bài × 2 prompt = 70 bản ghi).
- Sản phẩm: `report.pdf` + `docs/report_final.md`, `presentation.pptx` + `presentation.pdf`, `docs/results_analysis.md`.
- Dựng lại từ nguồn: `python scripts/build_artifacts.py`; đối chiếu không ghi file: `python scripts/build_artifacts.py --check`.

## Thay đổi từ alpha

| Hạng mục | `v0.1.0-alpha` | `v1.0.0` |
|---|---|---|
| Báo cáo | `docs/report_draft.md` | `docs/report_final.md` + `report.pdf` (10 mục theo proposal, có trích dẫn và phụ lục) |
| Slide | chưa có | `presentation.pptx` (13 slide, có ghi chú thuyết trình) + `presentation.pdf` |
| Phân tích | nhận xét trong draft | `docs/results_analysis.md` tách định lượng/định tính, nêu rõ phần chờ raw |
| Kiểm chứng | 19 test, `UI_OK` | giữ nguyên + `ARTIFACTS_CONSISTENT`, artifact khớp summary |

## Kiểm chứng bản phát hành

```text
python -m compileall -q .                        → OK
python -m unittest discover -s tests -q          → 19 tests, OK
python app/demo.py --check-ui                    → UI_OK
python scripts/check_ui_browser.py               → UI_BROWSER_OK (Chromium headless, offline)
python scripts/build_artifacts.py --check        → ARTIFACTS_CONSISTENT
python scripts/build_artifacts.py                → 3 artifact hợp lệ
python scripts/check_sandbox_posix.py            → POSIX_SANDBOX_OK (chạy trên Colab Linux, 8/8)
git ls-files document                            → 0 (không push tài liệu nội bộ)
```

## Giới hạn đã biết

- Chưa có `results/raw/benchmark_20261127T192206Z.jsonl` trong repo → chưa có p95 và ví dụ lỗi thật; báo cáo ghi rõ giới hạn này, không suy số và không tạo raw giả.
- Cấu hình kiến trúc đã đọc trực tiếp từ checkpoint gated 29/11 (khớp mirror; `head_dim` suy ra); 128 KiB/token vẫn là ước lượng, không phải đo VRAM.
- Sandbox là tiến trình con + guard best-effort; Windows không giới hạn RAM/network bằng stdlib. Bộ test POSIX đã chạy trên Colab Linux → `POSIX_SANDBOX_OK` (8 ca), nhưng vẫn không phải hardened container/network namespace.
- UI đã test bằng Chromium headless ở chế độ offline (`UI_BROWSER_OK`); chưa bấm với model thật trên Colab.
- Không có token, secret hay weights trong repo; `.env.example` để trống.

## Hướng dẫn nộp / chạy lại

Xem [README.md](../README.md), [demo_guide.md](demo_guide.md) và [report_final.md](report_final.md) mục 10.2. Máy không CUDA chỉ chạy `--offline` để kiểm tra pipeline; không báo cáo số liệu từ chế độ này và không fallback sang endpoint (checkpoint có `inferenceProviderMapping: {}`).

## Cập nhật v1.0.1–v1.0.3 (29/11/2026)

- Đã đọc `config.json` trực tiếp từ checkpoint gated (cell `hf_access`), cập nhật `docs/model_architecture.md`, `docs/report_final.md` và `document/02_architecture_analysis.md`; mirror chỉ còn dùng để đối chiếu.
- Thêm `scripts/check_sandbox_posix.py` (chạy trên Colab/Linux) và `scripts/check_ui_browser.py`; browser check chạy tại máy này cho `UI_BROWSER_OK`.
- `v1.0.2`: sửa ca `child PID differs from parent` trong script POSIX — so với `os.getppid()` (tiến trình điều khiển), không phải `os.getpid()` của chính tiến trình con.
- Không đổi số liệu benchmark: artifact vẫn dựng từ `run_id=20261127T192206Z`. Lượt đo mới `20261129T124642Z` trên Colab chỉ là bản kiểm chứng lại; nhóm đã quyết định **giữ lượt 27/11 làm lượt chính**, không trộn số liệu.
- `v1.0.3`: chạy `python scripts/check_sandbox_posix.py` trên Colab Linux → `POSIX_SANDBOX_OK` (8/8). Zip export `results_export_20261129T124642Z.zip` đã mang về máy; raw của nó khớp 100% summary `20261129T124642Z` (p95 A=3,789 s, B=8,332 s) nhưng chỉ dùng làm bằng chứng kiểm chứng, không thay p95 cho lượt 27/11. Raw của lượt 27/11 vẫn chưa có trong repo.
