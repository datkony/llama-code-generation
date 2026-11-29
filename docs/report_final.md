# Báo cáo cuối — Khảo sát sinh mã Python với Llama 3.1 8B Instruct

**Nhóm:** A = Đạt (trưởng nhóm, lý thuyết & phân tích) · B = Hảo (hạ tầng & demo) · C = Hiệp (dữ liệu, thực nghiệm & biên tập)  
**Mốc nộp:** 30/11/2026 · **Khóa nội dung:** 29/11/2026  
**Nguồn số liệu duy nhất:** `results/summary/benchmark_20261127T192206Z.json` (`run_id = 20261127T192206Z`, `offline = false`)  
**Bản dựng:** `python scripts/build_artifacts.py` → `report.pdf`, `presentation.pptx`, `presentation.pdf`

> Tuyên bố phạm vi: mọi con số trong báo cáo là kết quả đo của nhóm từ lượt chạy ngày 27/11/2026. Không chép số benchmark của Llama 3/Code Llama/Llama 4 hay của chế độ `--offline` làm kết quả thực nghiệm. Các suy luận kiến trúc được dẫn nguồn; con số KV cache là ước lượng từ `config.json`, không phải kết quả đo VRAM.

## Tóm tắt

Đồ án khảo sát khả năng sinh mã Python của `meta-llama/Llama-3.1-8B-Instruct` và ảnh hưởng của hai chiến lược prompt. Pipeline gồm: xây prompt (A trực tiếp / B có cấu trúc) → suy luận local 4-bit trên GPU Colab T4 → trích code block → `ast.parse` → chạy unit test trong tiến trình con có giới hạn → ghi JSONL và tổng hợp metric. Trên 35 bài `split=report` (70 bản ghi), cả hai prompt đạt **pass@1 = 0.914** (32/35) và **syntax validity = 1.000** (35/35). Prompt A có độ trễ sinh thấp hơn rõ rệt (trung bình 1,649 s so với 5,185 s). Giả thuyết “prompt có cấu trúc làm tăng pass@1” **không được ủng hộ** trong lần đo này; kết luận chỉ có giá trị trong phạm vi tập mẫu nhỏ và một lần lấy mẫu.

## 1. Giới thiệu và bài toán

Mô hình ngôn ngữ lớn (LLM) có thể sinh chương trình từ mô tả bằng ngôn ngữ tự nhiên, nhưng độ tin cậy phụ thuộc cả vào checkpoint lẫn cách đặt prompt. Với sinh mã, một output chỉ được coi là đúng khi vừa parse được, vừa chạy đúng bộ test công khai. Đồ án đặt câu hỏi thực tế: **với cùng một checkpoint và cùng cấu hình giải mã, prompt có cấu trúc (B) có sinh ra mã chạy đúng hơn prompt trực tiếp (A) không, và đánh đổi độ trễ thế nào?**

Phạm vi: một mô hình 8B Instruct, hai biến thể prompt, 35 bài tự biên soạn, một lượt sinh greedy, backend local 4-bit. Không so sánh giữa các mô hình và không ngoại suy sang toàn bộ họ Llama.

## 2. Cơ sở lý thuyết: LLM, Transformer và Llama

### 2.1 Transformer decoder-only và sinh tự hồi quy

Kiến trúc nền là Transformer [1] dạng decoder-only: mỗi block gồm self-attention có **causal mask** và một feed-forward network, dùng **pre-norm** (chuẩn hóa trước, cộng residual sau). Causal mask bảo đảm token ở vị trí *t* chỉ nhìn các token trước nó, nhờ đó xác suất chuỗi được phân rã thành `P(x_t | x_1..x_{t-1})` và việc sinh diễn ra tuần tự từng token. [2]

Khác với encoder–decoder dịch máy, decoder-only không có bước mã hóa riêng: đề bài và prompt được đưa vào dưới dạng prefix, sau đó mô hình dự đoán tiếp các token head. Đây là nền tảng để cùng một checkpoint vừa "đọc đề" vừa "viết code".

### 2.2 Các thành phần đặc trưng của Llama 3.1 8B

Bảng 1 tóm tắt các thành phần được dùng khi giải thích kết quả. Thông số đã được đối chiếu trực tiếp từ `config.json` của checkpoint gated ngày 29/11/2026 (cell `hf_access` trong notebook, token chỉ nằm trong môi trường) và từ hai bản mirror công khai cùng model card [2][3][13]. Checkpoint gated không khai báo `head_dim`; giá trị 128 trong bảng là suy từ `hidden_size / num_attention_heads`. KV cache là ước lượng từ config, không phải kết quả đo VRAM.

| Thành phần | Cấu hình tham chiếu | Vai trò trong suy luận |
|---|---|---|
| Attention | 32 query head, 8 KV head, `head_dim=128` (suy ra) | GQA [7]: 4 query head chia sẻ 1 nhóm K/V, giảm KV cache so với MHA |
| Vị trí | RoPE [4], `theta=500000`, `factor=8`, `low_freq_factor=1`, `high_freq_factor=4`, `rope_type=llama3` | Quay Q/K theo vị trí; cấu hình riêng của bản 3.1, đọc từ checkpoint gated |
| Chuẩn hóa | RMSNorm [5], `eps=1e-5` | Ổn định tính toán trước Attention và FFN |
| FFN | SwiGLU [6], chiều trung gian 14336 | Phần lớn trọng số/chi phí tính toán của block |
| Chiều sâu | 32 block, `hidden_size=4096` | Quyết định số bước attention cần đi qua |
| Từ vựng | 128256; embedding và `lm_head` không chia sẻ trọng số | Logits của token cuối dùng để chọn token mới |
| Ngữ cảnh | `max_position_embeddings=131072` | Lý thuyết rất lớn; thực tế bị giới hạn bởi VRAM |

**Bảng 1.** Thành phần kiến trúc Llama 3.1 8B và tác động khi suy luận. Nguồn: [2][3][4][5][6][7].

Ước lượng KV cache từ cấu hình: `32 lớp × 8 KV head × 128 × 2 (K,V) × 2 byte = 131 072 byte ≈ 128 KiB/token` [2]. Ở 131072 token con số này xấp xỉ 16 GiB **chưa tính trọng số**, giải thích việc demo giới hạn `max_new_tokens=256` và nạp trọng số 4-bit NF4 để vừa GPU T4 16 GiB. Quantization giảm kích thước trọng số, **không** làm KV cache nhỏ đi. Trên T4 (compute capability 7.5) mã nạp mô hình dùng compute dtype `float16` dù config khai báo `bfloat16`.

### 2.3 Từ base model đến Instruct

Bản `Instruct` là checkpoint base đã qua tinh chỉnh có giám sát (SFT) và căn chỉnh theo chỉ dẫn, nên phản hồi theo định dạng chat template thay vì chỉ tiếp tục văn bản. Đồ án dùng `apply_chat_template` để chèn vai trò hệ thống/người dùng; template sai có thể làm output sai định dạng ngay cả khi ý tưởng code đúng [3]. Đây là lý do luồng sinh mã (mục 3) đặt template ngay sau khi xây prompt.

## 3. Cơ chế sinh mã trong đồ án

Luồng suy luận (Hình 1) được hiện thực hóa trong `src/pipeline.py` và dùng chung cho UI, CLI, smoke test và benchmark:

```text
Đề bài + Prompt A/B
   -> apply_chat_template -> tokenizer (token IDs)
   -> embedding -> 32 block (GQA, RoPE, RMSNorm, SwiGLU) + KV cache
   -> RMSNorm cuối -> lm_head (logits) -> greedy decoding
   -> token mới -> [EOS hoặc max_new_tokens?] --chưa--> quay lại block
   -> detokenize -> trích 1 code block -> ast.parse -> sandbox unit test -> JSONL
```

**Hình 1.** Luồng sinh mã và đánh giá. `latency_s` đo quanh bước gọi mô hình; `exec_seconds` đo riêng bước chạy test trong sandbox. Hai giá trị này không trộn vào nhau.

Chiến lược giải mã là greedy (`temperature=0`, `top_p=1`, `do_sample=false`, `seed=42`) nên cùng một đầu vào cho cùng một output; điều này giúp so sánh A/B không bị nhiễu bởi ngẫu nhiên. KV cache được tái dùng giữa các bước decode, nhưng tăng theo độ dài ngữ cảnh — lý do `max_new_tokens` được cố định ở 256.

## 4. Phương pháp và thiết kế thực nghiệm

### 4.1 Câu hỏi nghiên cứu và giả thuyết

| RQ | Câu hỏi | Giả thuyết / cách trả lời |
|---|---|---|
| RQ1 | Llama 3.1 8B thuộc kiến trúc nào? | Decoder-only dense, GQA, RoPE, RMSNorm, SwiGLU; đối chiếu cấu hình (mục 2.2) |
| RQ2 | Cơ chế tự hồi quy hỗ trợ sinh mã ra sao? | Causal attention + KV cache; giải thích bằng Hình 1 |
| RQ3 | SFT/alignment tạo khả năng theo chỉ dẫn thế nào? | Chỉ mô tả cơ chế; **không** so sánh base vs Instruct vì không chạy cả hai |
| RQ4 | Prompt A/B ảnh hưởng thế nào tới pass@1? | H1: B cao hơn A; H0: không khác hoặc A cao hơn. Trả lời bằng bảng kết quả mục 6.1 |
| RQ5 | Lỗi thường gặp và cách thực thi an toàn? | Phân loại `error_type` từ log; sandbox tiến trình con (mục 5) |

**Bảng 2.** Câu hỏi nghiên cứu và nguồn bằng chứng tương ứng.

### 4.2 Cấu hình được đóng băng trước lượt đo

| Thành phần | Giá trị khóa |
|---|---|
| Model | `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f249a16976918f6564b8830bc894c89659` |
| Backend | `local`, 4-bit NF4 trên GPU Colab T4; `provider=null` |
| Decoding | `temperature=0`, `top_p=1`, `max_new_tokens=256`, `do_sample=false`, `seed=42` |
| Dữ liệu | 40 bài tự biên soạn: 5 bài `tune`, 35 bài `report` |
| Prompt | A = trực tiếp; B = vai trò + chữ ký hàm + ràng buộc + biên + định dạng output [8] |
| Metric | `pass@1`, `syntax_validity`, `latency_mean_s`, `latency_median_s`, `error_counts` |
| Thời điểm | Lượt đo thật 27/11/2026; guard sandbox bổ sung 28/11/2026 (không gộp số liệu) |

**Bảng 3.** Cấu hình thí nghiệm. Xem `configs/experiment.yaml` cho bản máy đọc được.

Checkpoint này có `inferenceProviderMapping: {}`, tức không có provider suy luận được hỗ trợ; vì vậy không thử endpoint và không có phương án fallback sang mô hình/provider khác [3]. Đây là ràng buộc hạ tầng, không phải lựa chọn tùy tiện.

### 4.3 Dữ liệu, prompt và kiểm soát

Mỗi bài có `prompt`, `entry_point`, `examples`, `test_code` công khai và `reference_code`. Chỉ 35 bài `report` được tính số liệu; 5 bài `tune` dùng để kiểm tra luồng. Hai biến thể prompt nhận **cùng task, cùng model, cùng decoding**, chỉ khác phần hướng dẫn. Không sửa tay output trước khi chấm điểm và không đọc test ẩn khi viết prompt. Offline mode (`--offline`) thay output bằng `reference_code` chỉ để validate pipeline; record của nó có `backend="offline-fixture"` và bị loại khỏi mọi bảng kết quả.

### 4.4 Metric

Với một lần sinh mỗi bài, `pass@1 = số bài test_passed=true / 35`, `syntax_validity = số bài ast.parse thành công / 35`. `latency_s` là thời gian quanh lời gọi `model.generate`; p50 là trung vị của `latency_s`. p95 được định nghĩa trong `docs/metrics.md` nhưng **chưa có số liệu** vì file raw của lượt 27/11 chưa được export về repo (xem mục 7). Mỗi dòng JSONL lưu `task_id`, `prompt_variant`, `model_id`, `revision`, `backend`, `decoding_config`, `latency_s`, `n_new_tokens`, `syntax_valid`, `test_passed`, `error_type`, `exec_seconds` và `generation`.

### 4.5 Quy trình chạy lại

```bash
python scripts/check_runtime.py
python scripts/smoke_test.py --backend local --variant B --log
python scripts/run_benchmark.py --backend local --variants A,B
```

Trên Colab chạy `scripts/runtime_probe.ipynb` cell 1–8; cell 8 đóng gói artifact kể cả file raw. Nếu chạy lại sau khi đổi sandbox, phải dùng `run_id` mới và giữ summary cũ nguyên vẹn — không trộn hai cấu hình.

## 5. Thiết kế và triển khai demo

Demo gồm giao diện Gradio (`app/demo.py`) và CLI (`scripts/generate_cli.py`) dùng chung `src.pipeline.run_task`. Giao diện có ô nhập đề, tên hàm, unit test, chọn Prompt A/B, thanh trượt `temperature/top_p/max_new_tokens`, vùng hiển thị mã, thông tin `model_id/revision/backend/dtype/latency` và nút chạy test. Model được nạp một lần và cache giữa các lượt bấm nút (`get_model`); callback có xử lý prompt rỗng và lỗi inference. Chế độ `--check-ui` cho phép kiểm tra khởi tạo giao diện trong CI mà không mở server.

Mã sinh ra **không** chạy trong tiến trình chính: `src.evaluator.evaluate` gọi `src.sandbox.run_tests`, chạy mã trong `subprocess` với `env` đã lọc, `timeout_s=5`, `memory_mb=512` và guard import/audit dạng best-effort. Trên Windows, stdlib không giới hạn RAM và network chưa bị cắt hoàn toàn — đây là giới hạn an toàn được công khai, không phải sandbox production [9]. Không đóng gói Docker trong phạm vi đồ án.

Kiểm chứng bản cuối: `python -m compileall -q .`, `python -m unittest discover -s tests -q` (19 test), `python app/demo.py --check-ui` → `UI_OK`. Hướng dẫn chi tiết và bảng xử lý sự cố ở `docs/demo_guide.md`.

## 6. Kết quả và phân tích

### 6.1 Kết quả định lượng

Nguồn: `results/summary/benchmark_20261127T192206Z.json`; `run_id=20261127T192206Z`, `offline=false`, 35 bài × 2 prompt = 70 bản ghi.

| Prompt | pass@1 | syntax validity | mean (s) | p50 / median (s) |
|---|---:|---:|---:|---:|
| A (trực tiếp) | 0.914 (32/35) | 1.000 (35/35) | 1.649 | 1.341 |
| B (cấu trúc) | 0.914 (32/35) | 1.000 (35/35) | 5.185 | 4.770 |

**Bảng 4.** Kết quả chính trên tập `report`. `latency` là thời gian sinh, không gồm thời gian chạy sandbox. p95 không có trong summary nên không trình bày ở đây.

Phân loại lỗi: A có `none=32`, `assertion=1`, `runtime=2`; B có `none=32`, `runtime=2`, `name=1`. Cả hai đều có 3 bài fail, không có lỗi cú pháp, timeout hay `generation_error` trong lượt này.

### 6.2 Độ trễ

Prompt B chậm hơn A khoảng **3,14 lần** theo trung bình (5,185 / 1,649) và **3,56 lần** theo trung vị (4,770 / 1,341). Vì cả hai dùng chung checkpoint, decoding và phần cứng, hiệu ứng này có liên hệ với chiến lược prompt; nguyên nhân cơ học (ví dụ output dài hơn do phần hướng dẫn dài hơn trong prompt) **chưa được kiểm chứng** vì cần độ dài token/output trong file raw. Đây là quan hệ tương quan trong một lượt đo, không phải kết luận nhân quả.

**Hình 2.** Biểu đồ so sánh `latency_mean_s` của A và B trong `presentation.pptx`, vẽ trực tiếp từ cùng file summary.

### 6.3 Phân tích định tính và phân loại lỗi

Ba lỗi của A gồm 1 `assertion` (mã chạy được nhưng sai kỳ vọng) và 2 `runtime`; ba lỗi của B gồm 2 `runtime` và 1 `name` (tham chiếu tên không tồn tại). Không có lỗi cú pháp ở cả hai nhóm, phù hợp với `syntax_validity = 1.000`: vấn đề nằm ở logic/chữ ký chứ không phải định dạng code.

**Giới hạn của phần định tính:** `results/raw/benchmark_20261127T192206Z.jsonl` hiện chưa có trong repo (chỉ có bản sao trên Colab), nên báo cáo chưa trích được đoạn mã sinh thật hay `stderr` thực tế cho từng lỗi. Phần trên chỉ dùng `error_counts` có trong summary. Sau khi export file raw, cần bổ sung 1 ví dụ đúng và 2 ví dụ lỗi (assertion/runtime/name) kèm `task_id` và `stderr` — không bịa đoạn code mẫu.

### 6.4 Trả lời câu hỏi nghiên cứu

- **RQ1–RQ2:** đã trả lời bằng mục 2 và Hình 1, có dẫn nguồn; không dùng số đo VRAM làm bằng chứng kiến trúc.
- **RQ3:** chỉ mô tả cơ chế SFT/Instruct; không khẳng định Instruct hơn base vì không chạy base.
- **RQ4:** H1 **không được ủng hộ** — pass@1 bằng nhau (32/35). Đổi lại, A có độ trễ thấp hơn đáng kể. Với 35 bài và một lần sinh, hiệu ứng nhỏ không đủ để khẳng định B tốt hơn; cần tăng số bài/số sample trước khi kết luận.
- **RQ5:** lỗi tập trung ở assertion/runtime/name; sandbox chặn được việc thực thi mã ngoài tiến trình con, nhưng chưa phải hardened container.

## 7. Hạn chế, rủi ro và hướng phát triển

1. **Cỡ mẫu:** 35 bài tự biên soạn là nhỏ; khoảng tin cậy của `pass@1` không được tính từ summary, và không ngoại suy sang toàn bộ mô hình hay họ Llama.
2. **Một lần lấy mẫu:** decoding greedy cho output xác định, nhưng không có nhiều sample để ước lượng độ bền của prompt.
3. **Thiếu file raw của lượt 27/11 trong repo:** chặn p95, đối chiếu từng bản ghi và trích ví dụ lỗi thật cho lượt đang báo cáo. Không suy p95 từ mean/median và không tạo raw giả. Lượt kiểm chứng 29/11 có raw riêng nhưng không được dùng thay số liệu đã chốt.
4. **Cấu hình kiến trúc:** đã đọc trực tiếp từ checkpoint gated 29/11 và khớp mirror; riêng `head_dim` không được khai báo nên 128 là suy ra. Ước lượng KV cache 128 KiB/token vẫn là suy từ config, không phải đo VRAM.
5. **Ngôn ngữ:** prompt tiếng Anh trong khi đề gốc có thể tiếng Việt; không có phép đối chiếu song ngữ.
6. **Sandbox:** guard best-effort; chưa có network namespace hay giới hạn RAM bằng stdlib trên Windows. Bộ test POSIX (timeout, import/socket, `os.fork`/`execv`, `RLIMIT_AS`, tách PID, chặn ghi ngoài thư mục) đã chạy trên Colab Linux ngày 29/11 → `POSIX_SANDBOX_OK` (8/8), nhưng đây vẫn không phải hardened container.
7. **UI:** `python app/demo.py --check-ui` → `UI_OK`; bổ sung `python scripts/check_ui_browser.py` dùng Chromium headless, tick Offline, bấm **Sinh mã** và **Chạy test trong sandbox** → `UI_BROWSER_OK`. Chưa bấm với model thật trên Colab.
8. **Hướng phát triển:** export raw của lượt 27/11 để bổ sung p95 + ví dụ lỗi; tăng tập bài và số sample; nếu được phép, đóng gói Docker cho nghiệm thu. (Đọc config gated, test POSIX và browser check đã hoàn tất 29/11.)

## 8. Kết luận

Đồ án đã dựng và chạy được pipeline thật với `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f…` trên GPU Colab T4, backend local 4-bit, 35 bài đánh giá, hai chiến lược prompt. Cả A và B đạt `pass@1 = 0.914` và `syntax_validity = 1.000`; Prompt A sinh nhanh hơn rõ rệt mà không làm giảm pass@1. Trong phạm vi tập mẫu này, không có bằng chứng prompt có cấu trúc vượt prompt trực tiếp. Sản phẩm gồm repo công khai có tag cuối, báo cáo này, slide và hướng dẫn chạy; dữ liệu thô cần được mang về repo để hoàn tất phân tích định tính trước khi nộp bản in.

## 9. Tài liệu tham khảo

1. Vaswani, A. et al. (2017). *Attention Is All You Need.* arXiv:1706.03762.
2. Llama Team, AI @ Meta (2024). *The Llama 3 Herd of Models.* arXiv:2407.21783.
3. Meta AI (2024). *Llama 3.1 8B Instruct — Model Card* và hướng dẫn chat template. Hugging Face.
4. Su, J. et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864.
5. Zhang, B. & Sennrich, R. (2019). *Root Mean Square Layer Normalization.* arXiv:1910.07467.
6. Shazeer, N. (2020). *GLU Variants Improve Transformer.* arXiv:2002.05202.
7. Ainslie, J. et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* arXiv:2305.13245.
8. `prompts/A.txt`, `prompts/B.txt` trong repository này (prompt thí nghiệm, truy cập 27/11/2026).
9. `docs/sandbox.md` và `document/03_sandbox_security.md` (phân tích an toàn nội bộ, 28/11/2026).
10. Chen, M. et al. (2021). *Evaluating Large Language Models Trained on Code.* arXiv:2107.03374.
11. Austin, J. et al. (2021). *Program Synthesis with Large Language Models.* arXiv:2108.07732.
12. Rozière, B. et al. (2023). *Code Llama: Open Foundation Models for Code.* arXiv:2308.12950.
13. `config.json` của `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f…`, in từ cell `hf_access` của `scripts/runtime_probe.ipynb` trên Colab (29/11/2026; token chỉ dùng trong môi trường).

## 10. Phụ lục

### 10.1 Cấu hình máy đọc được

`configs/experiment.yaml` lưu model/revision, backend, decoding, dataset, sandbox và `report_deadline=2026-11-30`. Mọi record JSONL mang `revision` và `decoding_config` tương ứng. Token HF chỉ đọc từ biến môi trường; `.env.example` để trống và `.env` bị `.gitignore` chặn. Không có weights hay secret trong repo.

### 10.2 Hướng dẫn chạy lại và tạo artifact

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-docs.txt   # chỉ khi cần dựng PDF/PPTX
python -m compileall -q .
python -m unittest discover -s tests -q
python app/demo.py --check-ui
python scripts/build_artifacts.py                # kiểm tra số liệu khớp summary
```

Yêu cầu phần cứng cho lượt thật: GPU CUDA ≥ 8 GB (Colab T4) và tài khoản Hugging Face đã chấp nhận license Llama 3.1. Máy không CUDA chỉ chạy được chế độ `--offline` để kiểm tra pipeline; không báo cáo số liệu từ chế độ này. Hướng dẫn đầy đủ: `docs/demo_guide.md`, `docs/baseline.md`.

> Đối chiếu trước khi nộp: chạy `python scripts/build_artifacts.py --check` để đảm bảo mọi số trong slide/PDF vẫn khớp với file summary đã khóa. Nếu file raw được export, cập nhật mục 6.3 và dựng lại artifact trước khi nộp.
