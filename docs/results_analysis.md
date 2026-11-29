# Phân tích kết quả (GĐ5) — nguồn summary thật

**Nguồn:** `results/summary/benchmark_20261127T192206Z.json` · `run_id=20261127T192206Z` · `offline=false` · 35 bài `report` × 2 prompt = 70 bản ghi · đo ngày 27/11/2026.  
**Trạng thái:** định lượng chốt được từ summary; định tính ở mức `error_type`, chưa trích được mã/stderr thật vì file raw chưa có trong repo. Không dùng số offline hay số paper.

## 1. Bảng so sánh

| Prompt | pass@1 | syntax validity | mean (s) | p50 (s) | p95 (s) | error_counts |
|---|---:|---:|---:|---:|---:|---|
| A | 0.914 (32/35) | 1.000 (35/35) | 1.649 | 1.341 | — | none 32, assertion 1, runtime 2 |
| B | 0.914 (32/35) | 1.000 (35/35) | 5.185 | 4.770 | — | none 32, runtime 2, name 1 |

Công thức: `pass@1 = 32/35 = 0.914285… ≈ 0.914`; `syntax_validity = 35/35 = 1.000`.

## 2. Đọc số liệu

- **Pass@1 bằng nhau.** Cả hai prompt đúng 32/35 và sai 3/35. Giả thuyết H1 (“B cao hơn A”) không được ủng hộ; không có bằng chứng B cải thiện độ đúng trong lượt này.
- **Cú pháp không phải điểm nghẽn.** 70/70 bản ghi parse được bằng `ast.parse`. Các ca fail nằm ở thực thi/logic, không phải định dạng code block.
- **Độ trễ khác biệt lớn.** B chậm hơn A 3,14 lần theo mean và 3,56 lần theo p50. Cả hai dùng chung checkpoint/decoding/backend nên khác biệt gắn với prompt, nhưng cơ chế cụ thể (độ dài output, số token prompt) cần raw log để kiểm chứng. `latency_s` chỉ đo `model.generate`; `exec_seconds` (sandbox) nằm riêng nên không giải thích được khoảng cách này.
- **Dạng lỗi thay đổi.** A: 1 assertion + 2 runtime; B: 2 runtime + 1 name. Tổng số fail như nhau (3), nhưng B chuyển một lỗi assertion thành lỗi name. Đây là quan sát ở mức đếm, chưa đủ để nói prompt B “tốt hơn” hay “xấu hơn” về mặt lỗi.

## 3. Kết luận có gắn dữ liệu

| RQ | Kết luận | Bằng chứng |
|---|---|---|
| RQ4 | H1 không được ủng hộ | pass@1 A = B = 0.914 (32/35) |
| RQ4 (đánh đổi) | A nhanh hơn đáng kể mà không giảm pass@1 | mean 1.649 so với 5.185; p50 1.341 so với 4.770 |
| RQ5 | Lỗi là logic/execution, không phải cú pháp | syntax 1.000; error_counts chỉ có assertion/runtime/name |

Không ngoại suy sang họ Llama hay sang tập bài khác: cỡ mẫu 35, một lần sinh greedy, bài tự biên soạn có nguy cơ trùng dữ liệu huấn luyện.

## 4. Công việc chờ file raw

Khi `results/raw/benchmark_20261127T192206Z.jsonl` có trong repo:

1. Tính p95 theo định nghĩa trong `docs/metrics.md` (`ceil(0.95×N)` sau sắp xếp) cho từng variant; điền vào bảng mục 1 và mục 6.1 của báo cáo.
2. Đối chiếu 70 dòng raw với summary (task_id, variant, error_type, test_passed) để khẳng định không có mẫu bị loại.
3. Trích 1 ca đúng và 2–3 ca lỗi kèm `task_id`, `generation`, `stderr`, phân loại assertion/runtime/name; cập nhật mục 6.3 của `docs/report_final.md`.
4. Nếu có `n_new_tokens`, so sánh độ dài output A/B để giải thích độ trễ — ghi rõ đây là phân tích sau, không đổi số liệu đã khóa.
5. Chạy lại `python scripts/build_artifacts.py` để đồng bộ PDF/slide, rồi chốt tag cuối.

Không tạo file raw giả và không suy p95 từ mean/median. Nếu không export được raw trước 30/11, giữ báo cáo với dòng “p95 chưa có số liệu” như hiện tại và nói rõ khi trình bày.
