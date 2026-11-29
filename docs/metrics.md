# Chỉ số đánh giá

Mỗi bài ở tập `report` được sinh **một** lần nên `pass@1` bằng tỉ lệ bài chạy đúng test.

| Chỉ số | Cách tính |
|---|---|
| `pass@1` | Số bài `test_passed = true` / 35 |
| `syntax_validity` | Số bài trích được code và parse được bằng `ast.parse` / 35 |
| `latency_mean_s` | Trung bình `latency_s` (thời gian sinh, đo quanh bước gọi mô hình) |
| p50 / median | Giá trị trung vị của `latency_s` |
| p95 | Phần tử thứ `ceil(0.95 × N)` sau khi sắp xếp `latency_s` tăng dần |
| `error_counts` | Số bản ghi theo loại lỗi: `none`, `assertion`, `runtime`, `name`, `syntax`, `timeout`, v.v. |

`scripts/run_benchmark.py` ghi các chỉ số này vào `results/summary/benchmark_<run_id>.json`. Thư mục `results/` được tạo khi chạy và không được commit — repo này chỉ chứa mã nguồn demo.

Ví dụ công thức: với tập `report` có 35 bài thì `pass@1 = số bài test_passed=true / 35`, `syntax_validity = số bài ast.parse được / 35`. Summary không lưu p95; muốn có p95 phải giữ file log thô của cùng `run_id` và tự tính từ `latency_s`. Không suy p95 từ mean/median, không báo cáo số liệu chế độ `--offline` và không dùng số từ bài báo làm kết quả đo của nhóm.
