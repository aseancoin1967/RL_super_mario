# Data Model: Feature 003 — Màn thưởng

**Feature**: `003-train-bonus-level` | **Date**: 2026-11-27

## 1. Màn ứng viên (`CandidateLevel`)

| Trường | Kiểu | Mô tả |
|---|---|---|
| `level` | `str` | Mã màn trong danh sách đề (`2-1`, `3-1`, `6-1`; dự phòng `1-2`) |
| `level_length` | `int` | Vị trí `x_pos` của cột cờ (độ dài màn) |
| `machine` | `str` | Máy chạy thử (`Máy A`, `Máy B`, `Máy C`) |
| `mean_x_1m` | `float` | `x_pos` trung bình 100 lượt gần nhất tại mốc 1M bước (từ `progress.csv`) |
| `x_ratio` | `float` | `mean_x_1m / level_length` |
| `flag_rate_1m` | `float` | `flag_rate` 100 lượt gần nhất tại mốc 1M bước |
| `selected` | `bool` | Màn được chọn để chạy tiếp lên 10M |

**Quy tắc chọn**: Chọn `max(x_ratio)`; nếu hiệu giữa hai màn cao nhất < `0.02`, chọn màn có `flag_rate_1m` cao hơn.

## 2. Lần chạy huấn luyện (`TrainingRun`)

| Trường | Kiểu | Mô tả |
|---|---|---|
| `run_id` | `str` | Mã lần chạy (`T01-2-1`, `T02-3-1`, `T03-6-1` hoặc `R03`, `R04`, ...) |
| `level` | `str` | Màn huấn luyện |
| `init_from` | `str \| null` | Đường dẫn checkpoint 1-1 nguồn (`runs/1-1/baseline-s1/checkpoints/step_005001216.pt`) |
| `resume` | `str \| null` | Đường dẫn checkpoint để chạy tiếp (loại trừ lẫn nhau với `init_from`) |
| `config_file` | `str` | `configs/default.yaml` (chính/thử) hoặc `configs/1-1-tricks.yaml` (dự phòng) |
| `seed` | `int` | `1` |
| `total_steps_budget` | `int` | Tối đa `10_000_000` (tính từ bước 0 trên màn thưởng) |
| `run_dir` | `Path` | Thư mục lưu `config.yaml`, `progress.csv`, `evals.csv`, `checkpoints/`, `videos/` |
| `sps` | `float` | Tốc độ trung bình (bước/giây) |

## 3. Kết quả đánh giá chính thức (`OfficialEvalResult`)

| Trường | Kiểu | Mô tả |
|---|---|---|
| `level` | `str` | Màn thưởng đã chọn |
| `checkpoint` | `str` | Đường dẫn file `.pt` |
| `global_step` | `int` | Bước của checkpoint (≤ `10_000_000` theo ngân sách) |
| `episodes` | `int` | `20` |
| `seed` | `int` | `2026` |
| `flag_rate` | `float` | Tỉ lệ chạm cờ (mục tiêu ≥ `0.8`) |
| `x_pos` | `list[int]` | Vị trí `x` cuối của 20 lượt |
| `steps` | `list[int]` | Số bước của 20 lượt |

## 4. Báo cáo phân tích thất bại (`FailureAnalysis`)

Lưu trong `specs/003-train-bonus-level/eval-results.md` (hoặc mục riêng cuối file):
- So sánh ít nhất **2 checkpoint**: 1 checkpoint giữa lần chạy và checkpoint nộp.
- Thống kê phân bố `x_pos` cuối 20 lượt (min, median, mean, các cụm điểm chết).
- Mô tả chướng ngại vật ở các vùng hay chết dựa trên video `evaluate.py` / `videos/step_*.mp4`.
- Mẹo đã thử (nếu có dùng R-dự phòng) hoặc đề xuất.
