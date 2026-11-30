# Quickstart: Feature 003 — Màn thưởng

## Bước 1: Hoàn thiện & kiểm tra `init_from` (B)
1. Viết `tests/test_init_from.py` trước (chạy `pytest -q tests/test_init_from.py` thấy đỏ).
2. Thêm `init_from: null` vào `configs/default.yaml` và xử lý trong `mario_ppo/train.py`.
3. Chạy toàn bộ test trước khi huấn luyện dài:
   ```powershell
   .venv\Scripts\python.exe -m pytest -q
   ```
   Tất cả test cũ (42) + test mới đều phải qua.

## Bước 2: Chạy thử 1M bước trên 3 màn ứng viên (Cả nhóm)
Đảm bảo mỗi máy có file `runs/1-1/baseline-s1/checkpoints/step_005001216.pt` (tải từ Google Drive nếu máy chưa có).
- **Máy B** chạy màn `2-1`
- **Máy A** chạy màn `3-1`
- **Máy C** chạy màn `6-1`

Lệnh mẫu (thay `<level>` tương ứng):
```powershell
.venv\Scripts\python.exe -m mario_ppo.train level=<level> init_from=runs/1-1/baseline-s1/checkpoints/step_005001216.pt run_dir=runs/<level>/transfer-s1 algo.total_steps=10000000 seed=1 torch_threads=4
```
Sau khi lưu `step_001003520.pt` (mốc 1M), nhấn `Ctrl+C` và chép dòng cuối `progress.csv` + `evals.csv` báo cho B.

## Bước 3: Chọn màn & chạy chính lên 10M (B, máy C)
1. B tính `x_ratio = mean_x_1m / level_length` cho 3 màn, ghi vào `specs/003-train-bonus-level/eval-results.md` và `docs/PLAN.md`.
2. Chuyển thư mục `runs/<màn-thắng>/transfer-s1/` sang máy C (nếu màn thắng không chạy thử trên máy C) và chạy tiếp:
   ```powershell
   .venv\Scripts\python.exe -m mario_ppo.train resume=runs/<màn-thắng>/transfer-s1/checkpoints/step_001003520.pt run_dir=runs/<màn-thắng>/transfer-s1 torch_threads=4
   ```
3. Kiểm tra mốc 4M: nếu `flag_rate < 0.05` và `x_pos` tăng < 5% từ 3M → 4M, dừng và chạy dự phòng bằng `configs/1-1-tricks.yaml` + `init_from=...` + `algo.total_steps=10000000`.

## Bước 4: Đánh giá chính thức & phân tích thất bại (B, A)
1. B chạy `evaluate.py` (`--episodes 20 --seed 2026`) trên 3 checkpoint cuối để chọn checkpoint tốt nhất, xuất `ket-qua-<màn>.json` và `<màn>.mp4`.
2. A lấy kết quả 20 lượt của checkpoint giữa và checkpoint nộp + video để viết mục phân tích thất bại vào `specs/003-train-bonus-level/eval-results.md`.
3. Chép hồ sơ (`config.yaml`, `progress.csv`, `evals.csv`, checkpoint nộp, JSON, MP4) lên Google Drive nhóm.
