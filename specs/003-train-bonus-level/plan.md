# Implementation Plan: Huấn luyện tác tử vượt màn thưởng

**Branch**: `003-train-bonus-level` (code trên nhánh cá nhân, merge qua PR) | **Date**: 2026-11-27 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/003-train-bonus-level/spec.md`

## Summary

Chuyển giao trọng số từ checkpoint 1-1 tốt nhất của nhóm (`runs/1-1/baseline-s1/checkpoints/step_005001216.pt`) để huấn luyện tác tử vượt 1 màn thưởng trong tối đa 10M bước:

1. **Tùy chọn `init_from` (B)**: Thêm khóa `init_from: null` vào `configs/default.yaml` và xử lý trong `mario_ppo/train.py` (chỉ nạp trọng số mạng, giữ `global_step = 0`, khởi tạo optimizer mới, cấm dùng chung với `resume`, kiểm tra lệch shape/action). Viết `tests/test_init_from.py` trước khi cài.
2. **Chạy thử 1M chọn màn (Cả nhóm, B tổng hợp)**: Cả 3 máy chạy song song 3 màn ứng viên (`2-1`, `3-1`, `6-1`), khai báo `total_steps=10000000`, dừng sau mốc 1M; chọn màn có `mean_x_1m / level_length` cao nhất.
3. **Lần chạy chính & dự phòng (B trên máy C)**: Nối tiếp lần chạy thử của màn thắng bằng `resume` lên tối đa 10M bước. Kiểm tra mốc 4M để kích hoạt phương án dự phòng dùng `configs/1-1-tricks.yaml` nếu bị kẹt.
4. **Đánh giá & phân tích thất bại (B, A)**: B đánh giá 3 checkpoint cuối (20 lượt, seed 2026), xuất `ket-qua-<màn>.json` và `<màn>.mp4`; A phân tích phân bố `x_pos` cuối lượt và video để tìm nguyên nhân chết.

## Technical Context

**Language/Version**: Python 3.12 (`.venv` quản lý bởi `uv`)

**Primary Dependencies**: PyTorch, Gymnasium, `nes-py`, `gym-super-mario-bros` (`mo-supermario-v0`), OmegaConf, NumPy < 2, pytest (không thêm thư viện mới)

**Storage**: `runs/<màn>/<tên-lần-chạy>/` (`config.yaml`, `progress.csv`, `evals.csv`, `checkpoints/`, `videos/`); sao chép hồ sơ lần nộp lên Google Drive nhóm; file nộp ở gốc repo `ket-qua-<màn>.json`, `<màn>.mp4`

**Testing**: `pytest` (42 test hiện có + `tests/test_init_from.py` mới)

**Target Platform**: Windows 11 (3 máy: Máy C ~377 sps làm máy chính, Máy A ~171–302 sps, Máy B ~148 sps)

**Project Type**: CLI huấn luyện & đánh giá (`python -m mario_ppo.train`, `python -m mario_ppo.evaluate`)

**Performance Goals**: `flag_rate ≥ 0.8` (≥ 16/20 lượt) trên màn thưởng với ngân sách ≤ 10M bước; chọn màn trong 1 ngày; xong trước 8/12/2026

**Constraints**: Không sửa `mario_ppo/evaluate.py`, nhánh `eval_mode` của `mario_ppo/env.py`, hay các test có sẵn; `runs/`, `*.pt`, `*.mp4` không commit vào git

**Scale/Scope**: Sửa 2 file (`mario_ppo/train.py`, `configs/default.yaml`), thêm 1 file test (`tests/test_init_from.py`); 3 lần chạy thử 1M + 1 lần chạy chính 10M (+ 1 lần dự phòng nếu cần)

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| # | Nguyên tắc | Kiểm tra trong plan này | Trước P0 | Sau P1 |
|---|---|---|---|---|
| I | Bất biến giao thức đánh giá | Không sửa `evaluate.py` và nhánh `eval_mode` của `env.py`; mẹo dự phòng (nếu dùng) chỉ bật trong `if not eval_mode:` | ✅ | ✅ |
| II | Đầu vào mạng chỉ là khung hình | Giữ nguyên pipeline quan sát `(B, 4, 84, 84)` | ✅ | ✅ |
| III | Tự cài, không trọng số ngoài | Học chuyển giao từ chính checkpoint R01 5M của nhóm; ghi rõ trong cấu hình và báo cáo | ✅ | ✅ |
| IV | Test trước, huấn luyện sau | Viết `tests/test_init_from.py` trước khi sửa `train.py`; chạy toàn bộ `pytest -q` qua hết trước khi chạy thử 1M | ✅ | ✅ |
| V | Tái lập | `config.yaml` tự lưu `init_from`; ghi đầy đủ vào `docs/PLAN.md` mục 5; dùng `resume` khi nối tiếp 1M → 10M | ✅ | ✅ |
| VI | Thí nghiệm một yếu tố | Đây là luồng huấn luyện chuyển giao mục tiêu điểm hạng mục C (không phải thí nghiệm so sánh tham số ở feature 004) | ✅ | ✅ |
| VII | Giữ giao diện ActorCritic | Không đổi chữ ký `ActorCritic`, `forward`, `act` | ✅ | ✅ |

## Project Structure

### Documentation (this feature)

```text
specs/003-train-bonus-level/
├── spec.md
├── plan.md              # File này
├── research.md          # Phase 0: thiết kế init_from, lịch lr, độ dài màn, kiểm mốc 4M
├── data-model.md        # Phase 1: CandidateLevel, TrainingRun, OfficialEvalResult, FailureAnalysis
├── quickstart.md        # Phase 1: hướng dẫn chạy cho B, A, C
├── contracts/
│   └── init-and-runs.md # Phase 1: hợp đồng init_from, lệnh CLI, quy tắc kiểm tra
├── checklists/requirements.md
└── tasks.md             # Sinh ở bước /speckit-tasks
```

### Source Code (repository root)

```text
mario_ppo/
├── train.py             # SỬA (B): thêm xử lý cfg.init_from + kiểm xung đột/shape
├── evaluate.py          # CẤM SỬA
└── env.py               # KHÔNG SỬA nhánh eval_mode

configs/
└── default.yaml         # SỬA (B): thêm khóa init_from: null

tests/
└── test_init_from.py    # MỚI (B): test nạp trọng số, giữ step=0, từ chối xung đột/lệch shape

docs/PLAN.md             # SỬA (cả nhóm): cập nhật bảng mục 5 cho các lần chạy thử, chính, dự phòng
```

**Structure Decision**: Giữ nguyên kiến trúc repo; chỉ bổ sung `init_from` tối thiểu vào `train.py` và `configs/default.yaml` kèm tệp test riêng.

## Phân công và thứ tự

| Bước | Ai | Phụ thuộc | Đầu ra |
|---|---|---|---|
| 1 | B | — | `tests/test_init_from.py`, sửa `train.py` + `configs/default.yaml`, PR & merge (`pytest -q` qua hết) |
| 2 | Cả nhóm (A, B, C) | Bước 1 merge | 3 lần chạy thử 1M bước song song trên 3 máy (`2-1`, `3-1`, `6-1`) |
| 3 | B | Bước 2 | Bảng so sánh tỉ lệ `x / độ dài màn`, quyết định chọn màn thưởng |
| 4 | B (máy C) | Bước 3 | Chạy tiếp màn thắng lên 10M bước (kiểm mốc 4M; chạy dự phòng nếu kẹt) |
| 5 | B | Bước 4 | Đánh giá 20 lượt, chọn checkpoint nộp, xuất `ket-qua-<màn>.json`, `<màn>.mp4`, up Drive |
| 6 | A | Bước 5 | Phân tích thất bại (checkpoint giữa & checkpoint nộp, phân bố `x_pos`, video) |

## Complexity Tracking

Không có vi phạm Constitution nào cần giải trình.
