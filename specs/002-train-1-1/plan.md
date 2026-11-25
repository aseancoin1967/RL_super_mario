# Implementation Plan: Huấn luyện tác tử vượt màn 1-1

**Branch**: `002-train-1-1` (code trên nhánh cá nhân, merge qua PR) | **Date**: 2026-11-25 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/002-train-1-1/spec.md`

## Summary

Hai lần chạy song song trên hai máy, rồi đánh giá chính thức để chọn checkpoint nộp:

- **R01 (B)**: `configs/default.yaml` gần như nguyên vẹn, chỉ ghi đè những gì phần cứng bắt buộc
  (`run_dir`, `torch_threads`, và nếu thiếu RAM thì `num_envs=8, num_steps=512` để giữ nguyên 4096 mẫu
  mỗi lần cập nhật). 5M bước; kéo dài tối đa 8M bằng `resume` nếu chưa đạt mà còn tăng.
- **R02 (C)**: như R01 + hai mẹo chỉ dùng khi huấn luyện: `NoProgressTruncation` (cắt lượt sau 200 bước
  tác tử không tiến) và `FlagBonus` (+5 vào thành phần x khi chạm cờ). A viết hai wrapper, bật trong khối
  `if not eval_mode:` của `make_env`, đọc khóa từ mục `env:` của cấu hình; mặc định tắt.
- **Đánh giá (B)**: lệnh của đề, 20 lượt seed 2026, trên 3 checkpoint cuối của mỗi lần chạy; chọn
  flag_rate cao nhất, hòa thì `mean_x_pos` cao hơn.

Không sửa `train.py` (ngoài PR #2 đã có), `evaluate.py`, nhánh `eval_mode`.

## Technical Context

**Language/Version**: Python 3.12 (như feature 001)

**Primary Dependencies**: như feature 001; không thêm thư viện

**Storage**: `runs/1-1/<tên-lần-chạy>/` (config.yaml, progress.csv, evals.csv, checkpoints/step_*.pt,
videos/step_*.mp4); bản sao của lần chạy nộp lên Google Drive nhóm; kết quả đánh giá `ket-qua-1-1.json`, `1-1.mp4`

**Testing**: pytest; thêm `tests/test_tricks.py` (tệp test mới của nhóm, không sửa test có sẵn) cho hai wrapper mẹo

**Target Platform**: Windows 11; máy chạy R01 là máy có bước/giây cao nhất ở T030 của feature 001. Laptop B
(i5-1135G7, 4 lõi / 8 luồng, 7.8 GB RAM, không GPU) ước lượng 150–190 bước/giây

**Project Type**: huấn luyện / thí nghiệm, dùng CLI có sẵn `python -m mario_ppo.train`, `python -m mario_ppo.evaluate`

**Performance Goals**: flag_rate ≥ 0.8 (20 lượt) trong ≤ 5M bước (tối đa 8M); một lần chạy 5M xong trong ≤ 10 giờ
trên máy được chọn

**Constraints**: phụ thuộc feature 001 đạt 35/35 và PR #2 (spawn trên Windows) đã merge; RAM 7.8 GB trên máy B;
`--config` thay hẳn `default.yaml` (không ghép) nên tệp cấu hình riêng phải đầy đủ

**Scale/Scope**: 2 lần chạy × 5–8M bước; 2 wrapper mới (khoảng 40 dòng); 1 tệp cấu hình; 1 tệp test; khoảng 6 lần
chạy `evaluate.py`

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| # | Nguyên tắc | Kiểm tra trong plan này | Trước P0 | Sau P1 |
|---|---|---|---|---|
| I | Bất biến giao thức đánh giá | Mẹo chỉ bật trong `if not eval_mode:`; không sửa `evaluate.py`; đánh giá chính thức dùng đúng lệnh của đề | ✅ | ✅ |
| II | Đầu vào mạng chỉ là khung hình | Hai wrapper đọc `info["x_pos"]`, `info["flag_get"]` chỉ để đổi phần thưởng / cờ `truncated`; không đổi quan sát ([contracts](contracts/tricks-and-runs.md)) | ✅ | ✅ |
| III | Tự cài, không trọng số ngoài | Huấn luyện từ đầu; không tải checkpoint ngoài | ✅ | ✅ |
| IV | Test trước, huấn luyện sau | R01/R02 chỉ chạy sau 35/35; wrapper mẹo có test riêng trước khi bật trong R02 | ✅ | ✅ |
| V | Tái lập | `run_dir` có tên; `config.yaml` tự lưu; bảng theo dõi trong `docs/PLAN.md`; lưu bản `config.yaml` gốc trước khi kéo dài | ✅ | ✅ |
| VI | Thí nghiệm một yếu tố | R02 đổi hai yếu tố cùng lúc: được phép vì R02 là **phương án dự phòng**, không phải thí nghiệm so sánh (thí nghiệm ở feature 004); báo cáo không được kết luận nhân quả từ R01 so với R02 | ✅ | ✅ |
| VII | Giữ giao diện ActorCritic | Không đổi kiến trúc trong feature này | ✅ | ✅ |

Kết quả: qua cổng.

## Project Structure

### Documentation (this feature)

```text
specs/002-train-1-1/
├── spec.md
├── plan.md              # File này
├── research.md          # Phase 0
├── data-model.md        # Phase 1: lần chạy, checkpoint, kết quả đánh giá, bảng theo dõi
├── quickstart.md        # Phase 1: lệnh chạy R01/R02, kéo dài, đánh giá, chọn checkpoint
├── contracts/
│   └── tricks-and-runs.md   # giao diện 2 wrapper, khóa cấu hình, quy ước lệnh
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks
```

### Source Code (repository root)

```text
mario_ppo/
├── wrappers.py      # SỬA (A): thêm NoProgressTruncation, FlagBonus ở mục "Wrapper bổ sung của nhóm"
├── env.py           # SỬA (A): bật 2 wrapper trong khối `if not eval_mode:` (không đụng nhánh eval)
├── train.py         # KHÔNG SỬA (đã có bản sửa spawn ở PR #2)
└── evaluate.py      # CẤM SỬA

configs/
├── default.yaml     # KHÔNG SỬA (R01 dùng tệp này + ghi đè dòng lệnh)
└── 1-1-tricks.yaml  # MỚI (A/C): bản sao đầy đủ default.yaml + env.max_no_progress_steps, env.flag_bonus

tests/
└── test_tricks.py   # MỚI (A): test 2 wrapper mẹo với môi trường giả

docs/PLAN.md         # SỬA (B, C): bảng theo dõi lần chạy mục 5
runs/                # không commit; bản sao lần chạy nộp lên Google Drive
```

**Structure Decision**: giữ cấu trúc kho mã; chỉ thêm ở các chỗ giảng viên dành cho nhóm (cuối `wrappers.py`,
khối `if not eval_mode:`, thư mục `configs/`).

## Phân công và thứ tự

| Bước | Ai | Phụ thuộc | Đầu ra |
|---|---|---|---|
| 0 | cả nhóm | 001 đạt 35/35, PR #2 merge | T030 của 001: bước/giây từng máy → chọn máy R01, máy R02 |
| 1 | B | bước 0 | R01 khởi chạy; kiểm RAM, bước/giây trong 15 phút đầu |
| 1 | A | 001 xong | 2 wrapper + test_tricks + env.py + `configs/1-1-tricks.yaml`, PR |
| 2 | C | wrapper của A merge | R02 khởi chạy trên máy thứ hai |
| 3 | B, C | mốc 1M | kiểm ngưỡng x ≥ 600; dưới ngưỡng thì dừng soát |
| 4 | B | R01, R02 xong 5M | đánh giá 3 checkpoint cuối mỗi lần chạy; quyết định kéo dài hay không |
| 5 | B | bước 4 | checkpoint nộp, `ket-qua-1-1.json`, `1-1.mp4`, bảng theo dõi, Drive |

## Complexity Tracking

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| R02 đổi 2 yếu tố cùng lúc (nguyên tắc VI chỉ áp cho thí nghiệm so sánh) | R02 là dự phòng để tăng khả năng đạt 0.8 trong thời gian ngắn; không dùng để kết luận | Hai lần chạy riêng cho từng mẹo cần thêm một máy và vài giờ mà nhóm không có; thí nghiệm một yếu tố để cho feature 004 |
