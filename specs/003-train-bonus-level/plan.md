# Implementation Plan: Huấn luyện tác tử vượt màn thưởng

**Branch**: `003-train-bonus-level` (code trên nhánh cá nhân, merge qua PR) | **Date**: 2026-11-27 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/003-train-bonus-level/spec.md`

## Summary

Bốn bước, B làm chính:

1. **Code (B)**: thêm khóa `init_from` vào `train.py`: chỉ nạp trọng số từ checkpoint, số bước, bộ tối ưu và lịch tốc
   độ học bắt đầu lại; từ chối khi dùng cùng `resume` hoặc khi kiến trúc / tập hành động khác. Test viết trước trong
   tệp mới `tests/test_transfer.py` ([research R1](research.md), [contract](contracts/transfer-and-runs.md)).
2. **Chọn màn (cả nhóm)**: đo độ dài 2-1, 3-1, 6-1 bằng cách chơi tay (R3); mỗi máy chạy thử một màn, khởi tạo từ R01
   5M, khai báo 10M bước, dừng ở 1M (R4); chọn màn có x / độ dài cao nhất (R6).
3. **Lần chạy chính (B, máy C)**: chạy tiếp lần chạy thử của màn thắng tới 10M; ở 4M nếu kẹt thì chuyển sang dự phòng
   R06 = khởi tạo lại từ R01 5M + hai mẹo của feature 002 (R7).
4. **Đánh giá, hồ sơ (B), phân tích thất bại (A)**: như feature 002 với `--level <màn>` (R8).

Không sửa `evaluate.py`, nhánh `eval_mode` của `env.py`, `configs/default.yaml`, test có sẵn.

## Technical Context

**Language/Version**: Python 3.12 (như feature 001, 002)

**Primary Dependencies**: như feature 001; không thêm thư viện. Đo độ dài màn dùng `nes_py.app.play_human` và
`gym_super_mario_bros` đã có trong `.venv`

**Storage**: `runs/<màn>/<tên-lần-chạy>/` (như 002, thêm `config-0-1M.yaml` khi chạy tiếp); kết quả nộp
`ket-qua-<màn>.json`, `<màn>.mp4`; bản sao lần chạy nộp lên Google Drive

**Testing**: pytest; thêm `tests/test_transfer.py` (6 test, không tạo môi trường Mario); tổng dự kiến 59 test (42 cũ + 11 của `tests/test_plot.py` feature 004 + 6 mới)

**Target Platform**: Windows 11; 3 máy chạy thử song song (C 377, A 171–302, B 148 bước/giây); lần chạy chính trên máy C

**Project Type**: huấn luyện / thí nghiệm, CLI có sẵn `python -m mario_ppo.train`, `python -m mario_ppo.evaluate`

**Performance Goals**: flag_rate ≥ 0.8 (20 lượt) trên màn thưởng trong ≤ 10M bước; chọn màn trong 1 ngày; lần chạy
chính 9M bước còn lại khoảng 6.6 giờ trên máy C

**Constraints**: hết tuần 3 (8/12/2026); `--config` thay hẳn `default.yaml` nên R06 dùng `configs/1-1-tricks.yaml` + ghi
đè `level`; `train()` ghi đè `config.yaml` khi chạy tiếp nên phải chép bản 0–1M trước

**Scale/Scope**: khoảng 25 dòng code trong `train.py` (2 hàm + 2 lệnh gọi); 1 tệp test; 3 lần chạy thử × 1M; 1 lần chạy
chính tới 10M (tối đa thêm R06 10M); khoảng 6–8 lần chạy `evaluate.py`

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| # | Nguyên tắc | Kiểm tra trong plan này | Trước P0 | Sau P1 |
|---|---|---|---|---|
| I | Bất biến giao thức đánh giá | Chỉ sửa `train.py`; không đụng `evaluate.py`, nhánh `eval_mode`; mẹo của R06 vẫn chỉ trong `if not eval_mode:` (có sẵn từ 002); đánh giá dùng đúng lệnh của đề với `--level` | ✅ | ✅ |
| II | Đầu vào mạng chỉ là khung hình | Không đổi quan sát; script đo độ dài màn đọc vị trí x để đo, không đưa vào mạng | ✅ | ✅ |
| III | Tự cài, không trọng số ngoài | `init_from` chỉ dùng checkpoint R01 của nhóm | ✅ | ✅ |
| IV | Test trước, huấn luyện sau | `tests/test_transfer.py` viết trước, thấy đỏ rồi mới cài; chạy thử chỉ sau khi toàn bộ test qua (dự kiến 59) | ✅ | ✅ |
| V | Tái lập | `init_from` lưu trong `config.yaml` và checkpoint; `config-0-1M.yaml` giữ nguồn khởi tạo khi chạy tiếp; bảng theo dõi ghi khởi tạo, phần cứng, thời gian | ✅ | ✅ |
| VI | Thí nghiệm một yếu tố | 3 lần chạy thử chỉ khác màn (để chọn màn, không phải thí nghiệm so sánh); R06 đổi 2 yếu tố vì là dự phòng, không kết luận nhân quả | ✅ | ✅ |
| VII | Giữ giao diện ActorCritic | Không đổi kiến trúc; `load_init_weights` từ chối checkpoint khác kiến trúc | ✅ | ✅ |

Kết quả: qua cổng.

## Project Structure

### Documentation (this feature)

```text
specs/003-train-bonus-level/
├── spec.md
├── plan.md              # File này
├── research.md          # Phase 0: R1–R8
├── data-model.md        # Phase 1: màn ứng viên, lần chạy, ràng buộc ngân sách
├── quickstart.md        # Phase 1: lệnh kiểm tra, chạy thử, chạy tiếp, dự phòng, đánh giá
├── contracts/
│   └── transfer-and-runs.md   # khóa init_from, 2 hàm, 6 test, quy ước lần chạy
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks
```

### Source Code (repository root)

```text
mario_ppo/
├── train.py         # SỬA (B): check_start_options, load_init_weights, 2 lệnh gọi trong train()
├── env.py           # KHÔNG SỬA (mẹo đã có từ 002)
└── evaluate.py      # CẤM SỬA

configs/
├── default.yaml     # KHÔNG SỬA (init_from đặt bằng dòng lệnh)
└── 1-1-tricks.yaml  # KHÔNG SỬA (R06 dùng + ghi đè level)

tests/
└── test_transfer.py # MỚI (B): 6 test

docs/PLAN.md         # SỬA (B): dòng R03–R05 (và R06 nếu có) ở mục 5
runs/                # không commit; lần chạy nộp lên Google Drive
```

**Structure Decision**: giữ cấu trúc kho mã; code mới chỉ trong `train.py` (tệp "CÓ SẴN" nhưng không bị cấm sửa,
đã sửa một lần ở PR #2), thêm một tệp test mới.

## Phân công và thứ tự

| Bước | Ai | Phụ thuộc | Đầu ra |
|---|---|---|---|
| 1 | B | feature 002 xong | `tests/test_transfer.py` (đỏ) → `init_from` (59 passed) → kiểm tra quickstart bước 1 → PR, A review |
| 1 | một người (gợi ý A) | không | độ dài 1-1, 2-1, 3-1, 6-1 (quickstart bước 2) |
| 2 | C, A, B | PR bước 1 merge | R03, R04, R05 chạy thử tới 1M, chép lên Drive |
| 3 | B | bước 2 | bảng so sánh, chọn màn, ghi `eval-results.md`, `docs/PLAN.md` |
| 4 | B (máy C) | bước 3 | chạy tiếp tới 10M; mốc 4M; R06 nếu kẹt |
| 5 | B | bước 4 | đánh giá 3 checkpoint cuối, `ket-qua-<màn>.json`, `<màn>.mp4`, hồ sơ, Drive |
| 6 | A | bước 5 | phân tích thất bại màn thưởng |

Máy C dành cho màn thưởng từ bước 2 tới bước 5; thí nghiệm γ (feature 004) dùng máy A, B trong lúc đó.

## Complexity Tracking

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| R06 (nếu chạy) đổi 2 yếu tố so với lần chạy chính | Dự phòng để tăng khả năng đạt 0.8 trước 8/12; không dùng để kết luận | Thử từng mẹo riêng cần thêm 10M bước mỗi lần, không đủ thời gian máy |
