# Implementation Plan: Thí nghiệm so sánh γ và script vẽ đồ thị

**Branch**: `004-gamma-experiment` (code trên nhánh cá nhân, merge qua PR) | **Date**: 2026-11-28 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/004-gamma-experiment/spec.md`

## Summary

Feature gồm hai phần chính do **C** phụ trách (máy A, B hỗ trợ chạy khi rảnh):

- **Thí nghiệm so sánh một yếu tố (US1, US2, US4)**: so sánh `γ = 0.9` (mặc định) với `γ = 0.99` trên màn `1-1`,
  mỗi cấu hình **2 seed** (`seed = 1, 2`), ngân sách **3 triệu bước** mỗi lần, khởi tạo từ đầu, không bật mẹo
  huấn luyện. Giả thuyết và thiết kế thí nghiệm được viết và **commit trước** khi khởi chạy bất kỳ lần chạy nào
  (constitution VI). Sau 4 lần chạy, đánh giá checkpoint cuối của mỗi lần bằng đúng lệnh của đề (20 lượt,
  `seed 2026`) và phân tích kết quả cho Mục 4 báo cáo.
- **Script vẽ đồ thị dùng chung (US3)**: thêm `mario_ppo/plot.py` (CLI `python -m mario_ppo.plot`) cùng bộ test
  `tests/test_plot.py` (viết trước theo constitution IV). Script hỗ trợ:
  1. Vẽ 6 đường cong học theo `global_step` từ một hoặc nhiều `progress.csv` (đơn lẻ hoặc gộp nhiều seed:
     trung bình + dải min–max).
  2. Vẽ phân bố (histogram) vị trí `x` cuối lượt từ một hoặc nhiều tệp JSON của `evaluate.py`, có vạch đánh dấu
     vị trí cột cờ nếu biết.
  Dùng chung cho màn 1-1 (R01/R02), màn thưởng (feature 003) và thí nghiệm γ (feature 004).

Không sửa `mario_ppo/evaluate.py`, nhánh `eval_mode` của `mario_ppo/env.py`, `configs/default.yaml` hay bất kỳ
test có sẵn nào.

## Technical Context

**Language/Version**: Python 3.12 (như feature 001, 002)

**Primary Dependencies**: như feature 001 + thêm `matplotlib` vào `pyproject.toml` và `uv.lock` (backend `Agg`,
không cần giao diện đồ họa)

**Storage**:
- Thí nghiệm: `runs/1-1/exp-gamma09-s1/`, `runs/1-1/exp-gamma09-s2/`, `runs/1-1/exp-gamma099-s1/`,
  `runs/1-1/exp-gamma099-s2/` (không commit; bản sao lên Google Drive nhóm)
- Hình xuất ra: `runs/figures/` hoặc thư mục người dùng chỉ định bằng `--out` (không commit ảnh nặng vào git)
- Tài liệu thí nghiệm: `specs/004-gamma-experiment/experiment-design.md` (commit trước khi chạy) và
  `specs/004-gamma-experiment/experiment-results.md` (sau khi chạy xong)

**Testing**: pytest; thêm `tests/test_plot.py` (tệp test mới của nhóm, không sửa 42 test có sẵn) kiểm phần đọc
CSV/JSON, báo lỗi thiếu tệp/cột/rỗng, gộp nhiều seed, tính mốc đạt ngưỡng và xuất ảnh không cần GUI

**Target Platform**: Windows 11 (PowerShell); chạy headless không cần màn hình/GUI

**Project Type**: thí nghiệm RL + công cụ CLI vẽ đồ thị (`python -m mario_ppo.plot`)

**Performance Goals**:
- 4 lần chạy × 3M bước: mỗi lần ≈ 2.2 giờ trên máy C (≈ 377 bước/giây), ≈ 2.8 giờ trên máy A (≈ 302 bước/giây),
  ≈ 5.6 giờ trên máy B (≈ 148 bước/giây)
- Script vẽ đồ thị chạy trong < 5 giây cho một bộ hình

**Constraints**:
- Tuần 3 **ưu tiên máy cho màn thưởng (feature 003)** vì đáng 15 điểm; 4 lần chạy thí nghiệm chạy xen kẽ khi
  máy rảnh
- Không dùng lại R01 (5M bước) vì lịch `lr` giảm tuyến tính theo `total_steps` khác lần chạy 3M bước (research R1)
- Giữ `numpy<2` khi cập nhật `pyproject.toml` và `uv.lock` (ràng buộc `nes-py 8.2.1`)

**Scale/Scope**: 4 lần chạy × 3M bước; 4 lần chạy `evaluate.py`; 1 module mới `mario_ppo/plot.py`; 1 tệp test
`tests/test_plot.py`; 2 tài liệu thí nghiệm (thiết kế + kết quả)

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| # | Nguyên tắc | Kiểm tra trong plan này | Trước P0 | Sau P1 |
|---|---|---|---|---|
| I | Bất biến giao thức đánh giá | Không sửa `evaluate.py` và `env.py`; đánh giá 4 checkpoint cuối bằng đúng lệnh của đề (20 lượt, seed 2026) | ✅ | ✅ |
| II | Đầu vào mạng chỉ là khung hình | Không sửa mạng hay quan sát | ✅ | ✅ |
| III | Tự cài, không trọng số ngoài | Cả 4 lần chạy khởi tạo từ đầu; script vẽ là công cụ phân tích, không thay thuật toán RL | ✅ | ✅ |
| IV | Test trước, huấn luyện sau | Viết `tests/test_plot.py` trước rồi mới cài `mario_ppo/plot.py`; giữ nguyên 42 test cũ và chạy `pytest -q` xanh toàn bộ trước khi chạy thí nghiệm | ✅ | ✅ |
| V | Tái lập | Đặt tên `run_dir` rõ ràng; chỉ ghi đè dòng lệnh trên `configs/default.yaml`; ghi đủ 4 dòng E01–E04 (cấu hình, phần cứng, sps, thời gian) vào `docs/PLAN.md` mục 5; chép bản sao lên Drive | ✅ | ✅ |
| VI | Thí nghiệm một yếu tố | Chỉ đổi duy nhất `algo.gamma` (0.9 vs 0.99); giữ nguyên mọi tham số khác và không bật mẹo; 2 seed mỗi cấu hình; commit `experiment-design.md` có giả thuyết **trước** khi khởi chạy | ✅ | ✅ |
| VII | Giữ giao diện ActorCritic | Không đụng `model.py` | ✅ | ✅ |

Kết quả: qua cổng.

## Project Structure

### Documentation (this feature)

```text
specs/004-gamma-experiment/
├── spec.md
├── plan.md                         # File này
├── research.md                     # Phase 0: quyết định thiết kế thí nghiệm và đồ thị
├── data-model.md                   # Phase 1: cấu trúc lần chạy E01–E04, CSV, JSON, chuỗi gộp
├── quickstart.md                   # Phase 1: lệnh vẽ đồ thị, lệnh chạy 4 lần thí nghiệm & đánh giá
├── contracts/
│   └── plot-and-experiment.md      # giao diện CLI & hàm lõi mario_ppo/plot.py, test, quy ước lệnh
├── checklists/requirements.md
├── experiment-design.md            # US1 (C): giả thuyết & thiết kế thí nghiệm (commit trước khi chạy)
├── experiment-results.md           # US4 (C): bảng đánh giá, số bước tới ngưỡng, phân tích kết luận
└── tasks.md                        # danh sách task theo phase
```

### Source Code (repository root)

```text
pyproject.toml                      # SỬA (C): thêm matplotlib (giữ numpy<2)
uv.lock                             # SỬA (C): cập nhật bằng `uv lock`

mario_ppo/
├── plot.py                         # MỚI (C): CLI và hàm vẽ đường cong học + histogram vị trí x
├── evaluate.py                     # CẤM SỬA
└── env.py                          # KHÔNG SỬA

configs/
└── default.yaml                    # KHÔNG SỬA (dùng ghi đè dòng lệnh algo.total_steps / algo.gamma / seed)

tests/
└── test_plot.py                    # MỚI (C): test đọc CSV/JSON, lỗi đầu vào, gộp seed, vẽ headless

docs/PLAN.md                        # SỬA (C): ghi 4 dòng E01–E04 vào bảng theo dõi mục 5
runs/                               # không commit; chép kết quả lên Google Drive nhóm
```

**Structure Decision**: đặt script vẽ ở `mario_ppo/plot.py` để gọi thống nhất qua `python -m mario_ppo.plot`
giống `mario_ppo.train` và `mario_ppo.evaluate`, không tạo thư mục `scripts/` rải rác và không cần sửa cấu hình
package trong `pyproject.toml`.

## Phân công và thứ tự

| Bước | Ai | Phụ thuộc | Đầu ra |
|---|---|---|---|
| 1 | C | Feature 002 xong | `experiment-design.md` (giả thuyết + thiết kế) commit lên nhánh |
| 2 | C | Song song bước 1 | Thêm `matplotlib`, viết `tests/test_plot.py` (đỏ) → cài `mario_ppo/plot.py` (xanh) → thử trên R01 → mở PR (B review) |
| 3 | C (+ máy A/B khi rảnh) | Bước 1 đã commit, ưu tiên máy sau feature 003 | Chạy 4 lần E01–E04 (3M bước mỗi lần) và chạy `evaluate.py` 20 lượt trên 4 checkpoint cuối |
| 4 | C | Bước 2, 3 | Vẽ hình gộp seed, ghi `experiment-results.md`, điền `docs/PLAN.md` mục 5, tải lên Drive |

## Complexity Tracking

Không có vi phạm Constitution nào cần ngoại lệ trong feature này.
