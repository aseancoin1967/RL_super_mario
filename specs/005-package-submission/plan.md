# Implementation Plan: Đóng gói và kiểm tra bài nộp

**Branch**: `005-package-submission` (code trên nhánh cá nhân, merge qua PR) | **Date**: 2026-12-05 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/005-package-submission/spec.md`

## Summary

Tạo công cụ CLI `python -m mario_ppo.package` (do **A** phụ trách chính) gồm 2 lệnh con để đóng gói và kiểm tra bài nộp `nhom-<số>.zip` theo Mục 7 của đề:

1. **`build`**: Đọc manifest `configs/submission.yaml`, gom mã nguồn sạch từ commit `HEAD` (không lấy file chưa commit, `.venv/`, `runs/` ngoài danh sách, `.specify/feature.json`) cùng hồ sơ kết quả của `1-1` và màn thưởng `6-1`, báo cáo PDF và slide thành `nhom-<số>.zip`. Hỗ trợ `--allow-partial` cho gói thử trước 8/12.
2. **`verify`**: Giải nén `nhom-<số>.zip` vào thư mục tạm sạch, kiểm tra đủ tệp bắt buộc, không chứa tệp cấm, `evaluate.py` & nhánh `eval_mode` của `env.py` khớp bản gốc (`8840995`), báo cáo PDF ≤ 8 trang, chạy `pytest -q`, và chạy lại `evaluate.py` (20 lượt, seed 2026) so khớp `flag_rate` với JSON trong gói.
3. **Danh sách duyệt tay**: Tạo `specs/005-package-submission/submission-checklist.md` để cả nhóm rà soát nội dung báo cáo & slide trước khi nộp.

## Technical Context

**Language/Version**: Python 3.12 (`.venv` quản lý bởi `uv`)

**Primary Dependencies**: Thư viện chuẩn Python (`zipfile`, `tempfile`, `subprocess`, `argparse`, `re`), `OmegaConf` (đã có sẵn trong `pyproject.toml`) — không cần thêm thư viện mới

**Storage**: `configs/submission.yaml` (commit vào git); tệp nén đầu ra `nhom-<số>.zip` (không commit vào git, thêm `nhom-*.zip` vào `.gitignore`)

**Testing**: `pytest` (59 test hiện có + `tests/test_package.py` mới)

**Target Platform**: Windows 11 (PowerShell, `PYTHONUTF8=1`)

**Project Type**: CLI đóng gói & kiểm tra (`python -m mario_ppo.package build|verify`)

**Performance Goals**: Đóng gói + kiểm tra đầy đủ (kể cả chạy lại `evaluate.py` 2 màn) dưới 15 phút; có gói thử trước 8/12/2026; gói chính thức trước 15/12/2026

**Constraints**: Không sửa `mario_ppo/evaluate.py`, nhánh `eval_mode` của `mario_ppo/env.py`, hay các test có sẵn; `verify` không làm thay đổi thư mục làm việc của nhóm

**Scale/Scope**: 1 module mới `mario_ppo/package.py`, 1 manifest `configs/submission.yaml`, 1 file test `tests/test_package.py`, 1 checklist duyệt tay `submission-checklist.md`

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| # | Nguyên tắc | Kiểm tra trong plan này | Trước P0 | Sau P1 |
|---|---|---|---|---|
| I | Bất biến giao thức đánh giá | Không sửa `evaluate.py` và nhánh `eval_mode` của `env.py`; `verify` kiểm tra trực tiếp điều này trên gói zip | ✅ | ✅ |
| II | Đầu vào mạng chỉ là khung hình | Không đụng mạng hay quan sát | ✅ | ✅ |
| III | Tự cài, không trọng số ngoài | Chỉ đóng gói checkpoint của chính nhóm (`1-1` R01 và `6-1` R05) | ✅ | ✅ |
| IV | Test trước, huấn luyện sau | Viết `tests/test_package.py` trước rồi mới cài `mario_ppo/package.py`; giữ nguyên 59 test cũ | ✅ | ✅ |
| V | Tái lập | `configs/submission.yaml` khai báo tường minh toàn bộ tệp nộp; `verify` chạy lại `evaluate.py` trên gói sạch | ✅ | ✅ |
| VI | Thí nghiệm một yếu tố | Không chạy thí nghiệm mới trong feature này | ✅ | ✅ |
| VII | Giữ giao diện ActorCritic | Không đụng `model.py` | ✅ | ✅ |

## Project Structure

### Documentation (this feature)

```text
specs/005-package-submission/
├── spec.md
├── plan.md                   # File này
├── research.md               # Phase 0: git archive, manifest, kiểm tra PDF/8840995, verify sạch
├── data-model.md             # Phase 1: SubmissionManifest, SubmissionArchive, VerificationReport
├── quickstart.md             # Phase 1: lệnh đóng gói thử và đóng gói chính thức
├── contracts/
│   └── package-and-verify.md # Phase 1: hợp đồng CLI build/verify và test_package.py
├── submission-checklist.md   # Danh sách duyệt tay (tạo ở bước implement)
├── checklists/requirements.md
└── tasks.md                  # Sinh ở bước /speckit-tasks
```

### Source Code (repository root)

```text
mario_ppo/
├── package.py                # MỚI (A): CLI build & verify gói nộp
├── evaluate.py               # CẤM SỬA
└── env.py                    # CẤM SỬA nhánh eval_mode

configs/
└── submission.yaml           # MỚI (A): danh sách tệp kết quả 1-1, 6-1, báo cáo PDF, slide

tests/
└── test_package.py           # MỚI (A): test build, verify, tệp thiếu/cấm, PDF > 8 trang, evaluate.py bị sửa

.gitignore                    # SỬA (A): thêm nhom-*.zip nếu chưa có
```

**Structure Decision**: Thêm `mario_ppo/package.py` song song với `mario_ppo/plot.py`, dùng lại `OmegaConf` và thư viện chuẩn Python, không thêm dependency mới.

## Phân công và thứ tự

| Bước | Ai | Phụ thuộc | Đầu ra |
|---|---|---|---|
| 1 | A | — | `tests/test_package.py` (đỏ) → `mario_ppo/package.py` + `configs/submission.yaml` → `pytest -q` xanh |
| 2 | A | Bước 1 | Chạy thử đóng gói & `verify` cho `1-1` trước 8/12; PR để B/C review & merge |
| 3 | B, C, A | Tuần 4 | Hoàn thiện báo cáo PDF (≤ 8 trang, A ghép) và slide (C ghép); gom file từ Drive |
| 4 | A & cả nhóm | Bước 3 | Đóng gói chính thức `nhom-<số>.zip`, `verify` đạt 100%, duyệt `submission-checklist.md` trước 15/12 |

## Complexity Tracking

Không có vi phạm Constitution nào cần giải trình.
