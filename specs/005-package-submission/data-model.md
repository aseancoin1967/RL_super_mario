# Data Model: Feature 005 — Đóng gói và kiểm tra bài nộp

**Feature**: `005-package-submission` | **Date**: 2026-12-05

## 1. Tệp khai báo nội dung (`SubmissionManifest` — `configs/submission.yaml`)

| Trường | Kiểu | Mô tả |
|---|---|---|
| `group_number` | `int \| str \| null` | Số nhóm (mặc định `null`, truyền qua `--group` khi thầy công bố) |
| `levels` | `dict[str, LevelEntry]` | Bản đồ tên màn (`"1-1"`, `"6-1"`) → thông tin tệp kết quả |
| `report_pdf` | `str` | Đường dẫn tệp báo cáo PDF (≤ 8 trang) |
| `slides` | `str` | Đường dẫn tệp slide trình chiếu (`.pptx` hoặc `.pdf`) |

### `LevelEntry`
| Trường | Kiểu | Đường dẫn đích trong gói |
|---|---|---|
| `run_dir` | `str` | `results/<level>/` |
| `config` | `str` | `results/<level>/config.yaml` |
| `progress` | `str` | `results/<level>/progress.csv` |
| `evals` | `str` | `results/<level>/evals.csv` |
| `checkpoint` | `str` | `results/<level>/checkpoint.pt` (hoặc giữ tên `step_*.pt`) |
| `eval_json` | `str` | `ket-qua-<level>.json` |
| `video` | `str` | `<level>.mp4` |

## 2. Gói nộp (`SubmissionArchive`)

- Tên tệp: `nhom-<số>.zip` (hoặc `nhom-test.zip` khi đóng gói thử).
- Cấu trúc bên trong file zip:
  ```text
  nhom-<số>/
  ├── mario_ppo/
  ├── configs/
  ├── tests/
  ├── docs/
  ├── specs/
  ├── pyproject.toml
  ├── uv.lock
  ├── README.md
  ├── de-bai.md
  ├── ket-qua-1-1.json
  ├── 1-1.mp4
  ├── ket-qua-6-1.json
  ├── 6-1.mp4
  ├── results/
  │   ├── 1-1/ (config.yaml, progress.csv, evals.csv, step_*.pt)
  │   └── 6-1/ (config.yaml, progress.csv, evals.csv, step_*.pt)
  ├── bao-cao.pdf
  └── slide.<pptx|pdf>
  ```

## 3. Báo cáo kiểm tra (`VerificationReport`)

| Hạng mục | Kiểu | Mô tả |
|---|---|---|
| `files_complete` | `bool` | Đủ mọi tệp bắt buộc theo Mục 7 của đề |
| `forbidden_clean` | `bool` | Không chứa `.venv`, `__pycache__`, `.specify/feature.json`, checkpoint thừa |
| `archive_size_mb` | `float` | Tổng dung lượng file zip (MB) |
| `eval_invariant_ok` | `bool` | `evaluate.py` và nhánh `eval_mode` của `env.py` khớp commit `8840995` |
| `pdf_pages` | `int \| null` | Số trang báo cáo PDF (đạt khi ≤ 8) |
| `pytest_passed` | `int` | Số test qua trên bản giải nén sạch |
| `eval_reproduced` | `dict[str, bool]` | Mỗi màn: `flag_rate` chạy lại trùng khớp `ket-qua-<màn>.json` |

## 4. Danh sách duyệt tay (`ManualChecklist` — `specs/005-package-submission/submission-checklist.md`)

Bảng markdown gồm các cột: `Hạng mục | Mô tả kiểm tra | Người kiểm | Ngày | Trạng thái`.
