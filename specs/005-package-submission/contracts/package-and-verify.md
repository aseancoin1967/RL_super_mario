# Contracts: Feature 005 — CLI `mario_ppo.package` & Kiểm tra nộp bài

**Feature**: `005-package-submission` | **Date**: 2026-12-05

## 1. Giao diện CLI `python -m mario_ppo.package`

### Lệnh `build` — Tạo gói nộp
```powershell
python -m mario_ppo.package build `
  --group <số-nhóm> `
  --manifest configs/submission.yaml `
  --out nhom-<số>.zip `
  [--allow-partial]
```
- **Hành vi**:
  1. Đọc `manifest` (`configs/submission.yaml`).
  2. Lấy danh sách tệp mã nguồn đã commit từ git (`HEAD`).
  3. Kiểm tra các tệp kết quả (`config`, `progress`, `evals`, `checkpoint`, `eval_json`, `video`, `report_pdf`, `slides`) có tồn tại trên đĩa; nếu thiếu và không có `--allow-partial` → thoát với mã lỗi khác 0 và liệt kê rõ tệp thiếu.
  4. Tạo file zip `nhom-<số>.zip` (ghi đè sạch, tất cả nằm trong thư mục gốc `nhom-<số>/`), loại bỏ mọi tệp thuộc danh sách cấm (`.venv/`, `__pycache__/`, `.pytest_cache/`, `.specify/feature.json`, `runs/` ngoài manifest).
  5. In tổng số tệp và dung lượng (MB).

### Lệnh `verify` — Kiểm tra gói trong thư mục sạch
```powershell
python -m mario_ppo.package verify `
  --zip nhom-<số>.zip `
  [--baseline-commit 8840995] `
  [--skip-eval] `
  [--skip-pytest] `
  [--allow-partial]
```
- **Hành vi**:
  1. Giải nén `--zip` vào `tempfile.TemporaryDirectory()` (không sửa thư mục làm việc hiện tại).
  2. Kiểm tra danh sách tệp bắt buộc (FR-003, FR-004) và danh sách tệp cấm (FR-005).
  3. Kiểm tra `mario_ppo/evaluate.py` và nhánh `eval_mode` của `mario_ppo/env.py` khớp `baseline-commit` (`8840995`).
  4. Kiểm tra báo cáo PDF ≤ 8 trang (FR-011).
  5. Chạy `pytest -q` trên thư mục giải nén (FR-010).
  6. Chạy `python -m mario_ppo.evaluate --ckpt ... --level <màn> --episodes 20 --seed 2026` cho từng màn trong gói và đối chiếu `flag_rate` với `ket-qua-<màn>.json` (FR-009).
  7. In bảng tổng hợp `PASS / FAIL` từng mục; trả exit code `0` khi đạt 100%, khác `0` nếu có mục `FAIL`.

## 2. Hợp đồng kiểm thử `tests/test_package.py`

Viết trước khi cài `mario_ppo/package.py` (constitution IV), dùng `tmp_path` và tệp giả:
1. Tạo gói chuẩn với dữ liệu giả (1-1 + PDF 4 trang) → cấu trúc zip đúng, không chứa tệp chưa commit hay tệp cấm.
2. Tạo gói khi thiếu tệp bắt buộc (không có `--allow-partial`) → báo lỗi rõ tên tệp thiếu; có `--allow-partial` → tạo được gói thử.
3. Chạy lại `build` 2 lần cùng đầu vào → danh sách tệp bên trong zip giống hệt nhau.
4. `verify` trên gói chuẩn (`--skip-eval --skip-pytest`) → tất cả mục đạt.
5. `verify` trên gói bị sửa `evaluate.py` hoặc bị thêm tệp cấm (`.venv/...`, `.specify/feature.json`) → báo `FAIL` đúng mục.
6. `verify` trên gói có báo cáo PDF > 8 trang (9 trang) → báo `FAIL` mục số trang PDF.
