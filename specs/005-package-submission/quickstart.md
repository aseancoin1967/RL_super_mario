# Quickstart: Feature 005 — Đóng gói và kiểm tra bài nộp

## Bước 1: Chạy test đóng gói (A)
```powershell
$env:PYTHONUTF8 = "1"
.venv\Scripts\python.exe -m pytest -q
```
Đảm bảo toàn bộ test cũ (59) + test mới `tests/test_package.py` đều qua.

## Bước 2: Đóng gói thử cho 1-1 (trước 8/12, A)
```powershell
.venv\Scripts\python.exe -m mario_ppo.package build --group test --out nhom-test.zip --allow-partial
.venv\Scripts\python.exe -m mario_ppo.package verify --zip nhom-test.zip --allow-partial
```
Kiểm tra: gói tạo ra chứa đúng mã nguồn sạch + kết quả `1-1`, `evaluate.py` không đổi, `pytest` và `evaluate.py` chạy lại trên thư mục giải nén cho `flag_rate = 1.00`.

## Bước 3: Chuẩn bị tệp cho gói chính thức (Tuần 4: A, B, C)
1. Tải từ Google Drive nhóm về đúng đường dẫn khai báo trong `configs/submission.yaml`:
   - `1-1` (R01): `config.yaml`, `progress.csv`, `evals.csv`, `step_005001216.pt`, `ket-qua-1-1.json`, `1-1.mp4`
   - `6-1` (màn thưởng 9M): `config.yaml`, `progress.csv`, `evals.csv`, `step_009003008.pt` (hoặc checkpoint nộp), `ket-qua-6-1.json`, `6-1.mp4`
2. Đặt báo cáo PDF (≤ 8 trang) và slide vào đường dẫn khai báo trong `configs/submission.yaml`.

## Bước 4: Đóng gói và kiểm tra chính thức (trước 15/12, A & cả nhóm)
```powershell
.venv\Scripts\python.exe -m mario_ppo.package build --group <số-nhóm> --out nhom-<số-nhóm>.zip
.venv\Scripts\python.exe -m mario_ppo.package verify --zip nhom-<số-nhóm>.zip
```
Cả nhóm duyệt tay `specs/005-package-submission/submission-checklist.md` trước khi nộp `nhom-<số-nhóm>.zip`.
