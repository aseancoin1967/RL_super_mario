# Research: Feature 005 — Đóng gói và kiểm tra bài nộp

**Feature**: `005-package-submission` | **Date**: 2026-12-05

## R1. Lấy mã nguồn sạch vào gói nộp (FR-002, FR-005)

- **Decision**: Dùng `git ls-files -z` (trên nhánh hiện tại / `HEAD`) kết hợp `git show HEAD:<path>` (hoặc `git archive --format=tar HEAD`) để trích xuất đúng các tệp mã nguồn đã commit (`mario_ppo/`, `configs/`, `tests/`, `docs/`, `specs/`, `pyproject.toml`, `uv.lock`, `README.md`, `de-bai.md`), loại trừ các tệp/thư mục cấu hình riêng nếu có trong danh sách cấm.
- **Rationale**: Bảo đảm 100% mã nguồn trong gói khớp trạng thái đã commit, không bị lẫn tệp nháp chưa commit, `.venv/`, `__pycache__/`, `.pytest_cache/`, `runs/` ngoài danh sách nộp, hay `.specify/feature.json`.
- **Alternatives considered**:
  - Copy trực tiếp thư mục làm việc rồi lọc bằng `shutil.ignore_patterns`: dễ sót tệp untracked hoặc nhật ký cá nhân.

## R2. Tệp khai báo nội dung (`configs/submission.yaml`, FR-006)

- **Decision**: Lưu danh sách tệp kết quả của các màn nộp (`1-1`, `6-1`), báo cáo PDF và slide trong `configs/submission.yaml` (đọc bằng `OmegaConf.load`, đã có sẵn trong `pyproject.toml`). Cho phép cờ `--dry-run` / `--allow-partial` khi đóng gói thử trước 8/12 (chỉ có `1-1`, chưa có `6-1` hoặc chưa có báo cáo PDF/slide).
- **Rationale**: Tệp YAML được commit để cả 3 thành viên tạo ra cùng cấu trúc gói `nhom-<số>.zip` lặp lại được (FR-006, SC-005).
- **Alternatives considered**:
  - Truyền tất cả đường dẫn qua CLI: dài dòng, dễ gõ nhầm giữa các lần đóng gói.

## R3. Kiểm tra bất biến `evaluate.py` và nhánh `eval_mode` của `env.py` (FR-008)

- **Decision**: Trong bước `verify`, so sánh nội dung `mario_ppo/evaluate.py` trong gói giải nén với bản gốc ở commit `8840995` (`git show 8840995:mario_ppo/evaluate.py`). Với `mario_ppo/env.py`, kiểm tra phần định nghĩa hàm `make_env` nhánh `if eval_mode:` (hoặc so sánh AST / diff từng dòng ngoài khối `if not eval_mode:`) khớp với `8840995:mario_ppo/env.py`.
- **Rationale**: Đáp ứng constitution I và FR-008 ngay cả khi kiểm tra trên bản giải nén từ file zip.
- **Alternatives considered**:
  - Chỉ chạy `git diff` trên thư mục làm việc: không kiểm tra được nội dung thực tế đã đóng gói bên trong file zip (vi phạm FR-007).

## R4. Đếm số trang báo cáo PDF ≤ 8 trang (FR-011)

- **Decision**: Cài hàm `count_pdf_pages(path)` bằng Python chuẩn (tìm các object `/Type /Page` không phải `/Type /Pages`, hoặc đọc `/Count` trong root `/Pages` dictionary nếu tệp không nén object stream), kết hợp hỗ trợ tùy chọn `pypdf` nếu môi trường có sẵn. Viết test trên tệp PDF mẫu hợp lệ (1 trang, 8 trang, 9 trang) và PDF lỗi.
- **Rationale**: Không phải thêm thư viện mới vào `pyproject.toml` / `uv.lock`, giữ môi trường nhẹ và ổn định trên mọi máy.
- **Alternatives considered**:
  - Thêm `pypdf` vào `pyproject.toml`: phát sinh thay đổi `uv.lock` không cần thiết cho một tác vụ kiểm tra đơn giản.

## R5. Kiểm tra tái lập `evaluate.py` và `pytest` trên thư mục giải nén sạch (FR-009, FR-010, FR-015)

- **Decision**: `verify` giải nén `nhom-<số>.zip` vào `tempfile.TemporaryDirectory()` (không ghi gì vào thư mục làm việc của nhóm, FR-015), đặt `PYTHONPATH` trỏ vào thư mục giải nén và `PYTHONUTF8=1`:
  1. Chạy `sys.executable -m pytest -q` trên `tests/` trong thư mục giải nén.
  2. Với mỗi màn trong manifest, chạy `sys.executable -m mario_ppo.evaluate --ckpt <ckpt_trong_goi> --level <màn> --episodes 20 --seed 2026 --out <tmp_json>` và kiểm tra `flag_rate` khớp chính xác với `ket-qua-<màn>.json` trong gói.
- **Rationale**: Mô phỏng chính xác cách giảng viên giải nén gói và chấm bài (Mục 4 & 7 của đề).
- **Alternatives considered**:
  - Chạy `pytest` trên repo hiện tại: không phát hiện được lỗi thiếu file trong gói zip.
