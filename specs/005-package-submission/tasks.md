# Tasks: Đóng gói và kiểm tra bài nộp

**Input**: Design documents from `/specs/005-package-submission/`
**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/package-and-verify.md](contracts/package-and-verify.md), [quickstart.md](quickstart.md)

**Tests**: Phần code mới (`mario_ppo/package.py`) bắt buộc có test trong tệp mới `tests/test_package.py`. Test viết trước, chạy thấy đỏ, rồi mới cài `mario_ppo/package.py` (constitution IV). Toàn bộ 59 test có sẵn phải giữ nguyên và qua.

**Người làm**: **(A)** làm chính (tạo gói, kiểm tra gói, danh sách duyệt, ghép báo cáo PDF); **(B)** cung cấp tệp kết quả `1-1`, `6-1` trên Drive & review PR; **(C)** ghép slide & review; **(cả nhóm)** duyệt danh sách cuối trước khi nộp.

## Format: `[ID] [P?] [Story] (Người) Mô tả`

- **[P]**: chạy song song được với task khác (khác tệp hoặc khác máy, không phụ thuộc task chưa xong).
- **[Story]**: US1 tạo gói `nhom-<số>.zip`, US2 kiểm tra gói sạch, US3 danh sách duyệt tay (theo [spec.md](spec.md)).

---

## Phase 1: Setup

- [X] T001 (A) `git pull origin main`; đặt `.specify/feature.json` = `{"feature_directory":"specs/005-package-submission"}` (không commit); kiểm tra `.venv\Scripts\python.exe -m pytest -q` (với `$env:PYTHONUTF8="1"`) → `59 passed`; kiểm tra `.gitignore` đã có `nhom-*.zip` (nếu chưa thì bổ sung)

---

## Phase 2: Foundational (Manifest khai báo nội dung)

**Purpose**: Khai báo tường minh các tệp kết quả của `1-1` và `6-1`, báo cáo PDF và slide để cả nhóm dùng chung một cấu hình (FR-006).

- [X] T002 (A) Tạo `configs/submission.yaml` theo `specs/005-package-submission/data-model.md`: khai báo `group_number: null`, `levels.1-1` (`runs/1-1/baseline-s1/...`, `ket-qua-1-1.json`, `1-1.mp4`), `levels.6-1` (`runs/6-1/transfer-s1/...`, `ket-qua-6-1.json`, `6-1.mp4`), `report_pdf: bao-cao.pdf`, `slides: slide.pptx`

---

## Phase 3: User Story 1 & 2 - Tạo gói và kiểm tra gói bằng CLI (Priority: P1, người làm: A) 🎯 MVP

**Goal**: Có CLI `python -m mario_ppo.package build|verify` đạt chuẩn, có test viết trước (FR-001 đến FR-012, FR-014, FR-015).

**Independent Test**: `pytest -q tests/test_package.py` qua hết; chạy `build` và `verify` thử trên `1-1` (`--allow-partial`) báo PASS toàn bộ mục kiểm tra.

### Test trước (phải thấy đỏ)

- [X] T003 [US1] [US2] (A) Tạo `tests/test_package.py` đủ 6 nhóm test ở `specs/005-package-submission/contracts/package-and-verify.md` mục 2 (tạo gói sạch từ `HEAD`, từ chối khi thiếu tệp, `--allow-partial` cho gói thử, lặp lại `build` cho kết quả giống nhau, `verify` PASS gói hợp lệ, `verify` FAIL khi sửa `evaluate.py`/thêm tệp cấm/PDF > 8 trang); chạy `python -m pytest -q tests/test_package.py` → fail vì chưa có `mario_ppo/package.py` (đỏ)

### Cài đặt `mario_ppo/package.py`

- [X] T004 [US1] (A) Cài phần `build` trong `mario_ppo/package.py`: đọc `configs/submission.yaml` bằng `OmegaConf`, trích xuất mã nguồn đã commit bằng `git ls-files -z` / `git show HEAD:<path>` (loại trừ tệp cấm: `.venv/`, `__pycache__/`, `.pytest_cache/`, `.specify/feature.json`, `runs/` ngoài manifest), kiểm tra đủ tệp kết quả (hỗ trợ `--allow-partial` cho gói thử), đóng gói thành `nhom-<số>.zip` (thư mục gốc `nhom-<số>/`), in số tệp và dung lượng MB
- [X] T005 [US2] (A) Cài hàm kiểm tra bất biến và PDF trong `mario_ppo/package.py`: so sánh `mario_ppo/evaluate.py` và nhánh `eval_mode` của `mario_ppo/env.py` trong gói giải nén với commit gốc `8840995` (FR-008); cài `count_pdf_pages(path)` bằng Python chuẩn kiểm tra báo cáo PDF ≤ 8 trang (FR-011); kiểm tra danh sách tệp cấm và tổng dung lượng (FR-012)
- [X] T006 [US2] (A) Cài lệnh con `verify` trong `mario_ppo/package.py`: giải nén zip vào `tempfile.TemporaryDirectory()` (không chạm thư mục làm việc, FR-015), chạy `python -m pytest -q` trên mã nguồn giải nén (hỗ trợ `--skip-pytest`), chạy lại `python -m mario_ppo.evaluate --ckpt ... --level <màn> --episodes 20 --seed 2026` so `flag_rate` với `ket-qua-<màn>.json` (hỗ trợ `--skip-eval`), in bảng `PASS / FAIL` từng mục và trả exit code `0` khi đạt 100%
- [X] T007 [US1] [US2] (A) Chạy `$env:PYTHONUTF8="1"; .venv\Scripts\python.exe -m pytest -q` → toàn bộ test qua (59 test cũ + test mới trong `tests/test_package.py`); kiểm tra `git diff 8840995 -- mario_ppo/evaluate.py` rỗng

---

## Phase 4: Đóng gói thử trước 8/12 & Review PR (Priority: P1, người làm: A, B/C review)

**Goal**: Hoàn thành mốc `SC-005` (gói thử cho `1-1` trước 8/12/2026) và merge code `package.py` vào `main`.

- [X] T008 [US1] [US2] (A) Chuẩn bị đủ tệp `1-1` (R01) từ Drive nếu thiếu (`config.yaml`, `progress.csv`, `evals.csv`, `step_005001216.pt`, `ket-qua-1-1.json`, `1-1.mp4`), chạy đóng gói thử và kiểm tra theo `specs/005-package-submission/quickstart.md` bước 2 (`build --group test --allow-partial` và `verify --zip nhom-test.zip --allow-partial`); xác nhận `flag_rate` tái lập `1.00`. *(12/12: `nhom-test.zip` 115 tệp 18.07 MB, 65 passed trong bản giải nén, PASS toàn bộ mục kiểm tra cấu trúc; `ket-qua-1-1.json` chưa có trên máy nên sẽ kiểm tái lập `evaluate.py` đủ 3 màn ở T013)*
- [X] T009 (A) Tự đọc lại, push nhánh `dat`, mở PR (`mario_ppo/package.py`, `configs/submission.yaml`, `tests/test_package.py`, `.gitignore`, `specs/005-package-submission/`); B/C review và merge vào `main` (đã merge ở PR #28)

---

## Phase 5: User Story 3 - Danh sách duyệt cuối & Gói chính thức trước 15/12 (Priority: P2, người làm: A, cả nhóm)

**Goal**: Có danh sách duyệt tay, đủ báo cáo PDF (≤ 8 trang) + slide + `1-1` + `6-1`, gói chính thức `nhom-<số>.zip` đạt 100% `verify` trước 15/12/2026 (FR-013, SC-001 đến SC-005).

- [X] T010 [P] [US3] (A) Tạo `specs/005-package-submission/submission-checklist.md` liệt kê đầy đủ các mục duyệt tay: 6 mục báo cáo theo Mục 6 đề, tên màn thưởng (`6-1`), ghi rõ chuyển giao từ `1-1`, bảng `pytest`, phân công thành viên, slide trình chiếu, tên & MSSV thành viên; mỗi mục có cột `Người kiểm`, `Ngày`, `Trạng thái`
- [X] T011 [P] (B) Cung cấp đủ tệp màn `1-1` và màn thưởng `6-1` trên Google Drive nhóm (`config.yaml`, `progress.csv`, `evals.csv`, checkpoint nộp, `ket-qua-*.json`, `*.mp4`) để A tải về đặt đúng đường dẫn trong `configs/submission.yaml`. 05/12: Drive `RL-project/1-1-R01` đủ config.yaml, progress.csv, evals.csv, step_005001216.pt (C tải 25/11), ket-qua-1-1.json, 1-1.mp4 (B tải 26/11); `RL-project/6-1-nop` đủ tệp 6-1 (B tải 01/12)
- [ ] T012 [P] (A, B, C) Hoàn thiện nội dung báo cáo (A viết phần wrappers + phân tích thất bại + phân công, rồi ghép bài của B, C thành `bao-cao.pdf` ≤ 8 trang) và slide trình chiếu (`slide.pptx` do C ghép)
- [ ] T013 [US1] [US2] (A) Chạy đóng gói chính thức `python -m mario_ppo.package build --group <số-nhóm> --out nhom-<số-nhóm>.zip` và `python -m mario_ppo.package verify --zip nhom-<số-nhóm>.zip`; xác nhận tất cả mục `PASS` (đủ tệp, không tệp cấm, `evaluate.py` & `eval_mode` không đổi, PDF ≤ 8 trang, `pytest` qua hết, `evaluate.py` tái lập `1.00` cho cả `1-1` và `6-1`)
- [ ] T014 [US3] (cả nhóm) Duyệt và đánh dấu toàn bộ `specs/005-package-submission/submission-checklist.md` (có người kiểm & ngày); chạy `/speckit-converge` cho `specs/005-package-submission` và nộp `nhom-<số-nhóm>.zip` trước 15/12/2026

---

## Dependencies & Execution Order

- **Phase 1 → Phase 2**: T001 → T002.
- **Phase 3 (MVP)**: T003 (test đỏ) → T004 (`build`) → T005 & T006 (`verify`) → T007 (`pytest -q` xanh).
- **Phase 4 (Gói thử trước 8/12)**: T007 → T008 → T009 (PR merge).
- **Phase 5 (Gói chính thức trước 15/12)**: T010, T011, T012 làm song song được; T013 cần T009 + T011 + T012; T014 cuối cùng.

## Parallel Opportunities

- T010 (`submission-checklist.md`), T011 (gom file Drive), và T012 (viết báo cáo PDF + slide) chạy song song trong Tuần 4.

## Implementation Strategy

- **MVP Scope**: Hoàn thành Phase 1–4 (`T001–T009`) trước **8/12/2026** để có công cụ đóng gói + kiểm tra tự động và gói thử `1-1` hoạt động trơn tru.
- **Final Delivery**: Tuần 4 (`T010–T014`) chỉ việc đưa `6-1`, `bao-cao.pdf`, `slide.pptx` vào đúng đường dẫn trong `configs/submission.yaml` rồi chạy một lệnh `build` + `verify` là xong.
