# Tasks: Thí nghiệm so sánh γ và script vẽ đồ thị

**Input**: Design documents from `/specs/004-gamma-experiment/`
**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/plot-and-experiment.md](contracts/plot-and-experiment.md), [quickstart.md](quickstart.md)

**Tests**: phần code mới (`mario_ppo/plot.py`) bắt buộc có test trong tệp mới `tests/test_plot.py`. Test viết trước,
chạy thấy đỏ, rồi mới cài `mario_ppo/plot.py` (constitution IV). Toàn bộ 42 test có sẵn phải giữ nguyên và qua.

**Người làm**: **(C)** làm chính toàn bộ feature (giả thuyết, script vẽ, phân tích, chạy thí nghiệm); **(A/B)** cho
mượn máy khi rảnh và dùng script vẽ cho phần báo cáo của mình; **(B)** review PR của C theo vòng B→C.

## Format: `[ID] [P?] [Story] (Người) Mô tả`

- **[P]**: chạy song song được với task khác (khác tệp hoặc khác máy, không phụ thuộc task chưa xong).
- **[Story]**: US1 giả thuyết & thiết kế, US2 chạy 4 lần & đánh giá, US3 script vẽ đồ thị, US4 phân tích & kết luận (theo [spec.md](spec.md)).

---

## Phase 1: Setup

- [X] T001 (C) `git pull origin main`; đặt `.specify/feature.json` = `{"feature_directory":"specs/004-gamma-experiment"}` (không commit); kiểm tra `pytest -q` → 42 passed

---

## Phase 2: User Story 1 - Giả thuyết và thiết kế trước khi chạy (Priority: P1, người làm: C) 🎯 Gate cho US2

**Goal**: viết và commit giả thuyết + thiết kế thí nghiệm γ = 0.9 vs 0.99 **trước** khi khởi chạy bất kỳ lần chạy nào (FR-001, FR-002, SC-001).

**Independent Test**: `specs/004-gamma-experiment/experiment-design.md` có đủ giả thuyết, yếu tố đổi, yếu tố giữ nguyên, seed, ngân sách, thước đo và quy tắc kết luận; timestamp commit sớm hơn giờ chạy E01–E04.

- [X] T002 [P] [US1] (C) Viết `specs/004-gamma-experiment/experiment-design.md` gồm: giả thuyết (dự đoán hướng khác biệt giữa `γ = 0.9` và `γ = 0.99` kèm lý do RL về chân trời chiết khấu / phương sai GAE), yếu tố duy nhất thay đổi (`algo.gamma`), bảng các yếu tố giữ nguyên (khớp `configs/default.yaml`, không mẹo), số seed (1, 2), ngân sách (3M bước), thước đo chính (`flag_rate` 20 lượt, bước đầu đạt `flag_rate ≥ 0.5` và `≥ 0.9`, đường cong học) và quy tắc kết luận khi chênh lệch nhỏ hơn độ dao động giữa 2 seed
- [X] T003 [US1] (C) Soát lại `experiment-design.md` theo constitution VI; commit trước khi khởi chạy bất kỳ lần chạy nào của US2

**Checkpoint**: Giả thuyết đã khóa trong lịch sử git → mở cổng cho US2.

---

## Phase 3: User Story 3 - Script vẽ đồ thị dùng chung (Priority: P1, người làm: C) 🎯 Dùng chung cho A, B, C

**Goal**: một script CLI `python -m mario_ppo.plot` vẽ 6 đường cong học (đơn lẻ & gộp seed) và histogram vị trí x cuối lượt, chạy headless, có test (FR-006 đến FR-011, SC-004).

**Independent Test**: `pytest -q tests/test_plot.py` qua hết; chạy thử trên `runs/1-1/baseline-s1/progress.csv` sinh ảnh PNG rõ ràng không cần GUI.

**Lưu ý**: Phase 3 làm **song song ngay** với Phase 2, không cần chờ train US2 hay chờ feature 003.

- [X] T004 [P] [US3] (C) Thêm `"matplotlib"` vào `pyproject.toml` (giữ `"numpy<2"`), chạy `uv lock` và `uv sync` để cập nhật `.venv` và `uv.lock`; kiểm tra `numpy < 2` và `import matplotlib` hoạt động (`numpy 1.26.4`, `matplotlib 3.11.2`)
- [X] T005 [US3] (C) Viết `tests/test_plot.py` đủ 10 nhóm test ở `specs/004-gamma-experiment/contracts/plot-and-experiment.md` mục 3 (đọc CSV hợp lệ, lỗi thiếu tệp/rỗng/thiếu cột, gộp seed cùng bước & lệch bước, tính mốc ngưỡng 0.5/0.9, đọc JSON hợp lệ & lỗi, vẽ ảnh PNG headless, gọi CLI); chạy `pytest -q tests/test_plot.py` → fail vì chưa có `mario_ppo/plot.py` (đỏ)
- [X] T006 [US3] (C) Cài `mario_ppo/plot.py` đúng hợp đồng `contracts/plot-and-experiment.md`: `matplotlib.use("Agg")`, `load_progress`, `aggregate_seeds`, `first_step_at_threshold`, `load_eval_json`, `plot_curves` (2×3 ô con cho 6 đại lượng, hỗ trợ gộp seed mean + dải min–max và `--smooth`), `plot_x_hist` (vẽ histogram `x_pos` + vạch cột cờ `--flag-x` hoặc tự nhận `1-1` = 3161), CLI `curves` và `hist` với cờ `--summary`
- [X] T007 [US3] (C) Chạy `pytest -q` → toàn bộ test qua (53 passed: 42 test cũ + 11 test trong `tests/test_plot.py`); chạy thử `python -m mario_ppo.plot curves` trên `runs/1-1/baseline-s1/progress.csv` xác nhận sinh ảnh `runs/figures/r01-curves.png` và in đúng mốc đạt `flag_rate` 0.5 (`618496`) và 0.9 (`1253376`)
- [ ] T008 [US3] (C) Mở PR chứa `specs/004-gamma-experiment/` (plan, tasks, `experiment-design.md`), `pyproject.toml`, `uv.lock`, `mario_ppo/plot.py`, `tests/test_plot.py`; B review theo vòng B→C rồi merge để A và B dùng sớm script vẽ

**Checkpoint**: US1 và US3 xong, đã merge; B và A có script vẽ đồ thị dùng ngay.

---

## Phase 4: User Story 2 - Chạy 4 lần thí nghiệm và đánh giá (Priority: P1, người làm: C; máy A/B khi rảnh)

**Goal**: đủ 4 lần chạy 3M bước (E01–E04) chỉ khác `gamma` và `seed`, cùng 4 tệp đánh giá 20 lượt (FR-003 đến FR-005, SC-002, SC-003).

**Independent Test**: 4 thư mục `runs/1-1/exp-gamma*/` đều có `config.yaml`, `progress.csv` tới 3M, `evals.csv`, checkpoint cuối và `eval-final.json`.

**Lưu ý**: Ưu tiên máy C cho màn thưởng (feature 003) trước; chạy E01–E04 khi máy C, A hoặc B rảnh. **Chỉ chạy sau T003 đã commit.**

- [X] T009 [P] [US2] (C) Ghi trước 4 dòng E01–E04 vào bảng ở `docs/PLAN.md` mục 5; chạy **E01** (`gamma=0.9`, `seed=1`, 3M bước) theo lệnh ở `contracts/plot-and-experiment.md` mục 4; nếu bị ngắt thì `resume` từ checkpoint cuối (29/11: xong 3.002.368 bước trên máy C RTX 3050 CUDA, 580.2 sps, 1h26m15s, không ngắt)
- [X] T010 [P] [US2] (C / máy rảnh) Chạy **E02** (`gamma=0.9`, `seed=2`, 3M bước) theo lệnh ở `contracts/plot-and-experiment.md` mục 4 (29/11: xong 3.002.368 bước trên máy C RTX 3050 CUDA, 589.7 sps, 1h24m51s, không ngắt)
- [X] T011 [P] [US2] (C / máy rảnh) Chạy **E03** (`gamma=0.99`, `seed=1`, 3M bước) theo lệnh ở `contracts/plot-and-experiment.md` mục 4 (29/11: xong 3.002.368 bước trên máy C RTX 3050 CUDA, 580.3 sps, 1h26m14s, không ngắt)
- [X] T012 [P] [US2] (C / máy rảnh) Chạy **E04** (`gamma=0.99`, `seed=2`, 3M bước) theo lệnh ở `contracts/plot-and-experiment.md` mục 4 (30/11: xong 3.002.368 bước trên máy C RTX 3050 CUDA, 593.9 sps, 1h24m15s, không ngắt)
- [X] T013 [US2] (C) So sánh 4 tệp `config.yaml` của E01–E04 xác nhận chỉ khác `algo.gamma`, `seed`, `run_dir` (và `torch_threads` nếu khác máy) (SC-003); chạy `evaluate.py` (20 lượt, `seed 2026`, `--level 1-1`) trên checkpoint cuối của cả 4 lần, lưu vào `eval-final.json` từng thư mục (E01 1.00, E02 1.00, E03 0.95, E04 1.00)
- [X] T014 [US2] (C) Điền đủ thông số thực tế (phần cứng, số bước, `sps`, thời gian, `flag_rate` 20 lượt) của E01–E04 vào `docs/PLAN.md` mục 5 và chép `config.yaml`, `progress.csv`, `evals.csv`, `eval-final.json`, checkpoint cuối + ảnh đồ thị lên Google Drive nhóm (thư mục `exp-gamma/`) (30/11: đã xong)

**Checkpoint**: Đủ số liệu 4 lần chạy + 4 kết quả đánh giá 20 lượt.

---

## Phase 5: User Story 4 - Phân tích và kết luận (Priority: P2, người làm: C)

**Goal**: hình so sánh gộp seed, bảng số liệu và đoạn phân tích kết luận cho Mục 4 báo cáo (~1 trang) (FR-012, SC-005, SC-006).

**Independent Test**: `specs/004-gamma-experiment/experiment-results.md` có bảng 4 lần chạy, mốc đạt 0.5/0.9, đường dẫn hình gộp seed và kết luận đối chiếu trực tiếp với `experiment-design.md`.

- [X] T015 [US4] (C) Chạy `python -m mario_ppo.plot curves --group ... --summary` để sinh hình so sánh gộp 2 seed (`gamma=0.9` vs `gamma=0.99`: `runs/figures/exp-gamma-curves.png`) và `plot hist` cho 4 tệp `eval-final.json` (`runs/figures/exp-gamma-x-hist.png`); lưu ảnh lên Drive cho báo cáo
- [X] T016 [US4] (C) Viết `specs/004-gamma-experiment/experiment-results.md`: bảng đánh giá 20 lượt theo cấu hình và seed, bảng bước đầu đạt `flag_rate` 0.5 & 0.9, nhận xét diễn biến `ep_return`, `x_pos`, `entropy`, `approx_kl`, `value_loss`/dao động giữa 2 seed, và kết luận so với giả thuyết (đúng / sai / chưa đủ bằng chứng, không kết luận vượt quá số liệu)

---

## Phase 6: Polish & Cross-Cutting Concerns

- [X] T017 [P] (C) Kiểm tra `git diff 8840995 -- mario_ppo/evaluate.py` rỗng; `git diff 8840995 -- mario_ppo/env.py` không đổi ngoài feature 002; `git diff 8840995 -- configs/default.yaml` rỗng; `pytest -q` qua toàn bộ (30/11: 53 passed) (FR-013)
- [ ] T018 (C) Chạy `/speckit-converge` cho `specs/004-gamma-experiment` sau khi xong toàn bộ, cập nhật `tasks.md` và mở PR cuối (B review)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1**: không phụ thuộc (feature 002 đã xong).
- **US1 (T002–T003)**: làm ngay sau Phase 1; **chặn toàn bộ US2** (constitution VI).
- **US3 (T004–T008)**: làm **song song ngay** với US1, không phụ thuộc US2 hay feature 003.
- **US2 (T009–T014)**: cần T003 đã commit; sắp xếp máy sau ưu tiên màn thưởng (feature 003). E01–E04 độc lập nhau, có thể chạy song song trên nhiều máy.
- **US4 (T015–T016)**: cần US2 và US3 xong.
- **Polish (T017–T018)**: cuối cùng.

### Dòng thời gian

```text
Bây giờ (không phải đợi ai)   C: T001 → T002–T003 (US1 giả thuyết) ──────────────────► commit
                              C: T004–T007 (US3 matplotlib + test_plot + plot.py) ──► T008 PR (B review)

Khi máy rảnh (sau 003)        Máy C/A/B: T009–T012 (E01–E04, 3M bước/lần) ──► T013–T014 (eval + Drive)
                                                                                    │
Cuối tuần 3 (trước 8/12)      C: T015–T016 (vẽ hình + experiment-results.md) ──► T017–T018
```

### Parallel Opportunities

- US1 (`experiment-design.md`) và US3 (`mario_ppo/plot.py` + `tests/test_plot.py`) chạy song song ngay hôm nay.
- E01, E02, E03, E04 có thể phân bổ song song trên máy C, A, B khi các máy không bận màn thưởng.

---

## Notes

- Không sửa `mario_ppo/evaluate.py`, nhánh `eval_mode` của `mario_ppo/env.py`, `configs/default.yaml`, hay 42 test có sẵn.
- `runs/`, `*.pt`, `*.mp4`, ảnh xuất trong `runs/figures/` không commit vào git; chép lên Google Drive nhóm.
- Chỉ tick `[X]` task khi đã kiểm chứng kết quả thật.
