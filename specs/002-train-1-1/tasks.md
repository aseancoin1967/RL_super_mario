# Tasks: Huấn luyện tác tử vượt màn 1-1

**Input**: Design documents from `/specs/002-train-1-1/`
**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/tricks-and-runs.md](contracts/tricks-and-runs.md), [quickstart.md](quickstart.md)

**Tests**: chỉ phần code mới (2 wrapper mẹo) có test, trong tệp mới `tests/test_tricks.py`. Test viết trước, chạy
thấy đỏ, rồi mới cài wrapper; mẹo chỉ được bật trong R02 khi test xanh. Phần huấn luyện kiểm bằng số liệu
(`progress.csv`, giao thức đánh giá 20 lượt).

**Người làm**: mỗi task ghi người phụ trách: **(A)** wrapper mẹo + test + env.py + config, **(B)** R01 + đánh giá +
chọn checkpoint, **(C)** R02, **(cả nhóm)**. Lọc khi chạy `/speckit-implement`, ví dụ "chỉ làm task (A)".

## Format: `[ID] [P?] [Story] (Người) Mô tả`

- **[P]**: chạy song song được với task khác (khác tệp hoặc khác máy, không phụ thuộc task chưa xong).
- **[Story]**: US1 R01, US2 mẹo + R02, US3 đánh giá, US4 hồ sơ (theo [spec.md](spec.md)).

---

## Phase 1: Setup

- [X] T001 (cả nhóm) `git pull origin main`; đặt `.specify/feature.json` = `{"feature_directory":"specs/002-train-1-1"}` (không commit); đọc phần của mình trong specs/002-train-1-1/quickstart.md

---

## Phase 2: Foundational (chặn US1 và việc chạy R02; KHÔNG chặn việc A viết code US2)

**Purpose**: constitution IV: không huấn luyện dài khi chưa 35/35; cần bước/giây để chọn máy.

- [X] T002 (B) Sau khi PR PPO của C merge: `pytest -q` → 35 passed (chính là T028 của specs/001-implement-ppo-todos/tasks.md)
- [X] T003 [P] (cả nhóm) Mỗi máy chạy thử `python -m mario_ppo.train algo.total_steps=200000 run_dir=runs/thu/smoke-<tên-máy> torch_threads=4`; ghi máy, CPU, số lõi, RAM, GPU, cột `sps` cuối và RAM cao nhất (Task Manager) vào docs/PLAN.md mục 5 (T030 của 001)
- [X] T004 (B) Chọn máy R01 = bước/giây cao nhất, máy R02 = thứ hai (research R9); ghi trước hai dòng R01, R02 (mã, màn 1-1, thay đổi, seed 1, máy) vào bảng ở docs/PLAN.md mục 5. 25/11: R01 chạy trên máy C (322 bước/giây), R02 trên máy A (171); C chạy T005 giúp B, A chạy T017 giúp C

**Checkpoint**: 35/35 + đã chọn máy → bắt đầu US1; R02 bắt đầu khi thêm US2 code xong.

---

## Phase 3: User Story 1 - Lần chạy chính R01 (Priority: P1, người làm: B) 🎯 MVP

**Goal**: một lần chạy cấu hình mặc định tới 5M bước, có checkpoint mỗi 500k (FR-001 đến FR-004).

**Independent Test**: `runs/1-1/baseline-s1/checkpoints/` có checkpoint tới 5M; `progress.csv` liền mạch; đánh giá được bằng US3.

- [X] T005 [US1] (B) Trên máy R01 (cắm sạc, tắt Sleep, đóng trình duyệt): `python -m mario_ppo.train run_dir=runs/1-1/baseline-s1 seed=1 torch_threads=4`; ghi giờ bắt đầu. 25/11: C chạy trên máy C, đã xong (26/11)
- [X] T006 [US1] (26/11: không cần; config.yaml giữ 16 env, chạy hết không đơ) (B) 15 phút đầu: nếu RAM > 90% hoặc máy đơ → Ctrl+C, xóa runs/1-1/baseline-s1, chạy lại có thêm `algo.num_envs=8 algo.num_steps=512` (research R2); ghi `sps` sau khoảng 10 dòng và thay đổi (nếu có) vào docs/PLAN.md mục 5
- [X] T007 [US1] (B) Mỗi mốc 500k: đọc dòng `[eval]` trong console, xem runs/1-1/baseline-s1/videos/step_*.mp4, ghi ngắn Mario thường chết ở đâu (dùng cho phân tích thất bại). 27/11: chỗ chết lấy từ `evals.csv` (x ≈ 1660–1790, 2758); video chỉ ghi lượt tốt nhất nên không thấy lượt chết, video 500k và 1M về tới cờ nhưng vấp nhẹ ở cụm bậc thang có hố ở giữa (ghi trong research.md)
- [X] T008 [US1] (26/11: x_pos ≥ 2000 ở mốc 1M) (B) Mốc 1M: đọc cột `x_pos` của dòng đầu tiên có `global_step ≥ 1000000` trong runs/1-1/baseline-s1/progress.csv; nếu < 600 → dừng, soát theo docs/HUONG_DAN.md mục 5, chạy lại với `run_dir=runs/1-1/baseline-s1-v2` và mã mới R03 (research R4)
- [X] T009 [US1] (26/11: không cần; progress.csv liền mạch 1221 dòng, không bị ngắt) (B) Nếu bị ngắt bất kỳ lúc nào: chạy lại đúng lệnh T005 (kèm ghi đè của T006 nếu có) + `resume=runs/1-1/baseline-s1/checkpoints/<checkpoint cuối>.pt`; ghi lần resume vào docs/PLAN.md

**Checkpoint**: R01 tới 5M bước.

---

## Phase 4: User Story 2 - Mẹo huấn luyện và R02 (Priority: P1, A viết, C chạy)

**Goal**: hai wrapper mẹo chỉ dùng khi huấn luyện, có test; R02 chạy song song R01 (FR-006 đến FR-010).

**Independent Test**: `pytest -q tests/test_tricks.py` → 7 passed; `make_env(eval_mode=True, ...)` không chứa wrapper mẹo.

**Lưu ý**: A làm T010–T016 **ngay**, không cần chờ 35/35 (viết wrapper không cần huấn luyện).

- [X] T010 [P] [US2] (A) Viết tests/test_tricks.py đủ 7 test ở specs/002-train-1-1/contracts/tricks-and-runs.md mục 3, dùng môi trường giả trả `info["x_pos"]`, `info["flag_get"]` và phần thưởng véc-tơ 5 thành phần `np.float32`; chạy `pytest -q tests/test_tricks.py` → fail vì chưa có `NoProgressTruncation`/`FlagBonus` (đỏ)
- [X] T011 [US2] (A) Cài `NoProgressTruncation(env, max_steps)` ở cuối mario_ppo/wrappers.py (mục "Wrapper bổ sung của nhóm"): `reset` đặt `best_x = -inf`, bộ đếm 0; `step` cập nhật `best_x`/bộ đếm theo `info["x_pos"]`, bộ đếm ≥ `max_steps` và `not terminated` → `truncated = True`; không đổi obs, reward, không bao giờ đặt `terminated` (research R5)
- [X] T012 [US2] (A) Cài `FlagBonus(env, bonus)` ở cuối mario_ppo/wrappers.py: nếu `info.get("flag_get")` thì trả bản sao phần thưởng véc-tơ với `[0] += bonus` (`np.float32`), không sửa mảng gốc (research R6)
- [X] T013 [US2] (A) Bật trong mario_ppo/env.py: thêm `FlagBonus, NoProgressTruncation` vào dòng import từ `mario_ppo.wrappers`; trong khối `if not eval_mode:` có sẵn, trước `RandomNoopStart`: `if tricks.get("flag_bonus"): env = FlagBonus(env, float(...))`, `if tricks.get("max_no_progress_steps"): env = NoProgressTruncation(env, int(...))`; không đụng chỗ nào khác (contract mục 2, constitution I)
- [X] T014 [US2] (A) Chạy `pytest -q tests/test_tricks.py` → 7 passed; `git diff -- mario_ppo/env.py` chỉ có dòng import và các dòng trong khối `if not eval_mode:`; nếu C đã merge PPO thì `pytest -q` → 42 passed (35 + 7)
- [X] T015 [P] [US2] (A) Tạo configs/1-1-tricks.yaml = bản sao đầy đủ configs/default.yaml + trong mục `env:` thêm `max_no_progress_steps: 200` và `flag_bonus: 5.0` (research R7); kiểm bằng `python -c "from mario_ppo.train import load_config; c = load_config(['--config', 'configs/1-1-tricks.yaml']); print(c.env.max_no_progress_steps, c.env.flag_bonus, c.algo.num_envs)"` → `200 5.0 16`
- [X] T016 [US2] (A) Tự đọc lại; push nhánh, mở PR (tests/test_tricks.py, mario_ppo/wrappers.py, mario_ppo/env.py, configs/1-1-tricks.yaml); C review theo vòng C→A, merge. 25/11: PR #10 đã merge; 42 passed
- [X] T017 [US2] (C) Sau T002, T004 và PR của A đã merge: trên máy R02 chạy `python -m mario_ppo.train --config configs/1-1-tricks.yaml run_dir=runs/1-1/tricks-s1 seed=1 torch_threads=4`; 15 phút đầu kiểm RAM như T006 (thiếu RAM thì `algo.num_envs=8 algo.num_steps=512`); ghi `sps` vào docs/PLAN.md mục 5
- [X] T018 [US2] (C) Theo dõi R02 như T007–T009 (mốc 500k, kiểm x_pos ≥ 600 ở mốc 1M trong runs/1-1/tricks-s1/progress.csv, resume khi bị ngắt); khi xong 5M, chép runs/1-1/tricks-s1/checkpoints/ của 3 checkpoint cuối và config.yaml lên Google Drive nhóm để B đánh giá. 27/11: A chạy xong 5.001.216 bước, 302 bước/giây, không bị ngắt; B đã nhận file

**Checkpoint**: R02 tới 5M bước, checkpoint đã lên Drive.

---

## Phase 5: User Story 3 - Đánh giá chính thức và chọn checkpoint (Priority: P1, người làm: B)

**Goal**: checkpoint nộp có flag_rate ≥ 0.8 theo giao thức của đề (FR-011 đến FR-013, FR-005).

**Independent Test**: chạy lại lệnh của đề trên checkpoint chọn ra cùng flag_rate.

- [X] T019 [US3] (B) Đánh giá 3 checkpoint cuối của R01 bằng vòng lặp ở specs/002-train-1-1/quickstart.md bước 4 (đúng lệnh của đề, `--episodes 20 --seed 2026`), lưu JSON vào runs/1-1/baseline-s1/eval/
- [X] T020 [P] [US3] (B) Tải 3 checkpoint cuối của R02 từ Drive về runs/1-1/tricks-s1/checkpoints/, đánh giá giống T019, lưu vào runs/1-1/tricks-s1/eval/. 27/11: cả 3 checkpoint 1.00
- [X] T021 [US3] (B) Lập bảng 6 checkpoint (lần chạy, bước, flag_rate, mean_x_pos) trong specs/002-train-1-1/eval-results.md
- [X] T022 [US3] (không cần: R01 đạt 1.00 ở 5M) (B) Nếu flag_rate tốt nhất < 0.8 và `x_pos` hoặc `flag_rate` trong progress.csv còn tăng ở 1M bước cuối: chép config.yaml → config-0-5M.yaml rồi chạy tiếp tới 8M theo quickstart bước 5; ghi quyết định và bước nhảy lr (≈ 0.94e-4) vào docs/PLAN.md mục 5; sau đó lặp lại T019, T021 (FR-005, research R3)
- [X] T023 [US3] (26/11: step_005001216, 1.00 cả hai lần) (B) Chọn checkpoint flag_rate cao nhất (hòa: mean_x_pos) theo specs/002-train-1-1/eval-results.md; chạy `python -m mario_ppo.evaluate --ckpt <ckpt> --level 1-1 --episodes 20 --seed 2026 --out ket-qua-1-1.json --video 1-1.mp4` ở thư mục gốc; chạy lại lần hai, xác nhận cùng flag_rate (SC-003)

**Checkpoint**: có `ket-qua-1-1.json`, `1-1.mp4` (SC-001 nếu ≥ 0.8; nếu không vẫn nộp checkpoint tốt nhất).

---

## Phase 6: User Story 4 - Hồ sơ tái lập và số liệu báo cáo (Priority: P2, người làm: B, C)

**Goal**: đủ hồ sơ để tái tạo và viết mục "Thiết lập huấn luyện", "Đường cong học" (FR-014, FR-015).

**Independent Test**: người khác đọc bảng theo dõi và thư mục Drive là biết đủ cấu hình, phần cứng, số bước, thời gian, kết quả.

- [X] T024 [P] [US4] (B) Điền đủ dòng R01 (và R03 nếu có) trong bảng ở docs/PLAN.md mục 5: thay đổi so với mặc định, seed, bước cuối, máy, bước/giây, flag_rate 20 lượt, ghi chú (resume, kéo dài, giờ bắt đầu/kết thúc)
- [X] T025 [P] [US4] (C) Điền đủ dòng R02 trong bảng ở docs/PLAN.md mục 5, như T024
- [X] T026 [US4] (26/11: thư mục Drive RL-project/wei-feature001) (B) Chép lên Google Drive nhóm, thư mục `1-1/`: config.yaml (và config-0-5M.yaml nếu có), progress.csv, evals.csv của lần chạy nộp, checkpoint chọn, ket-qua-1-1.json, 1-1.mp4 (không commit vào git)
- [X] T027 [US4] (B) Viết vào specs/002-train-1-1/eval-results.md: bảng cấu hình cuối của lần chạy nộp, phần cứng, tổng bước, tổng thời gian, bước/giây, chuyển giao hay từ đầu (từ đầu) — nguồn cho mục "Thiết lập huấn luyện" của báo cáo

---

## Phase 7: Polish & Cross-Cutting Concerns

- [X] T028 [P] (B) `git diff 8840995 -- mario_ppo/evaluate.py` rỗng; `git diff 8840995 -- mario_ppo/env.py` chỉ có dòng import và các dòng trong khối `if not eval_mode:` (SC-006 của 001, constitution I)
- [X] T029 [P] (B) Thêm vào cuối specs/002-train-1-1/research.md mục "Quan sát khi huấn luyện": approx_kl, clipfrac, entropy diễn biến thế nào, Mario kẹt ở đâu, R02 khác R01 ra sao (không kết luận nhân quả, constitution VI) — nguồn cho "Đường cong học" và "Phân tích thất bại"
- [X] T030 (B) Chạy `/speckit-converge` cho specs/002-train-1-1, lặp đến khi báo Converged. 27/11: Converged lần đầu, không thêm task

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1**: không phụ thuộc.
- **Phase 2**: T002 cần PR PPO của C (feature 001); T003 cần T002; T004 cần T003.
- **US1 (B)**: cần Phase 2.
- **US2 (A)**: T010–T016 chỉ cần Phase 1, **làm song song ngay**; T017–T018 (C) cần Phase 2 + PR của A đã merge.
- **US3 (B)**: T019 cần R01 xong 5M; T020 cần R02 xong 5M và T018.
- **US4**: sau US3.
- **Polish**: T028 bất cứ lúc nào sau T013; T029, T030 cuối cùng.

### Dòng thời gian

```
Bây giờ       A: T010–T016 (wrapper + test + config) ─────────────► PR (C review)
              C: xong PPO feature 001 ──► B: T002 (35/35) ──► cả nhóm: T003 ──► B: T004
                                                                                  │
Máy R01                                                         B: T005 R01 ──────┼── 7–9 giờ ──► T019
Máy R02                                                         C: T017 R02 (sau PR của A) ───────► T020
                                                                                                    ▼
                                                                         B: T021 → (T022 nếu cần) → T023 → US4
```

### Parallel Opportunities

- A viết US2 trong khi C hoàn thành PPO của 001.
- R01 và R02 chạy cùng lúc trên hai máy khác nhau.
- T019 và T020 trên hai máy khác nhau; T024 và T025; T028 và T029.

---

## Parallel Example: hôm nay

```text
A: /speckit-implement làm việc trên specs/002-train-1-1, chỉ làm task (A) T010–T016
C: /speckit-implement làm việc trên specs/001-implement-ppo-todos, chỉ làm task (C) T016–T024
B: chờ PR của C để review; sau đó T002–T005
```

---

## Implementation Strategy

### MVP: R01 + đánh giá

1. Phase 2 → US1 (R01) → US3 với chỉ R01.
2. **DỪNG và KIỂM**: nếu R01 đạt ≥ 0.8 thì đã có 25/25 điểm hạng mục B; R02 chỉ còn là dữ liệu bổ sung.

### Dự phòng

R02 chạy song song phòng khi R01 kẹt. Nếu cả hai chưa đạt ở 5M → T022 kéo dài lần chạy có xu hướng tốt hơn.

### Thời gian

Hạn mốc tuần 2 là 1/12/2026. Một lần chạy 5M khoảng 7–9 giờ trên laptop B: khởi chạy buổi tối, đánh giá sáng
hôm sau. Nếu feature 001 xong muộn, mục tiêu muộn nhất 3/12/2026 (SC-005).

---

## Notes

- Không sửa `mario_ppo/evaluate.py`, nhánh đánh giá của `env.py`, `tests/` có sẵn, `configs/default.yaml`.
- `runs/`, `*.pt`, `*.mp4` không commit; chép lên Drive.
- Chỉ tick `[X]` task của mình, khi đã có kết quả thật. `git pull` trước khi sửa `tasks.md`.
- Mã lần chạy mới (R03, ...) cho mọi lần chạy lại từ đầu; resume và kéo dài giữ nguyên mã.
