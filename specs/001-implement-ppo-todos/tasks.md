# Tasks: Cài đặt các hàm TODO của PPO

**Input**: Design documents from `/specs/001-implement-ppo-todos/`
**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/interfaces.md](contracts/interfaces.md), [quickstart.md](quickstart.md)

**Tests**: bộ kiểm tra đã có sẵn trong `tests/` (của giảng viên) và **cấm sửa** (constitution IV,
FR-015). "Test trước" ở đây nghĩa là: chạy test để thấy fail đúng chỗ TODO (đỏ) trước khi viết code,
rồi chạy lại sau mỗi hàm cho tới khi qua (xanh). Không viết thêm tệp test mới.

**Người làm**: mỗi task ghi người phụ trách trong ngoặc: **(A)** wrappers, **(B)** model, **(C)** ppo,
**(cả nhóm)**. Lọc task của mình khi chạy `/speckit-implement`, ví dụ "chỉ làm task (B)".

## Format: `[ID] [P?] [Story] (Người) Mô tả`

- **[P]**: chạy song song được với task của story khác (khác tệp, không phụ thuộc). Các task trong
  cùng một story sửa cùng một tệp, nên người phụ trách làm tuần tự theo thứ tự ID.
- **[Story]**: US1 wrappers, US2 model, US3 PPO, US4 ghép đầu-cuối (theo [spec.md](spec.md)).

---

## Phase 1: Setup (mỗi thành viên, trên máy mình)

**Purpose**: môi trường chạy được và test đang fail đúng chỗ TODO.

- [X] T001 (cả nhóm) Kiểm tra đường dẫn repo chỉ có ký tự ASCII, chạy `uv sync` rồi `.venv\Scripts\activate` theo docs/HUONG_DAN.md mục 1
- [X] T002 (cả nhóm) Chuyển sang nhánh cá nhân, `git pull origin main`, đặt `.specify/feature.json` = `{"feature_directory":"specs/001-implement-ppo-todos"}` (tệp này không commit)
- [X] T003 (cả nhóm) Chạy `pytest -q` ở thư mục gốc, xác nhận 34 failed, 1 passed, lỗi là `NotImplementedError` (không phải lỗi import hay cài đặt)

---

## Phase 2: Foundational

**Purpose**: phần nền chặn mọi story.

Không có task nền: kho mã khởi đầu đã có `env.py`, `train.py`, `evaluate.py`, hàm `_init`, `act`,
`linear_schedule`. Ba story US1, US2, US3 bắt đầu ngay sau Phase 1, song song.

**Checkpoint**: T003 qua trên máy mình → bắt đầu story của mình.

---

## Phase 3: User Story 1 - Wrappers (Priority: P1, người làm: A) 🎯 song song

**Goal**: biến trò chơi thành quan sát ảnh xám 84×84 và phần thưởng một số thực (FR-001 đến FR-004).

**Independent Test**: `pytest -q tests/test_wrappers.py` → 7 passed; không cần model hay ppo.

- [X] T004 [P] [US1] (A) Chạy `pytest -q tests/test_wrappers.py`, xác nhận 7 bài fail với `NotImplementedError` (đỏ)
- [X] T005 [US1] (A) Cài `FrameSkip.step` trong mario_ppo/wrappers.py: lặp `self.env.step(action)` tối đa `self.skip` lần, dừng khi `terminated or truncated`; cộng dồn phần thưởng thành `np.float32` cùng shape; giữ hai quan sát cuối, trả `np.maximum` của chúng (một khung thì trả khung đó); trả `terminated, truncated, info` của khung cuối (research R1)
- [X] T006 [US1] (A) Chạy `pytest -q -k frameskip` → 3 passed
- [X] T007 [US1] (A) Cài `GrayResize.__init__` (đặt `self.observation_space = Box(0, 255, (size, size), np.uint8)`, xóa dòng `raise`) và `GrayResize.observation` (`cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)` → `cv2.resize(..., (size, size), interpolation=cv2.INTER_AREA)` → `uint8`) trong mario_ppo/wrappers.py (research R2)
- [X] T008 [US1] (A) Chạy `pytest -q -k grayresize` → 2 passed
- [X] T009 [US1] (A) Cài `ScalarizeReward.__init__` (lưu `np.asarray(weights, np.float32)`; số thành phần = `env.unwrapped.reward_space.shape[0]` nếu có, ngược lại 5; sai thì `ValueError`) và `ScalarizeReward.step` (trả `float(np.dot(w, r_vec))`, gán `info["vector_reward"] = r_vec`) trong mario_ppo/wrappers.py (research R3)
- [X] T010 [US1] (A) Chạy `pytest -q -k scalarize` → 2 passed, rồi `pytest -q tests/test_wrappers.py` → 7 passed; tự đọc lại từng dòng; commit trên nhánh của A

**Checkpoint**: US1 xong, 7/7.

---

## Phase 4: User Story 2 - Mạng actor-critic (Priority: P1, người làm: B) 🎯 song song

**Goal**: mạng nhận `(B, C, 84, 84)` uint8, trả logits `(B, n_actions)` và value `(B,)` (FR-005 đến FR-007).

**Independent Test**: `pytest -q tests/test_model.py` → 5 passed; dùng ảnh ngẫu nhiên, không cần trò chơi.

- [X] T011 [P] [US2] (B) Chạy `pytest -q tests/test_model.py`, xác nhận 5 bài fail với `NotImplementedError` (đỏ)
- [X] T012 [US2] (B) Cài `ActorCritic.__init__` trong mario_ppo/model.py: xóa dòng `raise`; thân `nn.Sequential` gồm `_init(Conv2d(in_channels, 32, 8, stride=4))`, ReLU, `_init(Conv2d(32, 64, 4, stride=2))`, ReLU, `_init(Conv2d(64, 64, 3, stride=1))`, ReLU, Flatten, `_init(Linear(64*7*7, 512))`, ReLU (gain mặc định √2); `self.policy = _init(Linear(512, n_actions), gain=0.01)`; `self.value = _init(Linear(512, 1), gain=1.0)` (research R4, R5)
- [X] T013 [US2] (B) Cài `ActorCritic.forward` trong mario_ppo/model.py: `x = obs.float() / 255.0` → thân → trả `(self.policy(h), self.value(h).squeeze(-1))`; không nhận tham số nào ngoài `obs` (constitution II)
- [X] T014 [US2] (B) Chạy `pytest -q tests/test_model.py` → 5 passed (shape, số hành động/kênh khác, `act`, phân phối ban đầu gần đều, gradient tới mọi tham số)
- [X] T015 [US2] (B) Chạy `git diff -- mario_ppo/model.py`, xác nhận chỉ thân `__init__` và `forward` đổi; `_init`, `act`, chữ ký `ActorCritic(n_actions, in_channels=4)` giữ nguyên (constitution VII); tự đọc lại; commit trên nhánh của B

**Checkpoint**: US2 xong, 5/5.

---

## Phase 5: User Story 3 - Thuật toán PPO (Priority: P1, người làm: C) 🎯 song song

**Goal**: GAE, các mất mát PPO, chẩn đoán và vòng cập nhật (FR-008 đến FR-013).

**Independent Test**: `pytest -q tests/test_gae.py tests/test_ppo.py` → 18 passed; dữ liệu tính tay.

- [X] T016 [P] [US3] (C) Chạy `pytest -q tests/test_gae.py tests/test_ppo.py`, xác nhận 18 bài fail với `NotImplementedError` (đỏ)
- [X] T017 [US3] (C) Cài `compute_gae` trong mario_ppo/ppo.py: bản sao `truncated`, `final_values`; ở `t = T−1`, cột chưa terminated/truncated → đặt truncated = 1, final_values = `last_value`; duyệt ngược `t = T−1 … 0` vector hóa trên N: `V_next = where(trunc_t, final_values_t, values_{t+1})`, `δ = r + γ(1−term)V_next − v`, `A_t = δ + γλ(1−term)(1−trunc)A_{t+1}`; trả `(A, A + values)`; không sửa tensor đầu vào (research R6)
- [X] T018 [US3] (C) Chạy `pytest -q tests/test_gae.py` → 8 passed
- [X] T019 [US3] (C) Cài `clipped_policy_loss`, `value_loss` (cả bản cắt khi `old_values` và `clip` khác `None`, không hệ số 1/2) và `approx_kl_and_clipfrac` (`ratio = exp(log_ratio)`, `approx_kl = mean((ratio−1) − log_ratio)`, `clipfrac = mean(|ratio−1| > clip)`, trong `torch.no_grad()`, trả `float`) trong mario_ppo/ppo.py (research R7)
- [X] T020 [US3] (C) Chạy `pytest -q -k "clipped_policy_loss or value_loss or diagnostics"` → 5 passed
- [X] T021 [US3] (C) Cài `ppo_loss` trong mario_ppo/ppo.py: đọc `cfg` bằng thuộc tính; `log_ratio = new_logp − batch["old_logp"]`; nếu `cfg.norm_adv` thì chuẩn hóa lợi thế trên mini-batch với `std(unbiased=False) + 1e-8`; `returns` giữ nguyên; `loss = policy_loss + cfg.vf_coef·value_loss − cfg.ent_coef·entropy.mean()`; bản cắt giá trị khi `cfg.clip_vloss` với `clip = cfg.clip_coef`; trả `(loss, {policy_loss, value_loss, entropy, approx_kl, clipfrac})` dạng `float` (research R7, R8, R10)
- [X] T022 [US3] (C) Chạy `pytest -q -k total_loss` → 3 passed
- [X] T023 [US3] (C) Cài `ppo_update` trong mario_ppo/ppo.py: `cfg.update_epochs` epoch; mỗi epoch `torch.randperm(B, device=...)` chia `cfg.num_minibatches` mảnh; mỗi mảnh `model(obs)` → `Categorical(logits=...)` → `new_logp`, `entropy` → `ppo_loss` → `zero_grad` → `backward` → `clip_grad_norm_(model.parameters(), cfg.max_grad_norm)` → `step`; sau mỗi epoch dừng nếu `cfg.target_kl is not None` và KL trung bình epoch > `target_kl`; trả trung bình stats + `minibatch_updates` (research R9)
- [X] T024 [US3] (C) Chạy `pytest -q tests/test_ppo.py` → 10 passed, rồi `pytest -q tests/test_gae.py tests/test_ppo.py` → 18 passed; tự đọc lại; commit trên nhánh của C

**Checkpoint**: US3 xong, 18/18.

---

## Phase 6: User Story 4 - Ghép và chạy đầu-cuối (Priority: P2, người làm: B, cả nhóm review)

**Goal**: mốc tuần 1 của đề: toàn bộ 35 bài qua.

**Independent Test**: `pytest -q tests/test_pipeline.py` → 5 passed; `pytest -q` → 35 passed.

**Phụ thuộc**: T010, T015, T024 đều xong.

- [X] T025 [US4] (cả nhóm) Mỗi người push nhánh và mở Pull Request vào `main`; review chéo A→B→C→A, đối chiếu specs/001-implement-ppo-todos/contracts/interfaces.md; người review chạy lại test của phần đó trên máy mình rồi mới merge
- [X] T026 [US4] (B) `git pull origin main` sau khi cả ba PR đã merge; chạy `pytest -q tests/test_pipeline.py` → 5 passed
- [X] T027 [US4] (không cần: T026 qua) (B) Nếu T026 fail: đọc traceback, xác định tệp gây lỗi (thường là dtype hoặc `observation_space` của wrapper, kiểu phần thưởng, shape value), báo người phụ trách tệp đó sửa trên nhánh của họ qua PR mới; lặp lại T026
- [X] T028 [US4] (B) Chạy `pytest -q` → 35 passed; chụp màn hình kết quả cho bảng `pytest` của báo cáo (lưu Google Drive nhóm, không commit `.png`). 25/11: 35 passed, đã chụp màn hình

**Checkpoint**: 35/35 (SC-001). Bắt đầu được feature 002 (huấn luyện 1-1).

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: kiểm quy định, đo tốc độ máy, ghi lại cho báo cáo.

- [X] T029 [P] (B) Chạy `git diff 8840995 -- mario_ppo/evaluate.py mario_ppo/env.py tests/`, xác nhận rỗng (SC-004, constitution I)
- [X] T030 [P] (cả nhóm) Mỗi máy chạy `python -m mario_ppo.train algo.total_steps=200000 run_dir=runs/thu/smoke-<tên-máy>`; ghi máy, CPU, số lõi, GPU, bước/giây (cột `sps` cuối của progress.csv) vào bảng ở docs/PLAN.md mục 5 (SC-003, constitution V). 25/11: máy B xong, 148 bước/giây. 26/11: đủ 3 máy (A 171, C 322 bước/giây)
- [X] T031 [P] (cả nhóm) Chạy `python -m mario_ppo.evaluate --ckpt runs/thu/smoke-<tên-máy>/checkpoints/<step>.pt --level 1-1 --episodes 2 --seed 2026 --out smoke.json`, xác nhận in được `flag_rate` (theo specs/001-implement-ppo-todos/quickstart.md bước 5). 25/11: máy B chạy CLI thành công; coi là đạt cho cả nhóm vì cùng mã và `run_episodes` của evaluate đã chạy ở checkpoint cuối của cả 3 lần chạy thử
- [X] T032 [P] (cả nhóm) Mỗi người thêm vào cuối specs/001-implement-ppo-todos/research.md một mục "Lỗi đã gặp (A/B/C)": lỗi gặp khi cài phần mình và cách sửa (đề yêu cầu trong mục Cài đặt của báo cáo). 25/11: B đã viết. 13/12: C đã viết (B chép vào giúp); A đã viết xong (đủ A, B, C)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1 Setup**: không phụ thuộc; mỗi người tự làm trên máy mình.
- **Phase 2**: trống.
- **Phase 3, 4, 5 (US1, US2, US3)**: chỉ cần Phase 1 của chính người đó; ba story chạy song song.
- **Phase 6 (US4)**: cần US1, US2, US3 cùng xong và đã merge.
- **Phase 7**: T029 chạy được bất cứ lúc nào; T030, T031 cần US4 (35/35, constitution IV); T032 sau story của mình.

### User Story Dependencies

```
Phase 1 ──┬──► US1 (A) wrappers ──┐
          ├──► US2 (B) model ─────┼──► US4 (B) ghép, 35/35 ──► T030–T031 chạy thử
          └──► US3 (C) ppo ───────┘
```

### Within Each User Story

- Chạy test thấy đỏ trước (T004, T011, T016), rồi cài từng hàm, chạy test của hàm đó ngay sau.
- Trong US3: GAE trước (độc lập), rồi các mất mát nhỏ, rồi `ppo_loss`, cuối cùng `ppo_update` (dùng `ppo_loss`).

### Parallel Opportunities

- T004, T011, T016 và toàn bộ US1, US2, US3: ba người cùng làm, ba tệp khác nhau, không xung đột git.
- T029, T030, T031, T032 song song.

---

## Parallel Example: tuần này

```text
A: /speckit-implement làm việc trên specs/001-implement-ppo-todos, chỉ làm task (A) T004–T010
B: /speckit-implement làm việc trên specs/001-implement-ppo-todos, chỉ làm task (B) T011–T015
C: /speckit-implement làm việc trên specs/001-implement-ppo-todos, chỉ làm task (C) T016–T024
```

---

## Implementation Strategy

### Mỗi người: phần mình trước

1. Phase 1 trên máy mình.
2. Story của mình, chạy test sau mỗi hàm.
3. **DỪNG và KIỂM**: test của phần mình qua hết, tự giải thích được từng dòng.
4. Push, mở PR.

### Ghép (B)

1. Cả ba PR merge → T026–T028.
2. 35/35 → Phase 7 → chuyển sang feature 002.

### Nhóm đang chậm 1 tuần

Ưu tiên tuyệt đối US1–US4. T032 có thể làm muộn (khi viết báo cáo tuần 4), nhưng T030 cần trước khi
bắt đầu lần chạy 1-1 dài để biết ngân sách thời gian từng máy.

---

## Notes

- Không sửa `tests/`, `mario_ppo/evaluate.py`, `mario_ppo/env.py`, `mario_ppo/train.py`, `configs/default.yaml`.
  Ngoại lệ đã thống nhất (2026-11-25): `train.py` dùng `spawn` khi hệ điều hành không có `forkserver` (Windows),
  PR #2 `huyhung-fix-spawn`. Thiếu bản sửa này thì `test_pipeline.py` fail trên Windows dù code đúng.
- Code do AI viết: người phụ trách MUST đọc hiểu từng dòng trước khi tick `[X]` (constitution III).
- Chỉ tick `[X]` task của mình, và chỉ khi test tương ứng đã qua. `git pull` trước khi sửa `tasks.md` để tránh conflict.
- SC-005 (vấn đáp): trước buổi review, mỗi người tự trả lời được: vì sao xếp chồng 4 khung, terminated khác truncated thế nào trong GAE, vì sao cắt tỉ số xác suất.
