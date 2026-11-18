# Hướng dẫn kỹ thuật: Dạy Mario vượt màn bằng PPO

Tài liệu kỹ thuật: kiến trúc, công thức, siêu tham số, cách đọc chẩn đoán. Lịch làm việc và phân công nằm ở [PLAN.md](PLAN.md). Cách dùng spec-kit nằm ở [HUONG_DAN_SPECKIT.md](HUONG_DAN_SPECKIT.md). Đề bài gốc: [de-bai.md](../de-bai.md).

Docstring trong `mario_ppo/*.py` và `tests/` là **hợp đồng chính thức**. Nếu tài liệu này lệch với docstring, làm theo docstring.

---

## 1. Cài đặt môi trường (Windows)

Mã của thầy cần **Python 3.10–3.12** (máy đang có 3.13, không dùng được) và **trình biên dịch C++** để build `nes-py 8.2.1`.

> **Đường dẫn repo và `.venv` chỉ được chứa ký tự ASCII** (không dấu tiếng Việt, ví dụ không đặt trong `năm 3\Kì 1\...`). `nes_py` mở file ROM bằng thư viện C++, không đọc được đường dẫn có dấu. Khi đó `reset()` báo `OSError: exception: access violation reading 0x...`. Nên đặt repo ở dạng `E:\projects\RL_super_mario`.

1. Cài **Visual Studio Build Tools**, chọn workload *Desktop development with C++* (cần cho `nes-py`).
2. Tạo môi trường bằng `uv` (tự tải Python 3.12, repo đã có `.python-version` = 3.12):

```powershell
uv sync            # tạo .venv và cài đúng phiên bản ghi trong uv.lock
.venv\Scripts\activate
pytest -q          # ban đầu 34 failed, 1 passed (NotImplementedError): bình thường
```

Repo có `uv.lock` để cả nhóm dùng **cùng phiên bản** thư viện. Khi thêm hoặc đổi thư viện: sửa `pyproject.toml`, chạy `uv lock`, rồi commit cả `pyproject.toml` và `uv.lock`. Torch trong lock lấy từ PyPI: trên Windows là bản CPU. Máy có GPU NVIDIA muốn dùng CUDA thì sau `uv sync` chạy thêm `uv pip install torch --index-url https://download.pytorch.org/whl/cu128` (lưu ý lần `uv sync` sau sẽ đưa về bản CPU).

Ghi chú: `numpy<2` là bắt buộc (nes-py 8.2.1 tràn số với NumPy 2), đã ghim trong `pyproject.toml`.

---

## 2. Kiến trúc hệ thống

```
make_env(level, eval_mode)                                     mario_ppo/env.py (có sẵn)
  mo-supermario-v0
  → DeathPenaltyFix → XPosWrapFix                              (thầy đã sửa 2 lỗi môi trường)
  → ButtonActions(action set)
  → FrameSkip(4)                                               TODO
  → [if not eval_mode: mẹo huấn luyện của nhóm; RandomNoopStart]
  → ScalarizeReward(w)                                         TODO
  → GrayResize(84)                                             TODO
  → FrameStackObservation(4) → RecordEpisodeStatistics
  → [if not eval_mode: NormalizeReward]
        │  obs (4,84,84) uint8, r float, terminated, truncated
        ▼
train.py (có sẵn): num_envs env song song × num_steps bước
  rollout: obs, actions, logp, values, rewards, terminated, truncated, final_values
        ▼
ppo.py:  compute_gae → advantages, returns                     TODO
         ppo_update: update_epochs × num_minibatches           TODO
             ActorCritic.forward(obs) → logits, value          TODO (model.py)
             ppo_loss = policy_loss + vf_coef·value_loss − ent_coef·entropy
        ▼
checkpoint mỗi 500k bước + 5 lượt eval + video → runs/<màn>/<thời điểm>/
  config.yaml, progress.csv, evals.csv, checkpoints/step_*.pt, videos/step_*.mp4
        ▼
evaluate.py (KHÔNG SỬA): 20 lượt, seed 2026, NOOP ngẫu nhiên 0–30, eval_mode=True → JSON + mp4
```

**Phần quan sát (FrameSkip, GrayResize, FrameStack) phải giống hệt khi huấn luyện và khi đánh giá.** Mọi mẹo chỉ được thay đổi phần thưởng hoặc cách kết thúc lượt, trong khối `if not eval_mode:`.

### 2.1 Mô hình hóa bài toán RL (dùng cho báo cáo và vấn đáp)

| Thành phần MDP | Lựa chọn | Lý do |
|---|---|---|
| Trạng thái | 4 khung xám 84×84 xếp chồng | 1 khung không cho biết vận tốc, hướng nhảy; 4 khung xấp xỉ tính Markov |
| Hành động | `simple` (7 tổ hợp nút); có thể thử `right_only` (5) | Ít hành động thì khám phá nhanh hơn |
| Phần thưởng | `w · [x_pos, time, death, coin, enemy]`, mặc định `w = [1, 1, 2, 0.05, 0.05]` | x_pos là tín hiệu chính; death phạt chết; coin, enemy nhỏ để Mario không "đi lạc" |
| Kết thúc | chết / chạm cờ: `terminated`; hết giờ hoặc mẹo cắt lượt: `truncated` | terminated: tương lai = 0. truncated: bootstrap bằng `final_values` |
| Frame skip | 4 | Giảm độ dài chân trời gấp 4 |
| γ | 0.9 (mặc định) | Mario chỉ cần nhìn trước ngắn; γ nhỏ làm phương sai thấp |

---

## 3. Các hàm phải cài đặt (30 điểm, 35 test)

| Tệp | Hàm | Test | Số test |
|---|---|---|---|
| `mario_ppo/wrappers.py` | `FrameSkip.step`, `GrayResize`, `ScalarizeReward` | `tests/test_wrappers.py` | 7 |
| `mario_ppo/model.py` | `ActorCritic.__init__`, `forward` | `tests/test_model.py` | 5 |
| `mario_ppo/ppo.py` | `compute_gae` | `tests/test_gae.py` | 8 |
| `mario_ppo/ppo.py` | `clipped_policy_loss`, `value_loss`, `approx_kl_and_clipfrac`, `ppo_loss`, `ppo_update` | `tests/test_ppo.py` | 10 |
| (toàn bộ) | chạy được train + evaluate | `tests/test_pipeline.py` | 5 |

Thứ tự gợi ý của thầy: `test_wrappers` → `test_model` → `test_gae` → `test_ppo` → `test_pipeline`.

### 3.1 `wrappers.py`

- **`FrameSkip.step`**: gọi `env.step` tối đa `skip` lần, dừng sớm nếu terminated/truncated. Trả **tổng phần thưởng véc-tơ** (`np.float32`, cùng shape). Quan sát là **max từng điểm ảnh của hai khung cuối** (chống nhấp nháy sprite); nếu chỉ chạy được một khung thì trả khung đó. `terminated, truncated, info` lấy của khung cuối.
- **`GrayResize`**: RGB → xám theo độ sáng (`cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)`, **không** lấy trung bình 3 kênh) → resize `(size, size)`, `uint8`. Đặt `self.observation_space = Box(0, 255, (size, size), uint8)`.
- **`ScalarizeReward`**: lưu `w`; ném `ValueError` nếu `len(w)` khác `env.unwrapped.reward_space.shape[0]` (hoặc 5 nếu không có). `step` trả `float(np.dot(w, r_vec))` và gán `info["vector_reward"] = r_vec`.

### 3.2 `model.py`: ActorCritic (gợi ý Nature-CNN)

```
x = obs.float() / 255.0                                   # (B, 4, 84, 84)
Conv(4→32, 8, s4) → ReLU → Conv(32→64, 4, s2) → ReLU → Conv(64→64, 3, s1) → ReLU
→ Flatten (64·7·7 = 3136) → Linear(3136→512) → ReLU
   ├─ self.policy: Linear(512→n_actions)   _init(gain=0.01)   → logits (B, n_actions)
   └─ self.value:  Linear(512→1)           _init(gain=1.0)    → value.squeeze(-1) (B,)
```
Dùng hàm `_init` có sẵn (orthogonal, bias 0; gain √2 cho thân). Giữ nguyên tên `self.policy`, `self.value` và hàm `act` có sẵn.

### 3.3 `ppo.py`

Mảng của đoạn thu có shape `(T, N)`: hàng là bước thời gian, cột là môi trường.

```
compute_gae (duyệt ngược t = T−1 … 0):
  ở t = T−1: nếu chưa terminated/truncated → coi như truncated, V_next = last_value
  V_next_t = final_values_t   nếu truncated_t = 1
           = values_{t+1}     ngược lại
  δ_t = r_t + γ · (1 − terminated_t) · V_next_t − values_t
  A_t = δ_t + γλ · (1 − terminated_t) · (1 − truncated_t) · A_{t+1}
  returns = advantages + values

clipped_policy_loss = −mean( min(ratio·A, clamp(ratio, 1−ε, 1+ε)·A) )
value_loss          = mean( (V − R)² )                    # KHÔNG có hệ số 1/2
  bản clip: v_clip = V_old + clamp(V − V_old, −ε, ε); loss = mean( max((V−R)², (v_clip−R)²) )
approx_kl           = mean( (ratio − 1) − log_ratio ),  ratio = exp(log_ratio)   → float
clipfrac            = mean( |ratio − 1| > ε )                                     → float

ppo_loss: nếu norm_adv: A = (A − mean) / (std(unbiased=False) + 1e-8) trên mini-batch
  loss = policy_loss + vf_coef · value_loss − ent_coef · mean(entropy)
  trả (loss, {policy_loss, value_loss, entropy, approx_kl, clipfrac})

ppo_update: for epoch in update_epochs:
    xáo B = T·N mẫu, chia num_minibatches
    mỗi mini-batch: logits, values = model(obs); dist = Categorical(logits=logits)
                    new_logp = dist.log_prob(actions); entropy = dist.entropy()
                    ppo_loss → zero_grad → backward → clip_grad_norm_(max_grad_norm) → step
    nếu target_kl ≠ None và approx_kl trung bình của epoch > target_kl: dừng
  trả trung bình stats + "minibatch_updates"
```

Chỗ dễ sai nhất là **terminated khác truncated**: khi lượt bị cắt, trạng thái chưa phải trạng thái cuối, nên phải bootstrap bằng `final_values` chứ không đặt bằng 0.

---

## 4. Cấu hình và siêu tham số

Cấu hình mặc định ở `configs/default.yaml`. Ghi đè trên dòng lệnh, ví dụ `python -m mario_ppo.train level=1-4 algo.lr=1e-4`.

| Khóa | Mặc định | Ghi chú khi chỉnh |
|---|---|---|
| `algo.num_envs` | 16 | Bằng số lõi CPU; máy ít lõi dùng 8 |
| `algo.num_steps` | 256 | 16 × 256 = 4096 mẫu mỗi lần cập nhật |
| `algo.num_minibatches` / `update_epochs` | 8 / 4 | approx_kl nên < 0.02–0.03 |
| `algo.gamma` / `gae_lambda` | 0.9 / 0.95 | Thí nghiệm so sánh gợi ý: γ 0.9 và 0.99 |
| `algo.clip_coef` | 0.2 | |
| `algo.lr` | 2.5e-4, `anneal_lr: true` | Giảm tuyến tính về 0 |
| `algo.ent_coef` / `vf_coef` | 0.01 / 0.25 | entropy về 0 quá sớm thì tăng `ent_coef` |
| `algo.total_steps` | 5M | 1-1: 2–5M; màn thưởng: ≤ 10M |
| `env.weights` | [1, 1, 2, 0.05, 0.05] | |
| `env.noop_max` | 30 | NOOP ngẫu nhiên khi huấn luyện, giống điều kiện đánh giá |
| `env.normalize_reward` | true | Chỉ khi huấn luyện |

### 4.1 Thêm mẹo huấn luyện

1. Viết wrapper mới ở cuối `mario_ppo/wrappers.py` (phần "Wrapper bổ sung của nhóm").
2. Bật trong khối `if not eval_mode:` của `make_env` (`mario_ppo/env.py`), đọc tham số từ `tricks`.
3. Thêm khóa vào mục `env:` của cấu hình, ví dụ `env.max_no_progress_steps=200`.

Mẹo nên thử: cắt lượt khi x không tăng sau N bước (`NoProgressTruncation`, để không phí mẫu khi kẹt ở ống), thưởng thêm khi `flag_get`. Được dùng `info` để **tính thưởng** khi huấn luyện; **cấm** đưa RAM, tọa độ hay `info` vào **đầu vào mạng**.

---

## 5. Đọc chẩn đoán khi huấn luyện (`progress.csv`)

| Dấu hiệu | Ý nghĩa | Cách xử lý |
|---|---|---|
| approx_kl > 0.05, clipfrac > 0.3 | Cập nhật quá mạnh | Giảm lr, giảm epoch, ε 0.1, đặt `target_kl` |
| approx_kl ≈ 0, clipfrac ≈ 0 | Gần như không học | Tăng lr, kiểm tra dấu loss, kiểm tra old_logp |
| entropy về ≈ 0 rất sớm | Chính sách sụp, ngừng khám phá | Tăng `ent_coef` |
| x_pos tăng rồi đứng ở một mức | Kẹt tại một chướng ngại cụ thể | Xem `videos/`, vẽ histogram x cuối lượt |
| ep_return tăng nhưng flag_rate không tăng | Phần thưởng lệch mục tiêu | Xem lại trọng số, thêm thưởng chạm cờ |
| flag_rate trong `evals.csv` dao động mạnh | Chỉ 5 lượt eval, nhiễu lớn | Chạy `evaluate.py` 20 lượt trên vài checkpoint gần cuối |

---

## 6. Lệnh hay dùng

```powershell
pytest -q                                   # toàn bộ test
pytest -q tests/test_gae.py                 # một nhóm test
pytest -q -k frameskip                      # theo tên
python -m mario_ppo.train                                        # 1-1, cấu hình mặc định
python -m mario_ppo.train level=1-4 algo.total_steps=8000000 seed=2
python -m mario_ppo.train algo.num_envs=8 run_dir=runs/thu-nghiem
python -m mario_ppo.train resume=runs/1-1/<run>/checkpoints/step_002000000.pt
python -m mario_ppo.evaluate --ckpt runs/1-1/<run>/checkpoints/step_003000000.pt --level 1-1 --episodes 20 --seed 2026 --out ket-qua-1-1.json --video 1-1.mp4
```
