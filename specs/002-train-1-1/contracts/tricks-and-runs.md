# Contracts: wrapper mẹo, khóa cấu hình, quy ước lệnh

## 1. Wrapper (thêm ở cuối `mario_ppo/wrappers.py`, mục "Wrapper bổ sung của nhóm")

```python
class NoProgressTruncation(gym.Wrapper):
    def __init__(self, env, max_steps: int)
    def reset(self, **kwargs) -> (obs, info)          # đặt best_x = -inf, bộ đếm = 0
    def step(self, action) -> (obs, reward, terminated, truncated, info)
```
- Đọc `info["x_pos"]`. `x_pos > best_x` → `best_x = x_pos`, bộ đếm = 0; ngược lại bộ đếm += 1.
- Bộ đếm ≥ `max_steps` và `not terminated` → `truncated = True`. Không bao giờ đặt `terminated`.
- Không đổi `obs`, `reward`. Có thể thêm `info["no_progress_truncated"] = True` để tiện đếm.

```python
class FlagBonus(gym.Wrapper):
    def __init__(self, env, bonus: float)
    def step(self, action) -> (obs, reward_vec, terminated, truncated, info)
```
- Nhận phần thưởng véc-tơ (đặt trước `ScalarizeReward`). Nếu `info.get("flag_get")`: trả bản sao `reward_vec`
  với `reward_vec[0] += bonus` (`np.float32`). Không sửa mảng gốc tại chỗ.
- Không đổi `obs`, `terminated`, `truncated`.

Bất biến chung (constitution II): không wrapper nào đổi quan sát hay đưa `info` vào quan sát.

## 2. Bật trong `make_env` (`mario_ppo/env.py`)

Chỉ trong khối `if not eval_mode:` có sẵn, trước `RandomNoopStart`:

```text
if not eval_mode:
    if tricks.get("flag_bonus"):            → FlagBonus(env, float(tricks["flag_bonus"]))
    if tricks.get("max_no_progress_steps"): → NoProgressTruncation(env, int(tricks["max_no_progress_steps"]))
    if noop_max:                            → RandomNoopStart(env, noop_max)   (có sẵn)
```

Ngoài khối này chỉ được sửa đúng một chỗ: thêm `FlagBonus, NoProgressTruncation` vào dòng
`from mario_ppo.wrappers import (...)` đầu tệp. Không sửa chữ ký `make_env`, không đụng nhánh đánh giá.

## 3. Test (`tests/test_tricks.py`, tệp mới)

| Test | Kỳ vọng |
|---|---|
| đứng yên `max_steps` bước | `truncated=True`, `terminated=False` |
| x tăng đều | không bao giờ cắt |
| x tăng rồi đứng yên | cắt sau đúng `max_steps` bước kể từ lần tăng cuối |
| `reset` | bộ đếm về 0 |
| chạm cờ với `FlagBonus(5)` | `reward[0]` tăng đúng 5, các thành phần khác giữ nguyên, mảng gốc không đổi |
| `make_env(..., eval_mode=True, max_no_progress_steps=200, flag_bonus=5)` | không có hai wrapper trong chuỗi |
| `make_env(...)` không khóa mẹo | không có hai wrapper trong chuỗi |

## 4. Quy ước lệnh

| Việc | Lệnh |
|---|---|
| R01 | `python -m mario_ppo.train run_dir=runs/1-1/baseline-s1 seed=1 torch_threads=4` |
| R01, thiếu RAM | thêm `algo.num_envs=8 algo.num_steps=512` |
| R02 | `python -m mario_ppo.train --config configs/1-1-tricks.yaml run_dir=runs/1-1/tricks-s1 seed=1 torch_threads=4` |
| Chạy tiếp | thêm `resume=runs/1-1/<run>/checkpoints/step_<N>.pt` (cùng `run_dir`, cùng các ghi đè) |
| Kéo dài | chép `config.yaml` → `config-0-5M.yaml`; chạy tiếp với `algo.total_steps=8000000` |
| Đánh giá | `python -m mario_ppo.evaluate --ckpt <ckpt> --level 1-1 --episodes 20 --seed 2026 --out <json>` |
| Bản nộp | thêm `--out ket-qua-1-1.json --video 1-1.mp4` cho checkpoint được chọn |

Tên `run_dir` cho lần chạy lại sau khi dừng soát: thêm hậu tố, ví dụ `baseline-s1-v2`, mã mới R03.
