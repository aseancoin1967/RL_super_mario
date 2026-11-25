# Contracts: giao diện các hàm phải cài

Docstring trong `mario_ppo/*.py` là hợp đồng gốc; tệp này tóm tắt để review nhanh. Không được đổi
tên, chữ ký hay thứ tự tham số. Bên gọi: `env.py` (wrappers), `train.py` và `evaluate.py` (model, ppo).

## wrappers.py (A)

```python
class FrameSkip(gym.Wrapper):
    def __init__(self, env, skip=4)                   # có sẵn
    def step(self, action) -> (obs, reward_vec, terminated, truncated, info)
```
- `reward_vec`: `np.float32`, cùng shape phần thưởng gốc, là tổng của ≤ `skip` khung.
- `obs`: max từng điểm ảnh của hai khung cuối; một khung thì trả khung đó.
- Dừng ngay khi `terminated or truncated`. Ba giá trị cuối lấy của khung cuối.

```python
class GrayResize(gym.ObservationWrapper):
    def __init__(self, env, size=84)                  # MUST đặt self.observation_space
    def observation(self, obs) -> np.ndarray          # (size, size) uint8
```
- `observation_space == Box(0, 255, (size, size), np.uint8)`.
- Độ sáng kiểu `cv2.COLOR_RGB2GRAY`, không phải trung bình kênh.

```python
class ScalarizeReward(gym.Wrapper):
    def __init__(self, env, weights)                  # ValueError nếu len(weights) sai
    def step(self, action) -> (obs, float, terminated, truncated, info)
```
- Số thành phần đúng = `env.unwrapped.reward_space.shape[0]`, hoặc 5 nếu không có `reward_space`.
- Phần thưởng trả là `float` Python; `info["vector_reward"]` là véc-tơ gốc.

## model.py (B)

```python
class ActorCritic(nn.Module):
    def __init__(self, n_actions, in_channels=4)      # được thêm tham số TÙY CHỌN có mặc định
    def forward(self, obs) -> (logits, value)
    def act(self, obs) -> (action, logp, value)       # CÓ SẴN, không sửa
```
| | Shape | Dtype |
|---|---|---|
| `obs` vào | (B, in_channels, 84, 84) | uint8 (chấp nhận cả float) |
| `logits` ra | (B, n_actions) | float32 |
| `value` ra | (B,) | float32 |

Bất biến:
- Thuộc tính `self.policy` (đầu chính sách) và `self.value` (đầu giá trị) MUST tồn tại.
- Mạng ban đầu cho phân phối gần đều: `max |softmax(logits) − 1/A| < 0.05`.
- Mọi tham số nhận gradient hữu hạn khi lan truyền ngược qua cả hai đầu.
- `forward` không nhận gì ngoài `obs` (constitution II).

## ppo.py (C)

```python
compute_gae(rewards, values, terminated, truncated, final_values, last_value, gamma, lam)
    -> (advantages, returns)                          # (T, N), (T, N)
```
- Không sửa tensor đầu vào tại chỗ. `returns = advantages + values`.

```python
clipped_policy_loss(ratio, advantages, clip) -> Tensor (vô hướng)
value_loss(values, returns, old_values=None, clip=None) -> Tensor (vô hướng)
approx_kl_and_clipfrac(log_ratio, clip) -> (float, float)
```
- `clipped_policy_loss` ≥ âm mục tiêu không cắt (không bao giờ lạc quan hơn).
- `value_loss` không có hệ số 1/2; bản cắt dùng khi cả `old_values` và `clip` khác `None`.
- Hai giá trị chẩn đoán là `float` Python, không mang gradient.

```python
ppo_loss(new_logp, entropy, values, batch, cfg) -> (loss: Tensor vô hướng, stats: dict[str, float])
```
- `batch` cần `old_logp`, `advantages`, `returns`, `old_values`.
- `cfg` cần `clip_coef`, `vf_coef`, `ent_coef`, `norm_adv`, `clip_vloss`.
- `stats` có đúng các khóa `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clipfrac`.
- `loss` mang gradient về `new_logp`, `entropy`, `values`.

```python
ppo_update(model, optimizer, batch, cfg) -> dict
```
- `batch` cần `obs`, `actions`, `old_logp`, `old_values`, `advantages`, `returns` (B mẫu, cùng thiết bị model).
- `cfg` cần thêm `update_epochs`, `num_minibatches`, `max_grad_norm`, `target_kl`.
- `model(obs)` chỉ cần trả `(logits, values)`, nên chạy được với mô hình bất kỳ cùng giao diện (test dùng
  mô hình tí hon nhận véc-tơ).
- Trả trung bình stats + `minibatch_updates` = số bước gradient đã chạy
  (= `update_epochs × num_minibatches` khi không dừng sớm).
