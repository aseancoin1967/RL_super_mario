# Data Model: Cài đặt các hàm TODO của PPO

Ký hiệu: T = `algo.num_steps` (256), N = `algo.num_envs` (16), B = T·N (4096), A = số hành động
(7 với `simple`), C = `env.frame_stack` (4).

## 1. Luồng quan sát qua wrapper

| Giai đoạn | Shape | Dtype | Ghi chú |
|---|---|---|---|
| Ảnh gốc của môi trường | (240, 256, 3) | uint8 | RGB |
| Sau `FrameSkip` | (240, 256, 3) | uint8 | max hai khung cuối |
| Sau `GrayResize(84)` | (84, 84) | uint8 | độ sáng, `observation_space = Box(0, 255, (84, 84), uint8)` |
| Sau `FrameStackObservation(4)` | (4, 84, 84) | uint8 | có sẵn trong `env.py` |
| Lô vào mạng | (B', 4, 84, 84) | uint8 | mạng tự chia 255 |

## 2. Luồng phần thưởng

| Giai đoạn | Kiểu | Ghi chú |
|---|---|---|
| Phần thưởng gốc mỗi khung | véc-tơ (5,) | `[x_pos, time, death, coin, enemy]` |
| Sau `FrameSkip` | `np.ndarray` (5,) float32 | tổng các khung đã chạy |
| Sau `ScalarizeReward(w)` | `float` Python | `w · r`; `info["vector_reward"]` = véc-tơ (5,) |
| Sau `NormalizeReward` (chỉ khi huấn luyện) | float | có sẵn |

Ràng buộc: `len(w)` MUST bằng số thành phần thưởng (5), ngược lại `ValueError` lúc khởi tạo.

## 3. Đoạn thu (do `train.py` tạo, vào `compute_gae`)

| Trường | Shape | Dtype | Ý nghĩa |
|---|---|---|---|
| `rewards` | (T, N) | float32 | phần thưởng sau hành động ở bước t |
| `values` | (T, N) | float32 | v(S_t) lúc thu |
| `terminated` | (T, N) | float32 ∈ {0, 1} | kết thúc thật sau bước t |
| `truncated` | (T, N) | float32 ∈ {0, 1} | bị cắt sau bước t; train.py bảo đảm `truncated ∧ terminated = 0` |
| `final_values` | (T, N) | float32 | v(quan sát cuối thật); chỉ có nghĩa nơi `truncated = 1`, nơi khác 0 |
| `last_value` | (N,) | float32 | v(S_T), quan sát ngay sau đoạn thu |

Đầu ra: `advantages`, `returns` đều (T, N) float32, `returns = advantages + values`.

### Trạng thái của một bước t trong một cột n

```
            ┌─ terminated = 1 ──► tương lai = 0, không lan A_{t+1}
bước t ─────┼─ truncated  = 1 ──► V_next = final_values_t, không lan A_{t+1}
            ├─ t = T−1, chưa xong ─► coi như truncated, V_next = last_value
            └─ bình thường ───────► V_next = values_{t+1}, lan γλ·A_{t+1}
```

## 4. Batch của một lần cập nhật (vào `ppo_update`)

Đã làm phẳng (T, N) → B và chuyển lên thiết bị của mô hình.

| Khóa | Shape | Dtype | Cố định trong cập nhật? |
|---|---|---|---|
| `obs` | (B, C, 84, 84) | uint8 | có |
| `actions` | (B,) | int64 | có |
| `old_logp` | (B,) | float32 | có |
| `old_values` | (B,) | float32 | có |
| `advantages` | (B,) | float32 | có (thô, chưa chuẩn hóa) |
| `returns` | (B,) | float32 | có |

Mỗi mini-batch là một tập con chỉ số của B, kích thước B / `num_minibatches` (512 với mặc định).

## 5. Cấu hình dùng trong PPO (`cfg`, truy cập bằng thuộc tính)

| Khóa | Mặc định | Dùng ở |
|---|---|---|
| `clip_coef` (ε) | 0.2 | `clipped_policy_loss`, `approx_kl_and_clipfrac`, bản cắt `value_loss` |
| `vf_coef` | 0.25 | `ppo_loss` |
| `ent_coef` | 0.01 | `ppo_loss` |
| `norm_adv` | true | `ppo_loss` |
| `clip_vloss` | false | `ppo_loss` |
| `update_epochs` | 4 | `ppo_update` |
| `num_minibatches` | 8 | `ppo_update` |
| `max_grad_norm` | 0.5 | `ppo_update` |
| `target_kl` | null | `ppo_update` |

## 6. Thống kê trả về

`ppo_loss` → dict float: `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clipfrac`.
`ppo_update` → trung bình các khóa trên + `minibatch_updates` (int). `train.py` ghi các khóa này vào
`progress.csv`, dùng cho mục "Đường cong học" của báo cáo.
