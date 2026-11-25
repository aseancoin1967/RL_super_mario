# Data Model: Huấn luyện tác tử vượt màn 1-1

## 1. Lần chạy (Run)

| Trường | Ví dụ | Nguồn |
|---|---|---|
| Mã | R01, R02 | bảng theo dõi `docs/PLAN.md` mục 5 |
| `run_dir` | `runs/1-1/baseline-s1`, `runs/1-1/tricks-s1` | dòng lệnh |
| Cấu hình | `config.yaml` (đầy đủ, đã resolve) | train.py tự lưu; bị ghi đè khi resume, nên giữ `config-0-5M.yaml` |
| Seed | 1 | cấu hình |
| Máy | tên, CPU, số lõi, RAM, GPU | người chạy ghi |
| Bước/giây | cột `sps` dòng cuối `progress.csv` | train.py |
| Thời gian | giờ bắt đầu, giờ kết thúc (kể cả các lần resume) | người chạy ghi |
| Số bước cuối | 5M, hoặc tới 8M nếu kéo dài | `global_step` |
| flag_rate 20 lượt | của checkpoint được chọn | `ket-qua-1-1.json` |

Trạng thái:

```
chưa chạy → đang chạy ──(1M, x < 600)──► dừng soát ──► chạy lại (mã mới)
                 │
                 ├──(bị ngắt)──► chạy tiếp bằng resume (cùng mã, cùng run_dir)
                 ▼
            xong 5M ──(chưa đạt 0.8, còn tăng)──► kéo dài tới ≤ 8M (cùng mã, ghi lại)
                 ▼
            đã đánh giá ──► được chọn nộp / không
```

## 2. Tệp trong `run_dir`

**`progress.csv`** (một dòng mỗi lần cập nhật, nối thêm khi resume):
`global_step, sps, lr, policy_loss, value_loss, entropy, approx_kl, clipfrac, minibatch_updates, episodes,
ep_return, ep_length, x_pos, flag_rate`. Các cột từ `episodes` trở đi tính trên 100 lượt huấn luyện gần nhất
(`ep_return` là lợi tức thô trước chuẩn hóa, gồm cả thưởng mẹo nếu bật).

**`evals.csv`** (mỗi checkpoint): `global_step, flag_rate, x_pos` (5 lượt, `x_pos` là chuỗi 5 số).

**`checkpoints/step_XXXXXXXXX.pt`**: `model`, `optimizer`, `global_step`, `config`. Mỗi 500k bước.

**`videos/step_XXXXXXXXX.mp4`**: lượt tốt nhất trong 5 lượt đánh giá nhanh.

**`eval/step_XXXXXXXXX.json`** (nhóm tạo khi đánh giá chính thức, R8).

## 3. Kết quả đánh giá chính thức (JSON do `evaluate.py` sinh)

| Khóa | Kiểu | Ý nghĩa |
|---|---|---|
| `level` | str | "1-1" |
| `checkpoint`, `global_step` | str, int | checkpoint được đánh giá |
| `seed`, `episodes` | int | 2026, 20 |
| `flag_rate` | float | tỉ lệ chạm cờ, dùng tính điểm |
| `x_pos` | list[int] (20) | vị trí x cuối mỗi lượt, dùng cho histogram ở phân tích thất bại |
| `steps`, `noop_steps` | list[int] (20) | số bước, số NOOP đầu lượt |
| `mean_x_pos` | float | tiêu chí phụ khi hòa flag_rate |
| `threshold`, `solved` | float, bool | 0.8, `flag_rate ≥ 0.8` |

## 4. Khóa cấu hình mẹo (mục `env:`)

| Khóa | Kiểu | Mặc định khi vắng | Giá trị R02 | Ý nghĩa |
|---|---|---|---|---|
| `max_no_progress_steps` | int | không bật | 200 | cắt lượt sau N bước tác tử x không vượt `best_x` |
| `flag_bonus` | float | không bật | 5.0 | cộng vào thành phần x khi `flag_get` |

Hai khóa chỉ có tác dụng khi `eval_mode=False`. `0` hoặc vắng = tắt.

## 5. Luồng phần thưởng khi bật mẹo (huấn luyện)

```
véc-tơ 5 thành phần (đã co giãn 5/150)
  → FrameSkip: tổng 4 khung
  → FlagBonus: r[0] += 5 nếu flag_get              (chỉ huấn luyện)
  → NoProgressTruncation: không đổi r, có thể đặt truncated   (chỉ huấn luyện)
  → RandomNoopStart (chỉ khi reset)
  → ScalarizeReward: w · r
  → ... → NormalizeReward (chỉ huấn luyện)
```
