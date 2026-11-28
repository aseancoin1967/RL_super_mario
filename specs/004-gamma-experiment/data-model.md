# Data Model: Thí nghiệm so sánh γ và script vẽ đồ thị

## 1. Bốn lần chạy thí nghiệm (E01–E04)

Mọi lần chạy dùng `configs/default.yaml` (không sửa file), chỉ ghi đè `algo.total_steps=3000000`, `algo.gamma`, `seed`,
`run_dir`, `torch_threads=4`. Không bật mẹo huấn luyện, khởi tạo từ đầu.

| Mã | Cấu hình | `algo.gamma` | `seed` | `run_dir` | Ngân sách |
|---|---|---|---|---|---|
| E01 | `gamma=0.9` | `0.9` | `1` | `runs/1-1/exp-gamma09-s1` | 3.000.000 |
| E02 | `gamma=0.9` | `0.9` | `2` | `runs/1-1/exp-gamma09-s2` | 3.000.000 |
| E03 | `gamma=0.99` | `0.99` | `1` | `runs/1-1/exp-gamma099-s1` | 3.000.000 |
| E04 | `gamma=0.99` | `0.99` | `2` | `runs/1-1/exp-gamma099-s2` | 3.000.000 |

Mỗi lần chạy có một dòng trong bảng theo dõi ở `docs/PLAN.md` mục 5 (mã, màn `1-1`, thay đổi so với mặc định, seed,
số bước, máy, bước/giây, `flag_rate` 20 lượt, ghi chú gồm thời gian chạy và phần cứng).

## 2. Dữ liệu đầu vào: `progress.csv`

Do `mario_ppo/train.py` ghi mỗi lần cập nhật (4096 bước). Các cột bắt buộc cho `mario_ppo/plot.py`:

| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `global_step` | int/float | Trục hoành (tổng số bước môi trường) |
| `ep_return` | float | Lợi tức thô trung bình 100 lượt gần nhất |
| `x_pos` | float | Vị trí x trung bình 100 lượt gần nhất |
| `flag_rate` | float | Tỉ lệ chạm cờ 100 lượt gần nhất (`0.0` – `1.0`) |
| `entropy` | float | Entropy trung bình của chính sách |
| `approx_kl` | float | Xấp xỉ KL divergence giữa chính sách cũ và mới |
| `clipfrac` | float | Tỉ lệ mẫu bị cắt tỷ số xác suất PPO |

Các cột khác (`sps`, `lr`, `policy_loss`, `value_loss`, `minibatch_updates`, `episodes`, `ep_length`) có thể có
trong file nhưng không bắt buộc với lệnh vẽ 6 đường cong.

## 3. Dữ liệu đầu vào: JSON của `evaluate.py`

Do `mario_ppo/evaluate.py --out <file.json>` sinh ra:

| Khóa | Bắt buộc | Kiểu | Ý nghĩa |
|---|---|---|---|
| `x_pos` | Có | `list[int \| float]` (không rỗng) | Vị trí x cuối của từng lượt (thường 20 lượt) |
| `level` | Không | `str` | Tên màn (dùng tự tra vị trí cột cờ nếu không truyền `--flag-x`) |
| `flag_rate` | Không | `float` | Tỉ lệ chạm cờ (hiển thị trong chú thích nếu có) |
| `mean_x_pos` | Không | `float` | Vị trí x trung bình |
| `global_step` | Không | `int` | Bước của checkpoint |

## 4. Cấu trúc nội bộ trong `mario_ppo/plot.py`

- **`RunSeries`** (`dict[str, np.ndarray]`): kết quả `load_progress(path)`, chứa `global_step` (tăng dần, đã lọc
  trùng) và 6 mảng `float64` tương ứng 6 đại lượng.
- **`GroupedSeries`** (`dict`): kết quả `aggregate_seeds(runs)`, chứa:
  - `global_step`: lưới bước chung (`np.ndarray`)
  - `<metric>_mean`, `<metric>_min`, `<metric>_max`: mảng `float64` cho mỗi đại lượng trong 6 đại lượng
  - `n_seeds`: số seed đã gộp (`int`)
- **`EvalData`** (`dict`): kết quả `load_eval_json(path)`, chứa `x_pos` (`np.ndarray`), `level`, `flag_rate`, `mean_x_pos`.

## 5. Đầu ra hình ảnh

- Ảnh đường cong học (2×3 ô con): PNG (mặc định 200 DPI) hoặc PDF theo đuôi tệp `--out`.
- Ảnh histogram vị trí x cuối lượt: PNG hoặc PDF theo đuôi tệp `--out`, có chú thích từng tệp và vạch đứng vị trí
  cột cờ nếu có.
