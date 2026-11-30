# Kết quả thí nghiệm so sánh: Hệ số chiết khấu γ (0.9 so với 0.99)

**Feature**: `004-gamma-experiment` | **Người thực hiện**: C | **Ngày hoàn tất**: 2026-11-30
**Thiết kế & giả thuyết (đã commit trước khi chạy, commit `1a05dc0`)**: [experiment-design.md](experiment-design.md)

---

## 1. Xác nhận tính nhất quán thiết lập (SC-001, SC-003)

- Tài liệu thiết kế và giả thuyết (`experiment-design.md`) được commit lúc **2026-11-28** (`1a05dc0`), trước khi khởi
  chạy lần đầu tiên E01 (**2026-11-29**).
- Kiểm tra tự động 4 tệp `config.yaml` của `E01–E04` xác nhận chúng **chỉ khác nhau ở `algo.gamma`, `seed` và
  `run_dir`**; toàn bộ tham số môi trường, mạng, PPO, `total_steps = 3.000.000`, `torch_threads = 4`, không mẹo
  huấn luyện đều giống hệt nhau.
- Cả 4 lần đều chạy trên cùng phần cứng: **máy C** — AMD Ryzen 7 7840HS (8 lõi/16 luồng), 16 GB DDR5, **NVIDIA
  GeForce RTX 3050 6GB Laptop GPU** (`torch 2.11.0+cu128`, CUDA), chạy liền mạch **733 lần cập nhật**
  (`3.002.368` bước), không bị ngắt, không phải resume.

---

## 2. Bảng số liệu tổng hợp (4 lần chạy × 3M bước)

Đánh giá chính thức trên checkpoint cuối (`step_003002368.pt`) bằng đúng lệnh của đề:
`python -m mario_ppo.evaluate --ckpt <ckpt> --level 1-1 --episodes 20 --seed 2026 --out <run_dir>/eval-final.json`.

| Mã | `γ` | Seed | Bước đạt `flag_rate ≥ 0.5` | Bước đạt `flag_rate ≥ 0.9` | `flag_rate` (20 lượt) | `mean_x_pos` (20 lượt) | Số bước TB / lượt (eval) | `entropy` cuối | Thời gian (`sps`) |
|---|---|---|---|---|---|---|---|---|---|
| E01 | `0.9` | 1 | `585.728` | `1.249.280` | **1.00** (20/20) | `3161.0` | `267.8` | `0.588` | 1h 26m 15s (`580.2`) |
| E02 | `0.9` | 2 | `675.840` | `1.409.024` | **1.00** (20/20) | `3161.0` | `272.0` | `0.541` | 1h 24m 51s (`589.7`) |
| E03 | `0.99` | 1 | `1.183.744` | `2.146.304` | **0.95** (19/20) | `3126.4` | `278.6` | `0.799` | 1h 26m 14s (`580.3`) |
| E04 | `0.99` | 2 | `675.840` | `1.523.712` | **1.00** (20/20) | `3161.0` | `290.0` | `0.701` | 1h 24m 15s (`593.9`) |

### Tóm tắt theo cấu hình (trung bình và khoảng `[min, max]` của 2 seed)

| Cấu hình | Bước đạt `≥ 0.5` | Bước đạt `≥ 0.9` | `flag_rate` 20 lượt | Số bước TB / lượt (eval) | `entropy` cuối |
|---|---|---|---|---|---|
| **`γ = 0.9`** (E01, E02) | `630.784` (`585.728 – 675.840`) | **`1.329.152`** (`1.249.280 – 1.409.024`) | **1.00** (`1.00 – 1.00`) | **`269.9`** (`267.8 – 272.0`) | `0.565` (`0.541 – 0.588`) |
| **`γ = 0.99`** (E03, E04) | `929.792` (`675.840 – 1.183.744`) | **`1.835.008`** (`1.523.712 – 2.146.304`) | **0.975** (`0.95 – 1.00`) | **`284.3`** (`278.6 – 290.0`) | `0.750` (`0.701 – 0.799`) |

---

## 3. Hình minh họa (dùng cho Mục 4 báo cáo)

- **Đường cong học gộp 2 seed (mean + dải `[min, max]`)**: `runs/figures/exp-gamma-curves.png`
  *(tạo bằng `python -m mario_ppo.plot curves --group ... --smooth 5 --summary`)*.
- **Phân bố vị trí `x` cuối lượt (20 lượt)**: `runs/figures/exp-gamma-x-hist.png`
  *(tạo bằng `python -m mario_ppo.plot hist --eval ... --flag-x 3161`)*.
- **Phân bố số bước hoàn thành mỗi lượt (20 lượt)**: `runs/figures/exp-gamma-steps-hist.png`
  *(tạo bằng `python -m mario_ppo.plot hist --eval ... --metric steps --bins 15` — cho thấy rõ `γ = 0.9` về đích
  tập trung và ổn định hơn hẳn `γ = 0.99`: `E02` đạt 20/20 lượt đúng `272` bước, trong khi `E03–E04` trải rộng tới `329–347` bước)*.

*(Lưu ý: ảnh trong `runs/figures/` không commit vào git; chép lên Google Drive nhóm thư mục `exp-gamma/` để chèn vào báo cáo PDF.)*

---

## 4. Phân tích diễn biến huấn luyện

1. **Tốc độ hội tụ và độ ổn định giữa các seed**:
   - Ở mốc `flag_rate ≥ 0.9` (100 lượt gần nhất), **cả hai seed của `γ = 0.9` (`1.25M` và `1.41M`) đều đạt sớm hơn
     cả hai seed của `γ = 0.99` (`1.52M` và `2.15M`)** — hai khoảng `[min, max]` **không chồng lấn**.
   - Độ phân tán giữa 2 seed của `γ = 0.99` lớn gấp **~3.9 lần** so với `γ = 0.9` (`622.592` bước so với `159.744` bước
     ở mốc `≥ 0.9`, và `507.904` so với `90.112` bước ở mốc `≥ 0.5`). Trên đường cong gộp seed, dải `[min, max]` của
     `γ = 0.99` rộng hơn rõ rệt trong giai đoạn 0.5M – 2.2M bước.
2. **Đánh giá cuối ở 3M bước**:
   - Cả hai cấu hình đều học vượt màn `1-1` tốt trong ngân sách 3M bước: `γ = 0.9` đạt `1.00` ở cả 2 seed, còn
     `γ = 0.99` đạt `0.95` (E03, 1 lượt chết ở `x = 2469`) và `1.00` (E04). Về `flag_rate` cuối, hai khoảng
     `[1.00, 1.00]` và `[0.95, 1.00]` có chạm nhau tại `1.00`.
3. **Các chỉ số phụ khớp với cơ sở lý thuyết**:
   - **Entropy**: ở cuối 3M bước, `γ = 0.99` vẫn giữ `entropy` cao hơn rõ rệt ở cả 2 seed (`0.701 – 0.799` so với
     `0.541 – 0.588`), cho thấy chính sách hội tụ chậm và kém chắc chắn hơn.
   - **Tốc độ hoàn thành màn (`steps` trong eval 20 lượt)**: `γ = 0.9` đi nhanh hơn ở cả 2 seed (`267.8 – 272.0`
     bước/lượt so với `278.6 – 290.0` bước/lượt của `γ = 0.99`).
   - **Tính ổn định cập nhật PPO**: cả 4 lần đều giữ `approx_kl` tối đa trong ngưỡng an toàn (`0.0103 – 0.0130`) và
     `clipfrac` tối đa `0.132 – 0.159`; đỉnh `value_loss` cao nhất xuất hiện ở E04 (`2.826` so với `1.217 – 1.748`
     của `γ = 0.9`).

---

## 5. Kết luận đối chiếu giả thuyết (cho Mục 4 báo cáo)

Đối chiếu trực tiếp với quy tắc kết luận đã đặt trước trong [experiment-design.md](experiment-design.md):

- **Kết luận**: Kết quả **ủng hộ một phần giả thuyết** (nghiêng rõ về `γ = 0.9`, nhưng không kết luận vượt quá dữ liệu với `n = 2` seed):
  1. **Về tốc độ học tới mức cao (`flag_rate ≥ 0.9`) và độ ổn định giữa seed**: **Ủng hộ giả thuyết** — `γ = 0.9`
     đạt `≥ 0.9` sớm hơn ở cả 2 seed (`1.25M – 1.41M` vs `1.52M – 2.15M`, không chồng lấn), biên độ dao động giữa 2
     seed nhỏ hơn gần 4 lần, `entropy` cuối thấp hơn và về đích nhanh hơn. Điều này phù hợp với cơ chế phần thưởng
     dày theo `Δx_pos` của màn `1-1` (chân trời ngắn ~10 bước của `γ = 0.9` vừa đủ để né hố/ống/địch mà ít nhiễu gán công).
  2. **Về tỉ lệ chạm cờ cuối ở 3M bước và mốc `≥ 0.5`**: **Chưa đủ bằng chứng để khẳng định khác biệt lớn** với 2
     seed vì hai cấu hình chạm biên nhau (`flag_rate` cuối `[1.00, 1.00]` vs `[0.95, 1.00]`; mốc `≥ 0.5` chạm nhau
     tại `675.840`). Tuy `γ = 0.99` hội tụ chậm hơn, ngân sách 3M bước vẫn đủ để tác tử đuổi kịp và vượt màn.
- **Khuyến nghị thực tế cho đồ án**: Giữ mặc định **`γ = 0.9`** cho màn `1-1` (và làm điểm xuất phát cho màn thưởng)
  vì tốc độ hội tụ nhanh và ít nhạy với seed hơn.
