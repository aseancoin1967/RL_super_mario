# Kết quả: feature 003 (màn thưởng)

## 1. Chọn màn: so sánh 3 lần chạy thử

Cách đọc: độ dài màn đo theo [research R3](research.md) (chơi tay tới cột cờ, `env.unwrapped._x_position` khi
`_flag_get`). `x ở 1M`, `flag_rate ở 1M` lấy ở dòng đầu tiên có `global_step ≥ 1000000` trong `progress.csv` (trung
bình 100 lượt gần nhất). Tỉ lệ = x ở 1M / độ dài.

Đo 30/11 bằng `e:\BTL_RL\tools\do_do_dai_man.py` (ngoài repo): 1-1 chơi tay; cả 4 màn bằng bot `--auto` (tìm đường bằng lưu/khôi phục trạng thái trình giả lập, chỉ để đo, không liên quan tác tử). Đã kiểm mỗi màn nạp đúng thế giới/màn; 2-1 và 3-1 cùng 3193.

**Quy tắc** ([research R6](research.md)): tỉ lệ cao nhất thắng; chênh dưới 0.02 thì chọn `flag_rate` cao hơn; vẫn sát
thì đánh giá 20 lượt checkpoint `step_001003520.pt` của hai màn.

| Màn | Mã | Độ dài | Máy | x ở 1M | Tỉ lệ | flag_rate ở 1M | Chọn |
|---|---|---|---|---|---|---|---|
| 1-1 (kiểm cách đo) | | 3161 (chơi tay và bot cùng ra 3161, khớp ket-qua-1-1.json) | | | | | |
| 2-1 | R03 | 3193 | C | 1843.7 | 0.577 | 0.06 | |
| 3-1 | R04 | 3193 | A | 2468.3 | 0.773 | 0.44 | |
| 6-1 | R05 | 2969 | B | 2861.4 | 0.964 | 0.86 | **chọn** |

Số liệu R03, R04 lấy từ tệp C và A tải lên Drive (thư mục `2-1/`, `3-1/`), chép vào `runs/2-1/transfer-s1/` và
`runs/3-1/transfer-s1/` trên máy B. Cả ba `config.yaml` giống nhau, chỉ khác `level` và `run_dir` (cùng seed 1, cùng
`init_from` checkpoint 5M của R01). Đánh giá nhanh 5 lượt trong lúc huấn luyện: 2-1 ở 500k 0.00, 1M 0.00 (`1737 3026
1105 3026 1646`); 3-1 ở 500k 0.00, 1M 0.60 (`3193 1583 3193 2218 3193`). Tệp 3-1 không có checkpoint 500k.

Ghi chú R05 (6-1): ở mốc 500k (dòng 503.808) x 2649.0, flag_rate 0.58. Đánh giá nhanh 5 lượt trong lúc huấn luyện:
500k 0.80 (`2969 2969 2384 2969 2969`), 1M 0.40 (`1464 1645 2969 2969 2804`); 5 lượt dao động mạnh nên dùng
`progress.csv` (100 lượt) để so màn. Lượt chạm cờ có x = 2969, đúng bằng độ dài đo bằng bot.

**Đánh giá chính thức 20 lượt checkpoint 1M của 6-1** (01/12, máy B, đúng lệnh của đề `--level 6-1 --episodes 20 --seed 2026`, `runs/6-1/transfer-s1/eval/step_001003520.json`): **flag_rate 0.90** (18/20), mean_x_pos 2824.4, `solved: True`. Hai lượt chết ở x 1410 và 1636; 18 lượt còn lại chạm cờ ở 2969. Đã đạt ngưỡng 0.8 sau 1M bước trên màn thưởng (tổng 6M kể cả 5M của 1-1).

**Màn chọn**: 6-1 (01/12, T016).

**Lý do**: 6-1 có tỉ lệ cao nhất (0.964), hơn 3-1 (0.773) 0.191 và hơn 2-1 (0.577) 0.387, xa ngưỡng 0.02 nên không cần
so `flag_rate` hay đánh giá thêm. `flag_rate` ở 1M cũng xếp cùng thứ tự (0.86 > 0.44 > 0.06). Đánh giá chính thức 20
lượt checkpoint 1M của 6-1 đã đạt 0.90.

## 2. Bảng checkpoint (đánh giá chính thức, 20 lượt, seed 2026)

Lệnh (đúng giao thức của đề): `python -m mario_ppo.evaluate --ckpt <ckpt> --level 6-1 --episodes 20 --seed 2026 --out
runs/6-1/transfer-s1/eval/step_<bước>.json`. Đánh giá trên máy B (Intel i5-1135G7, CPU), 01/12/2026. Không có R06.

| Lần chạy | Checkpoint | Bước | flag_rate (20 lượt) | mean_x_pos | Số bước mỗi lượt | Ghi chú |
|---|---|---|---|---|---|---|
| R05 transfer-s1 | step_001003520.pt | 1.003.520 | 0.90 (18/20) | 2824.4 | | chết ở x 1410, 1636; dự phòng |
| R05 transfer-s1 | step_009003008.pt | 9.003.008 | **1.00** (20/20) | 2969.0 | 248 (cả 20 lượt) | **chọn nộp** |
| R05 transfer-s1 | step_009502720.pt | 9.502.720 | 0.95 (19/20) | 2902.6 | 141–250 | lượt 11 chết ở x 1641 |
| R05 transfer-s1 | step_010002432.pt | 10.002.432 | 0.95 (19/20) | 2902.6 | 141–251 | lượt 11 chết ở x 1641 |

**Checkpoint nộp**: `runs/6-1/transfer-s1/checkpoints/step_009003008.pt` (B chọn 01/12, T024): flag_rate cao nhất
trong 3 checkpoint cuối. Hai checkpoint sau cùng chết ở cùng lượt 11 (cùng giá trị noop ngẫu nhiên của seed 2026), cùng
x 1641.

Lệnh nộp chạy ở thư mục gốc, hai lần: `python -m mario_ppo.evaluate --ckpt
runs/6-1/transfer-s1/checkpoints/step_009003008.pt --level 6-1 --episodes 20 --seed 2026 --out ket-qua-6-1.json --video
6-1.mp4`. Cả hai lần flag_rate 1.00, mean_x_pos 2969, JSON giống hệt nhau (tái lập được, SC-003). Tạo
`ket-qua-6-1.json`, `6-1.mp4` (không commit, chép lên Drive).

## 3. Thiết lập huấn luyện

Nguồn: `runs/6-1/transfer-s1/config-0-1M.yaml`, `config.yaml`, `progress.csv` (bản trên Drive). Dùng cho mục "Thiết lập
huấn luyện" của báo cáo.

- **Màn**: 6-1.
- **Khởi tạo**: chuyển giao từ checkpoint 1-1 R01 `step_005001216.pt` (khóa `init_from`): chỉ nạp trọng số mạng; bộ
  tối ưu Adam, số bước và lịch tốc độ học bắt đầu lại từ 0.
- **Cấu hình**: giống hệt R01 (xem [eval-results 002](../002-train-1-1/eval-results.md)), chỉ khác `level: 6-1`,
  `run_dir`, `algo.total_steps: 10000000` (tốc độ học giảm tuyến tính theo 10M bước) và `init_from`. Không mẹo huấn
  luyện. `config-0-1M.yaml` là cấu hình đoạn đầu (có `init_from`); `config.yaml` là cấu hình đoạn chạy tiếp (có
  `resume=.../step_001003520.pt` thay cho `init_from`), còn lại giống nhau.

| Đoạn | Máy | Bước | Tốc độ | Thời gian |
|---|---|---|---|---|
| 0 → 1.003.520 | máy B: Intel i5-1135G7 (4 lõi/8 luồng), 7.8 GB RAM, CPU | 1.003.520 | 171 bước/giây | 1 giờ 37 phút (30/11 23:19 → 01/12 00:58) |
| 1.003.520 → 10.002.432 | máy C: AMD Ryzen 7 7840HS, GPU RTX 3050 (CUDA, như E01–E04 của feature 004) | 8.998.912 | 580 bước/giây (489–598) | 4 giờ 19 phút (01/12, 14:48:45 → 19:07:50) |
| **Tổng trên 6-1** | | **10.002.432** | | **5 giờ 56 phút** |

Cộng 5.001.216 bước huấn luyện 1-1 trước đó (R01, 3 giờ 41 phút trên máy C, CPU): tổng 15.003.648 bước từ trọng số
ngẫu nhiên. Checkpoint nộp ở bước 9.003.008 của 6-1.

Thời gian = số bước của đoạn / sps dòng cuối của đoạn (đồng hồ của `train.py`). Giờ bắt đầu, kết thúc và
thiết bị của đoạn máy C do C báo ngày 12/12 (GPU RTX 3050 Laptop, torch 2.11.0+cu128; R01 trên cùng máy chạy CPU, 377
bước/giây). Bản trước ghi 06:49 → 11:07 là sai: giờ tệp trong zip Drive phải cộng 15, không phải 7, mới ra giờ Việt Nam
(checkpoint 10M: 04:07:36 + 15 giờ = 19:07:36).
