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

(chờ T022)

| Lần chạy | Bước | flag_rate | mean_x_pos |
|---|---|---|---|

## 3. Thiết lập huấn luyện

(chờ T027)
