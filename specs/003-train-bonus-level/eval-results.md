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
| 2-1 | R03 | 3193 | C | | | | |
| 3-1 | R04 | 3193 | A | | | | |
| 6-1 | R05 | 2969 | B | | | | |

**Màn chọn**: (chờ T016)

**Lý do**: (chờ T016)

## 2. Bảng checkpoint (đánh giá chính thức, 20 lượt, seed 2026)

(chờ T022)

| Lần chạy | Bước | flag_rate | mean_x_pos |
|---|---|---|---|

## 3. Thiết lập huấn luyện

(chờ T027)
