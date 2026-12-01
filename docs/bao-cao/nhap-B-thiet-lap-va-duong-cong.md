# Nháp báo cáo, phần của B: mục 2 "Thiết lập huấn luyện" và mục 3 "Đường cong học"

Bản nháp để A ghép vào báo cáo (đề mục 6). Số liệu lấy từ `runs/1-1/baseline-s1/config.yaml`, `progress.csv`,
`evals.csv` của R01 (bản trên Drive) và [specs/002-train-1-1/eval-results.md](../../specs/002-train-1-1/eval-results.md).
Cột 6-1 còn trống phần số bước, thời gian: điền khi lần chạy chính 6-1 xong (feature 003, T027).

---

## 2. Thiết lập huấn luyện

Cả hai màn dùng cùng mã PPO và cùng bộ siêu tham số, chỉ khác màn và cách khởi tạo. Màn 1-1 huấn luyện từ đầu. Màn
thưởng 6-1 khởi tạo từ checkpoint 1-1 cuối cùng (R01, bước 5.001.216): chỉ nạp trọng số mạng, bộ tối ưu Adam và lịch
tốc độ học bắt đầu lại từ đầu.

**Bảng 2.1. Cấu hình cuối cùng**

| Nhóm | Tham số | 1-1 (R01) | 6-1 (R05) |
|---|---|---|---|
| Môi trường | Tập hành động | `simple` (7 hành động) | như 1-1 |
| | Tiền xử lý | bỏ 4 khung, ảnh xám 84×84, xếp chồng 4 khung | như 1-1 |
| | NOOP ngẫu nhiên đầu lượt | tối đa 30 | như 1-1 |
| | Trọng số thưởng (x, thời gian, chết, xu, quái) | 1, 1, 2, 0.05, 0.05; chuẩn hóa thưởng | như 1-1 |
| | Mẹo huấn luyện thêm | không | không |
| Mạng | Kiến trúc | CNN 3 lớp tích chập + FC 512, thân chung cho policy và value | như 1-1 |
| | Số tham số | 1.688.232 | như 1-1 |
| PPO | Số môi trường × số bước mỗi lần thu | 16 × 256 = 4096 mẫu mỗi lần cập nhật | như 1-1 |
| | Epoch × minibatch | 4 × 8 | như 1-1 |
| | Tốc độ học | 2.5e-4, giảm tuyến tính về 0; Adam eps 1e-5 | như 1-1 (giảm theo tổng 10M bước) |
| | γ, λ (GAE) | 0.9, 0.95 | như 1-1 |
| | Hệ số cắt | 0.2 (không cắt value) | như 1-1 |
| | Chuẩn hóa lợi thế | có | như 1-1 |
| | Hệ số entropy, value | 0.01, 0.25 | như 1-1 |
| | Cắt gradient | chuẩn 0.5 | như 1-1 |
| Khác | Seed | 1 | 1 |
| | Khởi tạo | từ đầu (trọng số ngẫu nhiên) | từ checkpoint 1-1 R01 bước 5.001.216 |

**Bảng 2.2. Phần cứng, số bước, thời gian**

| | 1-1 (R01) | 6-1 (R05) |
|---|---|---|
| Phần cứng | AMD Ryzen 7 7840HS (8 lõi/16 luồng), 16 GB RAM; huấn luyện trên CPU | 0 → 1M: Intel i5-1135G7, CPU; 1M → hết: (chờ) |
| Số bước | 5.001.216 (1221 lần cập nhật) | (chờ) trên 6-1, cộng 5.001.216 bước của 1-1 trước đó |
| Thời gian chạy | 3 giờ 41 phút | 0 → 1M: 1 giờ 37 phút; (chờ) |
| Tốc độ | 377 bước/giây (thấp nhất 360, cao nhất 422) | 0 → 1M: 171 bước/giây; (chờ) |

Thời gian là thời gian đo thật của vòng huấn luyện (tổng bước chia tốc độ cuối, đồng hồ `time.perf_counter()`), gồm cả
các lần đánh giá 5 lượt ở mỗi checkpoint 500k bước.

---

## 3. Đường cong học

### Màn 1-1

![Hình 3.1](../../runs/figures/1-1-curves.png)

**Hình 3.1.** Đường cong học R01 trên màn 1-1. Mỗi điểm là trung bình 100 lượt gần nhất (lợi tức, x, tỉ lệ chạm cờ) hoặc
giá trị của một lần cập nhật (entropy, approx KL, clipfrac). Trục hoành: số bước môi trường (triệu).

Tác tử học gần như toàn bộ trong 1M bước đầu. Vị trí x trung bình tăng từ 470 lên 2995, lợi tức từ 12 lên 97. Tỉ lệ chạm
cờ vượt 0.05 ở bước 344.064, đạt 0.5 ở bước 618.496 và 0.9 ở bước 1.253.376. Sau 2M bước các đường đi ngang: lợi tức
96–103, x 2962–3161 (cột cờ ở x = 3161), tỉ lệ chạm cờ 0.85–1.00. Đánh giá 5 lượt ở mỗi
checkpoint cho 0.4 (500k), 0.6 (1M), 0.8 (1.5M) và 1.0 ở mọi checkpoint từ 2M tới 5M.

Entropy bắt đầu ở 1.94, sát ln 7 ≈ 1.95 (chính sách gần đều trên 7 hành động), giảm nhanh còn 0.76 ở bước 270k. Sau đó
entropy nhích lên 1.02 ở bước 360k rồi giảm lại; đoạn này trùng lúc x tăng nhanh nhất và tỉ lệ chạm cờ bắt đầu tăng.
Từ 1M bước entropy dao động 0.61–0.77 và không sụp về 0, nên chính sách vẫn giữ một mức ngẫu nhiên.

Approx KL không vượt 0.018, clipfrac không vượt 0.15 trong suốt lần chạy, nên mỗi lần cập nhật chính sách chỉ thay đổi
nhỏ. Cả hai tăng trong 1M bước đầu, giữ cao tới khoảng 2M, rồi giảm dần về 0 ở 5M. Phần giảm về 0 là do tốc độ học
giảm tuyến tính (ở bước cuối còn 1.4e-7), không phải dấu hiệu hội tụ riêng của PPO.

### Màn 6-1

(chờ lần chạy chính 6-1 xong: vẽ bằng `python -m mario_ppo.plot curves --run "R05=runs/6-1/transfer-s1/progress.csv"
--out runs/figures/6-1-curves.png`)

---

Ghi chú cho người ghép báo cáo (xóa khi ghép):
- Hình `runs/figures/1-1-curves.png` không nằm trong git (`.gitignore` bỏ `*.png` và `runs/`). Vẽ lại bằng
  `python -m mario_ppo.plot curves --run "R01=runs/1-1/baseline-s1/progress.csv" --out runs/figures/1-1-curves.png
  --title "Màn 1-1: đường cong học R01 (baseline, seed 1)" --summary`, hoặc lấy trên Drive.
- Đường "approx KL", "clipfrac" khá nhiễu; nếu cần gọn khi in, vẽ lại với `--smooth 10`.
