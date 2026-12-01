# Nháp báo cáo, phần của B: mục 2 "Thiết lập huấn luyện" và mục 3 "Đường cong học"

Bản nháp để A ghép vào báo cáo (đề mục 6). Số liệu lấy từ `runs/1-1/baseline-s1/config.yaml`, `progress.csv`,
`evals.csv` của R01 (bản trên Drive) và [specs/002-train-1-1/eval-results.md](../../specs/002-train-1-1/eval-results.md).
Số liệu 6-1 lấy từ [specs/003-train-bonus-level/eval-results.md](../../specs/003-train-bonus-level/eval-results.md).
Còn chờ C xác nhận đoạn 1M → 10M chạy trên GPU và giờ thật.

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
| Phần cứng | AMD Ryzen 7 7840HS (8 lõi/16 luồng), 16 GB RAM; huấn luyện trên CPU | 0 → 1M: Intel i5-1135G7 (4 lõi/8 luồng), 7.8 GB RAM, CPU; 1M → 10M: AMD Ryzen 7 7840HS, GPU RTX 3050 (CUDA) |
| Số bước | 5.001.216 (1221 lần cập nhật) | 10.002.432 trên 6-1 (2442 lần cập nhật), sau 5.001.216 bước của 1-1 |
| Checkpoint nộp | bước 5.001.216 | bước 9.003.008 |
| Thời gian chạy | 3 giờ 41 phút | 5 giờ 56 phút (0 → 1M: 1 giờ 37 phút; 1M → 10M: 4 giờ 19 phút) |
| Tốc độ | 377 bước/giây (thấp nhất 360, cao nhất 422) | 0 → 1M: 171 bước/giây; 1M → 10M: 580 bước/giây (489–598) |
| flag_rate (20 lượt, seed 2026) | 1.00 | 1.00 |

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

![Hình 3.2](../../runs/figures/6-1-curves.png)

**Hình 3.2.** Đường cong học R05 trên màn 6-1, khởi tạo từ trọng số checkpoint 1-1 (R01, 5M bước). Đoạn 0 → 1M chạy
trên máy B, đoạn 1M → 10M chạy tiếp trên máy C từ checkpoint 1M. Cách đọc như hình 3.1.

Ở lần cập nhật đầu, chính sách 1-1 chỉ đi được x trung bình 578 trên màn 6-1 (gần mức chính sách ngẫu nhiên ở hình
3.1), nhưng học lại nhanh: tỉ lệ chạm cờ đạt 0.5 ở bước 376.832 và 0.8 ở bước 647.168, x đạt 2.861 ở 1M (cột cờ ở
x = 2969). Sau 1M tiến bộ chậm lại: tỉ lệ chạm cờ lần đầu ≥ 0.95 ở bước 1.265.664, lần đầu 1.00 ở bước 4.194.304; từ 2M
trở đi dao động 0.85–1.00 và từ 7M không xuống dưới 0.96. Ngay sau khi chạy tiếp ở 1M có một lần tụt xuống 0.64 (bước
1.040.384), hồi lại sau khoảng 100k bước.

Entropy bắt đầu ở 0.73, thấp hơn nhiều so với 1.94 khi 1-1 học từ đầu, vì chính sách đã được huấn luyện. Entropy dao
động 0.47–0.68 tới khoảng 7M, giảm xuống thấp nhất 0.33 ở 8M rồi tăng lại tới 0.50 ở cuối; tỉ lệ chạm cờ trong đoạn
này vẫn 0.97–1.00. Approx KL và clipfrac cao nhất ở lần cập nhật đầu sau khi chuyển giao (0.053 và 0.25, so với 0.008
và 0.11 ở lần cập nhật đầu của 1-1), sau đó giảm dần theo tốc độ học và về 0 ở cuối. Ngoài lần đầu, có hai lần cập nhật
lẻ kl lên khoảng 0.04 (bước 3.87M và 6.77M), dòng kế tiếp trở lại mức cũ.

---

Ghi chú cho người ghép báo cáo (xóa khi ghép):
- Hình `runs/figures/1-1-curves.png` không nằm trong git (`.gitignore` bỏ `*.png` và `runs/`). Vẽ lại bằng
  `python -m mario_ppo.plot curves --run "R01=runs/1-1/baseline-s1/progress.csv" --out runs/figures/1-1-curves.png
  --title "Màn 1-1: đường cong học R01 (baseline, seed 1)" --summary`, hoặc lấy trên Drive.
- Đường "approx KL", "clipfrac" khá nhiễu; nếu cần gọn khi in, vẽ lại với `--smooth 10`.
- Hình 3.2 vẽ bằng `python -m mario_ppo.plot curves --run "R05=runs/6-1/transfer-s1/progress.csv" --out
  runs/figures/6-1-curves.png --title "Màn 6-1: đường cong học R05 (khởi tạo từ R01 5M, seed 1)" --summary`. Dòng
  `--summary` in "≥ 0.9 tại 1007616" nhưng dòng đó chỉ tính trên 12 lượt (bộ đếm 100 lượt khởi động lại khi chạy tiếp);
  mốc đúng khi đủ 100 lượt là 1.134.592. Đừng dùng số 1.007.616.
