# Báo cáo, phần của B: mục 2 "Thiết lập huấn luyện" và mục 3 "Đường cong học"

## 2. Thiết lập huấn luyện

Nhóm huấn luyện nối tiếp ba màn bằng cùng mã PPO và cùng siêu tham số: 1-1 học từ đầu; **màn thưởng 6-1 chuyển giao từ 1-1**;
màn ngoài danh sách 4-2 (điểm thưởng) chuyển giao từ 6-1. Chuyển giao chỉ nạp trọng số mạng, còn bộ tối ưu Adam và lịch tốc độ
học bắt đầu lại từ đầu.

**Bảng 2.1. Cấu hình chung**

| Nhóm | Giá trị |
|---|---|
| Môi trường | 7 hành động (`simple`); bỏ 4 khung, ảnh xám 84×84, xếp chồng 4 khung; tối đa 30 NOOP đầu lượt; chuẩn hóa thưởng; không thưởng thêm khi chạm cờ, không cắt lượt sớm |
| Trọng số thưởng | x 1, thời gian 1, chết 2, xu 0.05, quái 0.05. **Riêng 4-2 đặt xu và quái về 0** (lý do ở mục 3) |
| Mạng | CNN 3 lớp tích chập + FC 512, thân chung cho policy và value; 1.688.232 tham số |
| Thu mẫu, cập nhật | 16 môi trường × 256 bước = 4096 mẫu; 4 epoch × 8 minibatch |
| PPO | γ 0.9, λ 0.95; hệ số cắt 0.2, không cắt value; chuẩn hóa lợi thế; hệ số entropy 0.01, value 0.25; cắt gradient 0.5 |
| Tối ưu | Adam (eps 1e-5), tốc độ học 2.5e-4 giảm tuyến tính về 0 theo tổng số bước khai báo: 5M (1-1), 10M (6-1, 4-2) |
| Seed | 1 |

**Bảng 2.2. Từng lần chạy nộp** (trong ngoặc là mã lần chạy)

| | 1-1 (R01) | 6-1 (R05) | 4-2 (R07) |
|---|---|---|---|
| Khởi tạo | ngẫu nhiên | checkpoint nộp của 1-1 | checkpoint nộp của 6-1 |
| Phần cứng | máy C, CPU | 0 → 1M: máy B, CPU; 1M → 10M: máy C, GPU | máy C, GPU |
| Số bước đã chạy | 5.001.216 | 10.002.432 | 4.554.752 (dừng sớm vì đã đạt 1.00) |
| Checkpoint nộp | 5.001.216 | 9.003.008 | 4.501.504 |
| Tích lũy cả các màn trước | 5.001.216 | 14.004.224 | 18.505.728 |
| Thời gian | 3 giờ 41 phút | 5 giờ 56 phút | 2 giờ 19 phút |
| Tốc độ (bước/giây) | 377 | 171 (máy B), 580 (máy C) | 545 |
| **flag_rate** (20 lượt, seed 2026) | **1.00** | **1.00** | **1.00** |

Máy B: Intel i5-1135G7 (4 lõi/8 luồng), 7.8 GB RAM. Máy C: AMD Ryzen 7 7840HS (8 lõi/16 luồng), 16 GB RAM, GPU RTX 3050 6 GB
Laptop. Thời gian tính cả các lần đánh giá 5 lượt ở mỗi 500k bước.

## 3. Đường cong học

Ở cả ba hình, lợi tức, x và tỉ lệ chạm cờ là trung bình 100 lượt gần nhất; entropy, approx KL và clipfrac là giá trị của từng
lần cập nhật.

### Màn 1-1

![Hình 3.1](../../runs/figures/1-1-curves.png)

**Hình 3.1.** Màn 1-1 (R01), học từ đầu.

Phần lớn tiến bộ diễn ra trong 1M bước đầu: x trung bình tăng từ 470 lên 2995 (cột cờ ở 3161), lợi tức từ 12 lên 97. Tỉ lệ chạm cờ
đạt 0.5 ở 0.62M và 0.9 ở 1.25M, rồi giữ trong khoảng 0.85–1.00 từ 2M. Entropy bắt đầu ở 1.94, sát ln 7 ≈ 1.95 của chính sách
đều trên 7 hành động, rồi dao động quanh 0.6–0.8 từ 1M, nên chính sách vẫn còn ngẫu nhiên một phần. Approx KL không vượt 0.018
và clipfrac không vượt 0.15: mỗi lần cập nhật chỉ đổi chính sách một ít. Cả hai về 0 ở cuối vì tốc độ học giảm về 0.

### Màn 6-1

![Hình 3.2](../../runs/figures/6-1-curves.png)

**Hình 3.2.** Màn 6-1 (R05), khởi tạo từ 1-1. Lần chạy chuyển từ máy B sang máy C ở 1M.

Chính sách 1-1 lúc đầu chỉ đi được x trung bình 578, khoảng 19% màn (cột cờ ở 2969), nhưng học lại nhanh: tỉ lệ chạm cờ đạt 0.5 ở
0.38M, sớm hơn 1-1 học từ đầu, và 0.8 ở 0.65M. Từ 2M nó dao động 0.85–1.00, từ 7M không xuống dưới 0.96. Cú tụt xuống 0.64 ngay
sau 1M xảy ra lúc chạy tiếp trên máy C và hồi lại sau khoảng 50k bước. Entropy bắt đầu ở 0.73 thay vì 1.94 vì chính sách đã được
huấn luyện. Approx KL (0.053) và clipfrac (0.25) cao nhất ở lần cập nhật đầu tiên, khi chính sách cũ gặp màn mới, rồi giảm dần
về 0 theo tốc độ học.

### Màn 4-2 (điểm thưởng)

![Hình 3.3](../../runs/figures/4-2-curves.png)

**Hình 3.3.** Màn 4-2, cùng khởi tạo từ 6-1 và cùng seed: R06 (trọng số xu, quái 0.05) và R07 (trọng số 0, lần nộp). Lợi tức hai
lần chạy không so trực tiếp được vì trọng số thưởng khác nhau.

Checkpoint 6-1 chưa học thêm không vượt được 4-2 (flag_rate 0.00 trên 20 lượt).

**R06 học cách cày điểm thay vì về đích.** Lợi tức tăng tới 173 nhưng x đứng quanh 1200 và không lượt nào chạm cờ. Video cho thấy
Mario nhảy tại chỗ trước ống cao ở x = 1234, mỗi lần được 100 hoặc 500 điểm, mà môi trường tính điểm này vào thưởng hạ quái.
Với trọng số 0.05, một lượt đứng cày được trung bình 174.8, còn một lượt chạm cờ chỉ được 106.0. Nhóm dừng R06 ở 4.03M.

**R07 bỏ nguồn thưởng đó**, giữ nguyên mọi tham số khác. Đứng cày khi ấy chỉ còn 28.1 mỗi lượt, so với 105.5 khi chạm cờ. x trung
bình vượt 2000 trong 200k bước đầu, nhưng tỉ lệ chạm cờ không quá 0.07 tới 2.3M; video ở 1.5M và 2M cho thấy Mario nhảy lên nóc
ống ra cuối màn (x = 3010) rồi đứng đó tới hết giờ. Khi tác tử học được cách chui vào ống, tỉ lệ chạm cờ tăng từ 0.11 lên 0.81
trong khoảng 150k bước (2.34M → 2.48M); cùng lúc approx KL đạt đỉnh 0.12 và entropy giảm từ khoảng 1.0–1.6 xuống khoảng 0.4.
KL và clipfrac không về 0 ở cuối vì lần chạy dừng khi tốc độ học còn 1.36e-4. Các checkpoint 2.5M, 3M, 3.5M, 4M, 4.5M có
flag_rate 0.85, 0.80, 0.85, 0.90, 1.00; nhóm nộp 4.5M. So sánh R06 và R07 chỉ có 1 seed mỗi cấu hình.

---

Ghi chú cho người ghép báo cáo (xóa khi ghép):
- Nguồn số liệu: `eval-results.md` của [002](../../specs/002-train-1-1/eval-results.md),
  [003](../../specs/003-train-bonus-level/eval-results.md), [006](../../specs/006-extra-level-4-2/eval-results.md).
- Ba hình không nằm trong git; lấy trên Drive hoặc vẽ lại từ `progress.csv`:
  - `python -m mario_ppo.plot curves --run "R01=runs/1-1/baseline-s1/progress.csv" --out runs/figures/1-1-curves.png
    --title "Màn 1-1: đường cong học R01 (baseline, seed 1)"`
  - `python -m mario_ppo.plot curves --run "R05=runs/6-1/transfer-s1/progress.csv" --out runs/figures/6-1-curves.png
    --title "Màn 6-1: đường cong học R05 (khởi tạo từ R01 5M, seed 1)"`
  - `python -m mario_ppo.plot curves --run "R06: xu, quái 0.05=runs/4-2/transfer-s1/progress.csv"
    --run "R07: xu, quái 0 (nộp)=runs/4-2/transfer-nofarm-s1/progress.csv" --out runs/figures/4-2-curves.png
    --title "Màn 4-2: đường cong học R06 và R07 (khởi tạo từ 6-1 R05 9M, seed 1)"`
- Dùng được cho mục 5 "Phân tích thất bại": Mario cày điểm (`runs/4-2/transfer-s1/videos/step_004001792.mp4`, Drive
  `4-2-weight_0.05`) và Mario đứng trên nóc ống (`runs/4-2/transfer-nofarm-s1/videos/step_001503232.mp4`).
