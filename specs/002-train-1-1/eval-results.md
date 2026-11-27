# Kết quả đánh giá: feature 002 (màn 1-1)

Lệnh (đúng giao thức của đề): `python -m mario_ppo.evaluate --ckpt <ckpt> --level 1-1 --episodes 20 --seed 2026 --out <json>`.
Đánh giá trên máy B (Intel i5-1135G7, CPU), ngày 26/11/2026 (R01) và 27/11/2026 (R02). JSON lưu ở `runs/<run>/eval/` (không commit, chép lên Drive).

## Bảng checkpoint

| Lần chạy | Checkpoint | Bước | flag_rate (20 lượt) | mean_x_pos | Số bước TB mỗi lượt | Ghi chú |
|---|---|---|---|---|---|---|
| R01 baseline-s1 | step_004001792.pt | 4.001.792 | 0.95 (19/20) | 3079.2 | | 1 lượt chết ở x = 1525 |
| R01 baseline-s1 | step_004501504.pt | 4.501.504 | **1.00** (20/20) | 3161.0 | 270.1 | |
| R01 baseline-s1 | step_005001216.pt | 5.001.216 | **1.00** (20/20) | 3161.0 | 271.1 | |
| R02 tricks-s1 | step_004001792.pt | 4.001.792 | **1.00** (20/20) | 3161.0 | 269.1 | |
| R02 tricks-s1 | step_004501504.pt | 4.501.504 | **1.00** (20/20) | 3161.0 | 269.3 | |
| R02 tricks-s1 | step_005001216.pt | 5.001.216 | **1.00** (20/20) | 3161.0 | 269.6 | A chạy trên máy A cho kết quả giống hệt |

Mốc 1M bước của R01: `x_pos` ≥ 2000 (ngưỡng 600, T008 đạt). R02 ở 1M: `x_pos` 2906–3026.

Cả hai lần chạy dùng cùng 20 giá trị noop ngẫu nhiên (seed 2026), nên 20 lượt so được từng cặp. Ở 5M, R01 mất
270 bước mỗi lượt (một lượt 291), R02 mất 269 (một lượt 280): chênh nhau khoảng 1 bước, coi như bằng nhau.

## Thiết lập huấn luyện của lần chạy nộp (R01)

Nguồn: `runs/1-1/baseline-s1/config.yaml` và `progress.csv` (bản trên Drive). Dùng cho mục "Thiết lập huấn luyện" của báo cáo.

| Nhóm | Tham số |
|---|---|
| Môi trường | màn 1-1, hành động `simple` (7), frame_skip 4, xếp chồng 4 khung 84×84 xám, noop_max 30, trọng số thưởng [1, 1, 2, 0.05, 0.05] (x, thời gian, chết, xu, quái), chuẩn hóa thưởng bật |
| Mẹo huấn luyện | không |
| Mạng | Nature-CNN (3 conv + FC 512), đầu policy và value dùng chung thân, 1.688.232 tham số |
| PPO | 16 env × 256 bước = 4096 mẫu/lần cập nhật; 4 epoch × 8 minibatch; lr 2.5e-4 giảm tuyến tính về 0; Adam eps 1e-5; γ 0.9; λ 0.95; clip 0.2 (không cắt value); chuẩn hóa lợi thế; ent_coef 0.01; vf_coef 0.25; max_grad_norm 0.5; không dùng target_kl |
| Khác | seed 1, torch_threads 4, checkpoint mỗi 500k (đánh giá 5 lượt + video) |

| Mục | Giá trị |
|---|---|
| Phần cứng | máy C: AMD Ryzen 7 7840HS (8 lõi/16 luồng), 16 GB DDR5; huấn luyện trên CPU (torch bản CPU, GPU không dùng) |
| Tổng số bước | 5.001.216 (1221 lần cập nhật, không bị ngắt, không chạy tiếp) |
| Tốc độ | 377 bước/giây trung bình (thấp nhất 360, cao nhất 422) |
| Thời gian | 3 giờ 41 phút (13.280 giây) = tổng bước / sps dòng cuối. Cột sps là số bước chia thời gian đo bằng `time.perf_counter()` từ lúc bắt đầu vòng lặp (`train.py`), nên đây là thời gian đo thật, gồm cả đánh giá ở checkpoint, không gồm vài giây khởi tạo môi trường |
| Khởi tạo | từ đầu (trọng số ngẫu nhiên, không chuyển giao) |

## Kết luận tạm thời

- R01 đạt mục tiêu flag_rate ≥ 0.8 trong 5M bước, không cần kéo dài tới 8M (T022 không cần).
- Hai checkpoint cuối hòa nhau cả flag_rate và mean_x_pos. **Checkpoint nộp: R01 step_005001216.pt (5M)**, là checkpoint cuối của lần chạy (B chọn 26/11).
- R02 (có mẹo) cũng đạt 1.00 ở cả 3 checkpoint cuối, nên với màn 1-1 không thấy khác biệt giữa có và không có mẹo
  ở thước đo của đề. Giữ R01 làm checkpoint nộp: cấu hình đơn giản hơn, và R02 đổi hai yếu tố cùng lúc nên chỉ là
  quan sát (constitution VI).
- Lệnh nộp chạy hai lần: cả hai lần flag_rate 1.00, `x_pos` và `steps` của 20 lượt giống hệt nhau (tái lập được). Tạo `ket-qua-1-1.json`, `1-1.mp4` (không commit, chép lên Drive).
