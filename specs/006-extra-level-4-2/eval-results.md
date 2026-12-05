# Kết quả: feature 006 (màn ngoài danh sách 4-2, lần chạy R06)

Quy tắc theo [contracts/run-and-handoff.md](contracts/run-and-handoff.md) §2: đánh giá 20 lượt khi `flag` 100 lượt ≥ 0.60
hoặc ≥ 4/5 lượt nhanh chạm cờ; chạy tới 10M; chỉ dừng sớm khi có checkpoint ≥ 0.95 hoặc máy C cần dùng việc khác;
kẹt (từ 2M) thì B báo người dùng.

## 1. Chạy thử zero-shot (bằng chứng chọn màn)

Checkpoint 6-1 `runs/6-1/transfer-s1/checkpoints/step_009003008.pt` (R05, flag_rate 1.00 trên 6-1) đánh giá **đứng
yên, không học** trên 10 màn ngoài danh sách của đề, ngày 05/12/2026, máy B, bằng đúng lệnh của đề:
`python -m mario_ppo.evaluate --ckpt <checkpoint> --level <màn> --episodes 20 --seed 2026`. Kết quả gốc:
`runs/zero-shot/<màn>_from-6-1-9M.json` và `.mp4` (không commit).

| Màn | flag_rate | x trung bình | x xa nhất |
|---|---|---|---|
| **4-2** | 0.00 | 653 | 1234 |
| 5-1 | 0.00 | 346 | 704 |
| 5-3 | 0.00 | 309 | 932 |
| 6-2 | 0.00 | 327 | 563 |
| 6-3 | 0.00 | 371 | 884 |
| 7-1 | 0.00 | 568 | 1194 |
| 7-3 | 0.00 | 722 | 1336 |
| 8-1 | 0.00 | 510 | 1068 |
| 8-2 | 0.00 | 404 | 1274 |
| 8-3 | 0.00 | 583 | 1730 |

Số trong bảng tính lại từ 10 tệp JSON (trung bình làm tròn, max của `x_pos`).

**Chi tiết 4-2** (20 lượt, `x_pos` sắp xếp): 197, 198, 198, 200, 224, 288, 327, 334, 345, 653, 659, 660, 696, 947, 969,
1234, 1234, 1234, 1234, 1234. 9/20 lượt chết trước x 350 (đoạn hố đầu màn); 5/20 lượt tới x 1234 thì dừng ở ống xanh
cao, trong đó 2 lượt đứng đó tới 2012 và 2025 bước.

**Lý do chọn 4-2**: cả 10 màn đều 0.00 nên chạy thử không phân biệt được màn nào dễ hơn; chưa có độ dài các màn nên x
trung bình giữa các màn không so sánh công bằng. Người dùng (B) quyết chọn 4-2 ngày 05/12 (ban đầu chọn 8-1, sau đổi),
chỉ huấn luyện 1 màn, không học thử nhiều màn. 4-2 có x trung bình cao thứ hai trong 10 màn và chỗ kẹt rõ ràng (ống
cao ở x 1234), là chướng ngại tác tử có thể học vượt bằng cách giữ nút nhảy qua nhiều bước.

## 2a. Theo dõi mốc R06

Điền ở mỗi checkpoint 500k theo [data-model §2](data-model.md). `flag`, `x`: dòng đầu tiên của `progress.csv` có
`global_step ≥ N`; 5 lượt nhanh: dòng `N` của `evals.csv`.

| Mốc (bước) | `flag` 100 lượt | `x` 100 lượt | 5 lượt nhanh (flag_rate; x) | Chạm ngưỡng | Kẹt (từ 2M) | Kết luận |
|---|---|---|---|---|---|---|
| (chưa chạy) | | | | | | |

Lý do dừng, giờ dừng: (chưa có)

## 2b. Đánh giá 20 lượt và checkpoint nộp

| Checkpoint (bước) | flag_rate | x trung bình | x xa nhất | Người chạy, máy | Ghi chú |
|---|---|---|---|---|---|
| (chưa có) | | | | | |

Checkpoint nộp: (chưa chọn). Lệnh nộp chạy 2 lần: (chưa chạy).

## 3. Thiết lập huấn luyện

(Điền sau khi R06 dừng: máy C, thiết bị CPU/CUDA, lệnh khởi chạy, giờ bắt đầu và kết thúc, số lần ngắt, tổng bước,
bước/giây, thời gian; chuỗi khởi tạo 1-1 5.001.216 → 6-1 9.003.008 → 4-2; chuyển giao, không mẹo.)
