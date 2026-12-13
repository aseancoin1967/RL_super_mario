# Kết quả: feature 006 (màn ngoài danh sách 4-2, lần chạy R06 và R07)

Có hai lần chạy, cùng khởi tạo từ 6-1 R05 9M, cùng seed, chỉ khác trọng số thưởng xu và hạ quái (so `config.yaml`):

| Mã | Trọng số xu, quái | Thư mục (máy B) | Drive | Kết quả |
|---|---|---|---|---|
| R06 | 0.05, 0.05 (đúng kế hoạch) | `runs/4-2/transfer-s1/` | `4-2-weight_0.05` | 0.00 ở 3M, 3.5M, 4M; dừng ở 4.026.368 |
| **R07** | **0, 0** | `runs/4-2/transfer-nofarm-s1/` | `4-2-weight_0.00` | **1.00** ở 4.501.504, **nộp** |

Bản tài liệu ở PR #29 gọi nhầm bản nộp là R06. B đã biết lần chạy đầu bị kẹt từ sáng 06/12, nhưng khi viết PR #29 chưa có số
liệu của nó và chưa tách thành hai mã.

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

## 2a. R06 (trọng số 0.05): kẹt ở x 1234

| Mốc (bước) | `flag` 100 lượt | `x` 100 lượt | Lợi tức 100 lượt | 5 lượt nhanh (flag_rate; x) | Kẹt (từ 2M) |
|---|---|---|---|---|---|
| 503.808 | 0.00 | 1180 | 106 | 0.0; 1234 1234 1234 1234 1234 | (chưa xét) |
| 1.003.520 | 0.00 | 1218 | 128 | 0.0; 1234 1234 1234 1234 1234 | (chưa xét) |
| 1.503.232 | 0.00 | 1211 | 144 | 0.0; 1234 1702 1234 1234 1234 | (chưa xét) |
| 2.002.944 | 0.00 | 1211 | 146 | 0.0; 1234 1234 1234 1234 1234 | **kẹt** (x -0.6% trong 1M) |
| 2.502.656 | 0.00 | 1201 | 146 | 0.0; 1234 1234 1234 1234 1234 | **kẹt** (x -0.8% trong 1M) |
| 3.002.368 | 0.00 | 1214 | 165 | 0.0; 1234 1234 1234 1234 1234 | **kẹt** (x +0.2% trong 1M) |
| 3.502.080 | 0.00 | 1224 | 146 | 0.0; 1234 1234 1234 1234 1234 | **kẹt** (x +1.9% trong 1M) |
| 4.001.792 | 0.00 | 1222 | 148 | 0.0; 1234 1234 1234 1234 1234 | **kẹt** (x +0.7% trong 1M) |

Đánh giá 20 lượt (C, máy C): 3M, 3.5M, 4M đều 0.00; 59/60 lượt dừng ở x 1234, lượt còn lại ở x 967. x trung bình 100 lượt
đứng quanh 1200 từ khoảng 100k bước tới hết, trong khi lợi tức vẫn tăng tới 173 (cao nhất ở 3.100.672).

**Nguyên nhân: cày điểm.** Video 4M cho thấy Mario nhảy tại chỗ ngay trước ống xanh cao, mỗi lần được 100 hoặc 500 điểm. Thành
phần "quái" của môi trường là mọi điểm số tăng thêm không đi cùng nhặt xu, nên mỗi cú nhảy như vậy đều sinh thưởng. B tách 5
thành phần thưởng ngày 12/12 (máy B, 20 lượt, seed 2026, cùng cách đánh giá của đề; `x_pos`, `steps` của R06 khớp JSON của C),
tính theo trọng số 1, 1, 2, 0.05, 0.05, trung bình mỗi lượt:

| Checkpoint | x | thời gian | chết | xu | quái | Tổng | Tổng nếu xu, quái = 0 | Bước mỗi lượt |
|---|---|---|---|---|---|---|---|---|
| R06 4M (đứng cày) | 39.8 | −10.1 | −1.7 | 1.9 | **144.8** | **174.8** | 28.1 | 1496 |
| R07 4.5M (chạm cờ) | 107.7 | −2.1 | 0.0 | 0.2 | 0.3 | 106.0 | **105.5** | 301 |

Với trọng số 0.05, đứng cày được nhiều thưởng hơn chạm cờ; với trọng số 0 thì ngược lại. 12/20 lượt của R06 đứng tới hết giờ.
C đo riêng một lượt trên checkpoint 4M: 1367 bước, điểm 77.900, phần quái 126.5, tổng 157.2. Số gốc:
`runs/4-2/transfer-s1/eval/thuong-4M.json`, `runs/4-2/transfer-nofarm-s1/eval/thuong-4.5M.json` (không commit).

**Quyết định khi kẹt (FR-008):** R06 đủ điều kiện kẹt từ mốc 2M.

| Khi nào | Ai | Việc |
|---|---|---|
| 05/12, 19:28 | C | dừng R06 ở 4.026.368 bước vì Mario kẹt ở x 1234 |
| 06/12, muộn nhất 09:16 | C báo B | Mario kẹt ở x 1234, nhảy tại chỗ để cày điểm |
| 06/12, trước 10:41 | B đưa các hướng xử lý, **C chọn** | đặt trọng số thưởng xu, quái về 0 để bỏ nguồn thưởng cày điểm, học lại từ checkpoint 6-1 |
| 06/12, 10:41 | C | chạy R07 (mã mới vì đổi cấu hình) |

C là người phát hiện việc cày điểm, chọn cách giải và chạy R07. B xác nhận việc này ngày 13/12; trước đó hồ sơ chưa ghi ai quyết.
Số liệu gốc của R06 tới B ngày 12/12. Mỗi cấu hình chỉ có 1 seed.

## 2b. R07 (trọng số 0): theo dõi mốc

Điền ở mỗi checkpoint 500k theo [data-model §2](data-model.md). `flag`, `x`: dòng đầu tiên của `progress.csv` có
`global_step ≥ N`; 5 lượt nhanh: dòng `N` của `evals.csv`.

| Mốc (bước) | `flag` 100 lượt | `x` 100 lượt | 5 lượt nhanh (flag_rate; x) | Chạm ngưỡng | Kẹt (từ 2M) | Kết luận |
|---|---|---|---|---|---|---|
| 503.808 | 0.00 | 2352 | 0.0; 3010 2271 2510 3010 2270 | không | (chưa xét) | chạy tiếp |
| 1.003.520 | 0.00 | 2435 | 0.0; 2866 2866 2866 1343 2057 | không | (chưa xét) | chạy tiếp |
| 1.503.232 | 0.00 | 2592 | 0.0; 3010 3010 3010 3010 3010 | không | (chưa xét) | chạy tiếp |
| 2.002.944 | 0.04 | 2584 | 0.0; 3010 1247 1342 3010 3010 | không | không (x +6.1% trong 1M) | chạy tiếp |
| 2.502.656 | 0.85 | 3000 | 0.8; 3161 3161 3161 3161 1343 | có | không (x +15.7% trong 1M) | đánh giá 20 lượt |
| 3.002.368 | 0.87 | 2949 | 1.0; 3161 3161 3161 3161 3161 | có | không (x +14.1% trong 1M) | đánh giá 20 lượt |
| 3.502.080 | 0.87 | 3010 | 1.0; 3161 3161 3161 3161 3161 | có | không (x +0.4% trong 1M) | đánh giá 20 lượt |
| 4.001.792 | 0.92 | 3027 | 0.8; 3161 3161 3161 3161 2216 | có | không (x +2.6% trong 1M) | đánh giá 20 lượt |
| 4.501.504 | 0.95 | 3100 | 1.0; 3161 3161 3161 3161 3161 | có | không (x +3.0% trong 1M) | đánh giá 20 lượt: 1.00, dừng sớm (≥ 0.95) |

Lý do dừng: checkpoint 4.501.504 đạt 1.00 theo giao thức 20 lượt, đúng điều kiện dừng sớm (a) ≥ 0.95. Dòng cuối
`progress.csv` ở bước 4.554.752. Giờ dừng: 13:01:11 ngày 06/12 (C báo).

**Đoạn trước 2.3M**: tỉ lệ chạm cờ gần 0 dù x trung bình đã trên 2300. Trong 5 lượt đánh giá nhanh ở 1.5M, cả 5 lượt dừng ở
x 3010; 2M có 3/5 lượt. Video ở hai mốc này cho thấy Mario nhảy lên nóc ống ra cuối màn và đứng ở đó, bị đoạn ống dọc chặn,
cho tới hết giờ, thay vì chui vào miệng ống bên trái. Tỉ lệ chạm cờ tăng từ 0.11 (2.338.816) lên 0.81 (2.482.176).

## 2c. R07: đánh giá 20 lượt và checkpoint nộp

| Checkpoint (bước) | flag_rate | x trung bình | x xa nhất | Người chạy, máy | Ghi chú |
|---|---|---|---|---|---|
| 2.502.656 | 0.85 | 2977 | 3161 | C, máy C | lượt không chạm cờ dừng ở x 1234, 2285, 2286 |
| 3.002.368 | 0.80 | 2805 | 3161 | C, máy C | lượt không chạm cờ dừng ở x 661, 1248, 1342, 2272 |
| 3.502.080 | 0.85 | 2901 | 3161 | C, máy C | lượt không chạm cờ dừng ở x 1234, 1342, 1699 |
| 4.001.792 | 0.90 | 3021 | 3161 | C, máy C | lượt không chạm cờ dừng ở x 1234, 2290 |
| 4.501.504 | 1.00 | 3161 | 3161 | C, máy C; B, máy B (3 lần, cùng kết quả) | **nộp**; 20/20 lượt chạm cờ |

Checkpoint nộp: `runs/4-2/transfer-nofarm-s1/checkpoints/step_004501504.pt` (flag_rate cao nhất, FR-010). Điểm thưởng theo công thức của đề:
10 · min(1, 1.00 / 0.8) = 10. Ngày 12/12 B chạy lệnh đánh giá của đề 3 lần trên máy B, đều 1.00 (2 lần ra tệp tạm: `x_pos`
và `steps` từng lượt giống JSON của máy C; lần 3 sinh `ket-qua-4-2.json`, `4-2.mp4`). 3 checkpoint cuối (3.5M, 4M, 4.5M) đều đã
có JSON (FR-009).

## 3. Thiết lập huấn luyện

**Khác kế hoạch (FR-002)**: R06 chạy đúng cấu hình R05 nhưng kẹt (mục 2a). R07 đổi trọng số thưởng xu và hạ quái từ 0.05 về 0
(`env.weights: [1, 1, 2, 0, 0]`); ngoài màn, thư mục, `resume`/`init_from` thì chỉ khác R05 chỗ này. Đề cho phép đổi trọng số
phần thưởng (mục 3.4) miễn ghi trong báo cáo.

| Mục | R07 (nộp) | R06 |
|---|---|---|
| Máy | Máy C: AMD Ryzen 7 7840HS (8 lõi/16 luồng), 16 GB RAM, GPU RTX 3050 6 GB Laptop (CUDA, torch 2.11.0+cu128, C báo) | như R07 |
| Cấu hình | `runs/4-2/transfer-nofarm-s1/config.yaml`: seed 1, `algo.total_steps=10000000`, không `NoProgressTruncation`, không `FlagBonus` | `runs/4-2/transfer-s1/config.yaml`: như R07, trọng số xu, quái 0.05 |
| Khởi tạo | `init_from` 6-1 R05 bước 9.003.008; chuỗi 1-1 5.001.216 → 6-1 9.003.008 → 4-2 4.501.504, tích lũy 18.505.728 | cùng checkpoint 6-1; R07 không nối tiếp R06 |
| Số bước | 4.554.752 (1112 lần cập nhật); checkpoint nộp 4.501.504 | 4.026.368 (983 lần cập nhật) |
| Thời gian | 2 giờ 19 phút (tổng bước / sps cuối); 10:41:19 → 13:01:11 ngày 06/12 (C báo) | 1 giờ 44 phút; 17:44:19 → 19:28:30 ngày 05/12 (C báo) |
| Tốc độ | 544.8 bước/giây (cuối); 542–641 sau 500k bước đầu | 646.2 (cuối); 596–661 sau 500k bước đầu |
| Mốc học (100 lượt) | chạm cờ ≥ 0.5 ở 2.453.504, ≥ 0.9 ở 2.895.872 | chưa từng chạm cờ |
| Ngắt | không (C báo; `progress.csv` liền mạch, `resume: null`) | không (như R07) |

Lệnh khởi chạy R07, dựng lại từ `config.yaml` (không phải bản chép console của C):

```text
python -m mario_ppo.train level=4-2 run_dir=runs/4-2/transfer-nofarm-s1 seed=1 torch_threads=4 algo.total_steps=10000000 env.weights=[1.0,1.0,2.0,0.0,0.0] init_from=runs/6-1/transfer-s1/checkpoints/step_009003008.pt
```

R06: như trên, `run_dir=runs/4-2/transfer-s1`, bỏ `env.weights`.
