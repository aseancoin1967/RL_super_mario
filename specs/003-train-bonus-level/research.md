# Research: Huấn luyện tác tử vượt màn thưởng (feature 003)

Mỗi mục: **Quyết định**, **Lý do**, **Phương án đã cân nhắc**.

## R1. Cách khởi tạo từ checkpoint 1-1

- **Quyết định**: thêm khóa cấu hình `init_from` (mặc định không có). Khi có, `train()` chỉ nạp `ck["model"]` vào
  mạng; `global_step = 0`, bộ tối ưu Adam mới, lịch tốc độ học bắt đầu từ `algo.lr`. Khóa này nằm trong cấu hình nên
  tự được lưu vào `config.yaml` và vào mỗi checkpoint (`ck["config"]`). Phần logic tách thành 2 hàm nhỏ trong
  `train.py` để test được mà không cần môi trường Mario: `check_start_options(cfg)` và
  `load_init_weights(model, path, cfg_dict, device)` ([contracts](contracts/transfer-and-runs.md)).
- **Lý do**: `resume` nạp cả `optimizer` và `global_step` (train.py dòng 92–97). Dùng `resume` với checkpoint 5M của
  1-1 thì lần chạy bắt đầu ở bước 5M, lịch tốc độ học `linear_schedule(lr, 5M, total)` gần 0 và ngân sách bị tính lẫn
  với 1-1. Một khóa mới, mặc định tắt, không đổi hành vi khi không dùng (spec US1 kịch bản 5).
- **Phương án đã cân nhắc**: (a) dùng `resume` rồi đặt `total_steps = 15M`: tốc độ học bắt đầu ở 2/3 giá trị đầu, số
  bước checkpoint bắt đầu từ 5M, khó đọc và khó báo cáo. (b) Script ngoài sửa checkpoint (xóa optimizer, đặt bước 0)
  rồi `resume`: thêm một bước tay dễ quên, và cấu hình không ghi nguồn khởi tạo. (c) Sửa `configs/default.yaml` để
  thêm `init_from: null`: không cần, OmegaConf cho ghi đè khóa mới qua dòng lệnh; giữ nguyên `default.yaml` như
  feature 002.

## R2. Thống kê chuẩn hóa phần thưởng khi chuyển giao

- **Quyết định**: không chuyển. Thống kê chuẩn hóa phần thưởng nằm trong wrapper của môi trường, không nằm trong
  checkpoint, nên lần chạy mới ước lượng lại từ đầu.
- **Lý do**: phần thưởng màn mới có thang khác; vài nghìn bước đầu đủ để ước lượng lại. `resume` của kho mã cũng
  không lưu thống kê này.
- **Phương án đã cân nhắc**: lưu và nạp thống kê: phải sửa `env.py` ngoài khối mẹo, vi phạm tinh thần constitution I.

## R3. Đo độ dài màn (vị trí x của cột cờ)

- **Quyết định**: trước khi chạy thử, đo bằng cách người chơi bằng bàn phím: công cụ `play_human` của `nes_py` có sẵn
  trong `.venv` nhận `callback` sau mỗi bước; script đo nhỏ (ngoài repo hoặc `scripts/`) in
  `env.unwrapped._x_position` khi `env.unwrapped._flag_get` thành đúng. Mỗi màn chơi tới cột cờ một lần, ghi số vào
  [data-model](data-model.md) bảng màn ứng viên. Kiểm tra cách đo trên 1-1: phải ra khoảng 3161 (khớp `x_pos` lúc
  chạm cờ trong `ket-qua-1-1.json`).
- **Lý do**: tác tử ở 1M bước của màn mới hầu như chưa chạm cờ, nên không lấy độ dài màn từ lượt chạy được. Chơi
  tay mỗi màn khoảng 5 phút.
- **Phương án dự phòng** (nếu công cụ không chạy được do khác phiên bản gym): xếp hạng theo tỉ lệ chạm cờ (100 lượt)
  ở 1M, rồi theo x trung bình thô; ghi rõ trong bảng so sánh là chưa chuẩn hóa theo độ dài màn.
- **Phương án đã cân nhắc**: tra số trên mạng: không kiểm chứng được với bản trình giả lập của kho mã; đọc RAM để dịch
  chuyển Mario: phức tạp, dễ sai.

## R4. Chạy thử 1M rồi chạy tiếp

- **Quyết định**: lần chạy thử khai báo `algo.total_steps=10000000` và dừng tay (Ctrl+C) ngay sau dòng
  `[eval] step 1003520` (checkpoint `step_001003520.pt` đã lưu). Màn thắng chạy tiếp bằng `resume` từ checkpoint đó,
  cùng `run_dir`. Trước khi chạy tiếp: chép `config.yaml` thành `config-0-1M.yaml` (vì `train()` ghi đè
  `config.yaml` và lần chạy tiếp không có `init_from`), và xóa các dòng `progress.csv` có `global_step > 1003520`
  (các lần cập nhật sau checkpoint mà Ctrl+C cắt ngang), để đường cong không bị trùng bước.
- **Lý do**: lịch tốc độ học tính theo `total_steps`; khai báo 10M ngay từ đầu thì phần 1M chạy thử giống hệt 1M đầu
  của lần chạy 10M. Không phí 1M bước (spec FR-007, FR-011).
- **Phương án đã cân nhắc**: chạy thử với `total_steps=1000000`: tốc độ học về 0 ở 1M, chạy tiếp sẽ nhảy lại; chạy
  chính lại từ đầu sau khi chọn màn: phí 1M bước (khoảng 45 phút máy C).

## R5. Màn ứng viên và máy

- **Quyết định**: 2-1, 3-1, 6-1 (theo `docs/PLAN.md`), mã R03, R04, R05. Gợi ý gán máy: C chạy 2-1, A chạy 3-1, B chạy
  6-1. Lần chạy chính luôn trên máy C: nếu màn thắng chạy thử ở máy khác, chép cả thư mục lần chạy sang máy C rồi
  chạy tiếp. 1-2 thay thế nếu một màn không chạy được.
- **Lý do**: một máy một màn để 3 lần chạy thử xong cùng buổi (C khoảng 45 phút, A 1–1.6 giờ, B khoảng 1.9 giờ). Máy
  C nhanh nhất (377 bước/giây ở R01) nên 9M bước còn lại khoảng 6.6 giờ.
- **Phương án đã cân nhắc**: chạy thử nối tiếp trên máy C: khoảng 2.3 giờ nhưng chiếm máy C; chạy thử 500k: quá ít
  để tác tử chuyển giao thích nghi.

## R6. Tiêu chí chọn màn

- **Quyết định**: tỉ lệ = `x_pos` của dòng đầu tiên có `global_step ≥ 1000000` trong `progress.csv` / độ dài màn
  (R3); cao nhất thắng; chênh dưới 0.02 thì chọn `flag_rate` cao hơn ở cùng dòng (spec FR-006).
- **Lý do**: `x_pos` của `progress.csv` là trung bình 100 lượt gần nhất, ổn định hơn đánh giá nhanh 5 lượt.
- **Phương án đã cân nhắc**: chạy `evaluate.py` 20 lượt trên checkpoint 1M của mỗi màn: chính xác hơn nhưng thêm
  khoảng 10 phút mỗi màn; dùng làm cách phá hòa nếu hai màn vẫn sát nhau.

## R7. Mốc dự phòng ở 4M

- **Quyết định**: ở dòng đầu tiên có `global_step ≥ 4000000` của lần chạy chính: nếu `flag_rate < 0.05` và `x_pos`
  không tăng ít nhất 5% so với dòng đầu tiên có `global_step ≥ 3000000` thì dừng, khởi chạy dự phòng R06:
  `--config configs/1-1-tricks.yaml level=<màn> init_from=<checkpoint R01 5M>`, ngân sách 10M, máy C.
- **Lý do**: nhóm đã đồng ý (27/11). 4M đủ để tác tử chuyển giao học, vẫn còn đủ thời gian cho R06 (khoảng 7.4 giờ
  trên máy C) trước 8/12. `configs/1-1-tricks.yaml` đã có hai mẹo, chỉ cần ghi đè `level`.
- **Phương án đã cân nhắc**: tạo tệp cấu hình mới cho màn thưởng có mẹo: không cần, ghi đè `level` là đủ và ít tệp hơn.

## R8. Đánh giá và phân tích thất bại

- **Quyết định**: như feature 002 nhưng `--level <màn>` và tên tệp `ket-qua-<màn>.json`, `<màn>.mp4`. A phân tích từ
  JSON 20 lượt của checkpoint nộp và checkpoint giữa lần chạy (ví dụ 5M), dùng script vẽ phân bố x của feature 004
  nếu đã có; nếu chưa có, lập bảng tần suất x cuối lượt theo khoảng 100 pixel.
- **Lý do**: giữ giao thức của đề; không phụ thuộc cứng vào feature 004.

## Quan sát khi huấn luyện

Mô tả số liệu, không kết luận nhân quả (constitution VI). Nguồn: `progress.csv` (trung bình 100 lượt gần nhất ở mỗi
lần cập nhật) và `evals.csv` (5 lượt ở mỗi checkpoint) của R03 (2-1), R04 (3-1), R05 (6-1), đều khởi tạo từ R01 5M;
R01 (1-1, từ đầu) đặt cạnh để tham khảo. Ba màn khác nhau về địa hình và độ khó, lại chạy trên ba máy, nên chênh lệch
giữa các màn không quy được cho riêng việc chuyển giao.

### Ba lần chạy thử (0 → 1M bước)

| Lần chạy | Bước | x TB | Chạm cờ | Độ dài lượt | Entropy | approx_kl | clipfrac | value_loss |
|---|---|---|---|---|---|---|---|---|
| R03 2-1 | 4.096 | 512 | 0.00 | 68 | 0.947 | 0.030 | 0.258 | 1.020 |
| | 503.808 | 1.822 | 0.01 | 290 | 0.851 | 0.017 | 0.142 | 0.104 |
| | 1.003.520 | 1.844 | 0.06 | 373 | 1.283 | 0.014 | 0.121 | 0.054 |
| R04 3-1 | 4.096 | 480 | 0.00 | 65 | 0.847 | 0.042 | 0.265 | 1.391 |
| | 503.808 | 2.033 | 0.08 | 216 | 0.707 | 0.046 | 0.164 | 0.119 |
| | 1.003.520 | 2.468 | 0.44 | 236 | 0.639 | 0.018 | 0.121 | 0.068 |
| R05 6-1 | 4.096 | 578 | 0.00 | 69 | 0.731 | 0.053 | 0.249 | 1.309 |
| | 503.808 | 2.649 | 0.58 | 250 | 0.643 | 0.021 | 0.164 | 0.039 |
| | 1.003.520 | 2.861 | 0.86 | 252 | 0.546 | 0.020 | 0.127 | 0.021 |
| R01 1-1 (từ đầu) | 4.096 | 470 | 0.00 | 97 | 1.938 | 0.008 | 0.107 | 1.249 |
| | 503.808 | 2.360 | 0.22 | 250 | 0.785 | 0.009 | 0.113 | 0.122 |
| | 1.003.520 | 2.995 | 0.84 | 281 | 0.647 | 0.007 | 0.088 | 0.048 |

Bước đầu tiên chạm cờ (100 lượt) đạt ngưỡng:

| Lần chạy | ≥ 0.05 | ≥ 0.5 | ≥ 0.8 |
|---|---|---|---|
| R03 2-1 | 700.416 | chưa đạt | chưa đạt |
| R04 3-1 | 487.424 | 802.816 | chưa đạt |
| R05 6-1 | 167.936 | 376.832 | 647.168 |
| R01 1-1 (từ đầu) | 344.064 | 618.496 | 921.600 |

- **Ngay sau khi chuyển giao**: ở lần cập nhật đầu, x trung bình trên cả ba màn mới (480–578) ngang R01 lúc trọng số
  ngẫu nhiên (470); lượt ngắn hơn (65–69 bước so với 97). Chính sách 1-1 không đi xa hơn chính sách ngẫu nhiên ở màn
  mới, Mario chết sớm.
- **Entropy lúc đầu** 0.73–0.95, thấp hơn nhiều so với 1.94 của R01 lúc khởi tạo và gần mức 0.71 ở cuối R01: chính
  sách mang theo độ tự tin của 1-1 sang màn mới. Sau đó mỗi màn đi một kiểu:
  - 6-1 giảm khá đều, thấp nhất 0.52 (bước 638.976), còn 0.55 ở 1M; lớn nhất chỉ 0.84.
  - 3-1 tăng vọt lên 1.54 ở bước 53.248 rồi giảm dần còn 0.64 ở 1M.
  - 2-1 giảm còn 0.70 (bước 409.600), sau đó tăng lại lên 1.33 (bước 704.512) và 1.28 ở 1M. Từ 500k tới 1M x chỉ ở
    1.820–2.030 trong khi độ dài lượt tăng từ 290 lên 373–460 bước: Mario sống lâu hơn nhưng không đi xa hơn.
- **approx_kl, clipfrac ở lần cập nhật đầu** (0.030–0.053 và 0.25–0.27) cao gấp khoảng 4–7 lần và 2.3–2.5 lần so với
  lần cập nhật đầu của R01 (0.008 và 0.107). Lần đầu này cũng là lúc Adam bắt đầu lại từ trạng thái rỗng và dữ liệu
  đổi sang màn mới; chưa tách được yếu tố nào gây ra. Sau đó kl về 0.013–0.021, vẫn cao hơn R01 cùng giai đoạn (kl lớn
  nhất 0.0125 trong 1M đầu); clipfrac về 0.12–0.16, ngang R01 (lớn nhất 0.147). kl lớn nhất sau lần đầu: 0.046 ở 3-1
  (bước 503.808); không lần cập nhật nào vượt 0.06.
- **value_loss** lần đầu 1.0–1.4 (ngang R01 khi khởi tạo: đầu value của 1-1 không ước lượng đúng lợi tức ở màn mới),
  giảm về khoảng 0.1 sau 100k bước ở cả ba màn.
- **6-1 so với R01**: 6-1 đạt các ngưỡng chạm cờ sớm hơn R01 trên 1-1 (0.5 ở 377k so với 618k; 0.8 ở 647k so với
  922k). Không có lần chạy 6-1 từ đầu để so, và 6-1 ngắn hơn 1-1 (2969 so với 3161), nên không kết luận chuyển giao làm
  học nhanh hơn.
- **Đánh giá 5 lượt ở checkpoint** dao động mạnh so với 100 lượt huấn luyện: 6-1 cho 0.80 ở 500k nhưng 0.40 ở 1M
  (20 lượt ở 1M: 0.90); 3-1 0.00 rồi 0.60; 2-1 0.00 cả hai lần dù có lượt tới x = 3026.

### Lần chạy chính 6-1 (1M → 10M)

R05 chạy tiếp trên máy C từ checkpoint 1.003.520 tới 10.002.432, không bị ngắt; không có R06 (mốc 4M không kẹt).

| Bước | x TB | Chạm cờ | Độ dài lượt | Lợi tức | Entropy | approx_kl | clipfrac | lr |
|---|---|---|---|---|---|---|---|---|
| 1.003.520 | 2.861 | 0.86 | 252 | 93.6 | 0.546 | 0.020 | 0.127 | 2.25e-4 |
| 2.002.944 | 2.883 | 0.90 | 244 | 94.3 | 0.580 | 0.013 | 0.109 | 2.00e-4 |
| 3.002.368 | 2.900 | 0.93 | 245 | 94.9 | 0.636 | 0.010 | 0.108 | 1.75e-4 |
| 4.001.792 | 2.965 | 0.98 | 249 | 97.1 | 0.621 | 0.009 | 0.105 | 1.50e-4 |
| 5.001.216 | 2.954 | 0.99 | 247 | 96.8 | 0.538 | 0.006 | 0.048 | 1.25e-4 |
| 7.000.064 | 2.933 | 0.97 | 246 | 96.1 | 0.551 | 0.003 | 0.029 | 7.5e-5 |
| 8.003.584 | 2.969 | 1.00 | 248 | 97.3 | 0.333 | 0.002 | 0.025 | 5.0e-5 |
| 10.002.432 | 2.940 | 0.98 | 247 | 96.3 | 0.503 | 0.000 | 0.000 | 4e-8 |

- **Chỗ nối 1M**: bộ đếm 100 lượt gần nhất nằm trong tiến trình, không lưu trong checkpoint, nên sau khi chạy tiếp
  6 dòng đầu chỉ tính trên 12–98 lượt (cột `episodes`); ví dụ dòng 1.007.616 (12 lượt) có chạm cờ 0.917, không so
  được với 0.86 của dòng 1.003.520 (100 lượt). Khi đủ 100 lượt mới, chạm cờ tụt xuống thấp nhất 0.64 (x 2.556) ở bước
  1.040.384, rồi hồi lại 0.86 ở 1.10M và ≥ 0.9 từ bước 1.134.592. Lúc chạy tiếp, Adam nạp lại từ checkpoint nhưng thống
  kê chuẩn hóa phần thưởng ước lượng lại từ đầu (research R2) và môi trường khởi động lại; chưa tách được yếu tố nào
  gắn với lần tụt này.
- **Tiến bộ sau 1M chậm**: chạm cờ (đủ 100 lượt) lần đầu ≥ 0.9 ở bước 1.134.592, ≥ 0.95 ở bước 1.265.664, 1.00 ở bước
  4.194.304. Từ 2M trở đi x 2.750–2.969, chạm cờ 0.85–1.00, lợi tức 89.8–97.3. Lần tụt thấp nhất sau 3M: 0.85 ở bước
  3.842.048. Từ 7M chạm cờ không xuống dưới 0.96.
- **Đánh giá 5 lượt ở checkpoint**: 1.00 ở 15/18 checkpoint từ 1.5M tới 10M; ba lần thấp là 3M (0.4: x 2804, 2807,
  2405), 6M (0.8: x 1372), 6.5M (0.8: x 2808).
- **Entropy** dao động 0.47–0.68 tới khoảng 7M, giảm nhanh từ 0.55 (7.0M) xuống thấp nhất 0.33 ở bước 8.011.776, rồi
  tăng lại tới 0.50 ở cuối. Chạm cờ trong đoạn này vẫn 0.97–1.00.
- **approx_kl, clipfrac** giảm dần theo tốc độ học tuyến tính, về 0 ở cuối (lr cuối 4e-8). Hai đỉnh kl sau 1M: 0.040
  ở bước 3.870.720 và 0.041 ở bước 6.774.784; cả hai là một lần cập nhật lẻ, dòng kế tiếp trở lại mức cũ.
- **Mốc 4M (T020)**: dòng 4.001.792: chạm cờ 0.98, x 2.964.6; dòng 3.002.368: 0.93, 2.899.5. Không kẹt.

## Phân tích thất bại (màn 6-1)

T028, B viết thay A (01/12). Nguồn: đánh giá 20 lượt đúng giao thức của đề (`--level 6-1 --episodes 20 --seed 2026`,
máy B, CPU) trên 10 checkpoint của R05, JSON ở `runs/6-1/transfer-s1/eval/step_*.json`. Video checkpoint chỉ ghi lượt
tốt nhất (lượt chạm cờ) nên không thấy lượt chết; để xem nguyên nhân, B phát lại đúng các lượt đó bằng script ngoài repo
`e:\BTL_RL\tools\death_frames.py` (chép logic `run_episodes` của `evaluate.py`, cùng seed, chỉ thêm lưu khung hình; không
sửa `evaluate.py`). Cả 23 lượt chết khi phát lại có `x_pos` khớp JSON. Ảnh 5 khung hình trước lúc chết, hai histogram và
JSON chép lên Drive thư mục `6-1-that-bai/`.

### Tỉ lệ chạm cờ theo checkpoint (20 lượt)

| Bước | 500k | 1M | 1.5M | 3M | 5M | 6M | 6.5M | **9M (nộp)** | 9.5M | 10M |
|---|---|---|---|---|---|---|---|---|---|---|
| flag_rate | 0.55 | 0.90 | 0.85 | 0.90 | 1.00 | 0.80 | 0.95 | **1.00** | 0.95 | 0.95 |
| Số lượt chết | 9 | 2 | 3 | 2 | 0 | 4 | 1 | 0 | 1 | 1 |

Tỉ lệ không tăng đều theo số bước: 5M đã 1.00 nhưng 6M chỉ 0.80. Vì vậy checkpoint nộp được chọn bằng đánh giá 20 lượt
(T022–T024) chứ không lấy checkpoint cuối. Lượt chết của 9.5M và 10M là cùng một lượt (lượt 11, 25 bước noop đầu), cùng
x 1641.

Hình: `runs/figures/6-1-x-hist.png` (x cuối lượt của 500k, 1M, 6M, 9M), `runs/figures/6-1-deaths-hist.png` (23 lượt chết
gộp). Vẽ bằng `python -m mario_ppo.plot hist ... --flag-x 2969 --bins 30`.

### Mario chết ở đâu, vì sao

Phân loại 23 lượt chết. B xem ảnh 12 lượt (ghi "xem ảnh"); 11 lượt còn lại xếp theo cùng cụm x, cùng diễn biến x ở 12
bước cuối và `y_pos` (các lượt rơi hố đã xem ảnh đều có `y_pos` 251–255 lúc kết thúc; chết do quái có `y_pos` 89–224).

| Nguyên nhân | Cụm x | Số lượt | Checkpoint | Mô tả |
|---|---|---|---|---|
| Rơi hố | 2180–2186 | 3 | 500k | dãy bậc nổi giữa các hố; nhảy hụt rơi xuống (xem ảnh x 2186) |
| Rơi hố | 2661–2683 | 3 | 3M, 6M, 6.5M | hố sau đồi xanh; chạy nhảy nhưng rơi xuống (xem ảnh x 2674) |
| Rơi hố | 2802–2813 | 5 | 500k, 1.5M | hố giữa cầu thang cuối và cột gạch cao trước cột cờ; x đứng ở 2802 vài bước trong lúc rơi thẳng xuống (xem ảnh x 2807) |
| Spiny (Lakitu ném) | 525; 1374–1410 | 3 | 1M, 1.5M, 6M | Spiny bò tới chỗ Mario đứng trên bậc hoặc đỉnh cột gạch; ở x 1410 Mario đứng yên 12 bước cuối (xem ảnh x 525, 1374, 1410) |
| Spiny (Lakitu ném) | 1969–2004 | 2 | 500k, 3M | Spiny ở trên cầu thang, Mario nhảy lên đúng chỗ đó (xem ảnh cả hai) |
| Spiny, Lakitu | 2354–2403 | 4 | 500k, 6M | đỉnh cầu thang x ≈ 2354: Mario đứng ở đỉnh vài bước rồi nhảy vào Spiny trên đỉnh (xem ảnh x 2378), hoặc nhảy cao chạm trứng Spiny đang rơi cạnh Lakitu (xem ảnh x 2387) |
| Cây ăn thịt | 1636–1641 | 3 | 1M, 9.5M, 10M | nhảy lên miệng ống xanh đúng lúc cây ăn thịt thò lên (xem ảnh x 1636, 1641) |

- **Rơi hố (11/23)** là nguyên nhân nhiều nhất, tập trung ở checkpoint sớm (6 trong 9 lượt chết của 500k là rơi hố; cả 9
  lượt đều ở nửa sau màn, x ≥ 1969). Từ 6.5M chỉ còn một lượt rơi hố (x 2674). Hố có vị trí cố định nên tác tử học được dần; lượt hụt
  còn lại có thể do chính sách lấy mẫu ngẫu nhiên khi đánh giá (giao thức của đề), entropy ở cuối lần chạy vẫn 0.50.
- **Spiny (9/23)** là chướng ngại di chuyển: Lakitu bay theo Mario và ném Spiny xuống, vị trí Spiny phụ thuộc thời
  điểm, khác nhau giữa các lượt (noop đầu lượt 0–30 bước làm lệch thời điểm). Hay gặp ở đỉnh cầu thang và đỉnh cột gạch,
  nơi chỗ đáp hẹp. Tác tử chỉ thấy Spiny qua 4 khung hình xếp chồng.
- **Cây ăn thịt (3/23)**: chu kỳ thò lên của cây cố định nhưng thời điểm Mario tới ống khác nhau giữa các lượt. Đây là
  lượt chết duy nhất của hai checkpoint cuối 9.5M và 10M, cùng một lượt.
- Checkpoint nộp (9M) và 5M không có lượt chết nào trong 20 lượt của giao thức.

### Nhóm đã thử gì

- **Chọn màn dễ học**: chạy thử 1M trên 3 màn rồi chọn 6-1 theo tỉ lệ x/độ dài (research R6). Ở 2-1, sau 500k x chỉ ở
  1.820–2.030 dù lượt dài ra (mục "Quan sát khi huấn luyện").
- **Chuyển giao từ 1-1** (R01 5M, `init_from`): tác tử 6-1 đạt flag_rate 0.90 ở 1M.
- **Huấn luyện đủ dài, chọn checkpoint bằng đánh giá 20 lượt**: đánh giá 3 checkpoint cuối, chọn 9M (1.00) thay cho 10M
  (0.95).
- **Mẹo định hình thưởng** (`NoProgressTruncation(200)` + `FlagBonus(5)`, R02): đã thử trên 1-1, không khác R01 ở thước
  đo của đề. Trên 6-1 có phương án R06 dùng hai mẹo này nếu kẹt ở 4M, nhưng không kẹt nên không chạy.
- **Chưa thử (đề xuất)**: tăng trọng số phạt chết trong `env.weights` (hiện 2) để tác tử thận trọng hơn ở đỉnh cầu thang
  có Spiny; giảm dần `ent_coef` để chính sách bớt hành động ngẫu nhiên khi đã về đích ổn định. Cả hai phải chạy thí nghiệm
  đổi một yếu tố mới kết luận được (constitution VI).
