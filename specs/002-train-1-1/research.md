# Research: Huấn luyện tác tử vượt màn 1-1

Mỗi mục: quyết định, lý do, phương án khác. Nguồn cho mục "Thiết lập huấn luyện" của báo cáo.

## R1. R01 dùng cấu hình mặc định, chỉ ghi đè theo phần cứng

- **Decision**: `python -m mario_ppo.train` với `configs/default.yaml` + ghi đè dòng lệnh `run_dir=runs/1-1/baseline-s1`,
  `seed=1`, `torch_threads=4`. Không đổi siêu tham số học nào.
- **Rationale**: cấu hình của giảng viên đã chỉnh cho 1-1 (γ 0.9, 16 × 256, lr 2.5e-4 giảm dần, ent 0.01). Đo trên laptop B:
  cập nhật mạng chiếm khoảng nửa thời gian, 4 luồng torch nhanh hơn 2 luồng khoảng 25% (0.34 s so với 0.44 s mỗi
  mini-batch 512). Số luồng torch không đổi kết quả học.
- **Alternatives considered**: đổi γ, lr ngay từ đầu (mất mốc so sánh với mặc định, và là việc của feature 004).

## R2. Khi thiếu RAM: 8 môi trường × 512 bước

- **Decision**: thử 16 môi trường trước. Nếu RAM dùng > 90% hoặc máy đơ trong 15 phút đầu, chạy lại với
  `algo.num_envs=8 algo.num_steps=512`.
- **Rationale**: 16 tiến trình `spawn` × khoảng 200 MB + tiến trình chính có thể vượt 7.8 GB khi còn ứng dụng khác.
  8 × 512 = 4096 giữ nguyên số mẫu mỗi lần cập nhật và kích thước mini-batch 512 (8 mini-batch), nên gần mặc định nhất.
  Cái giá: đoạn thu dài gấp đôi, lợi thế được tính trên chuỗi dài hơn, tương quan giữa các mẫu cao hơn một chút.
- **Alternatives considered**: `num_envs=8` giữ `num_steps=256` (chỉ 2048 mẫu, mini-batch 256, cập nhật nhiễu hơn và
  nhiều lần cập nhật hơn trên cùng số bước).

## R3. Kéo dài tới 8M và lịch giảm tốc độ học

- **Decision**: R01 đặt `total_steps=5000000` (mặc định). Nếu cần kéo dài: chép `config.yaml` thành
  `config-0-5M.yaml`, rồi chạy `resume=<step_005000000.pt> algo.total_steps=8000000` vào **cùng** `run_dir`.
- **Rationale**: `linear_schedule` giảm lr tuyến tính theo `global_step / total_steps`. Đặt 8M từ đầu sẽ làm 5M bước
  đầu khác cấu hình mặc định (lr ở 5M còn 0.94e-4 thay vì 0). Kéo dài bằng resume làm lr bật lên 2.5e-4·(1 − 5/8) ≈ 0.94e-4
  rồi giảm về 0 ở 8M; bước nhảy này phải ghi trong bảng theo dõi và báo cáo. `progress.csv`, `evals.csv` mở ở chế độ
  nối thêm nên đường cong liền mạch; `config.yaml` bị ghi đè nên phải giữ bản gốc.
- **Alternatives considered**: lần chạy mới từ checkpoint với `run_dir` khác (đường cong bị tách đôi, khó vẽ);
  tắt `anneal_lr` khi kéo dài (đổi thêm một yếu tố).

## R4. Ngưỡng tiến bộ ở mốc 1M

- **Decision**: tại dòng `progress.csv` đầu tiên có `global_step ≥ 1000000`, nếu cột `x_pos` (trung bình 100 lượt
  huấn luyện gần nhất) < 600 thì dừng và soát pipeline (bảng chẩn đoán ở `docs/HUONG_DAN.md` mục 5).
- **Rationale**: 1-1 dài khoảng 3200 (cờ ở khoảng 3160); tác tử ngẫu nhiên thường chết ở 300–400 (con Goomba đầu,
  ống đầu tiên). Qua 600 nghĩa là đã học nhảy qua ống. Một tác tử học bình thường thường vượt mức này trước 1M.
- **Alternatives considered**: dùng `evals.csv` (chỉ 5 lượt, quá nhiễu); không có điểm dừng (có thể phí 8 giờ máy).

## R5. `NoProgressTruncation`

- **Decision**: wrapper đặt ngay sau `FrameSkip` (trong khối mẹo), đếm bước **tác tử** (mỗi bước = 4 khung). Giữ
  `best_x` của lượt; mỗi bước nếu `info["x_pos"] > best_x` thì cập nhật và đặt bộ đếm về 0, ngược lại tăng bộ đếm.
  Bộ đếm ≥ `max_no_progress_steps` và lượt chưa kết thúc thật → trả `truncated=True`. Đặt lại khi `reset`.
  Mặc định 200 (khoảng 13 giây chơi ở 60 khung/giây).
- **Rationale**: đánh dấu là **bị cắt** (không phải kết thúc thật) nên GAE vẫn bootstrap bằng giá trị quan sát cuối
  (`train.py` lấy `info["final_obs"]`); critic không học sai rằng đứng yên là trạng thái cuối. Bỏ được các lượt kẹt
  trước ống tới hết giờ (tối đa 400 giây trò chơi), tiết kiệm mẫu. `RandomNoopStart` bọc ngoài wrapper này nên ≤ 30
  bước NOOP đầu lượt cũng được đếm; 30 < 200 nên không gây cắt sớm.
- **Alternatives considered**: kết thúc thật kèm phạt (dạy critic sai, và khác với điều kiện đánh giá); đếm theo
  khung (khó đọc, phụ thuộc `frame_skip`); N = 100 (có thể cắt lúc Mario chờ địch đi qua hợp lý).

## R6. `FlagBonus`

- **Decision**: khi `info["flag_get"]` là True, cộng `flag_bonus` vào **thành phần x_pos (chỉ số 0)** của phần thưởng
  véc-tơ. Mặc định 5.
- **Rationale**: khối mẹo nằm **trước** `ScalarizeReward` trong `make_env`, nên phần thưởng ở đó vẫn là véc-tơ 5
  thành phần đã co giãn theo hệ số 5/150. Thêm vào thành phần x (trọng số 1) thì thưởng thực = `w[0]·flag_bonus`.
  So sánh độ lớn sau co giãn: phạt chết = −25·5/150 ≈ −0.83, nhân trọng số 2 → −1.67; tiến tối đa mỗi bước tác tử
  khoảng 0.3–0.4; cả màn x khoảng 105. Thưởng 5 ≈ 3 lần độ lớn phạt chết, ≈ 13–15 bước chạy hết tốc. Đủ để
  `NormalizeReward` không làm mất tín hiệu, không lấn át phần thưởng tiến.
  Với γ = 0.9, thưởng này chỉ lan khoảng 10–20 bước trước cờ: tác dụng chính là ưu tiên chạm cờ hơn chết sát cờ;
  nó không giúp vượt chướng ngại giữa màn (`NoProgressTruncation` lo phần đó).
- **Alternatives considered**: đặt wrapper sau `ScalarizeReward` (phải thêm một khối `if not eval_mode:` thứ hai
  trong `make_env`, dễ bị hiểu là sửa ngoài vùng cho phép); thưởng 15 (đã ghi trong bản spec đầu, lớn gấp 9 lần phạt
  chết: quá lớn so với thang phần thưởng); thêm một thành phần thứ 6 (vỡ kiểm tra số trọng số của `ScalarizeReward`).

## R7. Tệp cấu hình cho R02

- **Decision**: `configs/1-1-tricks.yaml` = bản sao **đầy đủ** `default.yaml` + `env.max_no_progress_steps: 200`,
  `env.flag_bonus: 5.0`. Chạy `--config configs/1-1-tricks.yaml run_dir=runs/1-1/tricks-s1`.
- **Rationale**: `load_config` dùng `OmegaConf.load(args.config)` rồi ghép dòng lệnh; tệp riêng **thay thế** mặc định
  chứ không ghép. Khóa mới trong `env:` đi vào `make_env(**tricks)`; khi đánh giá, `make_env(eval_mode=True)` bỏ qua
  chúng, nên checkpoint của R02 vẫn đánh giá đúng giao thức.
- **Alternatives considered**: chỉ ghi đè dòng lệnh `env.max_no_progress_steps=200 env.flag_bonus=5` (chạy được,
  nhưng tệp cấu hình nộp kèm rõ ràng hơn cho báo cáo).

## R8. Chọn checkpoint và đánh giá

- **Decision**: với mỗi lần chạy, đánh giá 3 checkpoint cuối (ví dụ 4.0M, 4.5M, 5.0M) bằng đúng lệnh của đề, mỗi
  checkpoint một tệp JSON riêng (`runs/1-1/<run>/eval/step_X.json`). Chọn flag_rate cao nhất; hòa thì `mean_x_pos`.
  Chạy lại lệnh cho checkpoint được chọn với `--out ket-qua-1-1.json --video 1-1.mp4`.
- **Rationale**: `evals.csv` chỉ 5 lượt, sai số lớn (một lượt = 0.2). Giao thức 20 lượt xác định theo seed
  (`torch.manual_seed(seed)`, NOOP sinh từ seed) nên chạy lại trên cùng máy ra cùng kết quả. Khác máy có thể lệch rất
  nhỏ do số thực, nên ghi kết quả của máy nào.
- **Alternatives considered**: chỉ đánh giá checkpoint cuối (checkpoint cuối không luôn tốt nhất); tự viết vòng lặp
  gọi `evaluate_checkpoint` (tương đương, nhưng FR-011 yêu cầu dùng đúng lệnh của đề).

## R9. Chọn máy

- **Decision**: R01 trên máy có bước/giây cao nhất ở T030 (001); R02 trên máy thứ hai. Máy còn lại để dành cho chạy
  thử màn thưởng (PLAN tuần 2, việc của A).
- **Rationale**: bước/giây quyết định một lần chạy 5M mất 7 giờ hay 15 giờ. Đề không yêu cầu người phụ trách chạy
  trên máy của chính mình.
- **Alternatives considered**: Kaggle CPU (khoảng 4 lõi, phiên ≤ 12 giờ, phải resume; dùng khi thiếu máy, không nhanh hơn).

## Quan sát khi huấn luyện

Mô tả số liệu, không kết luận nhân quả (constitution VI). Nguồn: `progress.csv` (giá trị trung bình 100 lượt gần nhất
tại mỗi lần cập nhật) và `evals.csv` (5 lượt đánh giá ở mỗi checkpoint) của R01.

### R01 (baseline, máy C)

| Bước | x TB | Chạm cờ (100 lượt) | Độ dài lượt | Entropy | approx_kl | clipfrac | value_loss |
|---|---|---|---|---|---|---|---|
| 4.096 | 470 | 0.00 | 97 | 1.938 | 0.0081 | 0.107 | 1.249 |
| 200.704 | 1.189 | 0.00 | 134 | 0.846 | 0.0055 | 0.071 | 0.309 |
| 503.808 | 2.360 | 0.22 | 250 | 0.785 | 0.0089 | 0.113 | 0.122 |
| 1.003.520 | 2.995 | 0.84 | 281 | 0.647 | 0.0069 | 0.088 | 0.048 |
| 1.503.232 | 3.025 | 0.88 | 284 | 0.667 | 0.0098 | 0.113 | 0.043 |
| 2.002.944 | 3.104 | 0.94 | 282 | 0.687 | 0.0078 | 0.088 | 0.038 |
| 3.002.368 | 3.086 | 0.95 | 268 | 0.709 | 0.0051 | 0.062 | 0.022 |
| 4.001.792 | 3.104 | 0.96 | 270 | 0.745 | 0.0028 | 0.034 | 0.040 |
| 5.001.216 | 3.136 | 0.98 | 268 | 0.710 | 0.0000 | 0.000 | 0.002 |

- **Học nhanh trong 1M bước đầu**: x trung bình từ 470 lên khoảng 3000. Tỉ lệ chạm cờ (100 lượt gần nhất) lần đầu
  ≥ 0.5 ở bước 618.496 và ≥ 0.9 ở bước 1.253.376. Đánh giá 5 lượt ở checkpoint: 0.4 (500k), 0.6 (1M), 0.8 (1.5M),
  1.0 từ 2M đến 5M.
- **Entropy**: lúc đầu 1.938, gần ln 7 ≈ 1.946 (chính sách gần đều trên 7 hành động, khớp với khởi tạo đầu policy
  gain 0.01). Giảm nhanh còn khoảng 0.65 ở 1M rồi dao động 0.67–0.75 tới cuối, không sụp về 0.
- **approx_kl và clipfrac** nằm trong khoảng an toàn suốt lần chạy (kl lớn nhất 0.018, clipfrac lớn nhất 0.147). Cả
  hai giảm dần và về 0 ở cuối vì tốc độ học giảm tuyến tính về 0 (lr ở dòng cuối ≈ 1.4e-7): đây là hệ quả của lịch lr,
  không phải lỗi.
- **value_loss** giảm từ 1.249 xuống 0.002.
- **Độ dài lượt** tăng tới khoảng 280 bước khi Mario bắt đầu đi hết màn, rồi giảm về khoảng 268–270: Mario về đích
  nhanh hơn. Đánh giá 20 lượt của checkpoint nộp cũng cho 270–291 bước mỗi lượt.
- **Chỗ Mario thất bại** (các lượt đánh giá không chạm cờ trong `evals.csv`): x = 1664, 1788, 2758 (500k); 2027, 2758
  (1M); 1790 (1.5M); và một lượt x = 1525 khi đánh giá 20 lượt ở 4M. Hai vùng lặp lại là x ≈ 1660–1790 và x ≈ 2758.
- **Video checkpoint** (B xem, 27/11): video 500k và 1M đều thấy Mario về tới cờ nhưng vấp nhẹ ở cụm
  bậc thang thứ nhất (hai khối bậc thang đối nhau, giữa có hố); có thể trùng vùng x ≈ 2758, chưa đo tọa độ để xác nhận. Mỗi video
  chỉ ghi lượt tốt nhất trong 5 lượt đánh giá (lượt chạm cờ đầu tiên, `evaluate.py`), nên không thấy lượt chết; chưa
  xác định được chướng ngại ở x ≈ 1660–1790 và x ≈ 2758.
- Tốc độ ổn định 360–422 bước/giây, không bị ngắt.

### R02 (có mẹo, máy A)

Cấu hình `configs/1-1-tricks.yaml`: giống R01, thêm cắt lượt khi 200 bước không tiến (`max_no_progress_steps: 200`)
và thưởng chạm cờ 5 (`flag_bonus: 5.0`), cùng seed 1, cùng 5.001.216 bước. Nguồn: `progress.csv`, `evals.csv`,
`config.yaml` A gửi qua Drive (27/11).

| Bước | x TB | Chạm cờ (100 lượt) | Độ dài lượt | Entropy | approx_kl | clipfrac | value_loss |
|---|---|---|---|---|---|---|---|
| 4.096 | 470 | 0.00 | 97 | 1.938 | 0.0084 | 0.108 | 1.254 |
| 200.704 | 1.014 | 0.01 | 118 | 0.817 | 0.0050 | 0.067 | 0.320 |
| 503.808 | 2.391 | 0.32 | 236 | 0.749 | 0.0081 | 0.097 | 0.105 |
| 1.003.520 | 2.976 | 0.88 | 266 | 0.696 | 0.0112 | 0.112 | 0.086 |
| 1.503.232 | 3.056 | 0.92 | 273 | 0.685 | 0.0081 | 0.099 | 0.078 |
| 2.002.944 | 3.157 | 0.99 | 272 | 0.559 | 0.0072 | 0.089 | 0.007 |
| 3.002.368 | 3.124 | 0.97 | 268 | 0.596 | 0.0047 | 0.054 | 0.033 |
| 4.001.792 | 3.146 | 0.97 | 268 | 0.533 | 0.0030 | 0.036 | 0.007 |
| 5.001.216 | 3.154 | 0.99 | 269 | 0.531 | 0.0000 | 0.000 | 0.006 |

- **Học nhanh tương đương R01**: tỉ lệ chạm cờ (100 lượt gần nhất) lần đầu ≥ 0.5 ở bước 524.288 (R01: 618.496) và
  ≥ 0.9 ở bước 1.429.504 (R01: 1.253.376). Mốc 1M: x trong khoảng 2906–3026 (R01: 2846–3039). Không thấy bên nào
  nhanh hơn rõ rệt.
- **Đánh giá 5 lượt ở checkpoint** (`evals.csv`): 0.8 (500k), 1.0 (1M), 0.8 (1.5M), 1.0 (2M), 0.8 (2.5M), 0.8 (3M),
  1.0 từ 3.5M đến 5M. Lượt hỏng ở x = 2019, 1791, 1979, 2468; vùng x ≈ 1790 trùng với R01.
- **Entropy** cuối thấp hơn R01 (0.53 so với 0.71): chính sách R02 chắc chắn hơn ở cuối lần chạy.
- **approx_kl, clipfrac** vẫn trong khoảng an toàn (kl lớn nhất 0.025, clipfrac lớn nhất 0.149), về 0 ở cuối như R01
  vì lr giảm về 0.
- **Độ dài lượt** đầu lần chạy ngắn hơn R01 (118 so với 134 ở 200k), khớp với việc lượt bị cắt khi Mario kẹt.
- **Lưu ý khi so sánh**: x, tỉ lệ chạm cờ và độ dài lượt trong `progress.csv` của R02 đo trên môi trường huấn luyện
  có mẹo (lượt kẹt bị cắt sớm), nên chỉ so sánh thô với R01. So sánh công bằng dùng `evaluate.py` (môi trường
  không mẹo), xem `eval-results.md`. R02 đổi hai yếu tố cùng lúc nên đây chỉ là quan sát, không quy cho mẹo nào.
- **Tốc độ**: 302 bước/giây trung bình (258–315), không bị ngắt (1221 dòng, cách nhau đúng 4096 bước). Thời gian ≈
  4 giờ 36 phút (tổng bước / sps dòng cuối, là thời gian đo thật). Số này cao hơn nhiều so với lần chạy thử 200k trên máy A (171 bước/giây):
  cần hỏi A lần chạy dùng máy nào, có cắm sạc không.
