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
