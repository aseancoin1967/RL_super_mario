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
