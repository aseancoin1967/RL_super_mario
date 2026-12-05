# Research: feature 006 (màn ngoài danh sách 4-2)

Không có NEEDS CLARIFICATION trong Technical Context. Các mục dưới chốt những quyết định vận hành mà spec để cho plan.

## R1. Lệnh khởi chạy và độ giống cấu hình R05

- **Decision**: `python -m mario_ppo.train level=4-2 run_dir=runs/4-2/transfer-s1 seed=1 torch_threads=4
  algo.total_steps=10000000 init_from=runs/6-1/transfer-s1/checkpoints/step_009003008.pt`. Không dùng `--config`.
- **Rationale**: `config.yaml` của R05 chỉ khác `configs/default.yaml` ở `level`, `run_dir`, `torch_threads: 4`,
  `algo.total_steps: 10000000` và `init_from`/`resume`. Lệnh trên tái tạo đúng các khác biệt đó, đổi màn và nguồn.
  `load_init_weights` kiểm `env.actions`, `env.frame_stack`, `model` của checkpoint với cấu hình hiện tại: cả ba
  giống (simple, 4, {}). Sau khi chạy, `diff` `runs/4-2/transfer-s1/config.yaml` với `config-0-1M.yaml` của R05 chỉ
  được khác `level`, `run_dir`, `init_from`.
- **Alternatives considered**: viết `configs/4-2.yaml` riêng: thêm tệp không cần thiết; dùng `configs/1-1-tricks.yaml`:
  trái quyết định không mẹo.

## R2. Mã lần chạy và thư mục

- **Decision**: R06, `runs/4-2/transfer-s1`.
- **Rationale**: R06 từng được giữ cho lần dự phòng 6-1 nhưng không dùng (PLAN: "không cần R06"). Tên thư mục theo
  quy ước `runs/<màn>/transfer-s1` của feature 003.
- **Alternatives considered**: B01 (mã riêng cho điểm thưởng): lệch quy ước bảng theo dõi.

## R3. Theo dõi ở mỗi mốc 500k

- **Decision**: C đọc hai dòng mà `train.py` in ra ở mỗi checkpoint: dòng tiến trình (`step ... x ... flag ...`, `flag`
  là tỉ lệ chạm cờ 100 lượt huấn luyện gần nhất) và dòng `[eval] step N: flag_rate F x_pos [...]` (`F` là tỉ lệ trên 5
  lượt nhanh). Ngưỡng kích hoạt đánh giá 20 lượt: `flag ≥ 0.60` hoặc `F ≥ 0.80` (≥ 4/5). C chép `progress.csv`,
  `evals.csv`, `videos/` lên Drive ở mỗi checkpoint 500k (khoảng 15 phút), theo quy ước ở `docs/PLAN.md` mục 5
  ("cứ mỗi 500k bước chép progress.csv, evals.csv, videos/ lên Drive"), và mỗi khi gửi JSON đánh giá.
- **Rationale**: không cần công cụ mới, C nhìn ngay trên console. B đọc lại bằng CSV trên Drive để ghi bảng; nhịp
  500k giúp B kiểm kẹt (R6) và kiểm C không bỏ sót mốc chạm ngưỡng ngay sau mỗi mốc, không trễ 30 phút.
- **Alternatives considered**: script tự động theo dõi và gọi evaluate: thêm mã ngoài phạm vi, không đáng cho 1 lần chạy.

## R4. Đánh giá 20 lượt trong lúc huấn luyện, trên máy C

- **Decision**: C chạy trong cửa sổ PowerShell thứ hai:
  `python -m mario_ppo.evaluate --ckpt runs/4-2/transfer-s1/checkpoints/step_<N>.pt --level 4-2 --episodes 20
  --seed 2026 --out runs/4-2/transfer-s1/eval/step_<N>.json`, rồi gửi tệp JSON cho B (Drive hoặc tin nhắn).
- **Rationale**: `evaluate.py` chạy trên CPU (`device="cpu"`), không tranh GPU với huấn luyện; chỉ làm huấn luyện chậm
  đi chút ít trong vài phút. Kết quả xác định theo seed 2026 (lệnh nộp 6-1 chạy 2 lần ra JSON giống hệt), nên chạy trên
  máy C hay B như nhau.
- **Alternatives considered**: B tải checkpoint về máy B (phương án B ở clarify): chậm hơn vì qua Drive.

## R5. Quy tắc dừng

- **Decision**: chạy tới 10.002.432 bước (bội của 4096 đầu tiên ≥ 10M, như R05). Dừng sớm (Ctrl+C sau khi checkpoint
  đã lưu) chỉ khi (a) đã có JSON 20 lượt với `flag_rate ≥ 0.95` (B quyết), hoặc (b) máy C cần dùng việc khác (C báo B).
  Checkpoint nộp: `flag_rate` chính thức cao nhất trong các checkpoint đã đánh giá; hòa thì x trung bình cao hơn.
- **Rationale**: người dùng quyết 05/12. Tỉ lệ chạm cờ 20 lượt dao động giữa các checkpoint (6-1: 6M 0.80, 6.5M 0.95,
  9M 1.00), nên chạy hết ngân sách cho nhiều ứng viên. Biên trên 0.8 cũng che rủi ro nhỏ là máy chấm khác phần cứng
  hoặc phiên bản thư viện cho kết quả lệch.
- **Alternatives considered**: dừng khi ≥ 0.8 (mô tả ban đầu): người dùng bỏ.

## R6. Điều kiện kẹt (từ mốc 2M)

- **Decision**: tại mỗi mốc M ≥ 2M: lấy dòng đầu tiên của `progress.csv` có `global_step ≥ M` (dòng A) và dòng đầu
  tiên có `global_step ≥ M − 1M` (dòng B). Kẹt nếu `A.flag_rate < 0.05` và `A.x_pos < 1.05 · B.x_pos`. Khi kẹt, B gửi
  người dùng: hai dòng đó, `x_pos` 5 lượt nhanh gần nhất, video mốc gần nhất. Lần chạy giữ nguyên.
- **Rationale**: giống R7 của feature 003, chỉ đổi mốc theo clarify. Báo không dừng máy nên không mất gì.
- **Lưu ý riêng 4-2**: `x_pos` của trò chơi có thể đổi hệ tọa độ khi Mario qua ống ra khu cột cờ cuối màn (chưa kiểm), nên x trung bình
  có thể giảm khi tác tử bắt đầu tới được cuối màn. Nếu x giảm mà `flag_rate` tăng thì không coi là kẹt.

## R7. Đặc điểm 4-2 và tập hành động

- **Decision**: giữ `actions: simple` (NOOP, right, right+A, right+B, right+A+B, A, left).
- **Rationale**: tập này không có lên/xuống, nên Mario không leo dây leo, không vào được ống warp (cần nút xuống).
  Đường hợp lệ duy nhất là đi tới ống ngang ở cuối màn (đi sang phải để vào) rồi tới cột cờ, đúng điều kiện
  `flag_get`. Chạy thử zero-shot: 9/20 lượt chết trước x 350 (đoạn hố đầu), 5/20 dừng ở x 1234 (ống xanh cao, cần nhảy
  cao bằng giữ A qua nhiều bước).
- **Alternatives considered**: đổi tập hành động: đổi kiến trúc đầu ra, không nạp được checkpoint 6-1, trái quyết định
  cấu hình giống R05.
- **Độ dài màn**: chưa biết, không cần cho quy tắc nào. Ghi lại `x_pos` của lượt chạm cờ đầu tiên (nếu có) trong
  `eval-results.md`.

## R8. Kiểm test trước khi chạy

- **Decision**: chạy `python -m pytest -q` trong PowerShell; mong đợi 59 passed.
- **Rationale**: 05/12 trên máy B: PowerShell 59 passed; Git Bash 58 passed, 1 failed
  (`tests/test_plot.py::test_cli_curves_and_hist`, `'charmap' codec can't encode character 'Đ'`). Đây là lỗi bảng
  mã console khi tiến trình con in tiếng Việt, không phải lỗi mã; không sửa test (constitution IV). Nếu phải chạy trong
  Git Bash thì đặt `PYTHONIOENCODING=utf-8`.

## R9. Thời gian và hạn

- **Decision**: C khởi chạy muộn nhất 8/12 khoảng 12:00 để còn dư thời gian cho ngắt máy và đánh giá trước 9/12.
- **Rationale**: 10M / 580 bước/giây ≈ 4 giờ 47 phút, cộng đánh giá xen giữa. Đánh giá 20 lượt trên 4-2: zero-shot mất
  2 phút 43 giây trên máy B; lượt đi xa sẽ lâu hơn, ước 3–6 phút.
- **Còn mở**: C chưa xác nhận đoạn 1M → 10M của R05 dùng GPU hay CPU. Trước khi khởi chạy, C chạy
  `python -c "import torch; print(torch.cuda.is_available())"` (`device: auto` dùng CUDA nếu True) và ghi kết quả vào
  dòng R06.
