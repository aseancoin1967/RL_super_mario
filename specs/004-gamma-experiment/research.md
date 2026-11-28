# Research: Thí nghiệm so sánh γ và script vẽ đồ thị

## R1. Tại sao không tái sử dụng R01 (5M bước) làm một lần chạy của thí nghiệm?

- **Quyết định**: chạy mới cả 2 seed cho `γ = 0.9` với `algo.total_steps=3000000` thay vì lấy lại R01 (`seed=1`, 5M).
- **Lý do**: `configs/default.yaml` bật `anneal_lr: true`, nên tốc độ học giảm tuyến tính theo `global_step / total_steps`.
  Ở cùng mốc 1.5M bước, lần chạy 5M còn `lr = 1.75e-4`, trong khi lần chạy 3M chỉ còn `lr = 1.25e-4`. Dùng lại R01
  sẽ vô tình đổi **hai** yếu tố (`total_steps`/lịch `lr` và `gamma`), vi phạm nguyên tắc VI.

## R2. Ngân sách 3 triệu bước mỗi lần chạy

- **Quyết định**: `algo.total_steps=3000000` cho cả 4 lần chạy (E01–E04).
- **Lý do**: ở feature 002, R01 đạt `flag_rate` (100 lượt) ≥ 0.5 ở bước ~618k và ≥ 0.9 ở bước ~1.25M; đánh giá 5 lượt
  đạt 1.0 từ mốc 2M. Do đó 3M bước vừa nằm trong khung gợi ý 2–3M của `docs/PLAN.md`, vừa đủ dài để thấy rõ khác biệt
  tốc độ hội tụ lẫn ổn định cuối kỳ giữa `γ = 0.9` và `γ = 0.99`, trong khi mỗi lần chạy chỉ mất ~2.2 giờ trên máy C.

## R3. Cách gộp nhiều seed từ `progress.csv`

- **Quyết định**: khi gộp nhiều seed của cùng một cấu hình, xây dựng lưới `global_step` chung trên đoạn giao
  `[max(min_step), min(max_step)]` (nếu các seed cùng `num_envs × num_steps = 4096` và không lệch bước thì lưới
  trùng khít từng điểm; nếu có lệch do giảm `num_envs` hoặc resume thì nội suy tuyến tính `np.interp` từng seed
  lên lưới chung), rồi tính `mean`, `min`, `max` bằng `np.nanmean` / `np.nanmin` / `np.nanmax`.
- **Lý do**:
  - Giữ đúng dữ liệu gốc khi các seed trùng mốc bước (4096, 8192, ...).
  - Không bị sập nếu một seed chạy thiếu RAM phải đổi cấu hình hoặc có vài dòng đầu `NaN` trước khi lượt đầu tiên kết thúc.
  - Phù hợp với 2 seed: vẽ đường trung bình và dải `[min, max]` (trung thực hơn độ lệch chuẩn vốn vô nghĩa khi n = 2).

## R4. Thư viện vẽ đồ thị và chế độ headless

- **Quyết định**: thêm `matplotlib` vào `pyproject.toml` (giữ nguyên ràng buộc `numpy<2`), khóa `uv.lock` bằng `uv lock`.
  Trong `mario_ppo/plot.py`, gọi `matplotlib.use("Agg")` trước khi import `matplotlib.pyplot`.
- **Lý do**: `matplotlib` là thư viện chuẩn cho đồ thị khoa học trong Python, hỗ trợ xuất PNG độ phân giải cao (200–300 DPI)
  hoặc PDF chèn trực tiếp vào báo cáo, chạy ổn định trên Windows không cần cửa sổ GUI (`FR-009`).

## R5. 6 đại lượng đường cong học và mốc tốc độ học

- **Quyết định**:
  - 6 đồ thị con (lưới 2×3) lấy đúng 6 cột trong `progress.csv`:
    1. `ep_return` (Lợi tức trung bình 100 lượt)
    2. `x_pos` (Vị trí x trung bình 100 lượt)
    3. `flag_rate` (Tỉ lệ chạm cờ 100 lượt)
    4. `entropy` (Entropy chính sách)
    5. `approx_kl` (Approx KL)
    6. `clipfrac` (Tỉ lệ cắt PPO)
  - Hàm đo tốc độ học `first_step_at_threshold(run, "flag_rate", th)` trả về `global_step` đầu tiên có `flag_rate >= th`
    cho hai mốc `0.5` và `0.9` (`FR-012`), trả `None` nếu không đạt trong ngân sách.
- **Lý do**: khớp 100% với tên cột của `mario_ppo/train.py` (dòng 170–174) và yêu cầu mục 3 & mục 4 của đề bài.

## R6. Biểu đồ phân bố vị trí x và vạch cột cờ

- **Quyết định**: `plot_x_hist` đọc trường `x_pos` (mảng 20 số nguyên) từ một hoặc nhiều tệp JSON của `evaluate.py`.
  Hỗ trợ tham số `--flag-x <giá trị>` để vẽ đường đứt nét đánh dấu cột cờ; nếu không truyền `--flag-x`, có thể tự
  suy ra cho các màn đã biết (ví dụ `1-1` → `3161`), còn màn chưa biết thì bỏ qua vạch cột cờ thay vì đoán sai.
- **Lý do**: đáp ứng đúng `FR-008` và Acceptance Scenario 3 của US3 ("có vạch đánh dấu vị trí cột cờ nếu biết").

## R7. Ưu tiên lịch máy tuần 3

- **Quyết định**: 4 lần chạy thí nghiệm (E01–E04) được xếp lịch sau lần chạy thử chọn màn và lần chạy chính của
  feature 003 trên máy C; tranh thủ chạy song song trên máy A hoặc máy B khi các máy đó rảnh.
- **Lý do**: màn thưởng (feature 003) chiếm 15 điểm trực tiếp (hạng mục C); tốc độ máy khác nhau không ảnh hưởng kết
  quả theo `global_step` nên có thể chia 4 lần chạy lên các máy khác nhau miễn ghi rõ phần cứng và thời gian chạy.
