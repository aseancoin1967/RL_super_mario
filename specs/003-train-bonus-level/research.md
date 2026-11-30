# Research: Feature 003 — Huấn luyện tác tử vượt màn thưởng

**Feature**: `003-train-bonus-level` | **Date**: 2026-11-27

## R1. Khóa cấu hình và hành vi `init_from` trong `mario_ppo/train.py`

- **Decision**: Thêm khóa `init_from: null` vào `configs/default.yaml` (cùng cấp với `resume: null`). Trong `mario_ppo/train.py`:
  1. Nếu cả `cfg.resume` và `cfg.init_from` đều khác `null`/rỗng → raise `ValueError("Không được khai báo đồng thời `resume` và `init_from`")` ngay đầu `train(cfg)`, trước khi tạo `envs` hay huấn luyện (FR-002).
  2. Nếu `cfg.init_from` được khai báo → `torch.load(cfg.init_from, map_location=device, weights_only=False)`, kiểm tra khớp kiến trúc/số hành động bằng `model.load_state_dict(ck["model"], strict=True)` (kèm bắt `RuntimeError` để báo thông báo rõ ràng kèm đường dẫn checkpoint, shape/key lệch rồi dừng, không huấn luyện — FR-003).
  3. Giữ `global_step = 0` và `opt` mới khởi tạo (không nạp `ck["optimizer"]`, không nạp `ck["global_step"]`), nên `linear_schedule` bắt đầu từ `a.lr` (FR-001).
  4. `OmegaConf.save(cfg, run / "config.yaml", resolve=True)` đã có sẵn ở dòng 78 của `train.py` → đường dẫn `init_from` tự động được lưu trong `config.yaml` của lần chạy.
- **Rationale**: Thiết kế tối thiểu, đối xứng với `cfg.resume`, không làm thay đổi hành vi khi `init_from` là `null`.
- **Alternatives considered**:
  - Sửa checkpoint để xóa `optimizer`/`global_step` rồi dùng `resume`: vi phạm tính tái lập (FR-001 yêu cầu `config.yaml` lưu rõ nguồn khởi tạo) và dễ nhầm lẫn.

## R2. Lịch `lr` và cách dừng lần chạy thử ở 1 triệu bước

- **Decision**: Các lần chạy thử 3 màn ứng viên khai báo `algo.total_steps=10000000` (10M) ngay từ đầu (FR-005). Người chạy theo dõi console/thư mục `checkpoints/` và nhấn `Ctrl+C` sau khi checkpoint mốc `1M` (`step_001003520.pt` với `16 × 256 = 4096`) đã được lưu và `[eval]` mốc 1M đã in xong.
- **Rationale**: `train.py` tính `lr = linear_schedule(a.lr, global_step, a.total_steps)`. Nếu chạy thử đặt `total_steps=1_000_000` thì `lr` sẽ giảm về `0` ở bước 1M và khi `resume` với `total_steps=10_000_000` sẽ bị nhảy bậc `lr`. Đặt `total_steps=10_000_000` ngay từ đầu giúp lịch `lr` liên tục cho màn thắng khi chạy tiếp bằng `resume` (FR-007).
- **Alternatives considered**:
  - Dùng `total_steps=1_000_000` khi chạy thử: gây đứt gãy lịch `lr` khi nối tiếp lên 10M.

## R3. Xác định độ dài màn (vị trí `x` cột cờ) cho 3 màn ứng viên (`2-1`, `3-1`, `6-1`)

- **Decision**: Xác định vị trí `x_pos` tối đa/cột cờ của từng màn ứng viên bằng một trong hai cách nhất quán:
  1. Đọc từ các lượt chạm cờ trong `evals.csv` / `progress.csv` nếu tác tử chạm cờ trong 1M bước, hoặc
  2. Chạy một script ngắn dùng `make_env(level, eval_mode=True)` hoặc tham khảo bảng độ dài màn chuẩn của `mo-supermario-v0` / `gym_super_mario_bros` và ghi cố định vào bảng so sánh ở `specs/003-train-bonus-level/eval-results.md` trước khi chọn màn (FR-006).
- **Rationale**: Chuẩn hóa `mean_x_pos / level_length` tránh thiên vị các màn ngắn hơn khi so sánh 3 màn ứng viên.
- **Alternatives considered**:
  - So sánh trực tiếp `mean_x_pos` thô: không công bằng giữa các màn có tổng chiều dài khác nhau.

## R4. Chính sách kiểm tra giữa chừng (mốc 4M) và phương án dự phòng

- **Decision**:
  - Lần chạy chính (giữ nguyên thư mục và mã lần chạy của màn thắng, chạy tiếp trên máy C) dùng `configs/default.yaml` + `resume=<ckpt-1M>`.
  - Tại mốc 4M bước, kiểm tra `progress.csv`: nếu `flag_rate` (100 lượt gần nhất) < 0.05 **và** `x_pos` trung bình không tăng ít nhất 5% trong 1M bước cuối (3M → 4M) → dừng lần chạy chính, mở lần chạy dự phòng với mã mới (ví dụ `R04` hoặc `R-bonus-tricks`), dùng `configs/1-1-tricks.yaml` (hai mẹo `NoProgressTruncation(200)` + `FlagBonus(5.0)` đã có ở feature 002), `init_from` từ checkpoint R01 5M của 1-1, `algo.total_steps=10000000` (FR-010, FR-011).
- **Rationale**: Cắt lỗ sớm ở 4M nếu chuyển giao thuần túy bị kẹt cục bộ, vẫn còn đủ thời gian trong tuần 3 cho lần chạy dự phòng 10M.
- **Alternatives considered**:
  - Chạy cố tới 10M rồi mới đổi cấu hình: tốn gấp đôi thời gian máy và không kịp hạn 8/12/2026.

## R5. Kiểm thử `init_from` theo nguyên tắc IV (Test trước, cài sau)

- **Decision**: Thêm tệp test mới `tests/test_init_from.py` (không sửa các tệp test có sẵn trong `tests/`) kiểm tra 4 kịch bản bằng mô hình/checkpoint tạm trong `tmp_path`:
  1. Nạp trọng số thành công từ checkpoint: trọng số khớp, `global_step == 0`, optimizer mới (state rỗng), `config.yaml` lưu `init_from`.
  2. Khai báo cả `resume` và `init_from` → ném lỗi trước khi huấn luyện.
  3. Checkpoint không khớp `n_actions` hoặc kiến trúc → ném lỗi rõ ràng.
  4. `init_from=None` và `resume=None` → hành vi mặc định bình thường.
- **Rationale**: Đảm bảo `pytest -q` giữ nguyên toàn bộ test gốc (42 test từ 001 + 002) cộng thêm các test mới cho `init_from`.
