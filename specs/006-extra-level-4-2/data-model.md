# Data model: feature 006 (4-2)

Không có dữ liệu mới trong mã. Đây là các bản ghi vận hành và tệp mà feature sinh ra hoặc đọc.

## 1. Lần chạy R06

| Trường | Giá trị / nguồn |
|---|---|
| Mã | R06 |
| Màn | 4-2 |
| `run_dir` | `runs/4-2/transfer-s1` |
| Nguồn khởi tạo | `init_from=runs/6-1/transfer-s1/checkpoints/step_009003008.pt` (R05; 14.004.224 bước tích lũy: 1-1 5.001.216 + 6-1 9.003.008) |
| Cấu hình | `config.yaml` tự lưu; chỉ khác `config-0-1M.yaml` của R05 ở `level`, `run_dir`, `init_from` |
| Seed | 1 |
| Ngân sách | `algo.total_steps=10000000`; dừng thật ở 10.002.432 hoặc sớm hơn theo [research R5](research.md) |
| Máy, thiết bị | máy C; CPU hay CUDA ghi theo kiểm trước khi chạy |
| Giờ bắt đầu, kết thúc | C báo; nếu suy từ giờ tệp trong zip tải từ Drive thì cộng 15 giờ |
| Bước/giây | cột `sps` dòng cuối `progress.csv` |
| Tệp sinh ra | `config.yaml`, `progress.csv`, `evals.csv`, `checkpoints/step_*.pt` (mỗi 500k), `videos/`, `eval/step_*.json` |

Trạng thái: `chưa chạy` → `đang chạy` → (`bị ngắt` → `đang chạy` bằng `resume`)* → `xong 10M` | `dừng sớm ≥ 0.95` |
`dừng vì máy C bận` | `dừng theo quyết định người dùng`.

**R07 (lần chạy nộp)**: cùng các trường như trên, chỉ khác mã R07, `run_dir` `runs/4-2/transfer-nofarm-s1` và cấu hình có
`env.weights: [1, 1, 2, 0, 0]` (R06: `[1, 1, 2, 0.05, 0.05]`). Khởi tạo từ cùng checkpoint 6-1, không nối tiếp R06. Lệnh, giờ và số
bước ở [eval-results mục 3](eval-results.md). Đường dẫn `runs/4-2/transfer-s1/` ở mục 3 bên dưới với R07 là
`runs/4-2/transfer-nofarm-s1/`.

## 2. Bản ghi mốc (mỗi checkpoint 500k)

| Trường | Nguồn |
|---|---|
| `global_step` của checkpoint | tên tệp `step_<N>.pt` |
| `flag` 100 lượt, `x` 100 lượt | dòng đầu tiên của `progress.csv` có `global_step ≥ N` (cột `flag_rate`, `x_pos`) |
| 5 lượt nhanh | dòng `N` trong `evals.csv` (`flag_rate`, `x_pos` 5 giá trị) |
| Chạm ngưỡng kích hoạt | `flag ≥ 0.60` hoặc `flag_rate` 5 lượt ≥ 0.80 |
| Kẹt (chỉ khi N ≥ 2M) | theo [research R6](research.md) |
| Kết luận | `chạy tiếp` / `đánh giá 20 lượt` / `dừng sớm (≥ 0.95)` / `kẹt, chờ người dùng` |

Quy tắc: kẹt chỉ được báo, không làm đổi trạng thái lần chạy; mọi quyết định của người dùng ghi vào bảng theo dõi.

## 3. Kết quả đánh giá chính thức

Tệp JSON do `evaluate.py` sinh: `runs/4-2/transfer-s1/eval/step_<N>.json`; checkpoint nộp thêm `ket-qua-4-2.json` và
`4-2.mp4` ở thư mục gốc repo.

| Trường | Ý nghĩa |
|---|---|
| `level`, `checkpoint`, `global_step`, `seed` (2026), `episodes` (20) | định danh |
| `flag_rate` | tỉ lệ chạm cờ 20 lượt; điểm thưởng = `10 · min(1, flag_rate / 0.8)` |
| `x_pos[20]`, `steps[20]`, `noop_steps[20]` | vị trí x cuối, số bước, số NOOP đầu mỗi lượt |

Chọn checkpoint nộp: `flag_rate` cao nhất trong mọi JSON đã có; hòa thì trung bình `x_pos` cao hơn. Kiểm tái lập: chạy lại
lệnh nộp, `flag_rate` phải giống.

## 4. Bảng chạy thử zero-shot (bằng chứng chọn màn)

Nguồn: `runs/zero-shot/<màn>_from-6-1-9M.json` (05/12, checkpoint 6-1 9M đứng yên, 20 lượt, seed 2026). Ghi vào
`eval-results.md` mục 1.

| Màn | flag_rate | x trung bình | x xa nhất |
|---|---|---|---|
| 4-2 | 0.00 | 653 | 1234 |
| 5-1 | 0.00 | 346 | 704 |
| 5-3 | 0.00 | 309 | 932 |
| 6-2 | 0.00 | 327 | 563 |
| 6-3 | 0.00 | 371 | 884 |
| 7-1 | 0.00 | 568 | 1194 |
| 7-3 | 0.00 | 722 | 1336 |
| 8-1 | 0.00 | 510 | 1068 |
| 8-2 | 0.00 | 404 | 1274 |
| 8-3 | 0.00 | 583 | 1730 |

Lý do chọn 4-2: người dùng quyết 05/12 (cả 10 màn đều 0.00; chưa có độ dài màn nên x không so sánh công bằng giữa các màn).

## 5. Dòng bảng theo dõi (`docs/PLAN.md` mục 5)

`| R06 | 4-2 | init_from R05 6-1 9M (level=4-2, algo.total_steps=10000000) | 1 | <bước> | Máy C (<CPU/CUDA>) | <sps> |
<flag_rate 20 lượt của checkpoint nộp> | điểm thưởng (feature 006); giờ, ngắt, dừng sớm hay không, quyết định khi kẹt |`
