# Contract: lần chạy R06 và trao đổi C ↔ B (feature 006)

Feature không có giao diện mã mới. Contract này cố định lệnh, tệp và tin nhắn giữa C (máy C) và B (phụ trách), để
không ai phải đoán.

## 1. Lệnh (không được đổi tham số)

**Bản nộp là R07, không phải R06.** Các lệnh dưới đây là kế hoạch ban đầu cho R06 (trọng số xu, quái 0.05), lần chạy này đã kẹt
ở x 1234. Muốn tái tạo checkpoint nộp thì dùng lệnh khởi chạy R07 ở [eval-results mục 3](../eval-results.md): thêm
`env.weights=[1.0,1.0,2.0,0.0,0.0]` và đổi `run_dir=runs/4-2/transfer-nofarm-s1`. Các lệnh chạy tiếp và đánh giá 20 lượt cũng đổi
thư mục như vậy; riêng chạy tiếp phải kèm `env.weights` như lệnh khởi chạy.

| Việc | Người | Lệnh |
|---|---|---|
| Kiểm test | C | `python -m pytest -q` (PowerShell) → 59 passed |
| Kiểm GPU | C | `python -c "import torch; print(torch.cuda.is_available())"` |
| Khởi chạy | C | `python -m mario_ppo.train level=4-2 run_dir=runs/4-2/transfer-s1 seed=1 torch_threads=4 algo.total_steps=10000000 init_from=runs/6-1/transfer-s1/checkpoints/step_009003008.pt` |
| Chạy tiếp khi bị ngắt | C | `python -m mario_ppo.train level=4-2 run_dir=runs/4-2/transfer-s1 seed=1 torch_threads=4 algo.total_steps=10000000 resume=runs/4-2/transfer-s1/checkpoints/step_<N cuối>.pt` (không kèm `init_from`) |
| Đánh giá 20 lượt | C (trong lúc chạy), B (sau khi dừng) | `python -m mario_ppo.evaluate --ckpt runs/4-2/transfer-s1/checkpoints/step_<N>.pt --level 4-2 --episodes 20 --seed 2026 --out runs/4-2/transfer-s1/eval/step_<N>.json` |
| Tệp nộp | B | `python -m mario_ppo.evaluate --ckpt <checkpoint chọn> --level 4-2 --episodes 20 --seed 2026 --out ket-qua-4-2.json --video 4-2.mp4` (chạy 2 lần) |

Mong đợi khi khởi chạy: dòng `init from runs/6-1/transfer-s1/checkpoints/step_009003008.pt (step 9003008 of level 6-1)`;
dòng tiến trình đầu ở `step 4096`, `lr` 0.00025 trong `progress.csv`.

Chạy tiếp: trước khi `resume`, sao `config.yaml` thành `config-0-<N>.yaml` (train.py ghi đè `config.yaml`), giữ
`progress.csv` tới dòng `N` như feature 003.

## 2. Quy tắc quyết định

| Tình huống | Điều kiện | Ai | Hành động |
|---|---|---|---|
| Ngưỡng kích hoạt | ở checkpoint N: `flag` 100 lượt ≥ 0.60, hoặc `[eval] ... flag_rate` ≥ 0.80 (≥ 4/5) | C | đánh giá 20 lượt checkpoint N, gửi JSON cho B |
| Dừng sớm (a) | có JSON 20 lượt `flag_rate ≥ 0.95` | B quyết, C làm | Ctrl+C ngay (checkpoint N đã lưu trên đĩa, không chờ checkpoint kế tiếp) |
| Dừng sớm (b) | máy C cần dùng việc khác | C báo B, B đồng ý rồi báo người dùng | Ctrl+C sau checkpoint gần nhất |
| Không kịp hạn | thấy lần chạy không thể tới 10M trước 9/12 (ví dụ bị ngắt lâu) | B báo người dùng | dừng theo quyết định của người dùng |
| Máy C hỏng | không chạy tiếp được | B báo người dùng | không tự chuyển máy |
| Kẹt | N ≥ 2M, theo [research R6](../research.md) | B | báo người dùng kèm số liệu; lần chạy giữ nguyên |
| Đạt 0.8–0.9 | JSON 20 lượt trong khoảng này | B | ghi nhận, **không dừng** |
| Hết ngân sách | dòng checkpoint 10.002.432 | (tự dừng) | B đánh giá 3 checkpoint cuối còn thiếu JSON, chọn checkpoint nộp |

Không ai được tự bật mẹo, đổi màn, đổi cấu hình hay đổi máy: chỉ người dùng quyết sau khi B báo.

## 3. Tệp C gửi B (qua Drive, thư mục `4-2/` của nhóm)

| Khi nào | Tệp |
|---|---|
| Ngay sau khởi chạy | `config.yaml`, ảnh hoặc dán 3 dòng đầu của console (dòng `init from`), kết quả kiểm GPU, giờ bắt đầu |
| Mỗi checkpoint 500k (theo quy ước `docs/PLAN.md` mục 5) | `progress.csv`, `evals.csv`, `videos/` |
| Mỗi lần đánh giá 20 lượt | `eval/step_<N>.json` |
| Khi dừng | toàn bộ `runs/4-2/transfer-s1/` trừ checkpoint; các checkpoint có JSON và 3 checkpoint cuối; giờ kết thúc; ngắt bao nhiêu lần |

Giờ: C ghi giờ Việt Nam theo đồng hồ máy. B suy giờ từ tệp trong zip tải từ Drive thì cộng 15 giờ
(sửa 12/12: trước ghi 7 là sai).

## 4. Tệp B tạo

- `specs/006-extra-level-4-2/eval-results.md`: mục 1 bảng zero-shot ([data-model §4](../data-model.md)); mục 2 bảng
  checkpoint đã đánh giá, checkpoint nộp, lệnh nộp chạy 2 lần; mục 3 thiết lập huấn luyện (máy, thiết bị, bước, giờ,
  bước/giây, chuỗi khởi tạo).
- `docs/PLAN.md` mục 5: dòng R06 ([data-model §5](../data-model.md)).
- `ket-qua-4-2.json`, `4-2.mp4` ở thư mục gốc (không commit, chép lên Drive).
