# Quickstart: feature 006 (4-2)

Chạy ở thư mục gốc repo, trong `.venv`, bằng PowerShell (dùng `python -m ...`). Lệnh đầy đủ và quy tắc quyết định ở
[contracts/run-and-handoff.md](contracts/run-and-handoff.md); ở đây chỉ là thứ tự và kết quả mong đợi.

> **Muốn tái tạo checkpoint nộp thì chạy R07.** Bước 1 dưới đây là lệnh của R06, lần chạy này đã kẹt ở x 1234 và không chạm cờ.
> Lệnh R07 ở [eval-results mục 3](eval-results.md); các bước 0, 2, 3 và việc đánh giá ở bước 4 giữ nguyên, thay
> `runs/4-2/transfer-s1` bằng `runs/4-2/transfer-nofarm-s1`. Lệnh vẽ ở bước 4 đã ghi sẵn cả hai thư mục, không cần thay.

## 0. Điều kiện (C, khoảng 5 phút)

- `git pull origin main` (đã có `init_from` từ feature 003).
- Có `runs/6-1/transfer-s1/checkpoints/step_009003008.pt` (máy C đã sinh ra tệp này khi chạy R05; nếu mất thì lấy từ Drive).
- `python -m pytest -q` → **59 passed**. Trong Git Bash có thể thấy 1 test plot hỏng do bảng mã ([research R8](research.md)): chạy lại trong PowerShell.
- `python -c "import torch; print(torch.cuda.is_available())"` → ghi lại True/False.

## 1. Khởi chạy R06 (C; đã chạy, kẹt, không dùng để nộp)

Lệnh "Khởi chạy" trong contract §1. Mong đợi:
- console có `init from ... (step 9003008 of level 6-1)`;
- `runs/4-2/transfer-s1/config.yaml` có `level: 4-2`, `init_from: runs/6-1/...step_009003008.pt`, `total_steps: 10000000`;
- dòng tiến trình đầu: `step 4096`; x khoảng mức zero-shot (vài trăm), `flag 0.00`.

B kiểm: `config.yaml` chỉ khác `runs/6-1/transfer-s1/config-0-1M.yaml` ở `level`, `run_dir`, `init_from`.

## 2. Mỗi checkpoint 500k (khoảng 15 phút một lần)

- C nhìn dòng tiến trình (`flag`) và dòng `[eval] step N: flag_rate F ...`. Chạm ngưỡng (`flag ≥ 0.60` hoặc `F ≥ 0.80`)
  thì chạy lệnh "Đánh giá 20 lượt" ở cửa sổ thứ hai, gửi JSON cho B.
- B ghi bản ghi mốc ([data-model §2](data-model.md)). JSON ≥ 0.95 thì B báo C dừng. 0.8–0.9 thì không dừng.
- Từ mốc 2M: B kiểm kẹt ([research R6](research.md)); kẹt thì báo người dùng, lần chạy giữ nguyên.

## 3. Bị ngắt

Lệnh "Chạy tiếp" trong contract §1. Mong đợi: `resumed from ... at step N`; `progress.csv` nối tiếp, không trùng bước.

## 4. Sau khi dừng (B)

1. Gom mọi `eval/step_*.json`; đánh giá thêm 3 checkpoint cuối nếu chưa có JSON.
2. Chọn checkpoint `flag_rate` cao nhất (hòa: x trung bình cao hơn).
3. Chạy lệnh "Tệp nộp" 2 lần → hai `ket-qua-4-2.json` có cùng `flag_rate`; có `4-2.mp4`.
4. Vẽ đường cong của cả hai lần chạy: `python -m mario_ppo.plot curves --run "R06: xu, quái 0.05=runs/4-2/transfer-s1/progress.csv" --run "R07: xu, quái 0 (nộp)=runs/4-2/transfer-nofarm-s1/progress.csv" --out runs/figures/4-2-curves.png --title "Màn 4-2: đường cong học R06 và R07 (khởi tạo từ 6-1 R05 9M, seed 1)" --summary`.
5. Viết `eval-results.md`, dòng R06 và R07 trong `docs/PLAN.md`; chép tệp nộp lên Drive.
6. Kiểm `git diff 8840995 -- mario_ppo/evaluate.py` rỗng và `git diff b9db130 -- mario_ppo/env.py configs/default.yaml` rỗng.

## Kết quả mong đợi của feature

- Checkpoint nộp ≥ 0.8 trên 4-2 (+10 điểm), hoặc điểm theo tỉ lệ nếu thấp hơn.
- ≤ 10M bước trên 4-2; huấn luyện xong trước 9/12/2026.
- Mọi lần kẹt có quyết định của người dùng được ghi lại.
