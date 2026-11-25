# Quickstart: huấn luyện và đánh giá màn 1-1

PowerShell, thư mục gốc repo, đã `.venv\Scripts\activate`. Lệnh đầy đủ ở [contracts](contracts/tricks-and-runs.md) mục 4.

## 0. Điều kiện trước khi chạy

```powershell
git pull origin main
pytest -q                       # MUST: 35 passed (feature 001 + PR #2 spawn)
pytest -q tests/test_tricks.py  # trước R02: wrapper mẹo của A qua hết
```

Có bước/giây của từng máy (T030 của 001) → chọn máy R01 (nhanh nhất), máy R02. Ghi trước một dòng vào bảng ở
`docs/PLAN.md` mục 5. Máy chạy: cắm sạc, tắt Sleep, đóng trình duyệt.

## 1. Khởi chạy R01 (B)

```powershell
python -m mario_ppo.train run_dir=runs/1-1/baseline-s1 seed=1 torch_threads=4
```

15 phút đầu: mở Task Manager. RAM > 90% hoặc máy đơ → Ctrl+C, xóa `runs/1-1/baseline-s1`, chạy lại có thêm
`algo.num_envs=8 algo.num_steps=512` (ghi vào bảng). Ghi cột `sps` sau khoảng 10 dòng.

## 2. Khởi chạy R02 (C, máy thứ hai)

```powershell
python -m mario_ppo.train --config configs/1-1-tricks.yaml run_dir=runs/1-1/tricks-s1 seed=1 torch_threads=4
```

## 3. Theo dõi

| Khi nào | Xem gì | Hành động |
|---|---|---|
| Mỗi 500k | dòng `[eval]` trong console, `videos/step_*.mp4` | Ghi chú Mario chết ở đâu |
| Mốc 1M | cột `x_pos` của `progress.csv` | < 600 → dừng, soát theo `docs/HUONG_DAN.md` mục 5 |
| Bất kỳ lúc nào | `approx_kl` > 0.05 kéo dài, `entropy` ≈ 0 sớm | Ghi lại; cân nhắc cho lần chạy sau |
| Bị ngắt | checkpoint cuối trong `checkpoints/` | Chạy lại đúng lệnh cũ + `resume=<ckpt cuối>` |

## 4. Đánh giá chính thức (B)

Cho mỗi lần chạy, 3 checkpoint cuối:

```powershell
$run = "runs/1-1/baseline-s1"; New-Item -ItemType Directory -Force "$run/eval" | Out-Null
Get-ChildItem "$run/checkpoints/*.pt" | Sort-Object Name | Select-Object -Last 3 | ForEach-Object {
  python -m mario_ppo.evaluate --ckpt $_.FullName --level 1-1 --episodes 20 --seed 2026 --out "$run/eval/$($_.BaseName).json"
}
```

Chọn checkpoint flag_rate cao nhất (hòa: `mean_x_pos`), rồi:

```powershell
python -m mario_ppo.evaluate --ckpt <ckpt-chọn> --level 1-1 --episodes 20 --seed 2026 --out ket-qua-1-1.json --video 1-1.mp4
```

Kỳ vọng: in `flag_rate ≥ 0.80`; chạy lại lần hai ra cùng số (SC-003).

## 5. Chưa đạt 0.8 sau 5M

Nếu `x_pos` hoặc `flag_rate` trong `progress.csv` còn tăng ở 1M bước cuối:

```powershell
Copy-Item runs/1-1/baseline-s1/config.yaml runs/1-1/baseline-s1/config-0-5M.yaml
python -m mario_ppo.train run_dir=runs/1-1/baseline-s1 seed=1 torch_threads=4 algo.total_steps=8000000 resume=runs/1-1/baseline-s1/checkpoints/step_005000000.pt
```

Ghi quyết định kéo dài và bước nhảy lr (≈ 0.94e-4) vào bảng. Sau đó lặp lại bước 4.

## 6. Hoàn thành khi

- [ ] Checkpoint nộp có `flag_rate ≥ 0.8` theo lệnh của đề (SC-001), trong ≤ 5M hoặc ≤ 8M bước (SC-002)
- [ ] Có `ket-qua-1-1.json`, `1-1.mp4`; chạy lại ra cùng `flag_rate` (SC-003)
- [ ] Bảng theo dõi đủ cột cho R01, R02; `config.yaml`, `progress.csv`, `evals.csv`, checkpoint chọn đã lên Drive (SC-004, SC-006)
- [ ] `git diff 8840995 -- mario_ppo/evaluate.py` rỗng; khối thay đổi trong `env.py` chỉ nằm trong `if not eval_mode:`
