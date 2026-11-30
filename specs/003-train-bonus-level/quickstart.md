# Quickstart: feature 003 (màn thưởng)

Chạy ở thư mục gốc repo, trong `.venv` (dùng `python -m ...` để tránh lỗi uv trampoline). Đặt
`.specify/feature.json` = `{"feature_directory":"specs/003-train-bonus-level"}` (không commit).

## 0. Điều kiện

- `git pull origin main`; `python -m pytest -q` → 59 passed (cần `uv sync` để có `matplotlib` cho `tests/test_plot.py`; sau khi có `tests/test_transfer.py` và `init_from`).
- Mỗi máy có checkpoint nguồn: `runs/1-1/baseline-s1/checkpoints/step_005001216.pt` (lấy từ Drive).

## 1. Kiểm tra tùy chọn khởi tạo (B, khoảng 5 phút)

```powershell
python -m mario_ppo.train level=2-1 init_from=runs/1-1/baseline-s1/checkpoints/step_005001216.pt `
  algo.total_steps=8192 eval_episodes=0 run_dir=runs/thu/init-check torch_threads=4
```

Mong đợi: in dòng `init from ... (step 5001216 of level 1-1)`; `progress.csv` bắt đầu ở `global_step` 4096; `lr` dòng
đầu bằng 0.00025; `runs/thu/init-check/config.yaml` có `init_from`. Thêm `resume=<bất kỳ>` thì phải báo lỗi ngay.

## 2. Đo độ dài màn (một người, khoảng 20 phút)

Theo [research R3](research.md): chơi bằng bàn phím tới cột cờ ở 1-1 (phải ra ≈ 3161), 2-1, 3-1, 6-1; ghi vào bảng ở
[data-model](data-model.md). Không chạy được thì dùng phương án dự phòng của R3.

## 3. Chạy thử (mỗi máy một màn, cùng lúc)

```powershell
# máy C: R03                  # máy A: thay 2-1 bằng 3-1 (R04)   # máy B: 6-1 (R05)
python -m mario_ppo.train level=2-1 run_dir=runs/2-1/transfer-s1 seed=1 torch_threads=4 `
  algo.total_steps=10000000 init_from=runs/1-1/baseline-s1/checkpoints/step_005001216.pt
```

Thấy dòng `[eval] step 1003520: ...` thì bấm Ctrl+C. Chép `progress.csv`, `evals.csv`, `config.yaml`,
`checkpoints/step_001003520.pt` lên Drive.

## 4. Chọn màn (B)

Đọc `x_pos`, `flag_rate` ở dòng đầu tiên có `global_step ≥ 1000000` của 3 tệp `progress.csv`; điền bảng, chọn theo
[research R6](research.md); ghi vào `eval-results.md` và `docs/PLAN.md` mục 5.

## 5. Lần chạy chính (máy C)

Nếu màn thắng chạy thử ở máy khác: chép cả `runs/<màn>/transfer-s1/` sang máy C. Rồi:

```powershell
$r = "runs/<màn>/transfer-s1"
Copy-Item "$r/config.yaml" "$r/config-0-1M.yaml"
python -c "import csv,sys; p=sys.argv[1]; rows=list(csv.DictReader(open(p))); keep=[r for r in rows if int(float(r['global_step']))<=1003520]; w=csv.DictWriter(open(p,'w',newline=''),fieldnames=rows[0].keys()); w.writeheader(); w.writerows(keep)" "$r/progress.csv"
python -m mario_ppo.train level=<màn> run_dir=$r seed=1 torch_threads=4 algo.total_steps=10000000 `
  resume=$r/checkpoints/step_001003520.pt
```

Mong đợi: in `resumed from ... at step 1003520`; `progress.csv` nối tiếp không trùng bước.

## 6. Mốc 4M (B)

So `flag_rate`, `x_pos` ở dòng đầu tiên có `global_step ≥ 4000000` với dòng đầu tiên có `global_step ≥ 3000000`
([research R7](research.md)). Kẹt thì Ctrl+C và chạy R06:

```powershell
python -m mario_ppo.train --config configs/1-1-tricks.yaml level=<màn> run_dir=runs/<màn>/transfer-tricks-s1 `
  seed=1 torch_threads=4 algo.total_steps=10000000 init_from=runs/1-1/baseline-s1/checkpoints/step_005001216.pt
```

## 7. Đánh giá và chọn checkpoint (B)

```powershell
foreach ($s in "<3 checkpoint cuối>") {
  python -m mario_ppo.evaluate --ckpt "$r/checkpoints/step_$s.pt" --level <màn> --episodes 20 --seed 2026 `
    --out "$r/eval/step_$s.json"
}
python -m mario_ppo.evaluate --ckpt <checkpoint chọn> --level <màn> --episodes 20 --seed 2026 `
  --out ket-qua-<màn>.json --video <màn>.mp4    # chạy 2 lần, phải ra cùng flag_rate
```

## 8. Phân tích thất bại (A)

Đánh giá 20 lượt checkpoint giữa lần chạy (ví dụ 5M) và checkpoint nộp; từ `x_pos` trong JSON lập phân bố x cuối
lượt (script feature 004 nếu đã có); xem video; ghi vào `research.md` mục "Phân tích thất bại".
