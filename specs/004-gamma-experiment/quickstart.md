# Quickstart: Thí nghiệm so sánh γ và script vẽ đồ thị

PowerShell, thư mục gốc repo, đã kích hoạt `.venv\Scripts\activate`.

## 0. Chuẩn bị môi trường (sau khi kéo PR có `matplotlib`)

```powershell
git pull origin main
uv sync
pytest -q   # phải qua toàn bộ test (42 test cũ + test_plot.py)
```

## 1. Dùng script vẽ đồ thị (dùng chung cho A, B, C)

### Vẽ đường cong học cho 1-1 hoặc màn thưởng (B)
```powershell
python -m mario_ppo.plot curves `
  --run "R01 (mặc định)=runs/1-1/baseline-s1/progress.csv" `
  --out runs/figures/1-1-curves.png --title "Màn 1-1 — Đường cong học R01" --summary
```

### Vẽ phân bố vị trí x cuối lượt (A, B)
```powershell
python -m mario_ppo.plot hist `
  --eval "R01 5M=ket-qua-1-1.json" `
  --flag-x 3161 --out runs/figures/1-1-x-hist.png --title "Màn 1-1 — Phân bố vị trí x (20 lượt)"
```

### Vẽ so sánh gộp nhiều seed cho thí nghiệm γ (C)
```powershell
python -m mario_ppo.plot curves `
  --group "gamma=0.9=runs/1-1/exp-gamma09-s1/progress.csv,runs/1-1/exp-gamma09-s2/progress.csv" `
  --group "gamma=0.99=runs/1-1/exp-gamma099-s1/progress.csv,runs/1-1/exp-gamma099-s2/progress.csv" `
  --out runs/figures/exp-gamma-curves.png --title "Thí nghiệm so sánh gamma (2 seed)" --summary
```

## 2. Chạy 4 lần thí nghiệm γ (US2 — chạy sau khi `experiment-design.md` đã commit)

Ưu tiên lịch máy cho feature 003 (màn thưởng); chạy 4 lệnh dưới đây khi máy C (hoặc máy A/B) rảnh:

```powershell
# E01: gamma = 0.9, seed 1
python -m mario_ppo.train run_dir=runs/1-1/exp-gamma09-s1 seed=1 algo.total_steps=3000000 algo.gamma=0.9 torch_threads=4

# E02: gamma = 0.9, seed 2
python -m mario_ppo.train run_dir=runs/1-1/exp-gamma09-s2 seed=2 algo.total_steps=3000000 algo.gamma=0.9 torch_threads=4

# E03: gamma = 0.99, seed 1
python -m mario_ppo.train run_dir=runs/1-1/exp-gamma099-s1 seed=1 algo.total_steps=3000000 algo.gamma=0.99 torch_threads=4

# E04: gamma = 0.99, seed 2
python -m mario_ppo.train run_dir=runs/1-1/exp-gamma099-s2 seed=2 algo.total_steps=3000000 algo.gamma=0.99 torch_threads=4
```

Nếu bị ngắt giữa chừng, chạy tiếp từ checkpoint cuối:
```powershell
python -m mario_ppo.train run_dir=<run_dir> seed=<số> algo.total_steps=3000000 algo.gamma=<giá trị> torch_threads=4 resume=<run_dir>/checkpoints/<ckpt-cuối>.pt
```

## 3. Đánh giá 4 checkpoint cuối theo giao thức đề

```powershell
foreach ($d in @("exp-gamma09-s1","exp-gamma09-s2","exp-gamma099-s1","exp-gamma099-s2")) {
  $ckpt = (Get-ChildItem "runs/1-1/$d/checkpoints/*.pt" | Sort-Object Name | Select-Object -Last 1).FullName
  python -m mario_ppo.evaluate --ckpt $ckpt --level 1-1 --episodes 20 --seed 2026 --out "runs/1-1/$d/eval-final.json"
}
```

## 4. Hoàn thành khi

- [ ] `specs/004-gamma-experiment/experiment-design.md` đã commit trước thời điểm chạy E01–E04 (SC-001)
- [ ] Cả 4 lần chạy đạt 3M bước và có `eval-final.json` (SC-002), cấu hình chỉ khác `gamma` và `seed` (SC-003)
- [ ] `pytest -q` qua toàn bộ (42 test cũ + `tests/test_plot.py`); script vẽ dùng được bằng một lệnh cho R01, màn thưởng và thí nghiệm (SC-004)
- [ ] `specs/004-gamma-experiment/experiment-results.md` và bảng `docs/PLAN.md` mục 5 điền đủ trước 8/12/2026 (SC-005, SC-006)
