# Contracts: script vẽ đồ thị và quy ước thí nghiệm γ

## 1. Giao diện hàm lõi (`mario_ppo/plot.py`)

```python
REQUIRED_PROGRESS_COLS = (
    "global_step", "ep_return", "x_pos", "flag_rate", "entropy", "approx_kl", "clipfrac",
)
METRICS = ("ep_return", "x_pos", "flag_rate", "entropy", "approx_kl", "clipfrac")

def load_progress(path: str | Path) -> dict[str, np.ndarray]: ...
def aggregate_seeds(runs: Sequence[dict[str, np.ndarray]]) -> dict[str, Any]: ...
def first_step_at_threshold(run: dict[str, np.ndarray], metric: str = "flag_rate", threshold: float = 0.5) -> int | None: ...
def load_eval_json(path: str | Path) -> dict[str, Any]: ...
def plot_curves(series: Sequence[tuple[str, dict[str, Any]]], out: str | Path,
                title: str | None = None, smooth: int = 1, dpi: int = 200) -> Path: ...
def plot_x_hist(evals: Sequence[tuple[str, dict[str, Any]]], out: str | Path,
                flag_x: float | None = None, bins: int = 20,
                title: str | None = None, dpi: int = 200) -> Path: ...
```

### Quy tắc xử lý lỗi (FR-010)
- Tệp không tồn tại → `FileNotFoundError` ghi rõ đường dẫn tệp.
- Tệp CSV rỗng (không có header hoặc không có dòng dữ liệu) → `ValueError` ghi rõ đường dẫn tệp.
- Tệp CSV thiếu cột trong `REQUIRED_PROGRESS_COLS` → `ValueError` ghi rõ đường dẫn tệp và tên các cột bị thiếu.
- Tệp JSON rỗng / không hợp lệ / thiếu khóa `x_pos` hoặc `x_pos` rỗng → `ValueError` ghi rõ đường dẫn tệp và tên khóa `x_pos`.
- `aggregate_seeds([])` → `ValueError`.
- Chế độ không GUI (FR-009): đặt `matplotlib.use("Agg")` trước khi import `pyplot`.

## 2. Giao diện CLI (`python -m mario_ppo.plot`)

### Lệnh `curves` — vẽ 6 đường cong học
```powershell
# Vẽ một hoặc nhiều lần chạy đơn lẻ
python -m mario_ppo.plot curves `
  --run "R01=runs/1-1/baseline-s1/progress.csv" `
  --run "R02=runs/1-1/tricks-s1/progress.csv" `
  --out runs/figures/1-1-curves.png

# Vẽ gộp nhiều seed (đường trung bình + dải min–max) và in mốc đạt flag_rate 0.5 / 0.9
python -m mario_ppo.plot curves `
  --group "gamma=0.9=runs/1-1/exp-gamma09-s1/progress.csv,runs/1-1/exp-gamma09-s2/progress.csv" `
  --group "gamma=0.99=runs/1-1/exp-gamma099-s1/progress.csv,runs/1-1/exp-gamma099-s2/progress.csv" `
  --out runs/figures/exp-gamma-curves.png --summary
```

Tùy chọn: `--run LABEL=PATH` (lặp được), `--group LABEL=PATH1,PATH2,...` (lặp được), `--out PATH` (bắt buộc),
`--title TEXT`, `--smooth INT` (mặc định `1`), `--dpi INT` (mặc định `200`), `--summary`.

### Lệnh `hist` — vẽ phân bố vị trí x cuối lượt
```powershell
python -m mario_ppo.plot hist `
  --eval "R01 5M=runs/1-1/baseline-s1/eval/step_005001216.json" `
  --flag-x 3161 `
  --out runs/figures/1-1-x-hist.png
```

Tùy chọn: `--eval LABEL=PATH` (lặp được), `--out PATH` (bắt buộc), `--flag-x FLOAT` (tùy chọn; tự điền `3161` nếu
JSON ghi `level == "1-1"`), `--bins INT` (mặc định `20`), `--title TEXT`, `--dpi INT` (mặc định `200`).

## 3. Bộ test (`tests/test_plot.py`, tệp mới — viết trước khi cài)

| # | Test | Kỳ vọng |
|---|---|---|
| 1 | `load_progress` đọc CSV hợp lệ (kể cả `NaN` và dòng trùng step) | Trả đủ 7 mảng đúng giá trị, `global_step` tăng dần |
| 2 | `load_progress` tệp không tồn tại | `FileNotFoundError` chứa tên tệp |
| 3 | `load_progress` tệp rỗng / chỉ có header | `ValueError` chứa tên tệp |
| 4 | `load_progress` thiếu cột bắt buộc (vd. thiếu `approx_kl`, `clipfrac`) | `ValueError` chứa tên tệp và tên cột thiếu |
| 5 | `aggregate_seeds` 2 seed cùng lưới bước | Tính đúng `mean`, `min`, `max` cho cả 6 đại lượng |
| 6 | `aggregate_seeds` 2 seed lệch bước nhẹ | Nội suy về lưới chung, `min <= mean <= max` |
| 7 | `first_step_at_threshold` đạt và không đạt ngưỡng | Trả đúng bước đầu tiên đạt ≥ 0.5 / ≥ 0.9, hoặc `None` |
| 8 | `load_eval_json` hợp lệ và lỗi (thiếu tệp, rỗng, thiếu `x_pos`) | Đọc đúng mảng `x_pos`; báo lỗi rõ tệp và khóa `x_pos` |
| 9 | `plot_curves` (đơn lẻ + gộp seed) và `plot_x_hist` (có & không `flag_x`) | Tạo tệp ảnh PNG không rỗng ở chế độ headless |
| 10 | CLI `python -m mario_ppo.plot curves` và `hist` | Thoát mã 0, sinh tệp ảnh đầu ra; sai cột trả mã lỗi ≠ 0 |

## 4. Quy ước lệnh thí nghiệm (US2)

Tất cả chạy từ `configs/default.yaml` (không sửa file), chỉ ghi đè dòng lệnh:

| Mã | Lệnh huấn luyện | Lệnh đánh giá checkpoint cuối |
|---|---|---|
| E01 | `python -m mario_ppo.train run_dir=runs/1-1/exp-gamma09-s1 seed=1 algo.total_steps=3000000 algo.gamma=0.9 torch_threads=4` | `python -m mario_ppo.evaluate --ckpt runs/1-1/exp-gamma09-s1/checkpoints/<ckpt-cuối>.pt --level 1-1 --episodes 20 --seed 2026 --out runs/1-1/exp-gamma09-s1/eval-final.json` |
| E02 | `python -m mario_ppo.train run_dir=runs/1-1/exp-gamma09-s2 seed=2 algo.total_steps=3000000 algo.gamma=0.9 torch_threads=4` | `python -m mario_ppo.evaluate --ckpt runs/1-1/exp-gamma09-s2/checkpoints/<ckpt-cuối>.pt --level 1-1 --episodes 20 --seed 2026 --out runs/1-1/exp-gamma09-s2/eval-final.json` |
| E03 | `python -m mario_ppo.train run_dir=runs/1-1/exp-gamma099-s1 seed=1 algo.total_steps=3000000 algo.gamma=0.99 torch_threads=4` | `python -m mario_ppo.evaluate --ckpt runs/1-1/exp-gamma099-s1/checkpoints/<ckpt-cuối>.pt --level 1-1 --episodes 20 --seed 2026 --out runs/1-1/exp-gamma099-s1/eval-final.json` |
| E04 | `python -m mario_ppo.train run_dir=runs/1-1/exp-gamma099-s2 seed=2 algo.total_steps=3000000 algo.gamma=0.99 torch_threads=4` | `python -m mario_ppo.evaluate --ckpt runs/1-1/exp-gamma099-s2/checkpoints/<ckpt-cuối>.pt --level 1-1 --episodes 20 --seed 2026 --out runs/1-1/exp-gamma099-s2/eval-final.json` |

Nếu lần chạy bị ngắt: thêm `resume=<checkpoint cuối>` vào đúng lệnh gốc, giữ nguyên `run_dir` và các ghi đè.
