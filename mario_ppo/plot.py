"""Script vẽ đường cong học và phân bố vị trí x cuối lượt dùng chung cho báo cáo.

Ví dụ:
    python -m mario_ppo.plot curves \\
        --run "R01=runs/1-1/baseline-s1/progress.csv" \\
        --out runs/figures/1-1-curves.png --summary

    python -m mario_ppo.plot curves \\
        --group "gamma=0.9=runs/1-1/exp-gamma09-s1/progress.csv,runs/1-1/exp-gamma09-s2/progress.csv" \\
        --group "gamma=0.99=runs/1-1/exp-gamma099-s1/progress.csv,runs/1-1/exp-gamma099-s2/progress.csv" \\
        --out runs/figures/exp-gamma-curves.png --summary

    python -m mario_ppo.plot hist \\
        --eval "R01 5M=ket-qua-1-1.json" --flag-x 3161 \\
        --out runs/figures/1-1-x-hist.png
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REQUIRED_PROGRESS_COLS: tuple[str, ...] = (
    "global_step",
    "ep_return",
    "x_pos",
    "flag_rate",
    "entropy",
    "approx_kl",
    "clipfrac",
)
METRICS: tuple[str, ...] = (
    "ep_return",
    "x_pos",
    "flag_rate",
    "entropy",
    "approx_kl",
    "clipfrac",
)
METRIC_TITLES: dict[str, str] = {
    "ep_return": "Lợi tức trung bình (100 lượt)",
    "x_pos": "Vị trí x trung bình (100 lượt)",
    "flag_rate": "Tỉ lệ chạm cờ (100 lượt)",
    "entropy": "Entropy chính sách",
    "approx_kl": "Approx KL",
    "clipfrac": "Tỉ lệ cắt (clipfrac)",
}
KNOWN_FLAG_X: dict[str, float] = {
    "1-1": 3161.0,
}


def _parse_float(value: str | None, path: Path, col: str, row_num: int) -> float:
    if value is None:
        return float("nan")
    s = value.strip()
    if s == "" or s.lower() == "nan":
        return float("nan")
    try:
        return float(s)
    except ValueError as exc:
        raise ValueError(f"Tệp '{path}', dòng {row_num}, cột '{col}' có giá trị không phải số: {value!r}") from exc


def load_progress(path: str | Path) -> dict[str, np.ndarray]:
    """Đọc `progress.csv`, kiểm tra đủ cột bắt buộc, sắp xếp theo `global_step` và lọc bước trùng."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp tiến trình: '{p}'")

    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Tệp '{p}' rỗng (không có dòng tiêu đề)")
        fieldnames = [c.strip() for c in reader.fieldnames if c is not None]
        missing = [c for c in REQUIRED_PROGRESS_COLS if c not in fieldnames]
        if missing:
            raise ValueError(f"Tệp '{p}' thiếu các cột bắt buộc: {', '.join(missing)}")

        raw_rows: list[dict[str, float]] = []
        for idx, row in enumerate(reader, start=2):
            parsed = {col: _parse_float(row.get(col), p, col, idx) for col in REQUIRED_PROGRESS_COLS}
            if np.isfinite(parsed["global_step"]):
                raw_rows.append(parsed)

    if not raw_rows:
        raise ValueError(f"Tệp '{p}' rỗng (không có dòng dữ liệu)")

    # Giữ dòng sau cùng nếu có global_step trùng (trường hợp resume), sau đó sắp xếp tăng dần.
    by_step: dict[float, dict[str, float]] = {}
    for r in raw_rows:
        by_step[r["global_step"]] = r
    sorted_steps = sorted(by_step.keys())

    result: dict[str, np.ndarray] = {}
    for col in REQUIRED_PROGRESS_COLS:
        result[col] = np.array([by_step[s][col] for s in sorted_steps], dtype=np.float64)
    return result


def _interp_metric(src_steps: np.ndarray, src_vals: np.ndarray, target_steps: np.ndarray) -> np.ndarray:
    finite = np.isfinite(src_vals)
    if not np.any(finite):
        return np.full(len(target_steps), np.nan, dtype=np.float64)
    f_steps = src_steps[finite]
    f_vals = src_vals[finite]
    out = np.interp(target_steps, f_steps, f_vals)
    out[target_steps < f_steps[0]] = np.nan
    out[target_steps > f_steps[-1]] = np.nan
    return out


def aggregate_seeds(runs: Sequence[dict[str, np.ndarray]]) -> dict[str, Any]:
    """Gộp nhiều seed của cùng cấu hình thành đường trung bình và dải [min, max]."""
    if not runs:
        raise ValueError("Danh sách lần chạy để gộp seed không được rỗng")

    all_aligned = all(np.array_equal(runs[0]["global_step"], r["global_step"]) for r in runs[1:])
    if all_aligned:
        grid = runs[0]["global_step"].copy()
    else:
        low = max(float(r["global_step"][0]) for r in runs)
        high = min(float(r["global_step"][-1]) for r in runs)
        if high < low:
            raise ValueError("Các seed không có khoảng global_step giao nhau để gộp")
        combined = np.unique(np.concatenate([r["global_step"] for r in runs]))
        grid = combined[(combined >= low) & (combined <= high)]

    out: dict[str, Any] = {"global_step": grid, "n_seeds": len(runs)}
    for metric in METRICS:
        if all_aligned:
            stacked = np.vstack([r[metric] for r in runs])
        else:
            stacked = np.vstack([_interp_metric(r["global_step"], r[metric], grid) for r in runs])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[f"{metric}_mean"] = np.nanmean(stacked, axis=0)
            out[f"{metric}_min"] = np.nanmin(stacked, axis=0)
            out[f"{metric}_max"] = np.nanmax(stacked, axis=0)
    return out


def first_step_at_threshold(
    run: dict[str, np.ndarray],
    metric: str = "flag_rate",
    threshold: float = 0.5,
) -> int | None:
    """Trả về `global_step` đầu tiên có `run[metric] >= threshold`, hoặc `None` nếu chưa đạt."""
    if metric not in run:
        raise ValueError(f"Không có đại lượng '{metric}' trong dữ liệu lần chạy")
    vals = run[metric]
    steps = run["global_step"]
    mask = np.isfinite(vals) & (vals >= threshold)
    if not np.any(mask):
        return None
    return int(steps[int(np.argmax(mask))])


def load_eval_json(path: str | Path) -> dict[str, Any]:
    """Đọc tệp JSON do `mario_ppo.evaluate --out` sinh ra."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp kết quả đánh giá: '{p}'")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Tệp JSON '{p}' rỗng")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Tệp JSON '{p}' không hợp lệ: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Tệp JSON '{p}' phải là đối tượng JSON (dict)")
    if "x_pos" not in data or not isinstance(data["x_pos"], list) or len(data["x_pos"]) == 0:
        raise ValueError(f"Tệp '{p}' thiếu khóa 'x_pos' hoặc danh sách 'x_pos' rỗng")
    try:
        x_arr = np.array([float(v) for v in data["x_pos"]], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Tệp '{p}' có giá trị không phải số trong khóa 'x_pos'") from exc

    return {
        "x_pos": x_arr,
        "level": data.get("level"),
        "flag_rate": data.get("flag_rate"),
        "mean_x_pos": data.get("mean_x_pos", float(np.mean(x_arr))),
        "global_step": data.get("global_step"),
        "checkpoint": data.get("checkpoint"),
    }


def _smooth_array(arr: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(arr) < 2:
        return arr
    out = np.empty_like(arr, dtype=np.float64)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        seg = arr[start : i + 1]
        finite = seg[np.isfinite(seg)]
        out[i] = float(np.mean(finite)) if len(finite) else float("nan")
    return out


def plot_curves(
    series: Sequence[tuple[str, dict[str, Any]]],
    out: str | Path,
    title: str | None = None,
    smooth: int = 1,
    dpi: int = 200,
) -> Path:
    """Vẽ 6 đường cong học theo số bước (lưới 2x3) ra tệp ảnh."""
    if not series:
        raise ValueError("Cần ít nhất một lần chạy hoặc nhóm seed để vẽ đường cong")

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), constrained_layout=True)
    axes_flat = axes.ravel()

    for ax, metric in zip(axes_flat, METRICS):
        for label, data in series:
            steps_m = data["global_step"] / 1e6
            if f"{metric}_mean" in data:
                mean_v = _smooth_array(data[f"{metric}_mean"], smooth)
                min_v = _smooth_array(data[f"{metric}_min"], smooth)
                max_v = _smooth_array(data[f"{metric}_max"], smooth)
                (line,) = ax.plot(steps_m, mean_v, linewidth=1.8, label=label)
                ax.fill_between(steps_m, min_v, max_v, color=line.get_color(), alpha=0.2)
            else:
                vals = _smooth_array(data[metric], smooth)
                ax.plot(steps_m, vals, linewidth=1.6, label=label)

        ax.set_title(METRIC_TITLES[metric], fontsize=11)
        ax.set_xlabel("Số bước (triệu)")
        ax.grid(True, linestyle="--", alpha=0.35)
        if metric == "flag_rate":
            ax.set_ylim(-0.03, 1.05)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=min(4, len(labels)), frameon=False)
    if title:
        fig.suptitle(title, fontsize=13, y=1.08)

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_x_hist(
    evals: Sequence[tuple[str, dict[str, Any]]],
    out: str | Path,
    flag_x: float | None = None,
    bins: int = 20,
    title: str | None = None,
    dpi: int = 200,
) -> Path:
    """Vẽ histogram phân bố vị trí x cuối lượt từ một hoặc nhiều tệp JSON của `evaluate.py`."""
    if not evals:
        raise ValueError("Cần ít nhất một tệp kết quả đánh giá để vẽ histogram")

    if flag_x is None:
        levels = {ev.get("level") for _, ev in evals if ev.get("level")}
        if len(levels) == 1:
            only_level = next(iter(levels))
            flag_x = KNOWN_FLAG_X.get(only_level)

    all_x = np.concatenate([ev["x_pos"] for _, ev in evals])
    x_min = min(0.0, float(np.min(all_x)))
    x_max = max(float(np.max(all_x)), float(flag_x) if flag_x is not None else 0.0)
    bin_edges = np.linspace(x_min, x_max + 1.0, max(2, bins + 1))

    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    for label, ev in evals:
        fr = ev.get("flag_rate")
        legend_label = f"{label} (flag={fr:.2f})" if isinstance(fr, (int, float)) else label
        ax.hist(ev["x_pos"], bins=bin_edges, alpha=0.55, edgecolor="black", linewidth=0.6, label=legend_label)

    if flag_x is not None:
        ax.axvline(flag_x, color="crimson", linestyle="--", linewidth=1.6, label=f"Cột cờ (x={flag_x:.0f})")

    ax.set_xlabel("Vị trí x cuối lượt")
    ax.set_ylabel("Số lượt")
    ax.set_title(title or "Phân bố vị trí x cuối lượt")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _parse_label_value(spec: str, flag_name: str) -> tuple[str, str]:
    if "=" not in spec:
        raise ValueError(f"Tham số {flag_name} phải có dạng 'NHÃN=ĐƯỜNG_DẪN', nhận được: {spec!r}")
    label, value = spec.split("=", 1)
    label, value = label.strip(), value.strip()
    if not label or not value:
        raise ValueError(f"Tham số {flag_name} không được để trống nhãn hoặc đường dẫn: {spec!r}")
    return label, value


def _cmd_curves(args: argparse.Namespace) -> int:
    series: list[tuple[str, dict[str, Any]]] = []
    summary_rows: list[tuple[str, dict[str, np.ndarray]]] = []

    for item in args.run or []:
        label, path_str = _parse_label_value(item, "--run")
        run = load_progress(path_str)
        series.append((label, run))
        summary_rows.append((label, run))

    for item in args.group or []:
        label, paths_str = _parse_label_value(item, "--group")
        paths = [p.strip() for p in paths_str.split(",") if p.strip()]
        runs = [load_progress(p) for p in paths]
        agg = aggregate_seeds(runs)
        series.append((f"{label} (n={len(runs)})", agg))
        for idx, run in enumerate(runs, start=1):
            summary_rows.append((f"{label} [seed {idx}]", run))

    if not series:
        raise ValueError("Cần truyền ít nhất một --run hoặc --group")

    out_path = plot_curves(series, args.out, title=args.title, smooth=args.smooth, dpi=args.dpi)
    print(f"Đã lưu hình đường cong học: {out_path}")

    if args.summary:
        print("Mốc tốc độ học (global_step đầu tiên đạt flag_rate trên 100 lượt):")
        for label, run in summary_rows:
            s50 = first_step_at_threshold(run, "flag_rate", 0.5)
            s90 = first_step_at_threshold(run, "flag_rate", 0.9)
            print(
                f"  - {label}: >=0.5 tại {s50 if s50 is not None else 'chưa đạt'} | "
                f">=0.9 tại {s90 if s90 is not None else 'chưa đạt'}"
            )
    return 0


def _cmd_hist(args: argparse.Namespace) -> int:
    evals: list[tuple[str, dict[str, Any]]] = []
    for item in args.eval or []:
        label, path_str = _parse_label_value(item, "--eval")
        evals.append((label, load_eval_json(path_str)))

    if not evals:
        raise ValueError("Cần truyền ít nhất một --eval")

    out_path = plot_x_hist(evals, args.out, flag_x=args.flag_x, bins=args.bins, title=args.title, dpi=args.dpi)
    print(f"Đã lưu hình phân bố vị trí x: {out_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mario_ppo.plot",
        description="Vẽ đường cong học (6 đại lượng) và histogram vị trí x cho báo cáo Mario PPO.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_curves = sub.add_parser("curves", help="Vẽ 6 đường cong học từ progress.csv")
    p_curves.add_argument("--run", action="append", help="Lần chạy đơn lẻ dạng NHÃN=ĐƯỜNG_DẪN (lặp được)")
    p_curves.add_argument("--group", action="append", help="Nhóm nhiều seed dạng NHÃN=PATH1,PATH2,... (lặp được)")
    p_curves.add_argument("--out", required=True, help="Đường dẫn tệp ảnh đầu ra (.png/.pdf)")
    p_curves.add_argument("--title", default=None, help="Tiêu đề chung của hình")
    p_curves.add_argument("--smooth", type=int, default=1, help="Cửa sổ làm mượt trung bình trượt (mặc định 1)")
    p_curves.add_argument("--dpi", type=int, default=200, help="Độ phân giải ảnh đầu ra (mặc định 200)")
    p_curves.add_argument("--summary", action="store_true", help="In bước đầu đạt flag_rate >= 0.5 và >= 0.9")

    p_hist = sub.add_parser("hist", help="Vẽ phân bố vị trí x cuối lượt từ JSON của evaluate.py")
    p_hist.add_argument("--eval", action="append", required=True, help="Tệp JSON dạng NHÃN=ĐƯỜNG_DẪN (lặp được)")
    p_hist.add_argument("--out", required=True, help="Đường dẫn tệp ảnh đầu ra (.png/.pdf)")
    p_hist.add_argument("--flag-x", type=float, default=None, help="Vị trí cột cờ để vẽ đường đứt nét")
    p_hist.add_argument("--bins", type=int, default=20, help="Số khoảng histogram (mặc định 20)")
    p_hist.add_argument("--title", default=None, help="Tiêu đề hình")
    p_hist.add_argument("--dpi", type=int, default=200, help="Độ phân giải ảnh đầu ra (mặc định 200)")

    args = parser.parse_args(argv)
    try:
        if args.command == "curves":
            return _cmd_curves(args)
        return _cmd_hist(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
