"""Tests cho mario_ppo/plot.py (feature 004 - US3: script vẽ đường cong học và histogram vị trí x)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mario_ppo.plot import (
    METRICS,
    REQUIRED_PROGRESS_COLS,
    aggregate_seeds,
    first_step_at_threshold,
    load_eval_json,
    load_progress,
    plot_curves,
    plot_x_hist,
)


def _write_progress_csv(path: Path, rows: list[dict], fieldnames=None):
    fieldnames = fieldnames or list(REQUIRED_PROGRESS_COLS)
    lines = [",".join(fieldnames)]
    for r in rows:
        lines.append(",".join(str(r[c]) for c in fieldnames))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sample_rows(offset: float = 0.0, steps=(4096, 8192, 12288, 16384)):
    rows = []
    for idx, s in enumerate(steps):
        rows.append(
            {
                "global_step": s,
                "ep_return": 10.0 + idx * 5.0 + offset,
                "x_pos": 500.0 + idx * 600.0 + offset * 10,
                "flag_rate": min(1.0, idx * 0.35 + offset * 0.05),
                "entropy": max(0.1, 1.9 - idx * 0.3),
                "approx_kl": 0.01 + idx * 0.001,
                "clipfrac": 0.1 - idx * 0.01,
            }
        )
    return rows


# 1. Đọc progress.csv hợp lệ (kể cả NaN, thứ tự đảo, dòng trùng step)
def test_load_progress_valid_handles_nan_and_dedup(tmp_path):
    csv_path = tmp_path / "progress.csv"
    rows = [
        {
            "global_step": 8192,
            "ep_return": 15.0,
            "x_pos": 600.0,
            "flag_rate": 0.2,
            "entropy": 1.8,
            "approx_kl": 0.01,
            "clipfrac": 0.08,
        },
        {
            "global_step": 4096,
            "ep_return": "nan",
            "x_pos": "nan",
            "flag_rate": "nan",
            "entropy": 1.9,
            "approx_kl": 0.008,
            "clipfrac": 0.1,
        },
        # Dòng trùng step 8192 (như khi resume): giữ dòng sau
        {
            "global_step": 8192,
            "ep_return": 18.0,
            "x_pos": 650.0,
            "flag_rate": 0.25,
            "entropy": 1.75,
            "approx_kl": 0.012,
            "clipfrac": 0.09,
        },
    ]
    _write_progress_csv(csv_path, rows)

    data = load_progress(csv_path)
    assert np.array_equal(data["global_step"], np.array([4096.0, 8192.0]))
    assert np.isnan(data["ep_return"][0])
    assert data["ep_return"][1] == pytest.approx(18.0)
    assert data["x_pos"][1] == pytest.approx(650.0)
    assert data["flag_rate"][1] == pytest.approx(0.25)
    for col in METRICS:
        assert len(data[col]) == 2


# 2. Lỗi tệp progress.csv không tồn tại
def test_load_progress_missing_file(tmp_path):
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="does_not_exist.csv"):
        load_progress(missing)


# 3. Lỗi tệp progress.csv rỗng hoặc chỉ có header
@pytest.mark.parametrize("content", ["", "global_step,ep_return,x_pos,flag_rate,entropy,approx_kl,clipfrac\n"])
def test_load_progress_empty_or_header_only(tmp_path, content):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="empty.csv"):
        load_progress(csv_path)


# 4. Lỗi thiếu cột bắt buộc ghi rõ tên tệp và tên cột
def test_load_progress_missing_columns(tmp_path):
    csv_path = tmp_path / "bad_cols.csv"
    cols = ["global_step", "ep_return", "x_pos", "flag_rate", "entropy"]  # thiếu approx_kl, clipfrac
    _write_progress_csv(
        csv_path,
        [{"global_step": 4096, "ep_return": 10, "x_pos": 500, "flag_rate": 0.0, "entropy": 1.9}],
        fieldnames=cols,
    )
    with pytest.raises(ValueError) as exc:
        load_progress(csv_path)
    msg = str(exc.value)
    assert "bad_cols.csv" in msg
    assert "approx_kl" in msg
    assert "clipfrac" in msg


# 5. Gộp nhiều seed cùng lưới bước
def test_aggregate_seeds_aligned_steps(tmp_path):
    p1, p2 = tmp_path / "s1.csv", tmp_path / "s2.csv"
    _write_progress_csv(p1, _sample_rows(offset=0.0))
    _write_progress_csv(p2, _sample_rows(offset=2.0))

    r1, r2 = load_progress(p1), load_progress(p2)
    agg = aggregate_seeds([r1, r2])

    assert agg["n_seeds"] == 2
    assert np.array_equal(agg["global_step"], r1["global_step"])
    assert np.allclose(agg["ep_return_mean"], r1["ep_return"] + 1.0)
    assert np.allclose(agg["ep_return_min"], r1["ep_return"])
    assert np.allclose(agg["ep_return_max"], r2["ep_return"])
    for m in METRICS:
        assert np.all(agg[f"{m}_min"] <= agg[f"{m}_mean"] + 1e-12)
        assert np.all(agg[f"{m}_mean"] <= agg[f"{m}_max"] + 1e-12)


# 6. Gộp nhiều seed lệch bước nhẹ + danh sách rỗng
def test_aggregate_seeds_misaligned_and_empty(tmp_path):
    with pytest.raises(ValueError):
        aggregate_seeds([])

    p1, p2 = tmp_path / "s1.csv", tmp_path / "s2.csv"
    _write_progress_csv(p1, _sample_rows(offset=0.0, steps=(4096, 8192, 12288, 16384)))
    _write_progress_csv(p2, _sample_rows(offset=2.0, steps=(4096, 10240, 16384)))

    agg = aggregate_seeds([load_progress(p1), load_progress(p2)])
    assert agg["global_step"][0] == 4096.0
    assert agg["global_step"][-1] == 16384.0
    for m in METRICS:
        assert np.all(agg[f"{m}_min"] <= agg[f"{m}_mean"] + 1e-12)
        assert np.all(agg[f"{m}_mean"] <= agg[f"{m}_max"] + 1e-12)


# 7. Tính bước đầu tiên đạt ngưỡng flag_rate
def test_first_step_at_threshold(tmp_path):
    p = tmp_path / "run.csv"
    rows = _sample_rows(offset=0.0, steps=(4096, 8192, 12288, 16384))
    rows[0]["flag_rate"] = "nan"
    rows[1]["flag_rate"] = 0.45
    rows[2]["flag_rate"] = 0.55
    rows[3]["flag_rate"] = 0.92
    _write_progress_csv(p, rows)

    run = load_progress(p)
    assert first_step_at_threshold(run, "flag_rate", 0.5) == 12288
    assert first_step_at_threshold(run, "flag_rate", 0.9) == 16384
    assert first_step_at_threshold(run, "flag_rate", 0.99) is None


# 8. Đọc JSON của evaluate.py hợp lệ và các trường hợp lỗi
def test_load_eval_json_valid_and_errors(tmp_path):
    ok = tmp_path / "eval_ok.json"
    ok.write_text(
        json.dumps({"level": "1-1", "flag_rate": 0.9, "mean_x_pos": 3000.0, "x_pos": [3161, 1525, 3161]}),
        encoding="utf-8",
    )
    ev = load_eval_json(ok)
    assert ev["level"] == "1-1"
    assert ev["flag_rate"] == pytest.approx(0.9)
    assert np.array_equal(ev["x_pos"], np.array([3161.0, 1525.0, 3161.0]))

    with pytest.raises(FileNotFoundError, match="missing.json"):
        load_eval_json(tmp_path / "missing.json")

    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty.json"):
        load_eval_json(empty)

    no_x = tmp_path / "no_x.json"
    no_x.write_text(json.dumps({"level": "1-1", "flag_rate": 1.0}), encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_eval_json(no_x)
    assert "no_x.json" in str(exc.value)
    assert "x_pos" in str(exc.value)


# 9. Vẽ plot_curves (đơn lẻ + gộp seed) và plot_x_hist headless ra PNG
def test_plot_curves_and_hist_headless(tmp_path):
    p1, p2 = tmp_path / "s1.csv", tmp_path / "s2.csv"
    _write_progress_csv(p1, _sample_rows(offset=0.0))
    _write_progress_csv(p2, _sample_rows(offset=2.0))
    r1, r2 = load_progress(p1), load_progress(p2)
    agg = aggregate_seeds([r1, r2])

    out_curves = tmp_path / "sub" / "curves.png"
    res_curves = plot_curves([("R01", r1), ("gamma=0.9 (2 seeds)", agg)], out_curves, title="Test Curves", smooth=2)
    assert res_curves == out_curves
    assert out_curves.exists() and out_curves.stat().st_size > 1000

    ev_path = tmp_path / "eval.json"
    ev_path.write_text(json.dumps({"level": "1-1", "flag_rate": 0.95, "x_pos": [3161] * 19 + [1525]}), encoding="utf-8")
    ev = load_eval_json(ev_path)

    out_hist = tmp_path / "sub" / "hist.png"
    res_hist = plot_x_hist([("R01 5M", ev)], out_hist, flag_x=3161, title="Test Hist")
    assert res_hist == out_hist
    assert out_hist.exists() and out_hist.stat().st_size > 1000

    # Không truyền flag_x, level không rõ vẫn chạy bình thường
    ev_unknown = {"level": "9-9", "flag_rate": 0.5, "x_pos": np.array([500.0, 1200.0, 2000.0])}
    out_hist2 = tmp_path / "hist2.png"
    plot_x_hist([("Unknown", ev_unknown)], out_hist2)
    assert out_hist2.exists() and out_hist2.stat().st_size > 1000


# 10. Kiểm tra CLI `python -m mario_ppo.plot`
def test_cli_curves_and_hist(tmp_path):
    p1, p2 = tmp_path / "s1.csv", tmp_path / "s2.csv"
    _write_progress_csv(p1, _sample_rows(offset=0.0))
    _write_progress_csv(p2, _sample_rows(offset=1.5))

    out_curves = tmp_path / "cli_curves.png"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mario_ppo.plot",
            "curves",
            "--run",
            f"R01={p1}",
            "--group",
            f"gamma=0.9={p1},{p2}",
            "--out",
            str(out_curves),
            "--summary",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_curves.exists() and out_curves.stat().st_size > 1000

    ev_path = tmp_path / "eval.json"
    ev_path.write_text(json.dumps({"level": "1-1", "flag_rate": 1.0, "x_pos": [3161] * 20}), encoding="utf-8")
    out_hist = tmp_path / "cli_hist.png"
    proc_h = subprocess.run(
        [
            sys.executable,
            "-m",
            "mario_ppo.plot",
            "hist",
            "--eval",
            f"R01={ev_path}",
            "--out",
            str(out_hist),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_h.returncode == 0, proc_h.stderr
    assert out_hist.exists() and out_hist.stat().st_size > 1000

    # Lỗi thiếu cột trả mã lỗi != 0 và in thông báo rõ
    bad = tmp_path / "bad.csv"
    bad.write_text("global_step,ep_return\n4096,10.0\n", encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, "-m", "mario_ppo.plot", "curves", "--run", f"Bad={bad}", "--out", str(tmp_path / "x.png")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode != 0
    assert "bad.csv" in proc_bad.stderr
