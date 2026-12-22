"""Tổng hợp kết quả thí nghiệm phần C (feature 007: C1–C12) theo Luật 4 & 5 trong docs/THU_NGHIEM_MANG.md."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

OVERRIDES = {
    "C1": "algo.clip_coef=0.1",
    "C2": "algo.clip_coef=0.3",
    "C3": "algo.ent_coef=0.0",
    "C4": "algo.ent_coef=0.05",
    "C5": "algo.vf_coef=0.5",
    "C6": "algo.update_epochs=8",
    "C7": "algo.num_minibatches=4",
    "C8": "algo.gae_lambda=1.0",
    "C9": "algo.norm_adv=false",
    "C10": "algo.anneal_lr=false",
    "C11": "algo.clip_vloss=true",
    "C12": "env.normalize_reward=false",
}

TARGET_STEPS = 3_000_000
LOW_CLEAR = 950_000
HIGH_CLEAR = 1_710_000


def fmt_step(step: int | None, finished: bool) -> str:
    if step is None:
        return "> 3M" if finished else "—"
    return f"{step / 1_000_000:.3f}M"


def read_progress(csv_path: Path) -> tuple[int | None, int | None, float | None, int, bool]:
    """Đọc progress.csv đã khử trùng rollback (giữ chuỗi global_step tăng nghiêm ngặt cuối cùng)."""
    if not csv_path.exists():
        return None, None, None, 0, False

    timeline: list[tuple[int, float, float]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                step = int(float(row["global_step"]))
                flag = float(row["flag_rate"])
                sps = float(row["sps"])
            except (KeyError, ValueError, TypeError):
                continue
            while timeline and step <= timeline[-1][0]:
                timeline.pop()
            timeline.append((step, flag, sps))

    if not timeline:
        return None, None, None, 0, False

    m05: int | None = None
    m09: int | None = None
    for step, flag, _ in timeline:
        if m05 is None and flag >= 0.5:
            m05 = step
        if m09 is None and flag >= 0.9:
            m09 = step

    last_step, _, last_sps = timeline[-1]
    return m05, m09, last_sps, last_step, last_step >= TARGET_STEPS


def find_eval_json(run_dir: Path, root_dir: Path, code: str) -> Path | None:
    candidates = [
        run_dir / f"ket-qua-thu-{code}.json",
        root_dir / f"ket-qua-thu-{code}.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def parse_eval_json(eval_path: Path) -> tuple[bool, int | None, int | None, float | None]:
    """Kiểm tra tính hợp lệ của JSON evaluate (20 lượt, seed 2026, flag_rate trong [0, 1])."""
    try:
        data = json.loads(eval_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False, None, None, None
    if not isinstance(data, dict):
        return False, None, None, None
    try:
        level = data["level"]
        global_step = int(data["global_step"])
        episodes = int(data["episodes"])
        seed = int(data["seed"])
        rate = float(data["flag_rate"])
        x_pos = data["x_pos"]
    except (KeyError, ValueError, TypeError):
        return False, None, None, None
    if level != "1-1" or global_step != 3_002_368:
        return False, None, None, None
    if episodes != 20 or seed != 2026 or not isinstance(x_pos, list) or len(x_pos) != 20:
        return False, None, None, None
    if not (0.0 <= rate <= 1.0):
        return False, None, None, None
    wins = round(rate * episodes)
    return True, wins, episodes, rate


def classify(m09: int | None, finished: bool, wins: int | None) -> str:
    if not finished:
        return "Đang chạy / chưa xong"
    if m09 is None or m09 < LOW_CLEAR or m09 > HIGH_CLEAR:
        return "Khác rõ"
    if wins is not None and wins < 18:
        return "Khác rõ (sụp cuối)"
    return "Chưa phân biệt được (1 seed)"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", default="runs", help="Thư mục gốc chứa 1-1/thu-C*-s1")
    parser.add_argument("--codes", nargs="*", default=list(OVERRIDES.keys()), help="Danh sách mã cần tổng hợp")
    args = parser.parse_args(argv)

    runs_root = Path(args.runs_root)
    repo_root = Path(".")

    print("| Mã | Phần đổi | Bước cuối | Mốc 0,5 | Mốc 0,9 | 20 lượt | SPS | Kết luận (Luật 5) |")
    print("|---|---|---|---|---|---|---|---|")

    for code in args.codes:
        override = OVERRIDES.get(code, "?")
        run_dir = runs_root / "1-1" / f"thu-{code}-s1"
        progress_csv = run_dir / "progress.csv"
        if not progress_csv.exists():
            print(f"| {code} | `{override}` | — | — | — | — | — | Chưa chạy |")
            continue

        m05, m09, sps, last_step, finished = read_progress(progress_csv)
        eval_path = find_eval_json(run_dir, repo_root, code)
        eval_str = "—"
        wins: int | None = None
        if eval_path is not None:
            ok, w, eps, rate = parse_eval_json(eval_path)
            if ok and w is not None and eps is not None and rate is not None:
                wins = w
                eval_str = f"{w}/{eps} ({rate:.2f})"
            else:
                eval_str = "JSON lỗi"

        sps_str = f"{sps:.1f}" if sps is not None else "—"
        verdict = classify(m09, finished, wins)
        print(
            f"| {code} | `{override}` | {last_step / 1_000_000:.2f}M | "
            f"{fmt_step(m05, finished)} | {fmt_step(m09, finished)} | "
            f"{eval_str} | {sps_str} | {verdict} |"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
