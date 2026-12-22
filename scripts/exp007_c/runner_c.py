"""Trình điều phối huấn luyện an toàn cho phần C (feature 007: C1–C12) dùng chung Local & Kaggle.

Tính năng phòng vệ:
- Ghi nhận thông tin phần cứng & phiên bản thư viện vào thư mục runs.
- Kiểm tra toàn vẹn checkpoint (.pt): cấu trúc dict, khớp global_step với tên file, khớp config thí nghiệm;
  tự cách ly file hỏng (.corrupt) và lùi về checkpoint hợp lệ gần nhất.
- Cắt sạch dòng thừa trong progress.csv / evals.csv trước khi resume (có file backup .bak) và ghi resume_history.json.
- Kiểm tra tính hợp lệ của ket-qua-thu-<MÃ>.json (20 lượt, seed 2026, flag_rate trong [0, 1]) trước khi skip.
- Khôi phục xuyên phiên Kaggle từ /kaggle/input (hỗ trợ cả thư mục mount trực tiếp lẫn file .zip).
- Đóng gói ZIP an toàn ngay sau mỗi mã (trước khi gọi summarize_c.py) và hỗ trợ giới hạn thời gian mềm (--max-hours).
- Hỗ trợ --smoke-test (chạy thật 16 env Mario + CUDA + ffmpeg + save/resume + đo SPS/ETA).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

OVERRIDES: dict[str, str] = {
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

LEVEL = "1-1"
SEED = 1
TOTAL_STEPS = 3_000_000
GAMMA = 0.9
FINAL_STEP = 3_002_368
FINAL_TAG = f"step_{FINAL_STEP:09d}.pt"
CKPT_RE = re.compile(r"^step_(\d+)\.pt$")
REQUIRED_CKPT_KEYS = {"model", "optimizer", "global_step", "config"}


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _subproc_env(repo_root: Path) -> dict[str, str]:
    return dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(repo_root))


def _get_nested(mapping: dict[str, Any], dotted_key: str) -> Any:
    cur: Any = mapping
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _values_match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, (int, float)):
        try:
            return math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-9)
        except (TypeError, ValueError):
            return False
    return actual == expected


def _flatten_dict(d: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, key))
        else:
            items.append((key, v))
    return items


def log_hardware_info(runs_root: Path, filename: str, torch_threads: int) -> Path:
    import gymnasium
    import numpy
    import torch

    cpu_model = platform.processor() or platform.machine() or "unknown"
    proc_cpu = Path("/proc/cpuinfo")
    if proc_cpu.exists():
        for line in proc_cpu.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    ram_gb: float | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                ram_gb = int(line.split()[1]) / (1024 ** 2)
                break

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (NO CUDA)"
    lines = [
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"os: {platform.platform()}",
        f"cpu: {cpu_model} ({os.cpu_count()} logical cores/vCPU)",
    ]
    if ram_gb is not None:
        lines.append(f"ram_gb: {ram_gb:.1f}")
    lines += [
        f"gpu: {gpu_name}",
        f"python: {platform.python_version()}",
        f"torch: {torch.__version__}",
        f"numpy: {numpy.__version__}",
        f"gymnasium: {gymnasium.__version__}",
        f"torch_threads: {torch_threads}",
    ]
    runs_root.mkdir(parents=True, exist_ok=True)
    out = runs_root / filename
    text = "\n".join(lines) + "\n"
    out.write_text(text, encoding="utf-8")
    print(text, flush=True)
    return out


def validate_checkpoint(
    ckpt_path: Path,
    override: str,
    expected_level: str = LEVEL,
    expected_seed: int = SEED,
    expected_total: int = TOTAL_STEPS,
    expected_gamma: float = GAMMA,
) -> tuple[bool, int, str]:
    """Kiểm tra toàn vẹn checkpoint .pt: đọc được, đủ khóa, khớp global_step và config."""
    import torch

    m = CKPT_RE.match(ckpt_path.name)
    if not m:
        return False, 0, f"tên file không đúng mẫu step_*.pt: {ckpt_path.name}"
    name_step = int(m.group(1))

    if not ckpt_path.exists() or ckpt_path.stat().st_size == 0:
        return False, 0, "file rỗng hoặc không tồn tại"

    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001
        return False, 0, f"không load được bằng torch.load: {exc}"

    if not isinstance(ck, dict):
        return False, 0, "checkpoint không phải dict"
    missing = REQUIRED_CKPT_KEYS - set(ck.keys())
    if missing:
        return False, 0, f"thiếu khóa bắt buộc: {sorted(missing)}"

    if not isinstance(ck["model"], dict) or len(ck["model"]) == 0:
        return False, 0, "state_dict model rỗng hoặc không phải dict"
    if not isinstance(ck["optimizer"], dict) or len(ck["optimizer"]) == 0:
        return False, 0, "state_dict optimizer rỗng hoặc không phải dict"

    try:
        ck_step = int(ck["global_step"])
    except (TypeError, ValueError):
        return False, 0, f"global_step không hợp lệ: {ck['global_step']!r}"
    if ck_step != name_step:
        return False, 0, f"global_step={ck_step} lệch với tên file={name_step}"

    cfg = ck["config"]
    if not isinstance(cfg, dict):
        return False, 0, "config trong checkpoint không phải dict"

    if cfg.get("level") != expected_level:
        return False, 0, f"level={cfg.get('level')!r} != {expected_level!r}"
    if not _values_match(cfg.get("seed"), expected_seed):
        return False, 0, f"seed={cfg.get('seed')!r} != {expected_seed}"
    if not _values_match(_get_nested(cfg, "algo.total_steps"), expected_total):
        return False, 0, f"algo.total_steps={_get_nested(cfg, 'algo.total_steps')!r} != {expected_total}"
    if not _values_match(_get_nested(cfg, "algo.gamma"), expected_gamma):
        return False, 0, f"algo.gamma={_get_nested(cfg, 'algo.gamma')!r} != {expected_gamma}"

    expected_override = OmegaConf.to_container(OmegaConf.from_dotlist([override]), resolve=True)
    if isinstance(expected_override, dict):
        for k, v in _flatten_dict(expected_override):
            actual = _get_nested(cfg, k)
            if not _values_match(actual, v):
                return False, 0, f"lệch override {k}: thực tế {actual!r} != mong đợi {v!r}"

    return True, ck_step, "ok"


def find_valid_checkpoint(ckpt_dir: Path, override: str, quarantine: bool = True) -> tuple[Path | None, int]:
    """Trả về checkpoint hợp lệ mới nhất; tự cách ly file hỏng sang .corrupt nếu quarantine=True."""
    if not ckpt_dir.exists():
        return None, 0

    candidates: list[tuple[int, Path]] = []
    for p in ckpt_dir.glob("step_*.pt"):
        m = CKPT_RE.match(p.name)
        if m:
            candidates.append((int(m.group(1)), p))
    candidates.sort(key=lambda item: item[0], reverse=True)

    for _, p in candidates:
        ok, step, reason = validate_checkpoint(p, override)
        if ok:
            return p, step
        print(f"[WARN] Checkpoint hỏng {p.name}: {reason}", flush=True)
        if quarantine:
            dest = p.with_name(f"{p.name}.corrupt")
            if dest.exists():
                dest = p.with_name(f"{p.name}.{_now_tag()}.corrupt")
            p.rename(dest)
            print(f"[QUARANTINE] Đã đổi tên sang {dest.name}", flush=True)
    return None, 0


def truncate_csv_to_step(csv_path: Path, max_step: int) -> int:
    """Giữ chuỗi global_step tăng nghiêm ngặt với step <= max_step; sao lưu bản gốc nếu có dòng bị cắt."""
    if not csv_path.exists():
        return 0

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if not fieldnames:
            return 0
        all_rows = list(reader)

    timeline: list[tuple[int, dict[str, str]]] = []
    for row in all_rows:
        try:
            step = int(float(row["global_step"]))
        except (KeyError, ValueError, TypeError):
            continue
        if step > max_step:
            continue
        while timeline and step <= timeline[-1][0]:
            timeline.pop()
        timeline.append((step, row))

    kept = [r for _, r in timeline]
    removed = len(all_rows) - len(kept)
    if removed == 0:
        return 0

    bak = csv_path.with_name(f"{csv_path.stem}.bak.{_now_tag()}.csv")
    shutil.copy2(csv_path, bak)

    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)
    tmp.replace(csv_path)
    print(f"[TRIM] {csv_path.name}: cắt {removed} dòng thừa/trùng (giữ <= {max_step}), backup -> {bak.name}", flush=True)
    return removed


def record_resume(
    run_dir: Path,
    resumed_from: Path,
    ckpt_step: int,
    trimmed_progress: int,
    trimmed_evals: int,
) -> None:
    hist_path = run_dir / "resume_history.json"
    entries: list[dict[str, Any]] = []
    if hist_path.exists():
        try:
            data = json.loads(hist_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                entries = data
        except (OSError, json.JSONDecodeError):
            entries = []
    entries.append(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "resumed_from": resumed_from.name,
            "ckpt_step": ckpt_step,
            "trimmed_progress_rows": trimmed_progress,
            "trimmed_eval_rows": trimmed_evals,
        }
    )
    hist_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def validate_eval_json(eval_path: Path) -> bool:
    if not eval_path.exists():
        return False
    try:
        data = json.loads(eval_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    try:
        level = data["level"]
        global_step = int(data["global_step"])
        episodes = int(data["episodes"])
        seed = int(data["seed"])
        rate = float(data["flag_rate"])
        x_pos = data["x_pos"]
    except (KeyError, ValueError, TypeError):
        return False
    return (
        level == LEVEL
        and global_step == FINAL_STEP
        and episodes == 20
        and seed == 2026
        and isinstance(x_pos, list)
        and len(x_pos) == 20
        and 0.0 <= rate <= 1.0
    )


def _best_ckpt_step(ckpt_dir: Path, override: str) -> int:
    _, step = find_valid_checkpoint(ckpt_dir, override, quarantine=False)
    return step


def _copy_if_better_run_dir(src_run_dir: Path, dst_run_dir: Path, code: str, override: str) -> bool:
    src_ckpt, src_step = find_valid_checkpoint(src_run_dir / "checkpoints", override, quarantine=False)
    if src_ckpt is None:
        return False
    dst_step = _best_ckpt_step(dst_run_dir / "checkpoints", override)
    if dst_step >= src_step:
        return False

    (dst_run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    for name in ("config.yaml", "progress.csv", "evals.csv", "resume_history.json",
                 f"ket-qua-thu-{code}.json", f"eval-20ep-{code}.mp4"):
        sp = src_run_dir / name
        if sp.exists():
            shutil.copy2(sp, dst_run_dir / name)

    shutil.copy2(src_ckpt, dst_run_dir / "checkpoints" / src_ckpt.name)
    src_vids = src_run_dir / "videos"
    if src_vids.exists():
        dst_vids = dst_run_dir / "videos"
        dst_vids.mkdir(parents=True, exist_ok=True)
        for vf in src_vids.glob("*.mp4"):
            shutil.copy2(vf, dst_vids / vf.name)

    print(f"[RESTORE] {code}: khôi phục checkpoint {src_ckpt.name} từ thư mục {src_run_dir}", flush=True)
    return True


def _restore_from_zip(zip_path: Path, runs_root: Path, codes: list[str]) -> None:
    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except (OSError, zipfile.BadZipFile):
        return

    with zf:
        names = [n.replace("\\", "/") for n in zf.namelist()]
        for code in codes:
            override = OVERRIDES[code]
            marker = f"1-1/thu-{code}-s1/"
            matched = [n for n in names if marker in n and not n.endswith("/")]
            if not matched:
                continue
            with tempfile.TemporaryDirectory() as tmp:
                tmp_root = Path(tmp)
                extracted_run = tmp_root / "1-1" / f"thu-{code}-s1"
                for member in matched:
                    rel_after = member.split(marker, 1)[1]
                    if ".." in Path(rel_after).parts:
                        continue
                    target = extracted_run / rel_after
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                _copy_if_better_run_dir(extracted_run, runs_root / "1-1" / f"thu-{code}-s1", code, override)


def restore_from_inputs(input_root: Path, runs_root: Path, codes: list[str]) -> None:
    """Quét toàn bộ thư mục và tệp .zip trong input_root (vd. /kaggle/input) để khôi phục checkpoint mới nhất."""
    if not input_root.exists():
        return
    print(f"[RESTORE] Đang quét {input_root} tìm checkpoint cũ cho {codes} ...", flush=True)

    for code in codes:
        override = OVERRIDES[code]
        target_name = f"thu-{code}-s1"
        for candidate in sorted(input_root.rglob(target_name)):
            if candidate.is_dir() and candidate.parent.name == "1-1":
                _copy_if_better_run_dir(candidate, runs_root / "1-1" / target_name, code, override)

    for zp in sorted(input_root.rglob("*.zip")):
        _restore_from_zip(zp, runs_root, codes)


def update_zip(zip_out: Path, runs_root: Path, codes: list[str], hw_file: Path | None) -> Path:
    """Đóng gói ZIP nguyên tử sau mỗi mã: mã xong thì giữ step_003002368.pt, mã dở thì giữ checkpoint mới nhất."""
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_out.with_suffix(".zip.tmp")

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if hw_file is not None and hw_file.exists():
            zf.write(hw_file, hw_file.relative_to(runs_root))
        for code in codes:
            override = OVERRIDES[code]
            run_dir = runs_root / "1-1" / f"thu-{code}-s1"
            if not run_dir.exists():
                continue
            for name in ("config.yaml", "progress.csv", "evals.csv", "resume_history.json",
                         f"ket-qua-thu-{code}.json", f"eval-20ep-{code}.mp4"):
                p = run_dir / name
                if p.exists():
                    zf.write(p, p.relative_to(runs_root))
            videos_dir = run_dir / "videos"
            if videos_dir.exists():
                for vf in sorted(videos_dir.glob("*.mp4")):
                    zf.write(vf, vf.relative_to(runs_root))
            best_ckpt, _ = find_valid_checkpoint(run_dir / "checkpoints", override, quarantine=False)
            if best_ckpt is not None:
                zf.write(best_ckpt, best_ckpt.relative_to(runs_root))

    tmp_zip.replace(zip_out)
    size_mb = zip_out.stat().st_size / (1024 ** 2)
    print(f"[ZIP] Đã cập nhật {zip_out} ({size_mb:.1f} MB)", flush=True)
    return zip_out


def run_smoke_test(repo_root: Path, torch_threads: int, num_codes: int, is_kaggle: bool) -> float:
    """Chạy thử đầu-cuối 8.192 bước thật trên Mario CUDA + checkpoint + cắt CSV + resume + evaluate + video."""
    print("[SMOKE] Bắt đầu smoke test đầu-cuối (16 env, 8.192 bước, save/resume/evaluate/video)...", flush=True)
    env = _subproc_env(repo_root)
    with tempfile.TemporaryDirectory(prefix="mario_smoke_") as tmp:
        run_dir = Path(tmp) / "smoke"
        common = [
            sys.executable, "-m", "mario_ppo.train",
            f"run_dir={run_dir}",
            "level=1-1",
            "seed=1",
            "algo.num_envs=16",
            "algo.num_steps=256",
            "algo.total_steps=8192",
            "algo.gamma=0.9",
            "checkpoint_every=4096",
            "eval_episodes=1",
            "eval_max_steps=20",
            "video=true",
            f"torch_threads={torch_threads}",
            "device=cuda",
        ]
        subprocess.check_call(common, cwd=repo_root, env=env)
        ckpt1 = run_dir / "checkpoints" / "step_000004096.pt"
        ok, step, reason = validate_checkpoint(
            ckpt1, "algo.gamma=0.9", expected_level="1-1", expected_total=8192, expected_gamma=0.9
        )
        if not ok or step != 4096:
            raise RuntimeError(f"Smoke checkpoint 4096 không hợp lệ: {reason}")

        prog = run_dir / "progress.csv"
        trim = truncate_csv_to_step(prog, 4096)
        if trim < 1:
            raise RuntimeError("Smoke test: truncate_csv_to_step không cắt dòng bước 8192 như mong đợi")

        subprocess.check_call(common + [f"resume={ckpt1}"], cwd=repo_root, env=env)
        with prog.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        sps = float(rows[-1]["sps"]) if rows else 0.0

    eta_h = (num_codes * TOTAL_STEPS) / max(sps, 1.0) / 3600.0
    print(f"[SMOKE OK] SPS đo nhanh: {sps:.1f} | ETA dự kiến cho {num_codes} mã × 3M bước: {eta_h:.2f} giờ", flush=True)
    if is_kaggle and sps < 175.0:
        print(
            f"[WARN] SPS={sps:.1f} < 175: có nguy cơ vượt trần 12 giờ nếu chạy đủ {num_codes} mã trong 1 phiên. "
            "Script sẽ tự lưu checkpoint và đóng gói ZIP trước hạn --max-hours.",
            flush=True,
        )
    return sps


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codes", nargs="+", required=True, help="Danh sách mã cần chạy (vd. C1 C2 ...)")
    parser.add_argument("--runs-root", default="runs", help="Thư mục gốc lưu 1-1/thu-C*-s1")
    parser.add_argument("--torch-threads", type=int, default=4, help="Số luồng CPU của PyTorch")
    parser.add_argument("--hw-file", default="hardware_info.txt", help="Tên file lưu cấu hình máy")
    parser.add_argument("--restore-from", default=None, help="Thư mục quét checkpoint cũ (vd. /kaggle/input)")
    parser.add_argument("--zip-out", default=None, help="Đường dẫn ZIP tự cập nhật sau mỗi mã")
    parser.add_argument("--max-hours", type=float, default=None, help="Giới hạn giờ mềm trước khi dừng êm & đóng gói")
    parser.add_argument("--smoke-test", action="store_true", help="Chạy smoke test đầu-cuối trước khi train dài")
    parser.add_argument("--skip-hw-log", action="store_true", help="Bỏ qua ghi hardware_info")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    runs_root = Path(args.runs_root)
    codes = [c.strip().upper() for c in args.codes]
    for c in codes:
        if c not in OVERRIDES:
            raise ValueError(f"Mã không hợp lệ: {c!r} (chỉ chấp nhận C1..C12)")

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch không thấy GPU CUDA! Trên local chạy: "
            "uv pip install torch --index-url https://download.pytorch.org/whl/cu128; "
            "trên Kaggle bật Settings -> Accelerator -> GPU."
        )

    hw_path: Path | None = None
    if not args.skip_hw_log:
        hw_path = log_hardware_info(runs_root, args.hw_file, args.torch_threads)
    else:
        cand = runs_root / args.hw_file
        hw_path = cand if cand.exists() else None

    is_kaggle = args.restore_from is not None and "kaggle" in str(args.restore_from).lower()
    if args.smoke_test:
        run_smoke_test(repo_root, args.torch_threads, len(codes), is_kaggle=is_kaggle)

    if args.restore_from:
        restore_from_inputs(Path(args.restore_from), runs_root, codes)

    zip_out = Path(args.zip_out) if args.zip_out else None
    env = _subproc_env(repo_root)
    t_session_start = time.monotonic()
    deadline = (t_session_start + args.max_hours * 3600.0) if args.max_hours else None
    stopped_early = False

    for code in codes:
        override = OVERRIDES[code]
        run_dir = runs_root / LEVEL / f"thu-{code}-s1"
        ckpt_dir = run_dir / "checkpoints"
        final_ckpt = ckpt_dir / FINAL_TAG
        eval_json = run_dir / f"ket-qua-thu-{code}.json"
        eval_video = run_dir / f"eval-20ep-{code}.mp4"

        print(f"\n================ {code} ({override}) ================", flush=True)
        t0 = time.perf_counter()

        best_ckpt, best_step = find_valid_checkpoint(ckpt_dir, override, quarantine=True)
        if best_ckpt is not None and best_step >= FINAL_STEP and best_ckpt.name == FINAL_TAG:
            print(f"[SKIP] Checkpoint cuối hợp lệ đã có: {final_ckpt}", flush=True)
        else:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 120.0:
                    print(f"[TIME] Còn {remaining:.0f}s (< 120s), dừng êm trước khi bắt đầu {code}.", flush=True)
                    stopped_early = True
                    break
            else:
                remaining = None

            cmd = [
                sys.executable, "-m", "mario_ppo.train",
                f"run_dir={run_dir}",
                f"level={LEVEL}",
                f"seed={SEED}",
                f"algo.total_steps={TOTAL_STEPS}",
                f"algo.gamma={GAMMA}",
                f"torch_threads={args.torch_threads}",
                "device=cuda",
                override,
            ]
            if best_ckpt is not None:
                trim_p = truncate_csv_to_step(run_dir / "progress.csv", best_step)
                trim_e = truncate_csv_to_step(run_dir / "evals.csv", best_step)
                record_resume(run_dir, best_ckpt, best_step, trim_p, trim_e)
                print(f"[RESUME] Tiếp tục từ {best_ckpt} (step={best_step})", flush=True)
                cmd.append(f"resume={best_ckpt}")
            else:
                for stale in ("progress.csv", "evals.csv"):
                    sp = run_dir / stale
                    if sp.exists():
                        sp.unlink()
                        print(f"[CLEAN] Xóa {sp.name} cũ dở dang trước 500k", flush=True)

            try:
                proc = subprocess.run(cmd, cwd=repo_root, env=env, timeout=remaining, check=False)
                if proc.returncode != 0:
                    if zip_out is not None:
                        update_zip(zip_out, runs_root, codes, hw_path)
                    raise RuntimeError(f"Huấn luyện {code} thất bại (exit code {proc.returncode})")
            except subprocess.TimeoutExpired:
                print(f"[TIME] Đã chạm giới hạn mềm --max-hours={args.max_hours}h khi đang chạy {code}.", flush=True)
                find_valid_checkpoint(ckpt_dir, override, quarantine=True)
                stopped_early = True
                if zip_out is not None:
                    update_zip(zip_out, runs_root, codes, hw_path)
                break

        ok_final, final_step_ok, reason = validate_checkpoint(final_ckpt, override)
        if not ok_final or final_step_ok != FINAL_STEP:
            if zip_out is not None:
                update_zip(zip_out, runs_root, codes, hw_path)
            raise RuntimeError(f"Checkpoint cuối {final_ckpt} không hợp lệ: {reason}")

        if validate_eval_json(eval_json):
            print(f"[SKIP] JSON đánh giá hợp lệ đã có: {eval_json}", flush=True)
        else:
            if eval_json.exists():
                print(f"[WARN] JSON đánh giá hỏng {eval_json}, sẽ xóa và chạy lại evaluate.py", flush=True)
                eval_json.unlink()
            print(f"[EVAL] Đánh giá 20 lượt cho {code} ...", flush=True)
            subprocess.check_call(
                [
                    sys.executable, "-m", "mario_ppo.evaluate",
                    "--ckpt", str(final_ckpt),
                    "--level", LEVEL,
                    "--episodes", "20",
                    "--seed", "2026",
                    "--out", str(eval_json),
                    "--video", str(eval_video),
                ],
                cwd=repo_root,
                env=env,
            )
            if not validate_eval_json(eval_json):
                raise RuntimeError(f"File đánh giá sinh ra không hợp lệ: {eval_json}")

        if zip_out is not None:
            update_zip(zip_out, runs_root, codes, hw_path)
        print(f"[DONE] {code} xong sau {(time.perf_counter() - t0) / 60:.1f} phút", flush=True)

    if zip_out is not None and not zip_out.exists():
        update_zip(zip_out, runs_root, codes, hw_path)

    summarize_script = repo_root / "scripts" / "exp007_c" / "summarize_c.py"
    if summarize_script.exists():
        print("\n================ BẢNG TỔNG KẾT ================", flush=True)
        try:
            subprocess.check_call(
                [sys.executable, str(summarize_script), "--runs-root", str(runs_root), "--codes", *codes],
                cwd=repo_root,
                env=env,
            )
        except subprocess.CalledProcessError as exc:
            print(f"[WARN] Tổng hợp thất bại (exit {exc.returncode}), nhưng kết quả & ZIP vẫn an toàn.", flush=True)
    else:
        print(f"[WARN] Không tìm thấy {summarize_script}, bỏ qua bước in bảng tổng kết.", flush=True)

    if stopped_early:
        print("\n[INFO] Đã dừng êm theo --max-hours. Tải ZIP Output về và gắn vào Input phiên sau để resume.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
