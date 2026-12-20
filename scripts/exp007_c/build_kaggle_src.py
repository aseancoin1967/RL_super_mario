"""Đóng gói mã nguồn sạch thành dist/mario_ppo_kaggle_src.zip để đưa lên Kaggle Private Dataset."""

from __future__ import annotations

import zipfile
from pathlib import Path

INCLUDE_GLOBS = [
    "mario_ppo/*.py",
    "configs/*.yaml",
    "tests/*.py",
    "scripts/exp007_c/*.py",
    "pyproject.toml",
    "docs/THU_NGHIEM_MANG.md",
]

REQUIRED_ENTRIES = [
    "mario_ppo/train.py",
    "mario_ppo/evaluate.py",
    "mario_ppo/model.py",
    "mario_ppo/ppo.py",
    "configs/default.yaml",
    "scripts/exp007_c/runner_c.py",
    "scripts/exp007_c/summarize_c.py",
]


def build_zip(repo_root: Path, out_zip: Path) -> tuple[Path, int, float]:
    files: dict[str, Path] = {}
    for pattern in INCLUDE_GLOBS:
        for p in sorted(repo_root.glob(pattern)):
            if not p.is_file():
                continue
            rel = p.relative_to(repo_root).as_posix()
            if "__pycache__" in rel or rel.endswith((".pyc", ".pyo")):
                continue
            files[rel] = p

    missing = [req for req in REQUIRED_ENTRIES if req not in files]
    if missing:
        raise FileNotFoundError(f"Thiếu tệp bắt buộc khi đóng gói Kaggle src: {missing}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in sorted(files):
            zf.write(files[rel], rel)
    tmp_zip.replace(out_zip)

    size_kb = out_zip.stat().st_size / 1024.0
    return out_zip, len(files), size_kb


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    out_zip = repo_root / "dist" / "mario_ppo_kaggle_src.zip"
    path, count, size_kb = build_zip(repo_root, out_zip)
    print(f"[OK] Đã tạo {path} ({count} tệp, {size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
