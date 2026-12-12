"""Đóng gói và kiểm tra gói bài nộp `nhom-<số>.zip` (Mục 7 đề bài)."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from omegaconf import OmegaConf

FORBIDDEN_PARTS = (".venv/", "venv/", "__pycache__/", ".pytest_cache/", "local_notes/")
FORBIDDEN_SUFFIXES = (".pyc", ".pyo")
FORBIDDEN_EXACT = {".specify/feature.json", ".claude/settings.local.json"}


def _is_forbidden(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").removeprefix("./").lstrip("/")
    if norm in FORBIDDEN_EXACT:
        return True
    if any(part in norm for part in FORBIDDEN_PARTS):
        return True
    return norm.endswith(FORBIDDEN_SUFFIXES)


def count_pdf_pages(pdf_path: Path) -> int:
    """Count pages in a PDF file using standard-library parsing."""
    data = pdf_path.read_bytes()
    if not data.startswith(b"%PDF"):
        raise ValueError(f"Tệp không phải PDF hợp lệ: {pdf_path}")
    pages = re.findall(rb"/Type\s*/Page\b(?!s)", data)
    if pages:
        return len(pages)
    counts = [int(m) for m in re.findall(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", data, flags=re.S)]
    if counts:
        return max(counts)
    raise ValueError(f"Không đọc được số trang PDF: {pdf_path}")


def _git_bytes(repo_dir: Path, spec: str) -> bytes:
    proc = subprocess.run(
        ["git", "show", spec],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    return proc.stdout


def _git_committed_files(repo_dir: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    raw = proc.stdout.decode("utf-8")
    return sorted(p for p in raw.split("\0") if p and not _is_forbidden(p))


def _collect_manifest_files(cfg, repo_dir: Path, allow_partial: bool) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    missing: list[str] = []

    def _add(arc_rel: str, src_rel: str | None) -> None:
        if not src_rel:
            return
        src = (repo_dir / src_rel).resolve()
        if src.exists():
            items.append((arc_rel, src))
        else:
            missing.append(src_rel)

    for level, entry in (cfg.get("levels") or {}).items():
        _add(f"results/{level}/config.yaml", entry.get("config"))
        _add(f"results/{level}/progress.csv", entry.get("progress"))
        _add(f"results/{level}/evals.csv", entry.get("evals"))
        ckpt = entry.get("checkpoint")
        if ckpt:
            _add(f"results/{level}/{Path(ckpt).name}", ckpt)
        _add(f"ket-qua-{level}.json", entry.get("eval_json"))
        _add(f"{level}.mp4", entry.get("video"))

    _add("bao-cao.pdf", cfg.get("report_pdf"))
    slides = cfg.get("slides")
    if slides:
        _add(f"slide{Path(slides).suffix or '.pptx'}", slides)

    if missing and not allow_partial:
        raise FileNotFoundError(f"Thiếu tệp bắt buộc để đóng gói: {', '.join(missing)}")
    return items


def build_package(
    manifest_path: str | Path,
    out_zip: str | Path,
    group: str | int | None = None,
    repo_dir: str | Path | None = None,
    allow_partial: bool = False,
) -> dict:
    """Build `nhom-<group>.zip` from committed git files and submission manifest."""
    repo = Path(repo_dir or ".").resolve()
    cfg = OmegaConf.load(manifest_path)
    grp = str(group if group is not None else (cfg.get("group_number") or "test"))
    root_prefix = f"nhom-{grp}"

    committed = _git_committed_files(repo)
    extra_items = _collect_manifest_files(cfg, repo, allow_partial=allow_partial)

    out_path = Path(out_zip).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in committed:
            arcname = f"{root_prefix}/{rel}"
            zf.writestr(arcname, _git_bytes(repo, f"HEAD:{rel}"))
            written.append(arcname)
        for arc_rel, src_path in sorted(extra_items, key=lambda x: x[0]):
            arcname = f"{root_prefix}/{arc_rel}"
            zf.write(src_path, arcname)
            written.append(arcname)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    return {"zip": str(out_path), "file_count": len(written), "size_mb": round(size_mb, 2)}


def _extract_eval_branch(env_source: str) -> str:
    m = re.search(r"if eval_mode:\n(?:\s+.*\n)+", env_source)
    return m.group(0).replace("\r\n", "\n") if m else ""


def _resolve_root(extract_dir: Path) -> Path:
    children = [p for p in extract_dir.iterdir() if p.is_dir()]
    if len(children) == 1 and (children[0] / "mario_ppo").exists():
        return children[0]
    return extract_dir


def verify_package(
    zip_path: str | Path,
    baseline_commit: str = "8840995",
    repo_dir: str | Path | None = None,
    skip_eval: bool = False,
    skip_pytest: bool = False,
    allow_partial: bool = False,
) -> dict:
    """Extract zip into a clean temp dir and verify all submission requirements."""
    zpath = Path(zip_path).resolve()
    repo = Path(repo_dir or ".").resolve()
    size_mb = round(zpath.stat().st_size / (1024 * 1024), 2)

    with zipfile.ZipFile(zpath) as zf:
        names = [n.replace("\\", "/") for n in zf.namelist()]

    stripped_names = [n.split("/", 1)[1] if "/" in n else n for n in names]
    forbidden_found = [n for n in stripped_names if _is_forbidden(n)]
    forbidden_clean = len(forbidden_found) == 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(tmp_dir)
        root = _resolve_root(tmp_dir)

        has_core = (root / "mario_ppo" / "evaluate.py").exists() and (root / "tests").exists()
        has_results = any((root / "results").glob("*/*.pt")) if (root / "results").exists() else False
        has_pdf = (root / "bao-cao.pdf").exists()
        has_slide = any(root.glob("slide.*"))
        files_complete = has_core and has_results and (allow_partial or (has_pdf and has_slide))

        # Check evaluate.py & eval_mode branch against baseline commit
        base_eval = _git_bytes(repo, f"{baseline_commit}:mario_ppo/evaluate.py").decode("utf-8").replace("\r\n", "\n")
        pkg_eval_path = root / "mario_ppo" / "evaluate.py"
        eval_ok = pkg_eval_path.exists() and pkg_eval_path.read_text(encoding="utf-8").replace("\r\n", "\n") == base_eval

        base_env = _git_bytes(repo, f"{baseline_commit}:mario_ppo/env.py").decode("utf-8").replace("\r\n", "\n")
        pkg_env_path = root / "mario_ppo" / "env.py"
        env_ok = pkg_env_path.exists() and (
            _extract_eval_branch(pkg_env_path.read_text(encoding="utf-8").replace("\r\n", "\n"))
            == _extract_eval_branch(base_env)
        )
        eval_invariant_ok = eval_ok and env_ok

        # Check PDF page count
        pdf_pages = count_pdf_pages(root / "bao-cao.pdf") if has_pdf else None
        pdf_ok = (pdf_pages is not None and pdf_pages <= 8) if not allow_partial else (pdf_pages is None or pdf_pages <= 8)

        # Run pytest on clean extracted code
        env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(root))
        pytest_ok = True
        if not skip_pytest:
            p = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=root, env=env, check=False)
            pytest_ok = p.returncode == 0

        # Re-run evaluate.py on every packaged level
        eval_reproduced: dict[str, bool] = {}
        if not skip_eval:
            for json_path in sorted(root.glob("ket-qua-*.json")):
                level = json_path.stem.removeprefix("ket-qua-")
                expected = json.loads(json_path.read_text(encoding="utf-8"))
                ckpts = sorted((root / "results" / level).glob("*.pt"))
                if not ckpts:
                    eval_reproduced[level] = False
                    continue
                out_tmp = tmp_dir / f"reval-{level}.json"
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "mario_ppo.evaluate",
                        "--ckpt",
                        str(ckpts[-1]),
                        "--level",
                        level,
                        "--episodes",
                        "20",
                        "--seed",
                        "2026",
                        "--out",
                        str(out_tmp),
                    ],
                    cwd=root,
                    env=env,
                    check=False,
                )
                if proc.returncode != 0 or not out_tmp.exists():
                    eval_reproduced[level] = False
                else:
                    actual = json.loads(out_tmp.read_text(encoding="utf-8"))
                    eval_reproduced[level] = abs(actual["flag_rate"] - expected["flag_rate"]) < 1e-6

    eval_repro_ok = all(eval_reproduced.values()) if eval_reproduced else (skip_eval or allow_partial)
    ok = files_complete and forbidden_clean and eval_invariant_ok and pdf_ok and pytest_ok and eval_repro_ok
    return {
        "ok": ok,
        "size_mb": size_mb,
        "files_complete": files_complete,
        "forbidden_clean": forbidden_clean,
        "forbidden_found": forbidden_found,
        "eval_invariant_ok": eval_invariant_ok,
        "pdf_pages": pdf_pages,
        "pdf_ok": pdf_ok,
        "pytest_ok": pytest_ok,
        "eval_reproduced": eval_reproduced,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Tạo tệp nhom-<số>.zip")
    b.add_argument("--group", default=None, help="Số nhóm (vd. 7 hoặc test)")
    b.add_argument("--manifest", default="configs/submission.yaml")
    b.add_argument("--out", default=None, help="Đường dẫn file zip đầu ra")
    b.add_argument("--allow-partial", action="store_true", help="Cho phép thiếu file khi đóng gói thử")

    v = sub.add_parser("verify", help="Kiểm tra gói nộp trên thư mục sạch")
    v.add_argument("--zip", required=True, help="Đường dẫn file zip cần kiểm tra")
    v.add_argument("--baseline-commit", default="8840995")
    v.add_argument("--skip-eval", action="store_true")
    v.add_argument("--skip-pytest", action="store_true")
    v.add_argument("--allow-partial", action="store_true")

    args = p.parse_args(argv)
    if args.cmd == "build":
        grp = args.group or "test"
        out = args.out or f"nhom-{grp}.zip"
        info = build_package(args.manifest, out, group=args.group, allow_partial=args.allow_partial)
        print(f"Đã tạo {info['zip']}: {info['file_count']} tệp ({info['size_mb']} MB)")
        return 0

    report = verify_package(
        args.zip,
        baseline_commit=args.baseline_commit,
        skip_eval=args.skip_eval,
        skip_pytest=args.skip_pytest,
        allow_partial=args.allow_partial,
    )
    print(f"Tổng dung lượng: {report['size_mb']} MB")
    print(f"[{'PASS' if report['files_complete'] else 'FAIL'}] Đủ tệp bắt buộc")
    print(f"[{'PASS' if report['forbidden_clean'] else 'FAIL'}] Không chứa tệp cấm")
    print(f"[{'PASS' if report['eval_invariant_ok'] else 'FAIL'}] evaluate.py và eval_mode khớp bản gốc")
    print(f"[{'PASS' if report['pdf_ok'] else 'FAIL'}] Báo cáo PDF <= 8 trang (hiện tại: {report['pdf_pages']})")
    print(f"[{'PASS' if report['pytest_ok'] else 'FAIL'}] Toàn bộ pytest qua trên bản giải nén")
    if not report["eval_reproduced"]:
        status = "SKIP" if (args.skip_eval or args.allow_partial) else "FAIL"
        print(f"[{status}] Không có ket-qua-*.json trong gói để tái lập evaluate.py")
    for lvl, matched in report["eval_reproduced"].items():
        print(f"[{'PASS' if matched else 'FAIL'}] Tái lập evaluate.py màn {lvl}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
